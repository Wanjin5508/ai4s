"""
Profit-Oriented Pipeline v3.1: price top-k + residual hybrid window rerank

用途：
1. 复用 v2 的收益导向价格模型选择逻辑；
2. 用最佳价格模型/融合模型为每天生成 top-k 合法 tc/td 候选；
3. 训练 window_profit_model 直接预测候选窗口真实收益；
4. 在验证集上搜索 rerank threshold；
5. 如果 rerank 验证收益高于 price-only，则默认导出 rerank 提交；否则自动回退到 price-only；
6. 同时导出 price-only 和 rerank 两份提交，方便分别提交测试。

运行：
    python run_profit_v3_window_rerank.py

输出：
    outputs/predictions/sklearn_baseline_output.csv
    outputs/submissions/output.csv                  # 自动选择后的主提交
    outputs/submissions/output_price_only.csv       # price-only 对照提交
    outputs/submissions/output_window_rerank.csv    # rerank 对照提交
    outputs/reports/profit_v3_price_model_selection.csv
    outputs/reports/profit_v3_window_rerank_selection.csv
    outputs/reports/profit_v3_hybrid_residual_selection.csv
"""

from __future__ import annotations

import warnings
from pathlib import Path
from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd
import yaml

from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.ensemble import (
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    ExtraTreesRegressor,
    RandomForestRegressor,
    VotingRegressor,
)

try:
    from src.energy_pipeline.data.nwp_feature_engineer import (
        build_or_load_nwp_features,
        merge_nwp_into_main_df,
    )
except ImportError:
    # 兼容把 nwp_feature_engineer.py 放在项目根目录的情况。
    from nwp_feature_engineer import (
        build_or_load_nwp_features,
        merge_nwp_into_main_df,
    )

warnings.filterwarnings("ignore")


# =========================
# 全局配置
# =========================

RANDOM_STATE = 42
CONFIG_CANDIDATES = [Path("configs/config.yaml"), Path("config.yaml")]

OUTPUT_PRED_DIR = Path("outputs/predictions")
OUTPUT_SUB_DIR = Path("outputs/submissions")
OUTPUT_REPORT_DIR = Path("outputs/reports")

OUTPUT_PRED_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_SUB_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_REPORT_DIR.mkdir(parents=True, exist_ok=True)

POINTS_PER_DAY = 96
WINDOW_SIZE = 8
POWER_ABS = 1000
TOPK_CANDIDATES = 60


# =========================
# 基础工具
# =========================

def load_config() -> dict:
    for p in CONFIG_CANDIDATES:
        if p.exists():
            with open(p, "r", encoding="utf-8") as f:
                return yaml.safe_load(f)
    raise FileNotFoundError("未找到 configs/config.yaml 或 config.yaml")


def get_nested(d: dict, keys: list[str], default=None):
    cur = d
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur


def build_nwp_builder_if_enabled(config: dict):
    """按 config.nwp 初始化 NWP 特征缓存。

    关键点：v3.1 是独立收益导向脚本，不经过普通 DataPipeline，
    因此必须在本脚本内部显式加载 parquet 缓存并合并 NWP。
    """
    nwp_cfg = get_nested(config, ["nwp"], {}) or {}

    if not bool(nwp_cfg.get("enabled", False)):
        print("[NWP-CHECK] nwp.enabled=false，跳过 NWP 特征")
        return None

    nwp_builder = build_or_load_nwp_features(
        nwp_dir=nwp_cfg.get("dir", "data/external/all_nc"),
        parquet_dir=nwp_cfg.get("parquet_dir", "data/processed/nwp"),
        force_rebuild=bool(nwp_cfg.get("force_rebuild", False)),
        nc_date_format=nwp_cfg.get("nc_date_format", "%Y%m%d"),
    )

    slot_cols = nwp_builder.get_slot_feature_cols()
    print(f"[NWP-CHECK] NWP builder 已启用，slot 特征列数: {len(slot_cols)}")
    return nwp_builder


def append_nwp_slot_features(
    df: pd.DataFrame,
    nwp_builder,
    datetime_col: str,
    name: str,
) -> pd.DataFrame:
    """把 slot 级 NWP 特征合并到 v3.1 的价格模型输入表。

    合并键：date + slot。
    注意：slot 必须已经由 build_basic_features() 生成。
    """
    if nwp_builder is None:
        return df

    if "slot" not in df.columns:
        raise KeyError("NWP 合并前需要先调用 build_basic_features() 生成 slot 列")

    out = df.copy()
    out[datetime_col] = pd.to_datetime(out[datetime_col])
    out["date"] = out[datetime_col].dt.date

    out = merge_nwp_into_main_df(
        main_df=out,
        nwp_builder=nwp_builder,
        date_col="date",
        slot_col="slot",
    )

    nwp_cols = nwp_builder.get_slot_feature_cols()
    existing = [c for c in nwp_cols if c in out.columns]

    # 即使底层 merge 函数没有生成该列，也保证 feature_cols 中的列存在。
    if "nwp_missing_flag" not in out.columns:
        if existing:
            out["nwp_missing_flag"] = out[existing].isna().all(axis=1).astype(int)
        else:
            out["nwp_missing_flag"] = 1

    print(f"[NWP-CHECK] {name}: nwp_cols={len(existing)}")
    if existing:
        print(
            f"[NWP-CHECK] {name}: all_missing_ratio="
            f"{out[existing].isna().all(axis=1).mean():.4f}"
        )
        print(
            f"[NWP-CHECK] {name}: any_missing_ratio="
            f"{out[existing].isna().any(axis=1).mean():.4f}"
        )
        print(
            f"[NWP-CHECK] {name}: nwp_missing_flag_ratio="
            f"{out['nwp_missing_flag'].mean():.4f}"
        )
        print(f"[NWP-CHECK] {name}: date_range={out['date'].min()} ~ {out['date'].max()}")

    return out


def rmse(y_true, y_pred) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def mae(y_true, y_pred) -> float:
    return float(mean_absolute_error(y_true, y_pred))


# =========================
# 数据读取
# =========================

def load_data(config: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    train_feature_path = Path(get_nested(config, ["paths", "train_features_path"]))
    train_label_path = Path(get_nested(config, ["paths", "train_labels_path"]))
    test_feature_path = Path(get_nested(config, ["paths", "test_features_path"]))

    datetime_col = get_nested(config, ["data", "datetime_col"], "times")
    merge_on = get_nested(config, ["data", "merge_on"], datetime_col)
    target_col = get_nested(config, ["data", "target_col"], "A")

    df_feat = pd.read_csv(train_feature_path)
    df_label = pd.read_csv(train_label_path)
    df_test = pd.read_csv(test_feature_path)

    df_train = pd.merge(df_feat, df_label, on=merge_on, how="inner")
    df_train[datetime_col] = pd.to_datetime(df_train[datetime_col])
    df_test[datetime_col] = pd.to_datetime(df_test[datetime_col])

    df_train = df_train.sort_values(datetime_col).reset_index(drop=True)
    df_test = df_test.sort_values(datetime_col).reset_index(drop=True)

    if target_col not in df_train.columns:
        raise KeyError(f"训练数据缺少目标列: {target_col}")

    print(f"[data] train features: {df_feat.shape}, labels: {df_label.shape}, merged: {df_train.shape}")
    print(f"[data] test features: {df_test.shape}")

    return df_train, df_test


# =========================
# 安全特征工程：与 v2 / 当前管线保持一致
# =========================

def add_time_features(df: pd.DataFrame, datetime_col: str) -> pd.DataFrame:
    df = df.copy()
    df[datetime_col] = pd.to_datetime(df[datetime_col])

    df["hour"] = df[datetime_col].dt.hour
    df["minute"] = df[datetime_col].dt.minute
    df["dayofweek"] = df[datetime_col].dt.dayofweek
    df["month"] = df[datetime_col].dt.month
    df["day"] = df[datetime_col].dt.day
    df["is_weekend"] = (df["dayofweek"] >= 5).astype(int)

    df["slot"] = df["hour"] * 4 + df["minute"] // 15

    df["slot_sin"] = np.sin(2 * np.pi * df["slot"] / 96)
    df["slot_cos"] = np.cos(2 * np.pi * df["slot"] / 96)
    df["dow_sin"] = np.sin(2 * np.pi * df["dayofweek"] / 7)
    df["dow_cos"] = np.cos(2 * np.pi * df["dayofweek"] / 7)
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)

    df["is_morning_peak"] = df["hour"].between(7, 10).astype(int)
    df["is_evening_peak"] = df["hour"].between(17, 21).astype(int)
    df["is_peak_hour"] = ((df["is_morning_peak"] == 1) | (df["is_evening_peak"] == 1)).astype(int)

    return df


def add_power_system_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    eps = 1e-6

    load = df["系统负荷预测值"]
    wind_solar = df["风光总加预测值"]
    tie = df["联络线预测值"]
    wind = df["风电预测值"]
    pv = df["光伏预测值"]
    hydro = df["水电预测值"]
    non_market = df["非市场化机组预测值"]

    df["net_load_pred"] = load - wind_solar
    df["supply_pred"] = wind + pv + hydro + non_market + tie
    df["supply_demand_gap"] = load - df["supply_pred"]

    df["renewable_ratio"] = wind_solar / (np.abs(load) + eps)
    df["wind_ratio_in_renewable"] = wind / (np.abs(wind_solar) + eps)
    df["pv_ratio_in_renewable"] = pv / (np.abs(wind_solar) + eps)

    df["tie_load_ratio"] = tie / (np.abs(load) + eps)
    df["hydro_load_ratio"] = hydro / (np.abs(load) + eps)
    df["non_market_load_ratio"] = non_market / (np.abs(load) + eps)
    df["wind_pv_consistency_gap"] = wind_solar - wind - pv

    return df


def add_intraday_context_features(df: pd.DataFrame, datetime_col: str) -> pd.DataFrame:
    df = df.copy()
    df["date_tmp"] = pd.to_datetime(df[datetime_col]).dt.date

    context_cols = [
        "系统负荷预测值",
        "风光总加预测值",
        "风电预测值",
        "光伏预测值",
        "net_load_pred",
        "supply_demand_gap",
    ]

    for col in context_cols:
        daily_mean = df.groupby("date_tmp")[col].transform("mean")
        daily_std = df.groupby("date_tmp")[col].transform("std").replace(0, np.nan)
        daily_min = df.groupby("date_tmp")[col].transform("min")
        daily_max = df.groupby("date_tmp")[col].transform("max")

        df[f"{col}_daily_mean"] = daily_mean
        df[f"{col}_daily_z"] = (df[col] - daily_mean) / (daily_std + 1e-6)
        df[f"{col}_daily_range_pos"] = (df[col] - daily_min) / (daily_max - daily_min + 1e-6)

        df[f"{col}_diff1"] = df.groupby("date_tmp")[col].diff(1).fillna(0)
        df[f"{col}_diff4"] = df.groupby("date_tmp")[col].diff(4).fillna(0)
        df[f"{col}_diff8"] = df.groupby("date_tmp")[col].diff(8).fillna(0)
        df[f"{col}_diff16"] = df.groupby("date_tmp")[col].diff(16).fillna(0)

    return df.drop(columns=["date_tmp"])


def add_intraday_rank_features(df: pd.DataFrame, datetime_col: str) -> pd.DataFrame:
    df = df.copy()
    df["date_tmp"] = pd.to_datetime(df[datetime_col]).dt.date

    rank_cols = [
        "系统负荷预测值",
        "风光总加预测值",
        "net_load_pred",
        "supply_demand_gap",
        "renewable_ratio",
    ]

    for col in rank_cols:
        df[f"{col}_daily_rank_pct"] = df.groupby("date_tmp")[col].rank(pct=True)

        rank_desc = df.groupby("date_tmp")[col].rank(method="first", ascending=False)
        rank_asc = df.groupby("date_tmp")[col].rank(method="first", ascending=True)

        df[f"{col}_is_daily_top8"] = (rank_desc <= 8).astype(int)
        df[f"{col}_is_daily_bottom8"] = (rank_asc <= 8).astype(int)

    return df.drop(columns=["date_tmp"])


def add_interaction_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    df["net_load_x_slot_sin"] = df["net_load_pred"] * df["slot_sin"]
    df["net_load_x_slot_cos"] = df["net_load_pred"] * df["slot_cos"]
    df["renewable_ratio_x_slot_sin"] = df["renewable_ratio"] * df["slot_sin"]
    df["renewable_ratio_x_slot_cos"] = df["renewable_ratio"] * df["slot_cos"]
    df["supply_gap_x_is_peak_hour"] = df["supply_demand_gap"] * df["is_peak_hour"]

    return df


def build_basic_features(df: pd.DataFrame, datetime_col: str) -> pd.DataFrame:
    out = df.copy()
    out = add_time_features(out, datetime_col)
    out = add_power_system_features(out)
    out = add_intraday_context_features(out, datetime_col)
    out = add_intraday_rank_features(out, datetime_col)
    out = add_interaction_features(out)
    return out


def fit_price_profile(df: pd.DataFrame, target_col: str) -> dict:
    """
    在训练部分上拟合历史价格画像。

    注意：
      - 这里可以使用训练集真实价格 A，因为这些画像只在训练部分拟合；
      - apply 到验证集 / 测试集时只按 slot、dayofweek-slot、month-slot 做映射，
        不会读取验证集 / 测试集真实价格；
      - 独立脚本路径需要与模块化 FeatureEngineer 保持一致，补齐负电价和极端价画像。
    """
    tmp = df.copy()
    price = pd.to_numeric(tmp[target_col], errors="coerce")

    global_median = float(price.median())
    global_p01 = float(price.quantile(0.01))
    global_p99 = float(price.quantile(0.99))

    tmp["is_negative_price"] = (price < 0).astype(float)
    tmp["is_extreme_low_price"] = (price <= global_p01).astype(float)
    tmp["is_extreme_high_price"] = (price >= global_p99).astype(float)

    return {
        "global_median": global_median,
        "global_negative_rate": float(tmp["is_negative_price"].mean()),
        "global_extreme_low_rate": float(tmp["is_extreme_low_price"].mean()),
        "global_extreme_high_rate": float(tmp["is_extreme_high_price"].mean()),
        "global_p01": global_p01,
        "global_p99": global_p99,

        "slot_median": tmp.groupby("slot")[target_col].median().to_dict(),
        "dow_slot_median": tmp.groupby(["dayofweek", "slot"])[target_col].median().to_dict(),
        "month_slot_median": tmp.groupby(["month", "slot"])[target_col].median().to_dict(),

        "slot_negative_rate": tmp.groupby("slot")["is_negative_price"].mean().to_dict(),
        "dow_slot_negative_rate": tmp.groupby(["dayofweek", "slot"])["is_negative_price"].mean().to_dict(),
        "month_slot_negative_rate": tmp.groupby(["month", "slot"])["is_negative_price"].mean().to_dict(),

        "slot_extreme_low_rate": tmp.groupby("slot")["is_extreme_low_price"].mean().to_dict(),
        "dow_slot_extreme_low_rate": tmp.groupby(["dayofweek", "slot"])["is_extreme_low_price"].mean().to_dict(),
        "month_slot_extreme_low_rate": tmp.groupby(["month", "slot"])["is_extreme_low_price"].mean().to_dict(),

        "slot_extreme_high_rate": tmp.groupby("slot")["is_extreme_high_price"].mean().to_dict(),
        "dow_slot_extreme_high_rate": tmp.groupby(["dayofweek", "slot"])["is_extreme_high_price"].mean().to_dict(),
        "month_slot_extreme_high_rate": tmp.groupby(["month", "slot"])["is_extreme_high_price"].mean().to_dict(),
    }


def apply_price_profile(df: pd.DataFrame, profile: dict) -> pd.DataFrame:
    """
    将训练部分拟合出的历史价格画像映射到当前 DataFrame。

    所有画像特征都只依赖时间键：slot、dayofweek+slot、month+slot。
    因此可安全用于验证集和测试集。
    """
    df = df.copy()
    global_median = profile["global_median"]

    df["price_profile_slot"] = df["slot"].map(profile["slot_median"]).fillna(global_median)

    df["price_profile_dow_slot"] = [
        profile["dow_slot_median"].get((dow, slot), global_median)
        for dow, slot in zip(df["dayofweek"], df["slot"])
    ]

    df["price_profile_month_slot"] = [
        profile["month_slot_median"].get((month, slot), global_median)
        for month, slot in zip(df["month"], df["slot"])
    ]

    df["price_profile_blend"] = (
        0.40 * df["price_profile_slot"]
        + 0.35 * df["price_profile_dow_slot"]
        + 0.25 * df["price_profile_month_slot"]
    )

    df["price_profile_slot_minus_global"] = df["price_profile_slot"] - global_median
    df["price_profile_dow_slot_minus_slot"] = df["price_profile_dow_slot"] - df["price_profile_slot"]
    df["price_profile_month_slot_minus_slot"] = df["price_profile_month_slot"] - df["price_profile_slot"]

    slot_profile = pd.Series(profile["slot_median"])
    slot_rank = slot_profile.rank(pct=True).to_dict()
    df["price_profile_rank_by_slot"] = df["slot"].map(slot_rank).fillna(0.5)

    # =========================
    # 负电价历史画像
    # =========================
    global_neg_rate = profile.get("global_negative_rate", 0.0)

    df["price_profile_negative_rate_slot"] = (
        df["slot"].map(profile.get("slot_negative_rate", {})).fillna(global_neg_rate)
    )

    df["price_profile_negative_rate_dow_slot"] = [
        profile.get("dow_slot_negative_rate", {}).get((dow, slot), global_neg_rate)
        for dow, slot in zip(df["dayofweek"], df["slot"])
    ]

    df["price_profile_negative_rate_month_slot"] = [
        profile.get("month_slot_negative_rate", {}).get((month, slot), global_neg_rate)
        for month, slot in zip(df["month"], df["slot"])
    ]

    df["price_profile_negative_rate_blend"] = (
        0.40 * df["price_profile_negative_rate_slot"]
        + 0.35 * df["price_profile_negative_rate_dow_slot"]
        + 0.25 * df["price_profile_negative_rate_month_slot"]
    )

    # =========================
    # 极端低价 / 极端高价历史画像
    # =========================
    global_low_rate = profile.get("global_extreme_low_rate", 0.0)
    global_high_rate = profile.get("global_extreme_high_rate", 0.0)

    df["price_profile_extreme_low_rate_slot"] = (
        df["slot"].map(profile.get("slot_extreme_low_rate", {})).fillna(global_low_rate)
    )

    df["price_profile_extreme_low_rate_dow_slot"] = [
        profile.get("dow_slot_extreme_low_rate", {}).get((dow, slot), global_low_rate)
        for dow, slot in zip(df["dayofweek"], df["slot"])
    ]

    df["price_profile_extreme_low_rate_month_slot"] = [
        profile.get("month_slot_extreme_low_rate", {}).get((month, slot), global_low_rate)
        for month, slot in zip(df["month"], df["slot"])
    ]

    df["price_profile_extreme_low_rate_blend"] = (
        0.40 * df["price_profile_extreme_low_rate_slot"]
        + 0.35 * df["price_profile_extreme_low_rate_dow_slot"]
        + 0.25 * df["price_profile_extreme_low_rate_month_slot"]
    )

    df["price_profile_extreme_high_rate_slot"] = (
        df["slot"].map(profile.get("slot_extreme_high_rate", {})).fillna(global_high_rate)
    )

    df["price_profile_extreme_high_rate_dow_slot"] = [
        profile.get("dow_slot_extreme_high_rate", {}).get((dow, slot), global_high_rate)
        for dow, slot in zip(df["dayofweek"], df["slot"])
    ]

    df["price_profile_extreme_high_rate_month_slot"] = [
        profile.get("month_slot_extreme_high_rate", {}).get((month, slot), global_high_rate)
        for month, slot in zip(df["month"], df["slot"])
    ]

    df["price_profile_extreme_high_rate_blend"] = (
        0.40 * df["price_profile_extreme_high_rate_slot"]
        + 0.35 * df["price_profile_extreme_high_rate_dow_slot"]
        + 0.25 * df["price_profile_extreme_high_rate_month_slot"]
    )

    return df

def get_nwp_slot_features(
    config: dict,
    available_columns=None,
    nwp_builder=None,
) -> list[str]:
    """
    返回真正进入价格模型矩阵的 NWP slot 特征列。

    修复点：
    旧逻辑只读取 config.competition_features.nwp_slot_feature_cols。
    如果 config 没有手动列出全部 NWP 特征，模型通常只看到 nwp_missing_flag，
    即 NWP 列虽然已经 merge 到 DataFrame，却没有进入 prepare_matrix() 的白名单。

    优先级：
      1. config.competition_features.nwp_slot_feature_cols
         适合你手动精选少量物理特征；
      2. nwp_builder.get_slot_feature_cols()
         config 为空时，自动使用 parquet / builder 中的全部 slot 特征；
      3. available_columns 自动发现
         兜底识别已经 merge 到 DataFrame 的 NWP 列。

    注意：
      - nwp_missing_flag 会单独加入；
      - date、slot、valid_time_utc、valid_time_local 等辅助列不会进入模型；
      - 如果传入 available_columns，会自动过滤当前 DataFrame 中不存在的列。
    """
    if not bool(get_nested(config, ["nwp", "enabled"], False)):
        return []

    cfg_cols = get_nested(
        config,
        ["competition_features", "nwp_slot_feature_cols"],
        [],
    ) or []

    nwp_cols = list(cfg_cols)

    # config 没有手动列出时，优先从 builder 读取真实构建出的 NWP 列。
    if not nwp_cols and nwp_builder is not None:
        nwp_cols = list(nwp_builder.get_slot_feature_cols())

    # 最后兜底：从已 merge 的 DataFrame 列名中自动发现 NWP 特征。
    if not nwp_cols and available_columns is not None:
        exclude = {
            "times", "A", "date", "slot",
            "hour", "minute", "day", "month", "dayofweek",
            "is_weekend", "nwp_missing_flag",
            "valid_time_utc", "valid_time_local",
        }

        known_nwp_prefixes = (
            "u100_", "v100_", "t2m_", "tp_", "tcc_", "sp_", "ghi_",
            "wind_", "effective_ghi", "cooling_", "heating_",
            "is_heavy_cloud",
        )

        known_nwp_exact = {
            "wind_speed_100m",
            "wind_power_proxy",
            "wind_dir_sin",
            "wind_dir_cos",
            "effective_ghi",
            "t2m_celsius",
            "cooling_load_proxy",
            "heating_load_proxy",
            "is_heavy_cloud",
        }

        nwp_cols = [
            c for c in available_columns
            if c not in exclude
            and (
                c.startswith(known_nwp_prefixes)
                or c in known_nwp_exact
            )
        ]

    # 辅助缺失标记单独加入。它本身不是气象物理量，但对缺失日期有用。
    nwp_cols.append("nwp_missing_flag")

    # 去重并保持顺序。
    nwp_cols = list(dict.fromkeys(nwp_cols))

    # 避免 datetime / object 辅助列进入模型。
    forbidden_aux_cols = {
        "date",
        "slot",
        "valid_time_utc",
        "valid_time_local",
    }
    nwp_cols = [c for c in nwp_cols if c not in forbidden_aux_cols]

    if available_columns is not None:
        nwp_cols = [c for c in nwp_cols if c in available_columns]

    return nwp_cols


def get_model_features(
    config: dict,
    available_columns=None,
    nwp_builder=None,
) -> list[str]:
    """
    构造价格模型特征白名单。

    关键修复：
    当 nwp.enabled=true 时，NWP slot 特征必须进入 features。
    否则它们虽然存在于 DataFrame 中，但 prepare_matrix() 不会取这些列，
    模型实际只会看到非 NWP 特征，甚至只看到 nwp_missing_flag。
    """
    raw_feature_cols = get_nested(
        config,
        ["competition_features", "raw_feature_cols"],
        [
            "系统负荷预测值",
            "风光总加预测值",
            "联络线预测值",
            "风电预测值",
            "光伏预测值",
            "水电预测值",
            "非市场化机组预测值",
        ],
    )

    time_features = [
        "hour", "minute", "dayofweek", "month", "day",
        "is_weekend", "slot",
        "slot_sin", "slot_cos", "dow_sin", "dow_cos", "month_sin", "month_cos",
        "is_morning_peak", "is_evening_peak", "is_peak_hour",
    ]

    system_features = [
        "net_load_pred", "supply_pred", "supply_demand_gap", "renewable_ratio",
        "wind_ratio_in_renewable", "pv_ratio_in_renewable",
        "tie_load_ratio", "hydro_load_ratio", "non_market_load_ratio",
        "wind_pv_consistency_gap",
    ]

    context_base_cols = [
        "系统负荷预测值", "风光总加预测值", "风电预测值", "光伏预测值",
        "net_load_pred", "supply_demand_gap",
    ]

    context_features = []
    for col in context_base_cols:
        context_features.extend([
            f"{col}_daily_mean",
            f"{col}_daily_z",
            f"{col}_daily_range_pos",
            f"{col}_diff1",
            f"{col}_diff4",
            f"{col}_diff8",
            f"{col}_diff16",
        ])

    rank_features = []
    for col in ["系统负荷预测值", "风光总加预测值", "net_load_pred", "supply_demand_gap", "renewable_ratio"]:
        rank_features.extend([
            f"{col}_daily_rank_pct",
            f"{col}_is_daily_top8",
            f"{col}_is_daily_bottom8",
        ])

    interaction_features = [
        "net_load_x_slot_sin",
        "net_load_x_slot_cos",
        "renewable_ratio_x_slot_sin",
        "renewable_ratio_x_slot_cos",
        "supply_gap_x_is_peak_hour",
    ]

    profile_features = [
        "price_profile_slot",
        "price_profile_dow_slot",
        "price_profile_month_slot",
        "price_profile_blend",
        "price_profile_slot_minus_global",
        "price_profile_dow_slot_minus_slot",
        "price_profile_month_slot_minus_slot",
        "price_profile_rank_by_slot",

        # 负电价历史画像。蒙西负电价不是脏数据，而是重要低价/充电机会信号。
        "price_profile_negative_rate_slot",
        "price_profile_negative_rate_dow_slot",
        "price_profile_negative_rate_month_slot",
        "price_profile_negative_rate_blend",

        # 极端低价 / 极端高价历史画像。
        "price_profile_extreme_low_rate_slot",
        "price_profile_extreme_low_rate_dow_slot",
        "price_profile_extreme_low_rate_month_slot",
        "price_profile_extreme_low_rate_blend",
        "price_profile_extreme_high_rate_slot",
        "price_profile_extreme_high_rate_dow_slot",
        "price_profile_extreme_high_rate_month_slot",
        "price_profile_extreme_high_rate_blend",
    ]

    nwp_slot_features = get_nwp_slot_features(
        config=config,
        available_columns=available_columns,
        nwp_builder=nwp_builder,
    )

    features = (
        list(raw_feature_cols)
        + time_features
        + system_features
        + context_features
        + rank_features
        + interaction_features
        + profile_features
        + nwp_slot_features
    )

    # 去重，防止手动 config 与自动 builder 重复。
    features = list(dict.fromkeys(features))

    if available_columns is not None:
        features = [c for c in features if c in available_columns]

    forbidden_keywords = get_nested(config, ["competition_features", "forbidden_keywords"], ["实际值"])
    bad = [c for c in features if any(k in c for k in forbidden_keywords)]
    if bad:
        raise ValueError(f"模型特征中不允许包含实际值列: {bad}")

    return features


def prepare_matrix(
    df: pd.DataFrame,
    features: list[str],
    fill_values: pd.Series | None = None,
) -> tuple[pd.DataFrame, pd.Series]:
    missing = [c for c in features if c not in df.columns]
    if missing:
        raise KeyError(f"当前数据缺少特征列: {missing}")

    X = df[features].replace([np.inf, -np.inf], np.nan)

    if fill_values is None:
        fill_values = X.median(numeric_only=True).fillna(0)

    X = X.fillna(fill_values)
    return X, fill_values


def check_nwp_features_used(
    stage: str,
    frame: pd.DataFrame,
    features: list[str],
    nwp_builder=None,
) -> None:
    """
    硬检查：确认 NWP 列不仅存在于 DataFrame 中，而且真实进入模型特征白名单。

    目标日志：
      frame_nwp_cols > 0 且 used_nwp_cols > 1

    如果 frame 中有大量 NWP 列，但 features 里只有 nwp_missing_flag，
    说明气象特征仍然被 prepare_matrix() 白名单过滤掉，必须立刻报错。
    """
    if nwp_builder is not None:
        expected_nwp_cols = list(nwp_builder.get_slot_feature_cols())
    else:
        expected_nwp_cols = []

    if not expected_nwp_cols:
        known_nwp_prefixes = (
            "u100_", "v100_", "t2m_", "tp_", "tcc_", "sp_", "ghi_",
            "wind_", "effective_ghi", "cooling_", "heating_",
            "is_heavy_cloud",
        )
        known_nwp_exact = {
            "wind_speed_100m",
            "wind_power_proxy",
            "wind_dir_sin",
            "wind_dir_cos",
            "effective_ghi",
            "t2m_celsius",
            "cooling_load_proxy",
            "heating_load_proxy",
            "is_heavy_cloud",
        }
        expected_nwp_cols = [
            c for c in frame.columns
            if c.startswith(known_nwp_prefixes) or c in known_nwp_exact
        ]

    frame_nwp_cols = [c for c in expected_nwp_cols if c in frame.columns]
    used_nwp_cols = [c for c in features if c in frame_nwp_cols]
    used_missing_flag = "nwp_missing_flag" in features

    print(
        f"[NWP-FEATURE-CHECK] {stage}: "
        f"frame_nwp_cols={len(frame_nwp_cols)}, "
        f"used_nwp_cols={len(used_nwp_cols)}, "
        f"used_nwp_missing_flag={int(used_missing_flag)}"
    )
    if used_nwp_cols:
        print(f"[NWP-FEATURE-CHECK] {stage}: used_nwp_cols_sample={used_nwp_cols[:20]}")

    if frame_nwp_cols and len(used_nwp_cols) == 0:
        raise RuntimeError(
            f"{stage}: NWP 物理特征已存在于 DataFrame，但没有进入模型 features。"
            f"frame_nwp_cols={len(frame_nwp_cols)}, used_nwp_cols={len(used_nwp_cols)}"
        )




# =========================
# 日期切分
# =========================

def split_by_complete_days(df: pd.DataFrame, datetime_col: str, val_ratio: float = 0.2):
    df = df.copy().sort_values(datetime_col).reset_index(drop=True)
    df["date_tmp"] = pd.to_datetime(df[datetime_col]).dt.date

    dates = np.array(sorted(df["date_tmp"].unique()))
    n_val_days = max(1, int(round(len(dates) * val_ratio)))

    train_dates = set(dates[:-n_val_days])
    val_dates = set(dates[-n_val_days:])

    train_df = df[df["date_tmp"].isin(train_dates)].drop(columns=["date_tmp"]).reset_index(drop=True)
    val_df = df[df["date_tmp"].isin(val_dates)].drop(columns=["date_tmp"]).reset_index(drop=True)
    return train_df, val_df


# =========================
# 官方合法窗口策略
# =========================

def optimize_one_day_strategy(
    prices,
    min_predicted_profit: float = 0.0,
    points_per_day: int = 96,
    window_size: int = 8,
    power_abs: int = 1000,
):
    prices = np.asarray(prices, dtype=float)
    power = np.zeros(points_per_day, dtype=int)

    if len(prices) != points_per_day:
        return power, 0.0, -1, -1

    cumsum = np.concatenate([[0.0], np.cumsum(prices)])
    window_sum = cumsum[window_size:] - cumsum[:-window_size]

    best_profit = -np.inf
    best_tc = -1
    best_td = -1

    for tc in range(0, 81):
        charge_sum = window_sum[tc]
        for td in range(tc + window_size, 89):
            discharge_sum = window_sum[td]
            profit = power_abs * (discharge_sum - charge_sum)
            if profit > best_profit:
                best_profit = profit
                best_tc = tc
                best_td = td

    if best_profit > min_predicted_profit:
        power[best_tc:best_tc + window_size] = -power_abs
        power[best_td:best_td + window_size] = power_abs
        return power, float(best_profit), int(best_tc), int(best_td)

    return power, 0.0, -1, -1


def get_topk_candidates_by_pred_price(
    prices,
    k: int = TOPK_CANDIDATES,
    window_size: int = WINDOW_SIZE,
    power_abs: int = POWER_ABS,
) -> list[tuple[int, int, float]]:
    """返回按预测价差收益排序的 top-k 合法 tc/td 候选。"""
    prices = np.asarray(prices, dtype=float)
    cumsum = np.concatenate([[0.0], np.cumsum(prices)])
    window_sum = cumsum[window_size:] - cumsum[:-window_size]

    records = []
    for tc in range(0, 81):
        charge_sum = window_sum[tc]
        for td in range(tc + window_size, 89):
            discharge_sum = window_sum[td]
            pred_profit = power_abs * (discharge_sum - charge_sum)
            records.append((tc, td, float(pred_profit)))

    records.sort(key=lambda x: x[2], reverse=True)
    return records[:k]


def build_threshold_grid(times, pred_price) -> np.ndarray:
    tmp = pd.DataFrame({"times": pd.to_datetime(times), "pred": pred_price})
    tmp["date"] = tmp["times"].dt.date

    best_profits = []
    for _, g in tmp.groupby("date", sort=True):
        if len(g) != POINTS_PER_DAY:
            continue
        _, best_profit, _, _ = optimize_one_day_strategy(
            g["pred"].values,
            min_predicted_profit=-np.inf,
            points_per_day=POINTS_PER_DAY,
            window_size=WINDOW_SIZE,
            power_abs=POWER_ABS,
        )
        best_profits.append(best_profit)

    if len(best_profits) == 0:
        return np.array([0.0])

    best_profits = np.asarray(best_profits, dtype=float)
    max_profit = max(1.0, float(np.nanmax(best_profits)))

    grid = np.unique(np.concatenate([
        np.array([0.0]),
        np.linspace(0.0, 0.95 * max_profit, 45),
        np.nanpercentile(best_profits, [10, 20, 30, 40, 50, 60, 70, 80, 85, 90, 95]),
    ]))

    grid = grid[np.isfinite(grid)]
    grid = np.maximum(grid, 0.0)
    return np.sort(grid)


def backtest_thresholds(times, true_price, pred_price, threshold_grid) -> pd.DataFrame:
    df = pd.DataFrame({
        "times": pd.to_datetime(times),
        "true": np.asarray(true_price, dtype=float),
        "pred": np.asarray(pred_price, dtype=float),
    }).sort_values("times").reset_index(drop=True)

    df["date"] = df["times"].dt.date
    records = []

    for th in threshold_grid:
        daily_profits = []
        trade_days = 0
        negative_days = 0

        for _, g in df.groupby("date", sort=True):
            if len(g) != POINTS_PER_DAY:
                continue

            power, _, _, _ = optimize_one_day_strategy(
                g["pred"].values,
                min_predicted_profit=float(th),
                points_per_day=POINTS_PER_DAY,
                window_size=WINDOW_SIZE,
                power_abs=POWER_ABS,
            )

            # 与 baseline/v4 风格保持一致：不乘 0.25。
            actual_profit = float(np.sum(g["true"].values * power))
            daily_profits.append(actual_profit)

            if np.any(power != 0):
                trade_days += 1
                if actual_profit < 0:
                    negative_days += 1

        if daily_profits:
            records.append({
                "threshold": float(th),
                "mean_daily_profit": float(np.mean(daily_profits)),
                "total_profit": float(np.sum(daily_profits)),
                "trade_days": int(trade_days),
                "negative_profit_days": int(negative_days),
                "total_days": int(len(daily_profits)),
            })

    return pd.DataFrame(records).sort_values(
        ["mean_daily_profit", "negative_profit_days"],
        ascending=[False, True],
    ).reset_index(drop=True)


def oracle_profit(times, true_price) -> dict:
    df = pd.DataFrame({
        "times": pd.to_datetime(times),
        "true": np.asarray(true_price, dtype=float),
    }).sort_values("times").reset_index(drop=True)
    df["date"] = df["times"].dt.date

    daily = []
    for _, g in df.groupby("date", sort=True):
        if len(g) != POINTS_PER_DAY:
            continue
        power, _, _, _ = optimize_one_day_strategy(
            g["true"].values,
            min_predicted_profit=0.0,
            points_per_day=POINTS_PER_DAY,
            window_size=WINDOW_SIZE,
            power_abs=POWER_ABS,
        )
        daily.append(float(np.sum(g["true"].values * power)))

    return {
        "mean_daily_profit": float(np.mean(daily)) if daily else 0.0,
        "total_profit": float(np.sum(daily)) if daily else 0.0,
        "total_days": len(daily),
    }


def make_submission_from_pred(times, pred_price, best_threshold: float, datetime_col: str) -> pd.DataFrame:
    df = pd.DataFrame({
        datetime_col: pd.to_datetime(times),
        "pred": np.asarray(pred_price, dtype=float),
    }).sort_values(datetime_col).reset_index(drop=True)

    df["date"] = df[datetime_col].dt.date
    outputs = []

    for _, g in df.groupby("date", sort=True):
        if len(g) != POINTS_PER_DAY:
            continue
        power, _, _, _ = optimize_one_day_strategy(
            g["pred"].values,
            min_predicted_profit=best_threshold,
            points_per_day=POINTS_PER_DAY,
            window_size=WINDOW_SIZE,
            power_abs=POWER_ABS,
        )
        outputs.append(pd.DataFrame({
            datetime_col: g[datetime_col].values,
            "实时价格": g["pred"].values,
            "power": power,
        }))

    if not outputs:
        return pd.DataFrame(columns=[datetime_col, "实时价格", "power"])
    return pd.concat(outputs, axis=0).reset_index(drop=True)


# =========================
# 价格模型
# =========================

def make_model_builders() -> dict[str, Callable[[], object]]:
    builders: dict[str, Callable[[], object]] = {}

    builders["gbr_fast_current"] = lambda: GradientBoostingRegressor(
        n_estimators=80,
        learning_rate=0.05,
        max_depth=3,
        random_state=RANDOM_STATE,
    )

    builders["gbr_strong"] = lambda: GradientBoostingRegressor(
        loss="squared_error",
        n_estimators=350,
        learning_rate=0.035,
        max_depth=4,
        min_samples_leaf=20,
        subsample=0.85,
        random_state=RANDOM_STATE,
    )

    builders["hgb"] = lambda: HistGradientBoostingRegressor(
        loss="squared_error",
        learning_rate=0.035,
        max_iter=700,
        max_leaf_nodes=31,
        l2_regularization=0.03,
        early_stopping=True,
        validation_fraction=0.12,
        n_iter_no_change=50,
        random_state=RANDOM_STATE,
    )

    builders["extra_trees"] = lambda: ExtraTreesRegressor(
        n_estimators=450,
        max_depth=None,
        min_samples_leaf=3,
        max_features=0.85,
        bootstrap=False,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    builders["random_forest"] = lambda: RandomForestRegressor(
        n_estimators=200,
        max_depth=16,
        min_samples_leaf=3,
        max_features=0.85,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    builders["safe_sklearn_voting"] = lambda: VotingRegressor(
        estimators=[
            ("hgb", builders["hgb"]()),
            ("gbr", builders["gbr_strong"]()),
            ("etr", builders["extra_trees"]()),
        ],
        weights=[0.45, 0.25, 0.30],
        n_jobs=None,
    )

    try:
        from lightgbm import LGBMRegressor

        builders["lightgbm_price"] = lambda: LGBMRegressor(
            objective="regression",
            n_estimators=1200,
            learning_rate=0.025,
            num_leaves=47,
            max_depth=-1,
            min_child_samples=35,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_alpha=0.05,
            reg_lambda=1.0,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            force_col_wise=True,
            verbosity=-1,
        )

        builders["lightgbm_price_deep"] = lambda: LGBMRegressor(
            objective="regression",
            n_estimators=900,
            learning_rate=0.03,
            num_leaves=79,
            max_depth=-1,
            min_child_samples=45,
            subsample=0.80,
            colsample_bytree=0.80,
            reg_alpha=0.1,
            reg_lambda=1.5,
            random_state=RANDOM_STATE + 7,
            n_jobs=-1,
            force_col_wise=True,
            verbosity=-1,
        )
    except Exception as e:
        print(f"[model] LightGBM 不可用，跳过价格模型。原因: {e}")

    try:
        from catboost import CatBoostRegressor

        builders["catboost_price"] = lambda: CatBoostRegressor(
            loss_function="RMSE",
            iterations=700,
            learning_rate=0.035,
            depth=6,
            l2_leaf_reg=5.0,
            random_seed=RANDOM_STATE,
            verbose=False,
            allow_writing_files=False,
        )
    except Exception as e:
        print(f"[model] CatBoost 不可用，跳过价格模型。原因: {e}")

    return builders


@dataclass
class CandidateResult:
    name: str
    kind: str
    model_names: list[str]
    weights: list[float]
    rmse: float
    mae: float
    best_threshold: float
    mean_daily_profit: float
    total_profit: float
    trade_days: int
    negative_profit_days: int
    total_days: int
    oracle_mean_daily_profit: float
    regret: float


def evaluate_prediction_candidate(
    name: str,
    kind: str,
    model_names: list[str],
    weights: list[float],
    val_times,
    y_val,
    y_pred,
) -> CandidateResult:
    threshold_grid = build_threshold_grid(val_times, y_pred)
    threshold_result = backtest_thresholds(val_times, y_val, y_pred, threshold_grid)
    if len(threshold_result) == 0:
        raise RuntimeError(f"{name} 没有有效阈值搜索结果")

    best = threshold_result.iloc[0]
    oracle = oracle_profit(val_times, y_val)

    return CandidateResult(
        name=name,
        kind=kind,
        model_names=model_names,
        weights=weights,
        rmse=rmse(y_val, y_pred),
        mae=mae(y_val, y_pred),
        best_threshold=float(best["threshold"]),
        mean_daily_profit=float(best["mean_daily_profit"]),
        total_profit=float(best["total_profit"]),
        trade_days=int(best["trade_days"]),
        negative_profit_days=int(best["negative_profit_days"]),
        total_days=int(best["total_days"]),
        oracle_mean_daily_profit=float(oracle["mean_daily_profit"]),
        regret=float(oracle["mean_daily_profit"] - best["mean_daily_profit"]),
    )


# =========================
# Window rerank 特征和模型
# =========================

def window_stats(arr: np.ndarray, start: int, window_size: int = WINDOW_SIZE) -> dict[str, float]:
    w = np.asarray(arr[start:start + window_size], dtype=float)
    return {
        "mean": float(np.mean(w)),
        "std": float(np.std(w)),
        "min": float(np.min(w)),
        "max": float(np.max(w)),
        "sum": float(np.sum(w)),
        "first": float(w[0]),
        "last": float(w[-1]),
        "slope": float(w[-1] - w[0]),
    }


def get_window_curve_cols(df: pd.DataFrame) -> list[str]:
    """用于窗口统计的曲线列。保持克制，避免候选特征过多导致过拟合。"""
    preferred = [
        "系统负荷预测值",
        "风光总加预测值",
        "联络线预测值",
        "风电预测值",
        "光伏预测值",
        "水电预测值",
        "非市场化机组预测值",
        "net_load_pred",
        "supply_demand_gap",
        "renewable_ratio",
        "price_profile_blend",
        "price_profile_rank_by_slot",
        "price_profile_negative_rate_blend",
        "price_profile_extreme_low_rate_blend",
        "price_profile_extreme_high_rate_blend",

        # NWP slot 级曲线特征：只选物理意义强、可做窗口统计的少量列，
        # 避免把所有 NWP 统计列都展开成窗口特征导致过拟合。
        "wind_speed_100m",
        "wind_power_proxy",
        "wind_speed_100m_daily_z",
        "wind_speed_100m_daily_rank_pct",
        "effective_ghi",
        "effective_ghi_daily_z",
        "effective_ghi_daily_rank_pct",
        "ghi_mean",
        "tcc_mean",
        "is_heavy_cloud",
        "t2m_celsius",
        "cooling_load_proxy",
        "heating_load_proxy",

        "系统负荷预测值_daily_z",
        "风光总加预测值_daily_z",
        "net_load_pred_daily_z",
        "supply_demand_gap_daily_z",
        "系统负荷预测值_daily_rank_pct",
        "风光总加预测值_daily_rank_pct",
        "net_load_pred_daily_rank_pct",
        "supply_demand_gap_daily_rank_pct",
    ]
    return [c for c in preferred if c in df.columns]


def build_one_day_topk_candidates(
    day_df: pd.DataFrame,
    pred_prices: np.ndarray,
    datetime_col: str,
    target_col: str | None = None,
    topk: int = TOPK_CANDIDATES,
    window_curve_cols: list[str] | None = None,
) -> pd.DataFrame:
    day_df = day_df.sort_values(datetime_col).reset_index(drop=True)
    pred_prices = np.asarray(pred_prices, dtype=float)

    if len(day_df) != POINTS_PER_DAY or len(pred_prices) != POINTS_PER_DAY:
        return pd.DataFrame()

    if window_curve_cols is None:
        window_curve_cols = get_window_curve_cols(day_df)

    candidates = get_topk_candidates_by_pred_price(pred_prices, k=topk)
    best_price_profit = candidates[0][2] if candidates else 0.0

    # 可做窗口统计的曲线：预测价格 + 业务曲线。
    arrays: dict[str, np.ndarray] = {"pred_price": pred_prices}
    for col in window_curve_cols:
        arrays[col] = day_df[col].values.astype(float)

    if target_col is not None and target_col in day_df.columns:
        true_price = day_df[target_col].values.astype(float)
    else:
        true_price = None

    t0 = pd.to_datetime(day_df[datetime_col].iloc[0])
    dow = int(t0.dayofweek)
    month = int(t0.month)

    rows = []
    for rank, (tc, td, price_pred_profit) in enumerate(candidates, start=1):
        row = {
            "date": t0.date(),
            "tc": int(tc),
            "td": int(td),
            "candidate_rank_by_price": int(rank),
            "gap_slots": int(td - tc),
            "charge_hour": float(tc / 4.0),
            "discharge_hour": float(td / 4.0),
            "dayofweek": dow,
            "month": month,
            "is_weekend": int(dow >= 5),
            "price_pred_profit": float(price_pred_profit),
            "price_pred_profit_gap_to_best": float(best_price_profit - price_pred_profit),
            "price_pred_profit_ratio_to_best": float(price_pred_profit / (abs(best_price_profit) + 1e-6)),
        }

        for col, arr in arrays.items():
            cstats = window_stats(arr, tc)
            dstats = window_stats(arr, td)

            # 对每条曲线只保留较有意义的统计，避免特征爆炸。
            for k in ["mean", "std", "min", "max", "sum", "slope"]:
                row[f"charge_{col}_{k}"] = cstats[k]
                row[f"discharge_{col}_{k}"] = dstats[k]

            row[f"diff_{col}_sum"] = dstats["sum"] - cstats["sum"]
            row[f"diff_{col}_mean"] = dstats["mean"] - cstats["mean"]
            row[f"ratio_{col}_mean"] = dstats["mean"] / (abs(cstats["mean"]) + 1e-6)

        if true_price is not None:
            charge_sum = true_price[tc:tc + WINDOW_SIZE].sum()
            discharge_sum = true_price[td:td + WINDOW_SIZE].sum()
            row["target_profit"] = float(POWER_ABS * (discharge_sum - charge_sum))

        rows.append(row)

    return pd.DataFrame(rows)


def build_topk_candidate_dataset(
    frame: pd.DataFrame,
    pred_price: np.ndarray,
    datetime_col: str,
    target_col: str | None = None,
    topk: int = TOPK_CANDIDATES,
) -> pd.DataFrame:
    df = frame.copy().sort_values(datetime_col).reset_index(drop=True)
    pred_price = np.asarray(pred_price, dtype=float)

    if len(df) != len(pred_price):
        raise ValueError(f"frame 长度 {len(df)} 与 pred_price 长度 {len(pred_price)} 不一致")

    df["__pred_for_candidate__"] = pred_price
    df["date_tmp"] = pd.to_datetime(df[datetime_col]).dt.date
    window_curve_cols = get_window_curve_cols(df)

    outputs = []
    for _, day_df in df.groupby("date_tmp", sort=True):
        if len(day_df) != POINTS_PER_DAY:
            continue
        day_pred = day_df["__pred_for_candidate__"].values
        cand = build_one_day_topk_candidates(
            day_df=day_df.drop(columns=["date_tmp"]),
            pred_prices=day_pred,
            datetime_col=datetime_col,
            target_col=target_col,
            topk=topk,
            window_curve_cols=window_curve_cols,
        )
        if len(cand) > 0:
            outputs.append(cand)

    if not outputs:
        return pd.DataFrame()

    return pd.concat(outputs, axis=0).reset_index(drop=True)


def get_window_feature_cols(candidate_df: pd.DataFrame) -> list[str]:
    excluded = {"date", "target_profit"}
    cols = []
    for col in candidate_df.columns:
        if col in excluded:
            continue
        if pd.api.types.is_numeric_dtype(candidate_df[col]):
            cols.append(col)
    return cols


def prepare_window_matrix(
    candidate_df: pd.DataFrame,
    feature_cols: list[str],
    fill_values: pd.Series | None = None,
) -> tuple[np.ndarray, pd.Series]:
    X = candidate_df[feature_cols].replace([np.inf, -np.inf], np.nan)
    if fill_values is None:
        fill_values = X.median(numeric_only=True).fillna(0)
    X = X.fillna(fill_values)
    return X.values, fill_values


def make_window_model_builders() -> dict[str, Callable[[], object]]:
    builders: dict[str, Callable[[], object]] = {}

    builders["window_extra_trees"] = lambda: ExtraTreesRegressor(
        n_estimators=500,
        max_depth=None,
        min_samples_leaf=2,
        max_features=0.85,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    builders["window_gbr"] = lambda: GradientBoostingRegressor(
        loss="squared_error",
        n_estimators=300,
        learning_rate=0.035,
        max_depth=4,
        min_samples_leaf=20,
        subsample=0.85,
        random_state=RANDOM_STATE,
    )

    try:
        from lightgbm import LGBMRegressor

        builders["window_lightgbm"] = lambda: LGBMRegressor(
            objective="regression",
            n_estimators=900,
            learning_rate=0.03,
            num_leaves=63,
            max_depth=-1,
            min_child_samples=40,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_alpha=0.1,
            reg_lambda=1.0,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            force_col_wise=True,
            verbosity=-1,
        )
    except Exception as e:
        print(f"[window-model] LightGBM 不可用，跳过。原因: {e}")

    try:
        from catboost import CatBoostRegressor

        builders["window_catboost"] = lambda: CatBoostRegressor(
            loss_function="RMSE",
            iterations=700,
            learning_rate=0.035,
            depth=7,
            l2_leaf_reg=5.0,
            random_seed=RANDOM_STATE,
            verbose=False,
            allow_writing_files=False,
        )
    except Exception as e:
        print(f"[window-model] CatBoost 不可用，跳过。原因: {e}")

    return builders


@dataclass
class WindowRerankResult:
    name: str
    best_threshold: float
    mean_daily_profit: float
    total_profit: float
    trade_days: int
    negative_profit_days: int
    total_days: int


def build_window_threshold_grid(val_candidate_df: pd.DataFrame) -> np.ndarray:
    daily_max = val_candidate_df.groupby("date")["window_pred_profit"].max().values.astype(float)
    if len(daily_max) == 0:
        return np.array([0.0])

    max_profit = max(1.0, float(np.nanmax(daily_max)))
    grid = np.unique(np.concatenate([
        np.array([0.0]),
        np.linspace(0.0, 0.95 * max_profit, 45),
        np.nanpercentile(daily_max, [10, 20, 30, 40, 50, 60, 70, 80, 85, 90, 95]),
    ]))
    grid = grid[np.isfinite(grid)]
    grid = np.maximum(grid, 0.0)
    return np.sort(grid)


def evaluate_window_rerank_thresholds(
    val_candidate_df: pd.DataFrame,
    threshold_grid: np.ndarray,
) -> pd.DataFrame:
    records = []

    for th in threshold_grid:
        daily_profits = []
        trade_days = 0
        negative_days = 0

        for _, g in val_candidate_df.groupby("date", sort=True):
            if len(g) == 0:
                continue
            best_idx = g["window_pred_profit"].values.argmax()
            best_row = g.iloc[int(best_idx)]
            pred_profit = float(best_row["window_pred_profit"])

            if pred_profit > th:
                actual_profit = float(best_row["target_profit"])
                trade_days += 1
                if actual_profit < 0:
                    negative_days += 1
            else:
                actual_profit = 0.0

            daily_profits.append(actual_profit)

        if daily_profits:
            records.append({
                "threshold": float(th),
                "mean_daily_profit": float(np.mean(daily_profits)),
                "total_profit": float(np.sum(daily_profits)),
                "trade_days": int(trade_days),
                "negative_profit_days": int(negative_days),
                "total_days": int(len(daily_profits)),
            })

    return pd.DataFrame(records).sort_values(
        ["mean_daily_profit", "negative_profit_days"],
        ascending=[False, True],
    ).reset_index(drop=True)




def add_extra_thresholds(grid: np.ndarray, extra_thresholds: list[float] | None = None) -> np.ndarray:
    """把关键阈值强制加入搜索网格，保证 alpha=0 时能复现 price-only 阈值。"""
    if extra_thresholds is None:
        extra_thresholds = []
    extra = np.asarray([x for x in extra_thresholds if np.isfinite(x) and x >= 0], dtype=float)
    if len(extra) == 0:
        return np.sort(np.unique(grid))
    return np.sort(np.unique(np.concatenate([grid, extra])))


def evaluate_hybrid_residual_candidates(
    val_candidates: pd.DataFrame,
    residual_pred: np.ndarray,
    alpha: float,
    extra_thresholds: list[float] | None = None,
) -> pd.DataFrame:
    """
    hybrid score = price_pred_profit + alpha * residual_pred

    其中 residual_pred 学的是：真实收益 - price_pred_profit。
    alpha=0 时退化为纯 price-only top-k 选择；alpha>0 时只让 residual 模型做校正，
    避免 pure window model 完全推翻 price model 的强排序。
    """
    tmp = val_candidates.copy()
    tmp["window_pred_profit"] = tmp["price_pred_profit"].values.astype(float) + float(alpha) * np.asarray(residual_pred, dtype=float)
    grid = build_window_threshold_grid(tmp)
    grid = add_extra_thresholds(grid, extra_thresholds)
    return evaluate_window_rerank_thresholds(tmp, grid)


def make_submission_from_window_candidates(
    test_frame: pd.DataFrame,
    test_candidate_df: pd.DataFrame,
    window_pred_profit: np.ndarray,
    threshold: float,
    pred_price: np.ndarray,
    datetime_col: str,
) -> pd.DataFrame:
    df_time = test_frame.copy().sort_values(datetime_col).reset_index(drop=True)
    df_time["__pred_price__"] = np.asarray(pred_price, dtype=float)
    df_time["date"] = pd.to_datetime(df_time[datetime_col]).dt.date

    cand = test_candidate_df.copy()
    cand["window_pred_profit"] = np.asarray(window_pred_profit, dtype=float)

    outputs = []
    for date, day_df in df_time.groupby("date", sort=True):
        if len(day_df) != POINTS_PER_DAY:
            continue

        day_cand = cand[cand["date"] == date]
        power = np.zeros(POINTS_PER_DAY, dtype=int)

        if len(day_cand) > 0:
            best_idx = day_cand["window_pred_profit"].values.argmax()
            best_row = day_cand.iloc[int(best_idx)]
            if float(best_row["window_pred_profit"]) > threshold:
                tc = int(best_row["tc"])
                td = int(best_row["td"])
                power[tc:tc + WINDOW_SIZE] = -POWER_ABS
                power[td:td + WINDOW_SIZE] = POWER_ABS

        outputs.append(pd.DataFrame({
            datetime_col: day_df[datetime_col].values,
            "实时价格": day_df["__pred_price__"].values,
            "power": power,
        }))

    if not outputs:
        return pd.DataFrame(columns=[datetime_col, "实时价格", "power"])
    return pd.concat(outputs, axis=0).reset_index(drop=True)


# =========================
# 展示工具
# =========================

def print_price_results(results: list[CandidateResult]) -> None:
    rows = []
    for r in results:
        rows.append({
            "name": r.name,
            "kind": r.kind,
            "rmse": r.rmse,
            "mae": r.mae,
            "best_th": r.best_threshold,
            "val_profit": r.mean_daily_profit,
            "trade_days": r.trade_days,
            "neg_days": r.negative_profit_days,
            "regret": r.regret,
        })
    df = pd.DataFrame(rows).sort_values("val_profit", ascending=False)
    print("\n========== v3 价格模型收益导向评估 ==========")
    print(df.to_string(index=False))
    print("==========================================\n")


def print_window_results(results: list[WindowRerankResult], price_only_profit: float) -> None:
    rows = []
    for r in results:
        rows.append({
            "name": r.name,
            "best_th": r.best_threshold,
            "val_profit": r.mean_daily_profit,
            "trade_days": r.trade_days,
            "neg_days": r.negative_profit_days,
            "delta_vs_price_only": r.mean_daily_profit - price_only_profit,
        })
    df = pd.DataFrame(rows).sort_values("val_profit", ascending=False)
    print("\n========== v3 window rerank 评估 ==========")
    print(df.to_string(index=False))
    print("=========================================\n")


# =========================
# 主流程
# =========================

def main():
    config = load_config()

    datetime_col = get_nested(config, ["data", "datetime_col"], "times")
    target_col = get_nested(config, ["data", "target_col"], "A")
    val_ratio = float(get_nested(config, ["split", "validation_ratio"], 0.2))
    topk = int(get_nested(config, ["window_rerank", "topk_candidates"], TOPK_CANDIDATES))

    print("=" * 90)
    print("Profit-Oriented Pipeline v3.1: price top-k + residual hybrid window rerank")
    print("=" * 90)

    # 1. 数据和特征
    df_train_raw, df_test_raw = load_data(config)
    nwp_builder = build_nwp_builder_if_enabled(config)

    print("[features] 构建基础特征...")
    df_train_base = build_basic_features(df_train_raw, datetime_col)
    df_train_base = append_nwp_slot_features(
        df=df_train_base,
        nwp_builder=nwp_builder,
        datetime_col=datetime_col,
        name="validation_all_train",
    )

    train_part, val_part = split_by_complete_days(df_train_base, datetime_col, val_ratio=val_ratio)

    profile_for_val = fit_price_profile(train_part, target_col)
    train_part = apply_price_profile(train_part, profile_for_val)
    val_part = apply_price_profile(val_part, profile_for_val)

    features = get_model_features(
        config=config,
        available_columns=train_part.columns,
        nwp_builder=nwp_builder,
    )
    check_nwp_features_used(
        stage="validation",
        frame=train_part,
        features=features,
        nwp_builder=nwp_builder,
    )
    print(f"[features] price model 特征数量: {len(features)}")
    print("[features] 安全检查通过：显式特征，不包含实际值列。")

    X_train, fill_values = prepare_matrix(train_part, features)
    y_train = train_part[target_col].values
    X_val, _ = prepare_matrix(val_part, features, fill_values=fill_values)
    y_val = val_part[target_col].values
    val_times = val_part[datetime_col].values

    print(f"[split] train: {X_train.shape}, val: {X_val.shape}")

    # 2. 训练价格模型，收益导向选模
    builders = make_model_builders()
    print(f"[price-model] 候选模型: {list(builders.keys())}")

    fitted_models: dict[str, object] = {}
    train_preds: dict[str, np.ndarray] = {}
    val_preds: dict[str, np.ndarray] = {}
    price_results: list[CandidateResult] = []

    for name, builder in builders.items():
        print(f"[price-train] {name} ...")
        model = builder()
        model.fit(X_train, y_train)

        train_pred = np.asarray(model.predict(X_train), dtype=float)
        val_pred = np.asarray(model.predict(X_val), dtype=float)

        fitted_models[name] = model
        train_preds[name] = train_pred
        val_preds[name] = val_pred

        result = evaluate_prediction_candidate(
            name=name,
            kind="single",
            model_names=[name],
            weights=[1.0],
            val_times=val_times,
            y_val=y_val,
            y_pred=val_pred,
        )
        price_results.append(result)

        print(
            f"  -> rmse={result.rmse:.6f}, mae={result.mae:.6f}, "
            f"best_th={result.best_threshold:.2f}, val_profit={result.mean_daily_profit:.6f}, "
            f"trade_days={result.trade_days}, neg_days={result.negative_profit_days}"
        )

    # 3. 加入价格预测融合候选
    single_sorted = sorted(
        [r for r in price_results if r.kind == "single"],
        key=lambda r: r.mean_daily_profit,
        reverse=True,
    )

    def add_blend_candidate(name: str, model_names: list[str], weights: list[float]):
        weights_arr = np.asarray(weights, dtype=float)
        weights_arr = weights_arr / weights_arr.sum()

        blend_train = np.zeros_like(y_train, dtype=float)
        blend_val = np.zeros_like(y_val, dtype=float)
        for m, w in zip(model_names, weights_arr):
            blend_train += w * train_preds[m]
            blend_val += w * val_preds[m]

        train_preds[name] = blend_train
        val_preds[name] = blend_val

        result = evaluate_prediction_candidate(
            name=name,
            kind="blend",
            model_names=model_names,
            weights=weights_arr.tolist(),
            val_times=val_times,
            y_val=y_val,
            y_pred=blend_val,
        )
        price_results.append(result)

    if len(single_sorted) >= 2:
        top2 = [single_sorted[0].name, single_sorted[1].name]
        add_blend_candidate("blend_top2_equal", top2, [0.5, 0.5])
        add_blend_candidate("blend_top2_70_30", top2, [0.7, 0.3])

    if len(single_sorted) >= 3:
        top3 = [single_sorted[0].name, single_sorted[1].name, single_sorted[2].name]
        profits = np.array([max(r.mean_daily_profit, 1e-6) for r in single_sorted[:3]])
        weights = profits / profits.sum()
        add_blend_candidate("blend_top3_equal", top3, [1.0, 1.0, 1.0])
        add_blend_candidate("blend_top3_profit_weighted", top3, weights.tolist())

    price_results = sorted(
        price_results,
        key=lambda r: (r.mean_daily_profit, -r.negative_profit_days),
        reverse=True,
    )
    print_price_results(price_results)
    pd.DataFrame([r.__dict__ for r in price_results]).to_csv(
        OUTPUT_REPORT_DIR / "profit_v3_price_model_selection.csv",
        index=False,
        encoding="utf-8-sig",
    )

    best_price = price_results[0]
    print(f"[select-price] 最佳价格候选: {best_price.name}")
    print(f"[select-price] 类型: {best_price.kind}, 组成: {best_price.model_names}, 权重: {best_price.weights}")
    print(f"[select-price] 验证收益: {best_price.mean_daily_profit:.6f}, threshold={best_price.best_threshold:.6f}")

    # 4. 构造 top-k 候选并训练 window profit reranker
    backbone_train_pred = train_preds[best_price.name]
    backbone_val_pred = val_preds[best_price.name]

    print(f"[window] 生成 train top-{topk} 候选...")
    train_candidates = build_topk_candidate_dataset(
        frame=train_part,
        pred_price=backbone_train_pred,
        datetime_col=datetime_col,
        target_col=target_col,
        topk=topk,
    )

    print(f"[window] 生成 val top-{topk} 候选...")
    val_candidates = build_topk_candidate_dataset(
        frame=val_part,
        pred_price=backbone_val_pred,
        datetime_col=datetime_col,
        target_col=target_col,
        topk=topk,
    )

    if len(train_candidates) == 0 or len(val_candidates) == 0:
        raise RuntimeError("window candidate 数据为空，请检查日期完整性或 top-k 生成逻辑。")

    window_features = get_window_feature_cols(train_candidates)
    print(f"[window] train candidates: {train_candidates.shape}, val candidates: {val_candidates.shape}")
    print(f"[window] rerank 特征数量: {len(window_features)}")

    Xw_train, window_fill_values = prepare_window_matrix(train_candidates, window_features)
    yw_train = train_candidates["target_profit"].values.astype(float)

    Xw_val, _ = prepare_window_matrix(val_candidates, window_features, fill_values=window_fill_values)

    window_builders = make_window_model_builders()
    print(f"[window-model] 候选模型: {list(window_builders.keys())}")

    window_results: list[WindowRerankResult] = []
    fitted_window_models: dict[str, object] = {}
    val_window_preds: dict[str, np.ndarray] = {}

    for name, builder in window_builders.items():
        print(f"[window-train] {name} ...")
        model = builder()
        model.fit(Xw_train, yw_train)
        pred = np.asarray(model.predict(Xw_val), dtype=float)

        fitted_window_models[name] = model
        val_window_preds[name] = pred

        val_tmp = val_candidates.copy()
        val_tmp["window_pred_profit"] = pred
        th_grid = build_window_threshold_grid(val_tmp)
        th_result = evaluate_window_rerank_thresholds(val_tmp, th_grid)
        best_row = th_result.iloc[0]

        result = WindowRerankResult(
            name=name,
            best_threshold=float(best_row["threshold"]),
            mean_daily_profit=float(best_row["mean_daily_profit"]),
            total_profit=float(best_row["total_profit"]),
            trade_days=int(best_row["trade_days"]),
            negative_profit_days=int(best_row["negative_profit_days"]),
            total_days=int(best_row["total_days"]),
        )
        window_results.append(result)

        print(
            f"  -> best_th={result.best_threshold:.2f}, val_profit={result.mean_daily_profit:.6f}, "
            f"trade_days={result.trade_days}, neg_days={result.negative_profit_days}"
        )

    window_results = sorted(
        window_results,
        key=lambda r: (r.mean_daily_profit, -r.negative_profit_days),
        reverse=True,
    )

    print_window_results(window_results, price_only_profit=best_price.mean_daily_profit)
    pd.DataFrame([r.__dict__ for r in window_results]).to_csv(
        OUTPUT_REPORT_DIR / "profit_v3_window_rerank_selection.csv",
        index=False,
        encoding="utf-8-sig",
    )

    best_window = window_results[0]

    # 5.1 residual hybrid rerank：不让 window model 直接替代 price model，而是学习残差校正。
    print("[hybrid] 训练 residual hybrid rerank 模型...")
    residual_target = train_candidates["target_profit"].values.astype(float) - train_candidates["price_pred_profit"].values.astype(float)
    alpha_grid = np.array([0.0, 0.03, 0.05, 0.08, 0.10, 0.15, 0.20, 0.30, 0.50, 0.80, 1.00], dtype=float)

    hybrid_records = []
    val_hybrid_residual_preds: dict[str, np.ndarray] = {}

    for name, builder in window_builders.items():
        print(f"[hybrid-train] {name} residual ...")
        model = builder()
        model.fit(Xw_train, residual_target)
        residual_pred = np.asarray(model.predict(Xw_val), dtype=float)
        val_hybrid_residual_preds[name] = residual_pred

        for alpha in alpha_grid:
            th_result = evaluate_hybrid_residual_candidates(
                val_candidates=val_candidates,
                residual_pred=residual_pred,
                alpha=float(alpha),
                extra_thresholds=[best_price.best_threshold],
            )
            best_row = th_result.iloc[0]
            hybrid_records.append({
                "name": f"hybrid_residual_{name}_alpha_{alpha:.2f}",
                "window_model_name": name,
                "alpha": float(alpha),
                "best_threshold": float(best_row["threshold"]),
                "mean_daily_profit": float(best_row["mean_daily_profit"]),
                "total_profit": float(best_row["total_profit"]),
                "trade_days": int(best_row["trade_days"]),
                "negative_profit_days": int(best_row["negative_profit_days"]),
                "total_days": int(best_row["total_days"]),
                "delta_vs_price_only": float(best_row["mean_daily_profit"] - best_price.mean_daily_profit),
            })

    hybrid_df = pd.DataFrame(hybrid_records).sort_values(
        ["mean_daily_profit", "negative_profit_days"],
        ascending=[False, True],
    ).reset_index(drop=True)
    hybrid_df.to_csv(
        OUTPUT_REPORT_DIR / "profit_v3_hybrid_residual_selection.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print("\n========== v3.1 hybrid residual rerank 评估 ==========")
    print(hybrid_df.head(20).to_string(index=False))
    print("===================================================\n")

    best_hybrid = hybrid_df.iloc[0].to_dict()

    candidates_for_final = [
        ("price_only", best_price.mean_daily_profit),
        ("window_rerank", best_window.mean_daily_profit),
        ("hybrid_residual", float(best_hybrid["mean_daily_profit"])),
    ]
    final_mode = max(candidates_for_final, key=lambda x: x[1])[0]

    print(f"[select-window] 最佳 pure rerank 模型: {best_window.name}")
    print(f"[select-window] pure rerank 验证收益: {best_window.mean_daily_profit:.6f}, threshold={best_window.best_threshold:.6f}")
    print(f"[select-window] pure rerank 与 price-only 差值: {best_window.mean_daily_profit - best_price.mean_daily_profit:.6f}")
    print(f"[select-hybrid] 最佳 hybrid: {best_hybrid['name']}")
    print(f"[select-hybrid] hybrid 验证收益: {float(best_hybrid['mean_daily_profit']):.6f}, threshold={float(best_hybrid['best_threshold']):.6f}")
    print(f"[select-hybrid] hybrid 与 price-only 差值: {float(best_hybrid['delta_vs_price_only']):.6f}")
    print(f"[select-final] 主提交使用: {final_mode}")

    # 5. 全量重训价格模型 + 生成 full/test backbone pred
    print("[full] 构建全量训练集和测试集特征...")
    df_train_full = build_basic_features(df_train_raw, datetime_col)
    df_train_full = append_nwp_slot_features(
        df=df_train_full,
        nwp_builder=nwp_builder,
        datetime_col=datetime_col,
        name="full_train",
    )
    profile_full = fit_price_profile(df_train_full, target_col)
    df_train_full = apply_price_profile(df_train_full, profile_full)

    df_test_full = build_basic_features(df_test_raw, datetime_col)
    df_test_full = append_nwp_slot_features(
        df=df_test_full,
        nwp_builder=nwp_builder,
        datetime_col=datetime_col,
        name="test",
    )
    df_test_full = apply_price_profile(df_test_full, profile_full)

    check_nwp_features_used(
        stage="full_train",
        frame=df_train_full,
        features=features,
        nwp_builder=nwp_builder,
    )
    check_nwp_features_used(
        stage="test",
        frame=df_test_full,
        features=features,
        nwp_builder=nwp_builder,
    )

    X_full, full_fill_values = prepare_matrix(df_train_full, features)
    y_full = df_train_full[target_col].values
    X_test, _ = prepare_matrix(df_test_full, features, fill_values=full_fill_values)

    full_train_preds: dict[str, np.ndarray] = {}
    full_test_preds: dict[str, np.ndarray] = {}

    for model_name in best_price.model_names:
        print(f"[full-price-train] {model_name} ...")
        model = builders[model_name]()
        model.fit(X_full, y_full)
        full_train_preds[model_name] = np.asarray(model.predict(X_full), dtype=float)
        full_test_preds[model_name] = np.asarray(model.predict(X_test), dtype=float)

    backbone_full_pred = np.zeros(len(df_train_full), dtype=float)
    backbone_test_pred = np.zeros(len(df_test_full), dtype=float)
    for model_name, weight in zip(best_price.model_names, best_price.weights):
        backbone_full_pred += float(weight) * full_train_preds[model_name]
        backbone_test_pred += float(weight) * full_test_preds[model_name]

    # 6. price-only 提交
    price_pred_df = pd.DataFrame({
        datetime_col: df_test_full[datetime_col].values,
        target_col: backbone_test_pred,
    })
    price_path = OUTPUT_PRED_DIR / "sklearn_baseline_output.csv"
    price_pred_df.to_csv(price_path, index=False)
    print(f"[export] 价格预测文件: {price_path}")

    price_only_submission = make_submission_from_pred(
        times=df_test_full[datetime_col].values,
        pred_price=backbone_test_pred,
        best_threshold=best_price.best_threshold,
        datetime_col=datetime_col,
    )
    price_only_path = OUTPUT_SUB_DIR / "output_price_only.csv"
    price_only_submission.to_csv(price_only_path, index=False)
    print(f"[export] price-only 对照提交: {price_only_path}")

    # 7. 全量训练 window reranker + rerank 提交
    print(f"[full-window] 生成 full train top-{topk} 候选...")
    full_train_candidates = build_topk_candidate_dataset(
        frame=df_train_full,
        pred_price=backbone_full_pred,
        datetime_col=datetime_col,
        target_col=target_col,
        topk=topk,
    )

    print(f"[full-window] 生成 test top-{topk} 候选...")
    test_candidates = build_topk_candidate_dataset(
        frame=df_test_full,
        pred_price=backbone_test_pred,
        datetime_col=datetime_col,
        target_col=None,
        topk=topk,
    )

    # 用验证阶段选出来的 window_features，保证训练/推理列一致。
    missing_full = [c for c in window_features if c not in full_train_candidates.columns]
    missing_test = [c for c in window_features if c not in test_candidates.columns]
    if missing_full or missing_test:
        raise KeyError(f"window 特征列不一致。full缺失={missing_full}, test缺失={missing_test}")

    Xw_full, full_window_fill = prepare_window_matrix(full_train_candidates, window_features)
    yw_full = full_train_candidates["target_profit"].values.astype(float)
    Xw_test, _ = prepare_window_matrix(test_candidates, window_features, fill_values=full_window_fill)

    print(f"[full-window-train] {best_window.name} ...")
    final_window_model = window_builders[best_window.name]()
    final_window_model.fit(Xw_full, yw_full)
    test_window_pred = np.asarray(final_window_model.predict(Xw_test), dtype=float)

    rerank_submission = make_submission_from_window_candidates(
        test_frame=df_test_full,
        test_candidate_df=test_candidates,
        window_pred_profit=test_window_pred,
        threshold=best_window.best_threshold,
        pred_price=backbone_test_pred,
        datetime_col=datetime_col,
    )
    rerank_path = OUTPUT_SUB_DIR / "output_window_rerank.csv"
    rerank_submission.to_csv(rerank_path, index=False)
    print(f"[export] window-rerank 对照提交: {rerank_path}")

    # 8. hybrid residual rerank 对照提交
    print(f"[full-hybrid-train] {best_hybrid['window_model_name']} residual ...")
    hybrid_model = window_builders[str(best_hybrid["window_model_name"])]()
    hybrid_residual_target = full_train_candidates["target_profit"].values.astype(float) - full_train_candidates["price_pred_profit"].values.astype(float)
    hybrid_model.fit(Xw_full, hybrid_residual_target)
    test_hybrid_residual = np.asarray(hybrid_model.predict(Xw_test), dtype=float)
    test_hybrid_score = test_candidates["price_pred_profit"].values.astype(float) + float(best_hybrid["alpha"]) * test_hybrid_residual

    hybrid_submission = make_submission_from_window_candidates(
        test_frame=df_test_full,
        test_candidate_df=test_candidates,
        window_pred_profit=test_hybrid_score,
        threshold=float(best_hybrid["best_threshold"]),
        pred_price=backbone_test_pred,
        datetime_col=datetime_col,
    )
    hybrid_path = OUTPUT_SUB_DIR / "output_hybrid_residual.csv"
    hybrid_submission.to_csv(hybrid_path, index=False)
    print(f"[export] hybrid-residual 对照提交: {hybrid_path}")

    # 9. 主提交：验证集谁强用谁。alpha=0 可以自然回退到 price-only。
    if final_mode == "hybrid_residual":
        main_submission = hybrid_submission
    elif final_mode == "window_rerank":
        main_submission = rerank_submission
    else:
        main_submission = price_only_submission

    main_path = OUTPUT_SUB_DIR / "output.csv"
    main_submission.to_csv(main_path, index=False)
    print(f"[export] 主提交文件: {main_path}")

    print("=" * 90)
    print("v3.1 运行完成。")
    print(f"主提交: {main_path}")
    print(f"price-only 对照: {price_only_path}")
    print(f"window-rerank 对照: {rerank_path}")
    print(f"hybrid-residual 对照: {hybrid_path}")
    print("建议：优先提交 output.csv；如果 output.csv 不是 hybrid_residual，可把 output_hybrid_residual.csv 作为额外实验。")
    print("=" * 90)


if __name__ == "__main__":
    main()
