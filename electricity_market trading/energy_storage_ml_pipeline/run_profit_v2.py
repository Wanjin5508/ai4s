"""
收益导向高分实验脚本 v2

核心改动：
1. 不再先按 RMSE/MAE 选模型；
2. 每个模型都先预测验证集，再搜索自己的最佳收益阈值；
3. 按验证集真实收益选择模型/融合模型；
4. 增加 LightGBM / CatBoost 价格模型；
5. 增加 top-k 模型融合候选；
6. 严格只使用测试集可获得的预测值边界条件特征；
7. 输出格式保持 baseline 风格：
   outputs/predictions/sklearn_baseline_output.csv
   outputs/submissions/output.csv
"""

from __future__ import annotations

import os
import warnings
from pathlib import Path
from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd
import yaml

from sklearn.base import clone
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.ensemble import (
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    ExtraTreesRegressor,
    RandomForestRegressor,
    VotingRegressor,
)

warnings.filterwarnings("ignore")


# =========================
# 配置
# =========================

RANDOM_STATE = 42
CONFIG_CANDIDATES = [
    Path("configs/config.yaml"),
    Path("config.yaml"),
]

OUTPUT_PRED_DIR = Path("outputs/predictions")
OUTPUT_SUB_DIR = Path("outputs/submissions")
OUTPUT_REPORT_DIR = Path("outputs/reports")

OUTPUT_PRED_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_SUB_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_REPORT_DIR.mkdir(parents=True, exist_ok=True)

POINTS_PER_DAY = 96
WINDOW_SIZE = 8
POWER_ABS = 1000


# =========================
# 工具函数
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
# 安全特征工程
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
    return {
        "global_median": float(df[target_col].median()),
        "slot_median": df.groupby("slot")[target_col].median().to_dict(),
        "dow_slot_median": df.groupby(["dayofweek", "slot"])[target_col].median().to_dict(),
        "month_slot_median": df.groupby(["month", "slot"])[target_col].median().to_dict(),
    }


def apply_price_profile(df: pd.DataFrame, profile: dict) -> pd.DataFrame:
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

    return df


def get_model_features(config: dict) -> list[str]:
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
        "net_load_pred",
        "supply_pred",
        "supply_demand_gap",
        "renewable_ratio",
        "wind_ratio_in_renewable",
        "pv_ratio_in_renewable",
        "tie_load_ratio",
        "hydro_load_ratio",
        "non_market_load_ratio",
        "wind_pv_consistency_gap",
    ]

    context_base_cols = [
        "系统负荷预测值",
        "风光总加预测值",
        "风电预测值",
        "光伏预测值",
        "net_load_pred",
        "supply_demand_gap",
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
    for col in [
        "系统负荷预测值",
        "风光总加预测值",
        "net_load_pred",
        "supply_demand_gap",
        "renewable_ratio",
    ]:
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
    ]

    features = (
        list(raw_feature_cols)
        + time_features
        + system_features
        + context_features
        + rank_features
        + interaction_features
        + profile_features
    )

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


# =========================
# 切分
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
# 官方合法策略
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

            power, pred_profit, tc, td = optimize_one_day_strategy(
                g["pred"].values,
                min_predicted_profit=float(th),
                points_per_day=POINTS_PER_DAY,
                window_size=WINDOW_SIZE,
                power_abs=POWER_ABS,
            )

            # 与 v4 / baseline 风格保持一致：不乘 0.25。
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


def make_submission_from_pred(
    times,
    pred_price,
    best_threshold: float,
    datetime_col: str,
) -> pd.DataFrame:
    df = pd.DataFrame({
        datetime_col: pd.to_datetime(times),
        "pred": np.asarray(pred_price, dtype=float),
    }).sort_values(datetime_col).reset_index(drop=True)

    df["date"] = df[datetime_col].dt.date

    outputs = []

    for _, g in df.groupby("date", sort=True):
        if len(g) != POINTS_PER_DAY:
            continue

        power, pred_profit, tc, td = optimize_one_day_strategy(
            g["pred"].values,
            min_predicted_profit=best_threshold,
            points_per_day=POINTS_PER_DAY,
            window_size=WINDOW_SIZE,
            power_abs=POWER_ABS,
        )

        day_out = pd.DataFrame({
            datetime_col: g[datetime_col].values,
            "实时价格": g["pred"].values,
            "power": power,
        })
        outputs.append(day_out)

    if not outputs:
        return pd.DataFrame(columns=[datetime_col, "实时价格", "power"])

    return pd.concat(outputs, axis=0).reset_index(drop=True)


# =========================
# 模型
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
        print(f"[model] LightGBM 不可用，跳过。原因: {e}")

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
        print(f"[model] CatBoost 不可用，跳过。原因: {e}")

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


def print_results_table(results: list[CandidateResult]) -> None:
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
    print("\n========== 收益导向评估结果 ==========")
    print(df.to_string(index=False))
    print("=====================================\n")


# =========================
# 主流程
# =========================

def main():
    config = load_config()

    datetime_col = get_nested(config, ["data", "datetime_col"], "times")
    target_col = get_nested(config, ["data", "target_col"], "A")
    val_ratio = float(get_nested(config, ["split", "validation_ratio"], 0.2))

    print("=" * 80)
    print("Profit-Oriented Pipeline v2")
    print("=" * 80)

    # 1. 数据
    df_train_raw, df_test_raw = load_data(config)

    # 2. 基础特征
    print("[features] 构建基础特征...")
    df_train_base = build_basic_features(df_train_raw, datetime_col)

    train_part, val_part = split_by_complete_days(
        df_train_base,
        datetime_col=datetime_col,
        val_ratio=val_ratio,
    )

    # 验证阶段的价格画像只能用 train_part 拟合，避免验证泄漏。
    profile_for_val = fit_price_profile(train_part, target_col)
    train_part = apply_price_profile(train_part, profile_for_val)
    val_part = apply_price_profile(val_part, profile_for_val)

    features = get_model_features(config)
    print(f"[features] 特征数量: {len(features)}")
    print("[features] 安全检查通过：显式特征，不包含实际值列。")

    X_train, fill_values = prepare_matrix(train_part, features)
    y_train = train_part[target_col].values

    X_val, _ = prepare_matrix(val_part, features, fill_values=fill_values)
    y_val = val_part[target_col].values
    val_times = val_part[datetime_col].values

    print(f"[split] train: {X_train.shape}, val: {X_val.shape}")

    # 3. 训练价格模型，并按验证集收益评估
    builders = make_model_builders()
    print(f"[model] 候选模型: {list(builders.keys())}")

    fitted_models = {}
    val_preds = {}
    results: list[CandidateResult] = []

    for name, builder in builders.items():
        print(f"[train] {name} ...")
        model = builder()
        model.fit(X_train, y_train)

        pred = np.asarray(model.predict(X_val), dtype=float)
        fitted_models[name] = model
        val_preds[name] = pred

        result = evaluate_prediction_candidate(
            name=name,
            kind="single",
            model_names=[name],
            weights=[1.0],
            val_times=val_times,
            y_val=y_val,
            y_pred=pred,
        )
        results.append(result)

        print(
            f"  -> rmse={result.rmse:.6f}, "
            f"mae={result.mae:.6f}, "
            f"best_th={result.best_threshold:.2f}, "
            f"val_profit={result.mean_daily_profit:.6f}, "
            f"trade_days={result.trade_days}, "
            f"neg_days={result.negative_profit_days}"
        )

    # 4. 构造融合候选：不是简单盲目平均，而是用验证收益 top 模型做融合
    single_sorted = sorted(
        [r for r in results if r.kind == "single"],
        key=lambda r: r.mean_daily_profit,
        reverse=True,
    )

    def add_blend_candidate(name: str, model_names: list[str], weights: list[float]):
        weights_arr = np.asarray(weights, dtype=float)
        weights_arr = weights_arr / weights_arr.sum()

        blend_pred = np.zeros_like(y_val, dtype=float)
        for m, w in zip(model_names, weights_arr):
            blend_pred += w * val_preds[m]

        result = evaluate_prediction_candidate(
            name=name,
            kind="blend",
            model_names=model_names,
            weights=weights_arr.tolist(),
            val_times=val_times,
            y_val=y_val,
            y_pred=blend_pred,
        )
        results.append(result)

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

    # 5. 选择最终候选
    results = sorted(
        results,
        key=lambda r: (r.mean_daily_profit, -r.negative_profit_days),
        reverse=True,
    )

    print_results_table(results)

    result_df = pd.DataFrame([r.__dict__ for r in results])
    result_df.to_csv(OUTPUT_REPORT_DIR / "profit_v2_model_selection.csv", index=False, encoding="utf-8-sig")

    best = results[0]

    print(f"[select] 最佳候选: {best.name}")
    print(f"[select] 类型: {best.kind}")
    print(f"[select] 组成模型: {best.model_names}")
    print(f"[select] 权重: {best.weights}")
    print(f"[select] 验证收益: {best.mean_daily_profit:.6f}")
    print(f"[select] 最佳 threshold: {best.best_threshold:.6f}")

    # 6. 全量训练 + 测试集推理
    print("[full] 构建全量训练集和测试集特征...")

    df_train_full = build_basic_features(df_train_raw, datetime_col)
    profile_full = fit_price_profile(df_train_full, target_col)
    df_train_full = apply_price_profile(df_train_full, profile_full)

    df_test_full = build_basic_features(df_test_raw, datetime_col)
    df_test_full = apply_price_profile(df_test_full, profile_full)

    X_full, full_fill_values = prepare_matrix(df_train_full, features)
    y_full = df_train_full[target_col].values

    X_test, _ = prepare_matrix(df_test_full, features, fill_values=full_fill_values)

    # 只重训最终需要的模型，节省时间。
    full_test_preds = {}

    for model_name in best.model_names:
        print(f"[full-train] {model_name} ...")
        model = builders[model_name]()
        model.fit(X_full, y_full)
        full_test_preds[model_name] = np.asarray(model.predict(X_test), dtype=float)

    y_test_pred = np.zeros(len(df_test_full), dtype=float)
    for model_name, weight in zip(best.model_names, best.weights):
        y_test_pred += float(weight) * full_test_preds[model_name]

    # 7. 导出价格预测
    price_pred_df = pd.DataFrame({
        datetime_col: df_test_full[datetime_col].values,
        target_col: y_test_pred,
    })

    price_path = OUTPUT_PRED_DIR / "sklearn_baseline_output.csv"
    price_pred_df.to_csv(price_path, index=False)

    print(f"[export] 价格预测文件: {price_path}")

    # 8. 导出提交策略
    submission_df = make_submission_from_pred(
        times=df_test_full[datetime_col].values,
        pred_price=y_test_pred,
        best_threshold=best.best_threshold,
        datetime_col=datetime_col,
    )

    submission_path = OUTPUT_SUB_DIR / "output.csv"
    submission_df.to_csv(submission_path, index=False)

    print(f"[export] 提交文件: {submission_path}")
    print("=" * 80)
    print("运行完成。")
    print("=" * 80)


if __name__ == "__main__":
    main()