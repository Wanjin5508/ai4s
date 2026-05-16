"""
Profit-Oriented Pipeline v4.1.2:
D-rank compact feature ablation + risk filter search

背景：
    v4.1.1 中 D_market_rank_compact 表现稳健：
    - 特征数少；
    - 验证收益高于 legacy/full market；
    - 负收益天数很少。

本脚本继续围绕 D 方案做局部消融：

实验组：
    D_rank_compact_40:
        raw forecast + minimal time + core market + rank(bidding_space, thermal_need_ratio, zero_marginal_ratio)

    D_light_bidding_rank:
        raw forecast + minimal time + core market + rank(bidding_space only)

    D_no_time_rank:
        raw forecast + core market + rank(bidding_space, thermal_need_ratio, zero_marginal_ratio)
        不使用任何时间特征

    D_no_time_light:
        raw forecast + core market + rank(bidding_space only)
        不使用任何时间特征

风险过滤：
    对每个 feature set 的 selected 模型，在验证集上搜索 risk filter。
    risk filter 不改变模型预测价格，只决定某一天是否交易。

    支持的风险过滤条件：
        - min_predicted_profit
        - min_top1_margin
        - min_top1_margin_ratio
        - max_candidate_rank_instability

    其中 top1_margin / top1_margin_ratio 来自预测价格曲线的候选窗口排序：
        如果 top1 和 top2 预测收益非常接近，说明模型对最佳窗口选择不够确定，
        这类日期可视为高风险交易日。

运行：
    python run_profit_v4_1_2_d_rank_risk_ablation.py

主要输出：
    outputs/reports/profit_v4_1_2_feature_set_summary.csv
    outputs/reports/profit_v4_1_2_model_level_results.csv
    outputs/reports/profit_v4_1_2_risk_filter_summary.csv
    outputs/reports/profit_v4_1_2_daily_profit_selected_no_filter.csv
    outputs/reports/profit_v4_1_2_daily_profit_selected_risk_filtered.csv
    outputs/reports/profit_v4_1_2_feature_columns.json
    outputs/reports/profit_v4_1_2_submission_report.csv

    outputs/submissions/output_v4_1_2_<feature_set>_no_filter.csv
    outputs/submissions/output_v4_1_2_<feature_set>_risk_filtered.csv
    outputs/submissions/output_v4_1_2_best.csv
    outputs/submissions/output.csv
"""

from __future__ import annotations

import copy
import json
import warnings
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd

from src.energy_pipeline.config import load_config
from src.energy_pipeline.data.pipeline import DataPipeline

from run_profit_v3_1_hybrid_rerank import (
    CandidateResult,
    evaluate_prediction_candidate,
    make_model_builders,
    optimize_one_day_strategy,
)

warnings.filterwarnings("ignore")


# =========================
# Global config
# =========================

CONFIG_PATH = Path("configs/config.yaml")

OUTPUT_PRED_DIR = Path("outputs/predictions")
OUTPUT_SUB_DIR = Path("outputs/submissions")
OUTPUT_REPORT_DIR = Path("outputs/reports")

OUTPUT_PRED_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_SUB_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_REPORT_DIR.mkdir(parents=True, exist_ok=True)

POINTS_PER_DAY = 96
WINDOW_SIZE = 8
POWER_ABS = 1000

PROFIT_TOLERANCE_RATIO = 0.005

# 风险过滤是否允许牺牲少量收益换更少负收益日。
# 如果多个 risk filter 收益相差不超过 0.5%，优先选 neg_days 更少、trade_days 更少的。
RISK_PROFIT_TOLERANCE_RATIO = 0.005


# =========================
# Feature definitions
# =========================

DEFAULT_RAW_FORECAST_COLS = [
    "系统负荷预测值",
    "风光总加预测值",
    "联络线预测值",
    "风电预测值",
    "光伏预测值",
    "水电预测值",
    "非市场化机组预测值",
]

MINIMAL_TIME_COLS = [
    "hour",
    "minute",
    "dayofweek",
    "month",
    "day",
    "is_weekend",
    "slot",
    "slot_sin",
    "slot_cos",
    "dow_sin",
    "dow_cos",
    "month_sin",
    "month_cos",
    "is_morning_peak",
    "is_evening_peak",
    "is_peak_hour",
]

CORE_MARKET_COLS = [
    "bidding_space",
    "bidding_space_ratio",
    "zero_marginal_supply",
    "zero_marginal_ratio",
    "thermal_need_ratio",
    "renewable_surplus_score",
    "renewable_surplus_ratio",
    "tie_pressure_ratio",
]

RANK_SUFFIXES = [
    "daily_rank_pct",
    "is_daily_top8",
    "is_daily_bottom8",
]

D_RANK_BASE_COLS = [
    "bidding_space",
    "thermal_need_ratio",
    "zero_marginal_ratio",
]

D_LIGHT_RANK_BASE_COLS = [
    "bidding_space",
]


# =========================
# Data structures
# =========================

@dataclass
class FeatureSetSpec:
    name: str
    description: str
    feature_cols: list[str]


@dataclass
class FeatureSetEvalResult:
    feature_set: str
    description: str
    feature_cols: list[str]
    price_results: list[CandidateResult]
    best_by_profit: CandidateResult
    selected: CandidateResult
    val_preds: dict[str, np.ndarray]
    dataset: Any


@dataclass
class RiskFilterConfig:
    name: str
    min_predicted_profit: float
    min_top1_margin: float
    min_top1_margin_ratio: float


@dataclass
class RiskFilterResult:
    feature_set: str
    candidate_name: str
    risk_name: str
    min_predicted_profit: float
    min_top1_margin: float
    min_top1_margin_ratio: float
    mean_daily_profit: float
    total_profit: float
    trade_days: int
    neg_days: int
    skipped_days: int
    total_days: int


# =========================
# Config helpers
# =========================

def ensure_namespace(obj, attr_name: str):
    if not hasattr(obj, attr_name) or getattr(obj, attr_name) is None:
        setattr(obj, attr_name, SimpleNamespace())
    return getattr(obj, attr_name)


def set_market_logic_flags(config, enabled: bool = True):
    feature_flags = ensure_namespace(config, "feature_flags")
    feature_flags.use_market_logic_features = bool(enabled)
    feature_flags.use_market_logic_context_features = bool(enabled)
    feature_flags.use_market_logic_rank_features = bool(enabled)
    feature_flags.use_market_logic_interactions = bool(enabled)
    return config


def disable_nwp_for_v4_1_2(config):
    feature_flags = ensure_namespace(config, "feature_flags")
    feature_flags.use_nwp_features = False
    feature_flags.enable_nwp_features = False
    feature_flags.use_nwp_slot_features = False
    feature_flags.enable_nwp = False
    feature_flags.disable_nwp_for_v4_1_2 = True

    nwp_cfg = ensure_namespace(config, "nwp")
    nwp_cfg.enabled = False
    nwp_cfg.use_nwp = False
    nwp_cfg.use_features = False
    nwp_cfg.use_slot_features = False

    weather_cfg = ensure_namespace(config, "weather")
    weather_cfg.enabled = False
    weather_cfg.use_nwp = False

    competition_features = ensure_namespace(config, "competition_features")
    competition_features.use_nwp_features = False
    competition_features.use_nwp_slot_features = False
    competition_features.nwp_enabled = False

    data_cfg = ensure_namespace(config, "data")
    data_cfg.use_nwp = False
    data_cfg.use_nwp_features = False
    data_cfg.nwp_enabled = False

    return config


def get_raw_forecast_cols_from_config(config) -> list[str]:
    comp = getattr(config, "competition_features", None)
    if comp is None:
        return list(DEFAULT_RAW_FORECAST_COLS)

    raw_cols = getattr(comp, "raw_feature_cols", None)
    if raw_cols is None:
        return list(DEFAULT_RAW_FORECAST_COLS)

    return list(raw_cols)


# =========================
# Feature helpers
# =========================

def dedupe_keep_order(cols: list[str]) -> list[str]:
    seen = set()
    output = []
    for col in cols:
        if col not in seen:
            seen.add(col)
            output.append(col)
    return output


def only_existing(cols: list[str], available_cols: list[str]) -> list[str]:
    available = set(available_cols)
    return [col for col in cols if col in available]


def make_rank_feature_cols(base_cols: list[str]) -> list[str]:
    return [f"{col}_{suffix}" for col in base_cols for suffix in RANK_SUFFIXES]


def build_feature_set_specs(config, market_dataset) -> tuple[list[FeatureSetSpec], dict[str, list[str]]]:
    """
    构建 v4.1.2 的 D 系列局部消融特征组。

    注意：
    所有组都基于 full market dataset 生成，
    但通过 feature_cols 手动选择 compact 特征。
    """
    available_cols = list(market_dataset.feature_cols)

    raw_cols = only_existing(get_raw_forecast_cols_from_config(config), available_cols)
    time_cols = only_existing(MINIMAL_TIME_COLS, available_cols)
    core_cols = only_existing(CORE_MARKET_COLS, available_cols)

    full_rank_cols = only_existing(make_rank_feature_cols(D_RANK_BASE_COLS), available_cols)
    light_rank_cols = only_existing(make_rank_feature_cols(D_LIGHT_RANK_BASE_COLS), available_cols)

    specs = [
        FeatureSetSpec(
            name="D_rank_compact_40",
            description=(
                "D original: raw forecast + minimal time + core market "
                "+ rank(bidding_space, thermal_need_ratio, zero_marginal_ratio)"
            ),
            feature_cols=dedupe_keep_order(raw_cols + time_cols + core_cols + full_rank_cols),
        ),
        FeatureSetSpec(
            name="D_light_bidding_rank",
            description=(
                "D light: raw forecast + minimal time + core market "
                "+ rank(bidding_space only)"
            ),
            feature_cols=dedupe_keep_order(raw_cols + time_cols + core_cols + light_rank_cols),
        ),
        FeatureSetSpec(
            name="D_no_time_rank",
            description=(
                "D no-time: raw forecast + core market "
                "+ rank(bidding_space, thermal_need_ratio, zero_marginal_ratio)"
            ),
            feature_cols=dedupe_keep_order(raw_cols + core_cols + full_rank_cols),
        ),
        FeatureSetSpec(
            name="D_no_time_light",
            description=(
                "D no-time light: raw forecast + core market "
                "+ rank(bidding_space only)"
            ),
            feature_cols=dedupe_keep_order(raw_cols + core_cols + light_rank_cols),
        ),
    ]

    feature_columns = {spec.name: spec.feature_cols for spec in specs}
    feature_columns["_groups"] = {
        "raw_cols": raw_cols,
        "time_cols": time_cols,
        "core_market_cols": core_cols,
        "full_rank_cols": full_rank_cols,
        "light_rank_cols": light_rank_cols,
    }

    return specs, feature_columns


# =========================
# Model evaluation helpers
# =========================

def add_blend_candidates(
    price_results: list[CandidateResult],
    train_preds: dict[str, np.ndarray],
    val_preds: dict[str, np.ndarray],
    y_train: np.ndarray,
    y_val: np.ndarray,
    val_times,
) -> None:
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

        for model_name, weight in zip(model_names, weights_arr):
            blend_train += float(weight) * train_preds[model_name]
            blend_val += float(weight) * val_preds[model_name]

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


def select_risk_adjusted_candidate(
    price_results: list[CandidateResult],
    tolerance_ratio: float = PROFIT_TOLERANCE_RATIO,
) -> CandidateResult:
    max_profit = max(r.mean_daily_profit for r in price_results)
    tolerance = tolerance_ratio * abs(max_profit)

    near_best = [
        r for r in price_results
        if max_profit - r.mean_daily_profit <= tolerance
    ]

    return sorted(
        near_best,
        key=lambda r: (
            r.negative_profit_days,
            -r.mean_daily_profit,
            r.rmse,
        ),
    )[0]


def evaluate_feature_set(spec: FeatureSetSpec, dataset) -> FeatureSetEvalResult:
    missing_train = [c for c in spec.feature_cols if c not in dataset.X_train.columns]
    missing_valid = [c for c in spec.feature_cols if c not in dataset.X_valid.columns]

    if missing_train or missing_valid:
        raise KeyError(
            f"{spec.name}: 特征列缺失。"
            f"missing_train={missing_train}, missing_valid={missing_valid}"
        )

    bad = [c for c in spec.feature_cols if "实际值" in c]
    if bad:
        raise ValueError(f"{spec.name}: 模型特征中不允许包含实际值列: {bad}")

    X_train = dataset.X_train[spec.feature_cols]
    X_valid = dataset.X_valid[spec.feature_cols]

    y_train = dataset.y_train.to_numpy(dtype=float)
    y_valid = dataset.y_valid.to_numpy(dtype=float)
    val_times = dataset.valid_meta[dataset.datetime_col].values

    print("=" * 90)
    print(f"[feature-set] {spec.name}")
    print(f"[description] {spec.description}")
    print(f"[features] feature_count={len(spec.feature_cols)}")
    print(f"[split] train: {X_train.shape}, val: {X_valid.shape}")
    print("[features] 安全检查通过：显式特征，不包含实际值列。")
    print("=" * 90)

    builders = make_model_builders()
    print(f"[price-model] 候选模型: {list(builders.keys())}")

    train_preds: dict[str, np.ndarray] = {}
    val_preds: dict[str, np.ndarray] = {}
    price_results: list[CandidateResult] = []

    for name, builder in builders.items():
        print(f"[price-train] {spec.name} / {name} ...")

        model = builder()
        model.fit(X_train, y_train)

        train_pred = np.asarray(model.predict(X_train), dtype=float)
        val_pred = np.asarray(model.predict(X_valid), dtype=float)

        train_preds[name] = train_pred
        val_preds[name] = val_pred

        result = evaluate_prediction_candidate(
            name=name,
            kind="single",
            model_names=[name],
            weights=[1.0],
            val_times=val_times,
            y_val=y_valid,
            y_pred=val_pred,
        )

        price_results.append(result)

        print(
            f"  -> rmse={result.rmse:.6f}, mae={result.mae:.6f}, "
            f"best_th={result.best_threshold:.2f}, val_profit={result.mean_daily_profit:.6f}, "
            f"trade_days={result.trade_days}, neg_days={result.negative_profit_days}"
        )

    add_blend_candidates(
        price_results=price_results,
        train_preds=train_preds,
        val_preds=val_preds,
        y_train=y_train,
        y_val=y_valid,
        val_times=val_times,
    )

    best_by_profit = sorted(
        price_results,
        key=lambda r: (r.mean_daily_profit, -r.negative_profit_days),
        reverse=True,
    )[0]

    selected = select_risk_adjusted_candidate(price_results)

    print("\n========== v4.1.2 model selection ==========")
    rows = []
    for r in sorted(price_results, key=lambda x: x.mean_daily_profit, reverse=True):
        rows.append(
            {
                "name": r.name,
                "kind": r.kind,
                "rmse": r.rmse,
                "mae": r.mae,
                "best_th": r.best_threshold,
                "val_profit": r.mean_daily_profit,
                "trade_days": r.trade_days,
                "neg_days": r.negative_profit_days,
                "selected": r.name == selected.name,
            }
        )
    print(pd.DataFrame(rows).to_string(index=False))
    print("============================================\n")

    print(
        f"[select-profit] {spec.name}: {best_by_profit.name}, "
        f"val_profit={best_by_profit.mean_daily_profit:.6f}, "
        f"neg_days={best_by_profit.negative_profit_days}"
    )
    print(
        f"[select-risk]   {spec.name}: {selected.name}, "
        f"val_profit={selected.mean_daily_profit:.6f}, "
        f"neg_days={selected.negative_profit_days}"
    )

    return FeatureSetEvalResult(
        feature_set=spec.name,
        description=spec.description,
        feature_cols=spec.feature_cols,
        price_results=price_results,
        best_by_profit=best_by_profit,
        selected=selected,
        val_preds=val_preds,
        dataset=dataset,
    )


# =========================
# Candidate diagnostics and risk filter
# =========================

def get_all_window_candidates(prices: np.ndarray) -> list[dict]:
    """
    返回一天内所有合法充放电窗口候选，按预测收益降序排列。
    """
    prices = np.asarray(prices, dtype=float)
    cumsum = np.concatenate([[0.0], np.cumsum(prices)])
    window_sum = cumsum[WINDOW_SIZE:] - cumsum[:-WINDOW_SIZE]

    records = []
    for tc in range(0, POINTS_PER_DAY - 2 * WINDOW_SIZE + 1):
        charge_sum = window_sum[tc]
        first_td = tc + WINDOW_SIZE
        for td in range(first_td, POINTS_PER_DAY - WINDOW_SIZE + 1):
            discharge_sum = window_sum[td]
            pred_profit = POWER_ABS * float(discharge_sum - charge_sum)
            records.append(
                {
                    "tc": int(tc),
                    "td": int(td),
                    "predicted_profit": pred_profit,
                    "charge_sum": float(charge_sum),
                    "discharge_sum": float(discharge_sum),
                    "gap_slots": int(td - tc),
                }
            )

    records.sort(key=lambda x: x["predicted_profit"], reverse=True)
    return records


def build_daily_strategy_diagnostics(
    times,
    y_true,
    y_pred,
    threshold: float,
    feature_set: str,
    candidate_name: str,
) -> pd.DataFrame:
    """
    对 selected 模型的验证集预测生成每日策略诊断。

    诊断字段包括：
        predicted_profit
        top1_margin
        top1_margin_ratio
        pred_curve_std
        charge/discharge window
        actual_profit
    """
    df = pd.DataFrame(
        {
            "times": pd.to_datetime(times),
            "true_price": np.asarray(y_true, dtype=float),
            "pred_price": np.asarray(y_pred, dtype=float),
        }
    ).sort_values("times").reset_index(drop=True)

    df["date"] = df["times"].dt.date

    records = []

    for date, g in df.groupby("date", sort=True):
        if len(g) != POINTS_PER_DAY:
            continue

        pred_prices = g["pred_price"].values.astype(float)
        true_prices = g["true_price"].values.astype(float)

        candidates = get_all_window_candidates(pred_prices)

        if not candidates:
            continue

        top1 = candidates[0]
        top2 = candidates[1] if len(candidates) > 1 else candidates[0]

        top1_profit = float(top1["predicted_profit"])
        top2_profit = float(top2["predicted_profit"])

        top1_margin = top1_profit - top2_profit
        top1_margin_ratio = top1_margin / (abs(top1_profit) + 1e-6)

        if top1_profit > threshold:
            tc = int(top1["tc"])
            td = int(top1["td"])
            power = np.zeros(POINTS_PER_DAY, dtype=int)
            power[tc: tc + WINDOW_SIZE] = -POWER_ABS
            power[td: td + WINDOW_SIZE] = POWER_ABS
            traded = True
        else:
            tc = -1
            td = -1
            power = np.zeros(POINTS_PER_DAY, dtype=int)
            traded = False

        actual_profit = float(np.sum(true_prices * power))

        records.append(
            {
                "feature_set": feature_set,
                "candidate_name": candidate_name,
                "date": date,
                "actual_profit": actual_profit,
                "predicted_profit": top1_profit,
                "traded_by_base_threshold": traded,
                "negative_profit": bool(actual_profit < 0 and traded),
                "best_charge_start": tc,
                "best_discharge_start": td,
                "base_threshold": float(threshold),

                "top2_predicted_profit": top2_profit,
                "top1_margin": float(top1_margin),
                "top1_margin_ratio": float(top1_margin_ratio),
                "gap_slots": int(top1["gap_slots"]),
                "pred_curve_mean": float(np.mean(pred_prices)),
                "pred_curve_std": float(np.std(pred_prices)),
                "pred_curve_range": float(np.max(pred_prices) - np.min(pred_prices)),
                "pred_curve_min": float(np.min(pred_prices)),
                "pred_curve_max": float(np.max(pred_prices)),
            }
        )

    return pd.DataFrame(records)


def make_risk_filter_grid(daily_diag: pd.DataFrame) -> list[RiskFilterConfig]:
    """
    构造风险过滤网格。

    注意：
    这里不使用真实收益，只基于预测诊断字段构造阈值候选。
    """
    pred_profit = daily_diag["predicted_profit"].values.astype(float)
    margin = daily_diag["top1_margin"].values.astype(float)
    margin_ratio = daily_diag["top1_margin_ratio"].values.astype(float)

    pred_profit_grid = np.unique(
        np.concatenate(
            [
                np.array([0.0]),
                np.nanpercentile(pred_profit, [5, 10, 15, 20, 25, 30, 35]),
            ]
        )
    )

    margin_grid = np.unique(
        np.concatenate(
            [
                np.array([0.0]),
                np.nanpercentile(margin, [5, 10, 15, 20, 25, 30, 35]),
            ]
        )
    )

    margin_ratio_grid = np.unique(
        np.concatenate(
            [
                np.array([0.0]),
                np.nanpercentile(margin_ratio, [5, 10, 15, 20, 25, 30, 35]),
            ]
        )
    )

    configs = []

    # 单维过滤：更容易解释，避免过拟合。
    for th in pred_profit_grid:
        configs.append(
            RiskFilterConfig(
                name=f"pred_profit_ge_{th:.2f}",
                min_predicted_profit=float(max(0.0, th)),
                min_top1_margin=0.0,
                min_top1_margin_ratio=0.0,
            )
        )

    for th in margin_grid:
        configs.append(
            RiskFilterConfig(
                name=f"margin_ge_{th:.2f}",
                min_predicted_profit=0.0,
                min_top1_margin=float(max(0.0, th)),
                min_top1_margin_ratio=0.0,
            )
        )

    for th in margin_ratio_grid:
        configs.append(
            RiskFilterConfig(
                name=f"margin_ratio_ge_{th:.4f}",
                min_predicted_profit=0.0,
                min_top1_margin=0.0,
                min_top1_margin_ratio=float(max(0.0, th)),
            )
        )

    # 少量组合过滤：控制复杂度，避免过拟合过强。
    for p in np.nanpercentile(pred_profit, [10, 20, 30]):
        for mr in np.nanpercentile(margin_ratio, [10, 20, 30]):
            configs.append(
                RiskFilterConfig(
                    name=f"combo_pred_{p:.2f}_mr_{mr:.4f}",
                    min_predicted_profit=float(max(0.0, p)),
                    min_top1_margin=0.0,
                    min_top1_margin_ratio=float(max(0.0, mr)),
                )
            )

    # 去重
    unique = {}
    for cfg in configs:
        key = (
            round(cfg.min_predicted_profit, 8),
            round(cfg.min_top1_margin, 8),
            round(cfg.min_top1_margin_ratio, 8),
        )
        unique[key] = cfg

    return list(unique.values())


def evaluate_risk_filter(
    daily_diag: pd.DataFrame,
    cfg: RiskFilterConfig,
) -> RiskFilterResult:
    tmp = daily_diag.copy()

    base_trade = tmp["traded_by_base_threshold"].astype(bool)

    pass_filter = (
        base_trade
        & (tmp["predicted_profit"] >= cfg.min_predicted_profit)
        & (tmp["top1_margin"] >= cfg.min_top1_margin)
        & (tmp["top1_margin_ratio"] >= cfg.min_top1_margin_ratio)
    )

    profit = np.where(pass_filter, tmp["actual_profit"].values.astype(float), 0.0)

    total_profit = float(np.sum(profit))
    mean_profit = float(np.mean(profit))
    trade_days = int(np.sum(pass_filter))
    neg_days = int(np.sum((profit < 0) & pass_filter))
    skipped_days = int(len(tmp) - trade_days)

    return RiskFilterResult(
        feature_set=str(tmp["feature_set"].iloc[0]),
        candidate_name=str(tmp["candidate_name"].iloc[0]),
        risk_name=cfg.name,
        min_predicted_profit=cfg.min_predicted_profit,
        min_top1_margin=cfg.min_top1_margin,
        min_top1_margin_ratio=cfg.min_top1_margin_ratio,
        mean_daily_profit=mean_profit,
        total_profit=total_profit,
        trade_days=trade_days,
        neg_days=neg_days,
        skipped_days=skipped_days,
        total_days=int(len(tmp)),
    )


def select_best_risk_filter(results: list[RiskFilterResult]) -> RiskFilterResult:
    max_profit = max(r.mean_daily_profit for r in results)
    tolerance = RISK_PROFIT_TOLERANCE_RATIO * abs(max_profit)

    near_best = [
        r for r in results
        if max_profit - r.mean_daily_profit <= tolerance
    ]

    return sorted(
        near_best,
        key=lambda r: (
            r.neg_days,
            -r.mean_daily_profit,
            r.skipped_days,
        ),
    )[0]


def apply_risk_filter_to_daily_diag(
    daily_diag: pd.DataFrame,
    cfg: RiskFilterConfig,
) -> pd.DataFrame:
    tmp = daily_diag.copy()

    tmp["risk_trade"] = (
        tmp["traded_by_base_threshold"].astype(bool)
        & (tmp["predicted_profit"] >= cfg.min_predicted_profit)
        & (tmp["top1_margin"] >= cfg.min_top1_margin)
        & (tmp["top1_margin_ratio"] >= cfg.min_top1_margin_ratio)
    )

    tmp["risk_filtered_profit"] = np.where(
        tmp["risk_trade"],
        tmp["actual_profit"].astype(float),
        0.0,
    )

    tmp["risk_name"] = cfg.name
    tmp["risk_min_predicted_profit"] = cfg.min_predicted_profit
    tmp["risk_min_top1_margin"] = cfg.min_top1_margin
    tmp["risk_min_top1_margin_ratio"] = cfg.min_top1_margin_ratio

    return tmp


# =========================
# Submission generation with risk filter
# =========================

def train_full_predict(
    base_config,
    eval_result: FeatureSetEvalResult,
) -> tuple[pd.DataFrame, np.ndarray]:
    """
    全量训练 selected 模型，并返回测试集 frame 与预测价格。
    """
    cfg = copy.deepcopy(base_config)
    cfg = disable_nwp_for_v4_1_2(cfg)
    cfg = set_market_logic_flags(cfg, enabled=True)

    data_pipeline = DataPipeline(cfg)
    full_bundle = data_pipeline.build_full_train_and_test()

    missing_train = [c for c in eval_result.feature_cols if c not in full_bundle.X_train.columns]
    missing_test = [c for c in eval_result.feature_cols if c not in full_bundle.X_test.columns]

    if missing_train or missing_test:
        raise KeyError(
            f"{eval_result.feature_set}: 全量训练/测试特征列缺失。"
            f"missing_train={missing_train}, missing_test={missing_test}"
        )

    X_train = full_bundle.X_train[eval_result.feature_cols]
    X_test = full_bundle.X_test[eval_result.feature_cols]
    y_train = full_bundle.y_train

    selected = eval_result.selected
    builders = make_model_builders()

    test_pred = np.zeros(len(X_test), dtype=float)

    print(f"[full] {eval_result.feature_set}: selected={selected.name}, feature_count={len(eval_result.feature_cols)}")

    for model_name, weight in zip(selected.model_names, selected.weights):
        print(f"[full-price-train] {eval_result.feature_set} / {model_name} ...")
        model = builders[model_name]()
        model.fit(X_train, y_train)
        test_pred += float(weight) * np.asarray(model.predict(X_test), dtype=float)

    test_frame = full_bundle.test_frame.copy()
    return test_frame, test_pred


def make_submission_with_optional_risk_filter(
    times,
    pred_price,
    datetime_col: str,
    base_threshold: float,
    risk_cfg: RiskFilterConfig | None,
) -> pd.DataFrame:
    """
    基于预测价格生成提交文件。

    若 risk_cfg is None:
        使用普通 price-only threshold 策略。

    若 risk_cfg 非空:
        每天先找预测价格最优窗口；
        然后用 risk_cfg 判断是否交易。
    """
    df = pd.DataFrame(
        {
            datetime_col: pd.to_datetime(times),
            "pred": np.asarray(pred_price, dtype=float),
        }
    ).sort_values(datetime_col).reset_index(drop=True)

    df["date"] = df[datetime_col].dt.date

    outputs = []

    for _, g in df.groupby("date", sort=True):
        if len(g) != POINTS_PER_DAY:
            continue

        prices = g["pred"].values.astype(float)
        candidates = get_all_window_candidates(prices)

        power = np.zeros(POINTS_PER_DAY, dtype=int)

        if candidates:
            top1 = candidates[0]
            top2 = candidates[1] if len(candidates) > 1 else candidates[0]

            pred_profit = float(top1["predicted_profit"])
            top1_margin = pred_profit - float(top2["predicted_profit"])
            top1_margin_ratio = top1_margin / (abs(pred_profit) + 1e-6)

            base_trade = pred_profit > base_threshold

            if risk_cfg is None:
                trade = base_trade
            else:
                trade = (
                    base_trade
                    and pred_profit >= risk_cfg.min_predicted_profit
                    and top1_margin >= risk_cfg.min_top1_margin
                    and top1_margin_ratio >= risk_cfg.min_top1_margin_ratio
                )

            if trade:
                tc = int(top1["tc"])
                td = int(top1["td"])
                power[tc: tc + WINDOW_SIZE] = -POWER_ABS
                power[td: td + WINDOW_SIZE] = POWER_ABS

        day_out = pd.DataFrame(
            {
                datetime_col: g[datetime_col].values,
                "实时价格": g["pred"].values,
                "power": power,
            }
        )
        outputs.append(day_out)

    if not outputs:
        return pd.DataFrame(columns=[datetime_col, "实时价格", "power"])

    return pd.concat(outputs, axis=0).reset_index(drop=True)


# =========================
# Main
# =========================

def main() -> None:
    print("=" * 90)
    print("Profit-Oriented Pipeline v4.1.2: D-rank compact + risk filter ablation")
    print("=" * 90)
    print("[experiment] feature variants: D, D_light, D_no_time, D_no_time_light")
    print("[experiment] NWP features: disabled")
    print("[experiment] risk filter: predicted profit + top1 margin / margin ratio")
    print("=" * 90)

    raw_config = load_config(CONFIG_PATH)

    # 1. 构建 full market dataset，然后手动筛选 D 系列 compact 特征
    cfg = copy.deepcopy(raw_config)
    cfg = disable_nwp_for_v4_1_2(cfg)
    cfg = set_market_logic_flags(cfg, enabled=True)

    print("[data] 构建 full market validation dataset...")
    dataset = DataPipeline(cfg).build_validation_dataset()

    # 2. 构造特征组
    feature_specs, feature_columns = build_feature_set_specs(raw_config, dataset)

    feature_columns_path = OUTPUT_REPORT_DIR / "profit_v4_1_2_feature_columns.json"
    with feature_columns_path.open("w", encoding="utf-8") as f:
        json.dump(feature_columns, f, ensure_ascii=False, indent=2)
    print(f"[export] feature columns json: {feature_columns_path}")

    print("\n========== v4.1.2 feature groups ==========")
    for spec in feature_specs:
        print(f"{spec.name}: feature_count={len(spec.feature_cols)}, desc={spec.description}")
    print("===========================================\n")

    # 3. 训练和评估每个 feature set
    eval_results: list[FeatureSetEvalResult] = []
    model_records = []

    for spec in feature_specs:
        result = evaluate_feature_set(spec, dataset)
        eval_results.append(result)

        for candidate in result.price_results:
            model_records.append(
                {
                    "feature_set": result.feature_set,
                    "description": result.description,
                    "feature_count": len(result.feature_cols),
                    "candidate_name": candidate.name,
                    "kind": candidate.kind,
                    "model_names": "|".join(candidate.model_names),
                    "weights": "|".join([f"{w:.8f}" for w in candidate.weights]),
                    "rmse": candidate.rmse,
                    "mae": candidate.mae,
                    "best_threshold": candidate.best_threshold,
                    "val_profit": candidate.mean_daily_profit,
                    "total_profit": candidate.total_profit,
                    "trade_days": candidate.trade_days,
                    "neg_days": candidate.negative_profit_days,
                    "total_days": candidate.total_days,
                    "regret": candidate.regret,
                    "selected_by_profit": candidate.name == result.best_by_profit.name,
                    "selected_risk_adjusted": candidate.name == result.selected.name,
                }
            )

    model_df = pd.DataFrame(model_records)
    model_path = OUTPUT_REPORT_DIR / "profit_v4_1_2_model_level_results.csv"
    model_df.to_csv(model_path, index=False, encoding="utf-8-sig")
    print(f"[export] model-level results: {model_path}")

    # 4. 对 selected 模型做每日策略诊断 + risk filter 搜索
    daily_no_filter_frames = []
    daily_risk_filtered_frames = []
    risk_records = []
    selected_risk_cfg_by_feature_set: dict[str, RiskFilterConfig] = {}
    selected_risk_result_by_feature_set: dict[str, RiskFilterResult] = {}

    for result in eval_results:
        selected = result.selected
        y_valid = result.dataset.y_valid.to_numpy(dtype=float)
        val_times = result.dataset.valid_meta[result.dataset.datetime_col].values
        y_pred = result.val_preds[selected.name]

        daily_diag = build_daily_strategy_diagnostics(
            times=val_times,
            y_true=y_valid,
            y_pred=y_pred,
            threshold=selected.best_threshold,
            feature_set=result.feature_set,
            candidate_name=selected.name,
        )

        daily_no_filter_frames.append(daily_diag)

        risk_grid = make_risk_filter_grid(daily_diag)
        risk_results = [evaluate_risk_filter(daily_diag, cfg) for cfg in risk_grid]
        best_risk = select_best_risk_filter(risk_results)

        selected_risk_cfg = RiskFilterConfig(
            name=best_risk.risk_name,
            min_predicted_profit=best_risk.min_predicted_profit,
            min_top1_margin=best_risk.min_top1_margin,
            min_top1_margin_ratio=best_risk.min_top1_margin_ratio,
        )

        selected_risk_cfg_by_feature_set[result.feature_set] = selected_risk_cfg
        selected_risk_result_by_feature_set[result.feature_set] = best_risk

        for rr in risk_results:
            risk_records.append(rr.__dict__)

        daily_risk_filtered = apply_risk_filter_to_daily_diag(daily_diag, selected_risk_cfg)
        daily_risk_filtered_frames.append(daily_risk_filtered)

        print(
            f"[risk-select] {result.feature_set}: {best_risk.risk_name}, "
            f"mean_profit={best_risk.mean_daily_profit:.6f}, "
            f"trade_days={best_risk.trade_days}, neg_days={best_risk.neg_days}, "
            f"skipped_days={best_risk.skipped_days}"
        )

    daily_no_filter_df = pd.concat(daily_no_filter_frames, axis=0).reset_index(drop=True)
    daily_no_filter_path = OUTPUT_REPORT_DIR / "profit_v4_1_2_daily_profit_selected_no_filter.csv"
    daily_no_filter_df.to_csv(daily_no_filter_path, index=False, encoding="utf-8-sig")
    print(f"[export] no-filter daily profit: {daily_no_filter_path}")

    daily_risk_df = pd.concat(daily_risk_filtered_frames, axis=0).reset_index(drop=True)
    daily_risk_path = OUTPUT_REPORT_DIR / "profit_v4_1_2_daily_profit_selected_risk_filtered.csv"
    daily_risk_df.to_csv(daily_risk_path, index=False, encoding="utf-8-sig")
    print(f"[export] risk-filtered daily profit: {daily_risk_path}")

    risk_df = pd.DataFrame(risk_records)
    risk_path = OUTPUT_REPORT_DIR / "profit_v4_1_2_risk_filter_summary.csv"
    risk_df.to_csv(risk_path, index=False, encoding="utf-8-sig")
    print(f"[export] risk-filter summary: {risk_path}")

    # 5. 汇总 feature-set 结果
    summary_rows = []

    for result in eval_results:
        selected = result.selected
        risk_result = selected_risk_result_by_feature_set[result.feature_set]

        summary_rows.append(
            {
                "created_at": datetime.now().isoformat(timespec="seconds"),
                "feature_set": result.feature_set,
                "description": result.description,
                "feature_count": len(result.feature_cols),

                "selected_name": selected.name,
                "selected_kind": selected.kind,
                "selected_model_names": "|".join(selected.model_names),
                "selected_weights": "|".join([f"{w:.8f}" for w in selected.weights]),
                "selected_rmse": selected.rmse,
                "selected_mae": selected.mae,
                "selected_base_threshold": selected.best_threshold,

                "no_filter_val_profit": selected.mean_daily_profit,
                "no_filter_trade_days": selected.trade_days,
                "no_filter_neg_days": selected.negative_profit_days,

                "risk_name": risk_result.risk_name,
                "risk_min_predicted_profit": risk_result.min_predicted_profit,
                "risk_min_top1_margin": risk_result.min_top1_margin,
                "risk_min_top1_margin_ratio": risk_result.min_top1_margin_ratio,
                "risk_val_profit": risk_result.mean_daily_profit,
                "risk_total_profit": risk_result.total_profit,
                "risk_trade_days": risk_result.trade_days,
                "risk_neg_days": risk_result.neg_days,
                "risk_skipped_days": risk_result.skipped_days,

                "risk_delta_profit": risk_result.mean_daily_profit - selected.mean_daily_profit,
                "risk_delta_neg_days": risk_result.neg_days - selected.negative_profit_days,
            }
        )

    summary_df = pd.DataFrame(summary_rows)

    # 最终选择：优先 risk_val_profit，在 0.5% 容忍内选 neg_days 更少、特征数更少。
    max_profit = summary_df["risk_val_profit"].max()
    tol = RISK_PROFIT_TOLERANCE_RATIO * abs(max_profit)
    near_best = summary_df[summary_df["risk_val_profit"] >= max_profit - tol].copy()
    near_best = near_best.sort_values(
        ["risk_neg_days", "risk_val_profit", "feature_count"],
        ascending=[True, False, True],
    )
    final_feature_set = str(near_best.iloc[0]["feature_set"])

    summary_df["selected_final_feature_set"] = summary_df["feature_set"] == final_feature_set

    summary_path = OUTPUT_REPORT_DIR / "profit_v4_1_2_feature_set_summary.csv"
    summary_df.to_csv(summary_path, index=False, encoding="utf-8-sig")
    print(f"[export] feature-set summary: {summary_path}")

    print("\n========== v4.1.2 feature-set summary ==========")
    print(summary_df.to_string(index=False))
    print("================================================\n")

    # 6. 为每个 feature set 生成 no-filter 与 risk-filtered 测试集提交
    submission_records = []
    final_submission_df = None
    final_submission_path = None

    result_by_name = {r.feature_set: r for r in eval_results}

    for result in eval_results:
        test_frame, test_pred = train_full_predict(raw_config, result)
        datetime_col = raw_config.data.datetime_col

        # 导出测试价格预测
        price_pred_df = pd.DataFrame(
            {
                datetime_col: test_frame[datetime_col].values,
                raw_config.data.target_col: test_pred,
            }
        )
        price_path = OUTPUT_PRED_DIR / f"sklearn_baseline_output_v4_1_2_{result.feature_set}.csv"
        price_pred_df.to_csv(price_path, index=False, encoding="utf-8-sig")

        # no-filter submission
        no_filter_submission = make_submission_with_optional_risk_filter(
            times=test_frame[datetime_col].values,
            pred_price=test_pred,
            datetime_col=datetime_col,
            base_threshold=result.selected.best_threshold,
            risk_cfg=None,
        )
        no_filter_path = OUTPUT_SUB_DIR / f"output_v4_1_2_{result.feature_set}_no_filter.csv"
        no_filter_submission.to_csv(no_filter_path, index=False, encoding="utf-8-sig")

        # risk-filtered submission
        risk_cfg = selected_risk_cfg_by_feature_set[result.feature_set]
        risk_submission = make_submission_with_optional_risk_filter(
            times=test_frame[datetime_col].values,
            pred_price=test_pred,
            datetime_col=datetime_col,
            base_threshold=result.selected.best_threshold,
            risk_cfg=risk_cfg,
        )
        risk_path = OUTPUT_SUB_DIR / f"output_v4_1_2_{result.feature_set}_risk_filtered.csv"
        risk_submission.to_csv(risk_path, index=False, encoding="utf-8-sig")

        is_final = result.feature_set == final_feature_set

        submission_records.append(
            {
                "feature_set": result.feature_set,
                "feature_count": len(result.feature_cols),
                "selected_candidate": result.selected.name,
                "price_prediction_path": str(price_path),
                "no_filter_submission_path": str(no_filter_path),
                "risk_filtered_submission_path": str(risk_path),
                "is_final": is_final,
            }
        )

        if is_final:
            final_submission_df = risk_submission
            final_submission_path = risk_path

    submission_report_df = pd.DataFrame(submission_records)
    submission_report_path = OUTPUT_REPORT_DIR / "profit_v4_1_2_submission_report.csv"
    submission_report_df.to_csv(submission_report_path, index=False, encoding="utf-8-sig")
    print(f"[export] submission report: {submission_report_path}")

    if final_submission_df is None:
        raise RuntimeError("没有生成 final submission。")

    best_path = OUTPUT_SUB_DIR / "output_v4_1_2_best.csv"
    final_submission_df.to_csv(best_path, index=False, encoding="utf-8-sig")

    main_path = OUTPUT_SUB_DIR / "output.csv"
    final_submission_df.to_csv(main_path, index=False, encoding="utf-8-sig")

    final_row = summary_df[summary_df["feature_set"] == final_feature_set].iloc[0]

    print("=" * 90)
    print("[done] v4.1.2 D-rank compact + risk filter ablation finished.")
    print(f"[select-final] final feature set: {final_feature_set}")
    print(f"[select-final] risk_name: {final_row['risk_name']}")
    print(f"[select-final] risk_val_profit: {float(final_row['risk_val_profit']):.6f}")
    print(f"[select-final] risk_neg_days: {int(final_row['risk_neg_days'])}")
    print(f"[select-final] feature_count: {int(final_row['feature_count'])}")
    print(f"[export] final source submission: {final_submission_path}")
    print(f"[export] best submission: {best_path}")
    print(f"[export] main output.csv: {main_path}")
    print(f"[export] reports dir: {OUTPUT_REPORT_DIR}")
    print("=" * 90)


if __name__ == "__main__":
    main()
