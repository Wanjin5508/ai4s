"""
Profit-Oriented Pipeline v4.1.3:
A_raw_forecast + D_rank_compact strategy fusion

版本号命名：
    所有导出文件使用 v4_1_3，而不是 v4.1.3。

背景：
    v4.1.1 / v4.1.2 结果显示：
    - A_raw_forecast 验证收益最高，但负收益天数略多；
    - D_rank_compact_40 验证收益略低，但负收益天数更少；
    - 简单 risk filter 在 v4.1.2 中没有明显改善。

本脚本做策略层融合：
    A_only:
        只使用 A_raw_forecast 的窗口。

    D_only:
        只使用 D_rank_compact_40 的窗口。

    A_D_consensus:
        A 和 D 的充电/放电窗口足够接近时才交易。

    A_primary_D_guard_skip:
        默认用 A；如果 A 和 D 严重冲突，则跳过当天交易。

    A_primary_D_guard_switch:
        默认用 A；如果 A 和 D 严重冲突，则改用 D。

    D_primary_A_boost:
        默认用 D；只有当 A 明显比 D 更有收益且窗口不冲突时才改用 A。

运行：
    python run_profit_v4_1_3_ad_strategy_fusion.py

主要输出：
    outputs/reports/profit_v4_1_3_model_level_results.csv
    outputs/reports/profit_v4_1_3_strategy_summary.csv
    outputs/reports/profit_v4_1_3_daily_strategy_profit.csv
    outputs/reports/profit_v4_1_3_daily_ad_diagnostics.csv
    outputs/reports/profit_v4_1_3_feature_columns.json
    outputs/reports/profit_v4_1_3_submission_report.csv

    outputs/predictions/valid_predictions_v4_1_3_A_raw_forecast.csv
    outputs/predictions/valid_predictions_v4_1_3_D_rank_compact_40.csv
    outputs/predictions/sklearn_baseline_output_v4_1_3_A_raw_forecast.csv
    outputs/predictions/sklearn_baseline_output_v4_1_3_D_rank_compact_40.csv

    outputs/submissions/output_v4_1_3_<strategy_name>.csv
    outputs/submissions/output_v4_1_3_best.csv
    outputs/submissions/output.csv
"""

from __future__ import annotations

import copy
import json
import re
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
)

warnings.filterwarnings("ignore")


# =========================
# Global config
# =========================

VERSION_TAG = "v4_1_3"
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

MODEL_SELECT_PROFIT_TOLERANCE_RATIO = 0.005
STRATEGY_SELECT_PROFIT_TOLERANCE_RATIO = 0.005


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


# =========================
# Data structures
# =========================

@dataclass
class FeatureSetSpec:
    name: str
    description: str
    feature_cols: list[str]


@dataclass
class FeatureModelResult:
    feature_set: str
    description: str
    feature_cols: list[str]
    selected: CandidateResult
    best_by_profit: CandidateResult
    price_results: list[CandidateResult]
    val_pred: np.ndarray
    val_preds_by_candidate: dict[str, np.ndarray]
    dataset: Any


@dataclass
class DayDecision:
    trade: bool
    source: str
    tc: int
    td: int
    predicted_profit: float
    reason: str


@dataclass
class StrategySpec:
    name: str
    strategy_type: str
    tolerance_slots: int = 0
    conflict_slots: int = 8
    boost_ratio: float = 0.0
    boost_abs: float = 0.0
    choose_when_agree: str = "A"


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


def disable_nwp_for_v4_1_3(config):
    feature_flags = ensure_namespace(config, "feature_flags")
    feature_flags.use_nwp_features = False
    feature_flags.enable_nwp_features = False
    feature_flags.use_nwp_slot_features = False
    feature_flags.enable_nwp = False
    feature_flags.disable_nwp_for_v4_1_3 = True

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


def build_feature_specs(config, dataset) -> tuple[dict[str, FeatureSetSpec], dict[str, list[str]]]:
    """
    构造 A 和 D 两个特征视角。
    """
    available_cols = list(dataset.feature_cols)

    raw_cols = only_existing(get_raw_forecast_cols_from_config(config), available_cols)
    time_cols = only_existing(MINIMAL_TIME_COLS, available_cols)
    core_cols = only_existing(CORE_MARKET_COLS, available_cols)
    rank_cols = only_existing(make_rank_feature_cols(D_RANK_BASE_COLS), available_cols)

    specs = {
        "A": FeatureSetSpec(
            name="A_raw_forecast",
            description="A: raw forecast boundary-condition columns only",
            feature_cols=dedupe_keep_order(raw_cols),
        ),
        "D": FeatureSetSpec(
            name="D_rank_compact_40",
            description=(
                "D: raw forecast + minimal time + core market "
                "+ rank(bidding_space, thermal_need_ratio, zero_marginal_ratio)"
            ),
            feature_cols=dedupe_keep_order(raw_cols + time_cols + core_cols + rank_cols),
        ),
    }

    feature_columns = {
        specs["A"].name: specs["A"].feature_cols,
        specs["D"].name: specs["D"].feature_cols,
        "_groups": {
            "raw_cols": raw_cols,
            "time_cols": time_cols,
            "core_market_cols": core_cols,
            "rank_cols": rank_cols,
        },
    }

    return specs, feature_columns


# =========================
# Model helpers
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


def select_model_risk_adjusted(
    price_results: list[CandidateResult],
    tolerance_ratio: float = MODEL_SELECT_PROFIT_TOLERANCE_RATIO,
) -> CandidateResult:
    """
    特征视角内部选模：
    在最高收益 0.5% 容忍范围内优先选择负收益天数更少的模型。
    """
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


def train_and_select_feature_model(spec: FeatureSetSpec, dataset) -> FeatureModelResult:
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
    print(f"[feature-model] {spec.name}")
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

    selected = select_model_risk_adjusted(price_results)
    selected_pred = val_preds[selected.name]

    print("\n========== v4.1.3 feature model selection ==========")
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
    print("====================================================\n")

    print(
        f"[select-model] {spec.name}: selected={selected.name}, "
        f"val_profit={selected.mean_daily_profit:.6f}, "
        f"neg_days={selected.negative_profit_days}, threshold={selected.best_threshold:.6f}"
    )

    # valid prediction export
    pred_df = dataset.valid_meta[[dataset.datetime_col, dataset.target_col]].copy()
    pred_df["feature_set"] = spec.name
    pred_df["candidate_name"] = selected.name
    pred_df["y_true"] = y_valid
    pred_df["y_pred"] = selected_pred
    pred_df["error"] = pred_df["y_pred"] - pred_df["y_true"]

    pred_path = OUTPUT_PRED_DIR / f"valid_predictions_{VERSION_TAG}_{spec.name}.csv"
    pred_df.to_csv(pred_path, index=False, encoding="utf-8-sig")
    print(f"[export] validation prediction: {pred_path}")

    return FeatureModelResult(
        feature_set=spec.name,
        description=spec.description,
        feature_cols=spec.feature_cols,
        selected=selected,
        best_by_profit=best_by_profit,
        price_results=price_results,
        val_pred=selected_pred,
        val_preds_by_candidate=val_preds,
        dataset=dataset,
    )


# =========================
# Window candidate helpers
# =========================

def get_all_window_candidates(prices: np.ndarray) -> list[dict]:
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


def get_top1_decision_from_price(prices: np.ndarray, threshold: float) -> DayDecision:
    candidates = get_all_window_candidates(prices)

    if not candidates:
        return DayDecision(
            trade=False,
            source="none",
            tc=-1,
            td=-1,
            predicted_profit=0.0,
            reason="no_candidates",
        )

    top1 = candidates[0]
    pred_profit = float(top1["predicted_profit"])

    if pred_profit > threshold:
        return DayDecision(
            trade=True,
            source="price",
            tc=int(top1["tc"]),
            td=int(top1["td"]),
            predicted_profit=pred_profit,
            reason="trade",
        )

    return DayDecision(
        trade=False,
        source="none",
        tc=-1,
        td=-1,
        predicted_profit=pred_profit,
        reason="below_threshold",
    )


def window_distance(a: DayDecision, d: DayDecision) -> dict:
    if not a.trade or not d.trade:
        return {
            "charge_gap": np.nan,
            "discharge_gap": np.nan,
            "max_gap": np.nan,
            "sum_gap": np.nan,
        }

    charge_gap = abs(a.tc - d.tc)
    discharge_gap = abs(a.td - d.td)

    return {
        "charge_gap": int(charge_gap),
        "discharge_gap": int(discharge_gap),
        "max_gap": int(max(charge_gap, discharge_gap)),
        "sum_gap": int(charge_gap + discharge_gap),
    }


def build_ad_daily_diagnostics(
    dataset,
    a_result: FeatureModelResult,
    d_result: FeatureModelResult,
) -> pd.DataFrame:
    df = pd.DataFrame(
        {
            "times": pd.to_datetime(dataset.valid_meta[dataset.datetime_col].values),
            "true_price": dataset.y_valid.to_numpy(dtype=float),
            "a_pred": np.asarray(a_result.val_pred, dtype=float),
            "d_pred": np.asarray(d_result.val_pred, dtype=float),
        }
    ).sort_values("times").reset_index(drop=True)

    df["date"] = df["times"].dt.date

    records = []

    for date, g in df.groupby("date", sort=True):
        if len(g) != POINTS_PER_DAY:
            continue

        true_prices = g["true_price"].values.astype(float)
        a_prices = g["a_pred"].values.astype(float)
        d_prices = g["d_pred"].values.astype(float)

        a_dec = get_top1_decision_from_price(a_prices, a_result.selected.best_threshold)
        d_dec = get_top1_decision_from_price(d_prices, d_result.selected.best_threshold)

        a_dec.source = "A"
        d_dec.source = "D"

        dist = window_distance(a_dec, d_dec)

        records.append(
            {
                "date": date,

                "a_trade": a_dec.trade,
                "a_tc": a_dec.tc,
                "a_td": a_dec.td,
                "a_predicted_profit": a_dec.predicted_profit,
                "a_reason": a_dec.reason,

                "d_trade": d_dec.trade,
                "d_tc": d_dec.tc,
                "d_td": d_dec.td,
                "d_predicted_profit": d_dec.predicted_profit,
                "d_reason": d_dec.reason,

                "charge_gap": dist["charge_gap"],
                "discharge_gap": dist["discharge_gap"],
                "max_gap": dist["max_gap"],
                "sum_gap": dist["sum_gap"],

                "a_d_pred_profit_gap": a_dec.predicted_profit - d_dec.predicted_profit,
                "a_d_pred_profit_ratio": (
                    a_dec.predicted_profit / (abs(d_dec.predicted_profit) + 1e-6)
                    if d_dec.predicted_profit != 0
                    else np.nan
                ),

                "true_price_mean": float(np.mean(true_prices)),
                "true_price_std": float(np.std(true_prices)),
            }
        )

    return pd.DataFrame(records)


# =========================
# Strategy simulation
# =========================

def make_strategy_specs() -> list[StrategySpec]:
    specs: list[StrategySpec] = []

    specs.append(StrategySpec(name="A_only", strategy_type="A_only"))
    specs.append(StrategySpec(name="D_only", strategy_type="D_only"))
    specs.append(StrategySpec(name="A_or_D_higher_pred_profit", strategy_type="choose_higher_pred"))

    # Consensus strategies: only trade if A/D windows are close enough.
    for tol in [0, 2, 4, 8, 12]:
        specs.append(
            StrategySpec(
                name=f"consensus_tol_{tol}_choose_A",
                strategy_type="consensus",
                tolerance_slots=tol,
                choose_when_agree="A",
            )
        )
        specs.append(
            StrategySpec(
                name=f"consensus_tol_{tol}_choose_D",
                strategy_type="consensus",
                tolerance_slots=tol,
                choose_when_agree="D",
            )
        )

    # A primary with D guard.
    for conflict in [4, 8, 12, 16]:
        specs.append(
            StrategySpec(
                name=f"A_guard_skip_conflict_{conflict}",
                strategy_type="A_guard_skip",
                conflict_slots=conflict,
            )
        )
        specs.append(
            StrategySpec(
                name=f"A_guard_switch_D_conflict_{conflict}",
                strategy_type="A_guard_switch_D",
                conflict_slots=conflict,
            )
        )

    # D primary with A boost.
    for tol in [4, 8, 12, 16]:
        for boost_ratio in [0.05, 0.10, 0.20]:
            specs.append(
                StrategySpec(
                    name=f"D_boost_A_tol_{tol}_ratio_{str(boost_ratio).replace('.', '_')}",
                    strategy_type="D_primary_A_boost",
                    tolerance_slots=tol,
                    boost_ratio=boost_ratio,
                    boost_abs=0.0,
                )
            )

    return specs


def choose_day_decision(
    spec: StrategySpec,
    row: pd.Series,
) -> DayDecision:
    a_dec = DayDecision(
        trade=bool(row["a_trade"]),
        source="A",
        tc=int(row["a_tc"]),
        td=int(row["a_td"]),
        predicted_profit=float(row["a_predicted_profit"]),
        reason=str(row["a_reason"]),
    )

    d_dec = DayDecision(
        trade=bool(row["d_trade"]),
        source="D",
        tc=int(row["d_tc"]),
        td=int(row["d_td"]),
        predicted_profit=float(row["d_predicted_profit"]),
        reason=str(row["d_reason"]),
    )

    max_gap = row["max_gap"]
    if pd.isna(max_gap):
        max_gap_val = np.inf
    else:
        max_gap_val = float(max_gap)

    if spec.strategy_type == "A_only":
        if a_dec.trade:
            return a_dec
        return DayDecision(False, "none", -1, -1, 0.0, "A_no_trade")

    if spec.strategy_type == "D_only":
        if d_dec.trade:
            return d_dec
        return DayDecision(False, "none", -1, -1, 0.0, "D_no_trade")

    if spec.strategy_type == "choose_higher_pred":
        if a_dec.trade and d_dec.trade:
            return a_dec if a_dec.predicted_profit >= d_dec.predicted_profit else d_dec
        if a_dec.trade:
            return a_dec
        if d_dec.trade:
            return d_dec
        return DayDecision(False, "none", -1, -1, 0.0, "both_no_trade")

    if spec.strategy_type == "consensus":
        if a_dec.trade and d_dec.trade and max_gap_val <= spec.tolerance_slots:
            return a_dec if spec.choose_when_agree == "A" else d_dec
        return DayDecision(False, "none", -1, -1, 0.0, "no_consensus")

    if spec.strategy_type == "A_guard_skip":
        if not a_dec.trade:
            return DayDecision(False, "none", -1, -1, 0.0, "A_no_trade")

        if d_dec.trade and max_gap_val <= spec.conflict_slots:
            return a_dec

        # A 与 D 严重冲突，或 D 不交易，视为高风险，跳过。
        return DayDecision(False, "none", -1, -1, 0.0, "D_guard_conflict_skip")

    if spec.strategy_type == "A_guard_switch_D":
        if a_dec.trade and d_dec.trade:
            if max_gap_val <= spec.conflict_slots:
                return a_dec
            return d_dec

        if a_dec.trade and not d_dec.trade:
            return DayDecision(False, "none", -1, -1, 0.0, "D_no_trade_skip_A")

        if d_dec.trade:
            return d_dec

        return DayDecision(False, "none", -1, -1, 0.0, "both_no_trade")

    if spec.strategy_type == "D_primary_A_boost":
        if not d_dec.trade and not a_dec.trade:
            return DayDecision(False, "none", -1, -1, 0.0, "both_no_trade")

        if d_dec.trade and not a_dec.trade:
            return d_dec

        if a_dec.trade and not d_dec.trade:
            # D 是稳健基准，如果 D 不交易，则不轻易采用 A。
            return DayDecision(False, "none", -1, -1, 0.0, "D_no_trade_skip_A")

        # both trade
        assert a_dec.trade and d_dec.trade

        profit_gap = a_dec.predicted_profit - d_dec.predicted_profit
        enough_boost = profit_gap >= max(spec.boost_abs, spec.boost_ratio * abs(d_dec.predicted_profit))
        close_enough = max_gap_val <= spec.tolerance_slots

        if enough_boost and close_enough:
            return a_dec

        return d_dec

    raise ValueError(f"Unknown strategy_type: {spec.strategy_type}")


def decision_to_power(decision: DayDecision) -> np.ndarray:
    power = np.zeros(POINTS_PER_DAY, dtype=int)

    if decision.trade:
        power[decision.tc: decision.tc + WINDOW_SIZE] = -POWER_ABS
        power[decision.td: decision.td + WINDOW_SIZE] = POWER_ABS

    return power


def simulate_strategy_on_validation(
    spec: StrategySpec,
    ad_diag: pd.DataFrame,
    dataset,
) -> tuple[pd.DataFrame, dict]:
    df_price = pd.DataFrame(
        {
            "times": pd.to_datetime(dataset.valid_meta[dataset.datetime_col].values),
            "true_price": dataset.y_valid.to_numpy(dtype=float),
        }
    ).sort_values("times").reset_index(drop=True)

    df_price["date"] = df_price["times"].dt.date

    daily_records = []

    for _, row in ad_diag.iterrows():
        date = row["date"]
        g = df_price[df_price["date"] == date]

        if len(g) != POINTS_PER_DAY:
            continue

        decision = choose_day_decision(spec, row)
        power = decision_to_power(decision)

        actual_profit = float(np.sum(g["true_price"].values.astype(float) * power))

        daily_records.append(
            {
                "strategy_name": spec.name,
                "strategy_type": spec.strategy_type,
                "date": date,
                "actual_profit": actual_profit,
                "traded": bool(decision.trade),
                "negative_profit": bool(actual_profit < 0 and decision.trade),
                "source": decision.source,
                "tc": decision.tc,
                "td": decision.td,
                "predicted_profit": decision.predicted_profit,
                "decision_reason": decision.reason,

                "a_trade": bool(row["a_trade"]),
                "a_tc": int(row["a_tc"]),
                "a_td": int(row["a_td"]),
                "a_predicted_profit": float(row["a_predicted_profit"]),

                "d_trade": bool(row["d_trade"]),
                "d_tc": int(row["d_tc"]),
                "d_td": int(row["d_td"]),
                "d_predicted_profit": float(row["d_predicted_profit"]),

                "charge_gap": row["charge_gap"],
                "discharge_gap": row["discharge_gap"],
                "max_gap": row["max_gap"],
                "sum_gap": row["sum_gap"],

                "tolerance_slots": spec.tolerance_slots,
                "conflict_slots": spec.conflict_slots,
                "boost_ratio": spec.boost_ratio,
                "boost_abs": spec.boost_abs,
                "choose_when_agree": spec.choose_when_agree,
            }
        )

    daily_df = pd.DataFrame(daily_records)

    if len(daily_df) == 0:
        summary = {
            "strategy_name": spec.name,
            "strategy_type": spec.strategy_type,
            "mean_daily_profit": 0.0,
            "total_profit": 0.0,
            "trade_days": 0,
            "neg_days": 0,
            "skipped_days": 0,
            "total_days": 0,
        }
        return daily_df, summary

    summary = {
        "strategy_name": spec.name,
        "strategy_type": spec.strategy_type,
        "mean_daily_profit": float(daily_df["actual_profit"].mean()),
        "total_profit": float(daily_df["actual_profit"].sum()),
        "std_daily_profit": float(daily_df["actual_profit"].std(ddof=0)),
        "min_daily_profit": float(daily_df["actual_profit"].min()),
        "max_daily_profit": float(daily_df["actual_profit"].max()),
        "trade_days": int(daily_df["traded"].sum()),
        "neg_days": int(daily_df["negative_profit"].sum()),
        "skipped_days": int((~daily_df["traded"]).sum()),
        "total_days": int(len(daily_df)),

        "tolerance_slots": spec.tolerance_slots,
        "conflict_slots": spec.conflict_slots,
        "boost_ratio": spec.boost_ratio,
        "boost_abs": spec.boost_abs,
        "choose_when_agree": spec.choose_when_agree,
    }

    return daily_df, summary


def select_final_strategy(summary_df: pd.DataFrame) -> pd.Series:
    """
    策略层最终选择：
    在最高收益 0.5% 容忍范围内，优先选择负收益天数更少；
    若负收益相同，选择收益更高；
    若仍相同，选择交易天数更少。
    """
    max_profit = float(summary_df["mean_daily_profit"].max())
    tolerance = STRATEGY_SELECT_PROFIT_TOLERANCE_RATIO * abs(max_profit)

    near_best = summary_df[
        summary_df["mean_daily_profit"] >= max_profit - tolerance
    ].copy()

    near_best = near_best.sort_values(
        ["neg_days", "mean_daily_profit", "trade_days"],
        ascending=[True, False, True],
    )

    return near_best.iloc[0]


# =========================
# Full train + test prediction
# =========================

def train_full_predict_for_feature_model(
    base_config,
    model_result: FeatureModelResult,
) -> tuple[pd.DataFrame, np.ndarray]:
    cfg = copy.deepcopy(base_config)
    cfg = disable_nwp_for_v4_1_3(cfg)
    cfg = set_market_logic_flags(cfg, enabled=True)

    data_pipeline = DataPipeline(cfg)
    full_bundle = data_pipeline.build_full_train_and_test()

    missing_train = [c for c in model_result.feature_cols if c not in full_bundle.X_train.columns]
    missing_test = [c for c in model_result.feature_cols if c not in full_bundle.X_test.columns]

    if missing_train or missing_test:
        raise KeyError(
            f"{model_result.feature_set}: full train/test 特征列缺失。"
            f"missing_train={missing_train}, missing_test={missing_test}"
        )

    X_train = full_bundle.X_train[model_result.feature_cols]
    X_test = full_bundle.X_test[model_result.feature_cols]
    y_train = full_bundle.y_train

    selected = model_result.selected
    builders = make_model_builders()

    test_pred = np.zeros(len(X_test), dtype=float)

    print(
        f"[full] {model_result.feature_set}: selected={selected.name}, "
        f"feature_count={len(model_result.feature_cols)}"
    )

    for model_name, weight in zip(selected.model_names, selected.weights):
        print(f"[full-price-train] {model_result.feature_set} / {model_name} ...")
        model = builders[model_name]()
        model.fit(X_train, y_train)

        test_pred += float(weight) * np.asarray(model.predict(X_test), dtype=float)

    test_frame = full_bundle.test_frame.copy()

    return test_frame, test_pred


def make_test_ad_diagnostics(
    times,
    a_pred,
    d_pred,
    a_threshold: float,
    d_threshold: float,
) -> pd.DataFrame:
    df = pd.DataFrame(
        {
            "times": pd.to_datetime(times),
            "a_pred": np.asarray(a_pred, dtype=float),
            "d_pred": np.asarray(d_pred, dtype=float),
        }
    ).sort_values("times").reset_index(drop=True)

    df["date"] = df["times"].dt.date

    records = []

    for date, g in df.groupby("date", sort=True):
        if len(g) != POINTS_PER_DAY:
            continue

        a_dec = get_top1_decision_from_price(g["a_pred"].values.astype(float), a_threshold)
        d_dec = get_top1_decision_from_price(g["d_pred"].values.astype(float), d_threshold)

        a_dec.source = "A"
        d_dec.source = "D"

        dist = window_distance(a_dec, d_dec)

        records.append(
            {
                "date": date,

                "a_trade": a_dec.trade,
                "a_tc": a_dec.tc,
                "a_td": a_dec.td,
                "a_predicted_profit": a_dec.predicted_profit,
                "a_reason": a_dec.reason,

                "d_trade": d_dec.trade,
                "d_tc": d_dec.tc,
                "d_td": d_dec.td,
                "d_predicted_profit": d_dec.predicted_profit,
                "d_reason": d_dec.reason,

                "charge_gap": dist["charge_gap"],
                "discharge_gap": dist["discharge_gap"],
                "max_gap": dist["max_gap"],
                "sum_gap": dist["sum_gap"],

                "a_d_pred_profit_gap": a_dec.predicted_profit - d_dec.predicted_profit,
                "a_d_pred_profit_ratio": (
                    a_dec.predicted_profit / (abs(d_dec.predicted_profit) + 1e-6)
                    if d_dec.predicted_profit != 0
                    else np.nan
                ),
            }
        )

    return pd.DataFrame(records)


def make_submission_from_strategy(
    times,
    a_pred,
    d_pred,
    strategy_spec: StrategySpec,
    test_ad_diag: pd.DataFrame,
    datetime_col: str,
) -> pd.DataFrame:
    df = pd.DataFrame(
        {
            datetime_col: pd.to_datetime(times),
            "a_pred": np.asarray(a_pred, dtype=float),
            "d_pred": np.asarray(d_pred, dtype=float),
        }
    ).sort_values(datetime_col).reset_index(drop=True)

    df["date"] = df[datetime_col].dt.date
    diag_by_date = {row["date"]: row for _, row in test_ad_diag.iterrows()}

    outputs = []

    for date, g in df.groupby("date", sort=True):
        if len(g) != POINTS_PER_DAY:
            continue

        if date not in diag_by_date:
            continue

        row = diag_by_date[date]
        decision = choose_day_decision(strategy_spec, row)
        power = decision_to_power(decision)

        if decision.source == "D":
            pred_price_col = g["d_pred"].values
        else:
            pred_price_col = g["a_pred"].values

        day_out = pd.DataFrame(
            {
                datetime_col: g[datetime_col].values,
                "实时价格": pred_price_col,
                "power": power,
            }
        )
        outputs.append(day_out)

    if not outputs:
        return pd.DataFrame(columns=[datetime_col, "实时价格", "power"])

    return pd.concat(outputs, axis=0).reset_index(drop=True)


# =========================
# Utility
# =========================

def safe_filename(name: str) -> str:
    name = str(name)
    name = re.sub(r"[^0-9a-zA-Z_一-龥]+", "_", name)
    name = re.sub(r"_+", "_", name).strip("_")
    return name


# =========================
# Main
# =========================

def main() -> None:
    print("=" * 90)
    print("Profit-Oriented Pipeline v4.1.3: A-D strategy fusion")
    print("=" * 90)
    print(f"[version] {VERSION_TAG}")
    print("[experiment] A_raw_forecast captures high-profit opportunities")
    print("[experiment] D_rank_compact_40 provides stability guard")
    print("[experiment] NWP features: disabled")
    print("=" * 90)

    raw_config = load_config(CONFIG_PATH)

    cfg = copy.deepcopy(raw_config)
    cfg = disable_nwp_for_v4_1_3(cfg)
    cfg = set_market_logic_flags(cfg, enabled=True)

    print("[data] 构建 full market validation dataset...")
    dataset = DataPipeline(cfg).build_validation_dataset()

    feature_specs, feature_columns = build_feature_specs(raw_config, dataset)

    feature_columns_path = OUTPUT_REPORT_DIR / f"profit_{VERSION_TAG}_feature_columns.json"
    with feature_columns_path.open("w", encoding="utf-8") as f:
        json.dump(feature_columns, f, ensure_ascii=False, indent=2)
    print(f"[export] feature columns json: {feature_columns_path}")

    print("\n========== v4.1.3 feature models ==========")
    for key, spec in feature_specs.items():
        print(f"{key}: {spec.name}, feature_count={len(spec.feature_cols)}, desc={spec.description}")
    print("===========================================\n")

    # 1. Train A and D feature models.
    a_model = train_and_select_feature_model(feature_specs["A"], dataset)
    d_model = train_and_select_feature_model(feature_specs["D"], dataset)

    # 2. Export model-level records.
    model_records = []

    for result in [a_model, d_model]:
        for candidate in result.price_results:
            model_records.append(
                {
                    "version": VERSION_TAG,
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

    model_level_path = OUTPUT_REPORT_DIR / f"profit_{VERSION_TAG}_model_level_results.csv"
    pd.DataFrame(model_records).to_csv(model_level_path, index=False, encoding="utf-8-sig")
    print(f"[export] model-level results: {model_level_path}")

    # 3. Build validation A-D daily diagnostics.
    ad_diag = build_ad_daily_diagnostics(dataset, a_model, d_model)
    ad_diag_path = OUTPUT_REPORT_DIR / f"profit_{VERSION_TAG}_daily_ad_diagnostics.csv"
    ad_diag.to_csv(ad_diag_path, index=False, encoding="utf-8-sig")
    print(f"[export] A-D daily diagnostics: {ad_diag_path}")

    # 4. Strategy simulation.
    strategy_specs = make_strategy_specs()

    daily_frames = []
    strategy_records = []

    for spec in strategy_specs:
        daily_df, summary = simulate_strategy_on_validation(spec, ad_diag, dataset)
        daily_frames.append(daily_df)

        summary.update(
            {
                "version": VERSION_TAG,
                "a_model_name": a_model.selected.name,
                "a_model_threshold": a_model.selected.best_threshold,
                "a_model_val_profit": a_model.selected.mean_daily_profit,
                "a_model_neg_days": a_model.selected.negative_profit_days,
                "d_model_name": d_model.selected.name,
                "d_model_threshold": d_model.selected.best_threshold,
                "d_model_val_profit": d_model.selected.mean_daily_profit,
                "d_model_neg_days": d_model.selected.negative_profit_days,
            }
        )

        strategy_records.append(summary)

    daily_strategy_df = pd.concat(daily_frames, axis=0).reset_index(drop=True)
    daily_strategy_path = OUTPUT_REPORT_DIR / f"profit_{VERSION_TAG}_daily_strategy_profit.csv"
    daily_strategy_df.to_csv(daily_strategy_path, index=False, encoding="utf-8-sig")
    print(f"[export] daily strategy profit: {daily_strategy_path}")

    strategy_summary_df = pd.DataFrame(strategy_records)

    final_row = select_final_strategy(strategy_summary_df)
    final_strategy_name = str(final_row["strategy_name"])
    strategy_summary_df["selected_final_strategy"] = (
        strategy_summary_df["strategy_name"] == final_strategy_name
    )

    strategy_summary_path = OUTPUT_REPORT_DIR / f"profit_{VERSION_TAG}_strategy_summary.csv"
    strategy_summary_df.to_csv(strategy_summary_path, index=False, encoding="utf-8-sig")
    print(f"[export] strategy summary: {strategy_summary_path}")

    print("\n========== v4.1.3 strategy summary top 15 ==========")
    top15 = strategy_summary_df.sort_values(
        ["mean_daily_profit", "neg_days"],
        ascending=[False, True],
    ).head(15)
    print(top15.to_string(index=False))
    print("====================================================\n")

    print(
        f"[select-strategy] final={final_strategy_name}, "
        f"mean_profit={float(final_row['mean_daily_profit']):.6f}, "
        f"neg_days={int(final_row['neg_days'])}, "
        f"trade_days={int(final_row['trade_days'])}"
    )

    # 5. Full train predictions for A and D.
    a_test_frame, a_test_pred = train_full_predict_for_feature_model(raw_config, a_model)
    d_test_frame, d_test_pred = train_full_predict_for_feature_model(raw_config, d_model)

    datetime_col = raw_config.data.datetime_col
    target_col = raw_config.data.target_col

    # Export test price predictions.
    a_price_path = OUTPUT_PRED_DIR / f"sklearn_baseline_output_{VERSION_TAG}_{a_model.feature_set}.csv"
    pd.DataFrame(
        {
            datetime_col: a_test_frame[datetime_col].values,
            target_col: a_test_pred,
        }
    ).to_csv(a_price_path, index=False, encoding="utf-8-sig")
    print(f"[export] A test price prediction: {a_price_path}")

    d_price_path = OUTPUT_PRED_DIR / f"sklearn_baseline_output_{VERSION_TAG}_{d_model.feature_set}.csv"
    pd.DataFrame(
        {
            datetime_col: d_test_frame[datetime_col].values,
            target_col: d_test_pred,
        }
    ).to_csv(d_price_path, index=False, encoding="utf-8-sig")
    print(f"[export] D test price prediction: {d_price_path}")

    if len(a_test_frame) != len(d_test_frame):
        raise ValueError("A/D test_frame length mismatch.")

    if not np.all(pd.to_datetime(a_test_frame[datetime_col]).values == pd.to_datetime(d_test_frame[datetime_col]).values):
        raise ValueError("A/D test_frame times mismatch.")

    test_ad_diag = make_test_ad_diagnostics(
        times=a_test_frame[datetime_col].values,
        a_pred=a_test_pred,
        d_pred=d_test_pred,
        a_threshold=a_model.selected.best_threshold,
        d_threshold=d_model.selected.best_threshold,
    )

    test_ad_diag_path = OUTPUT_REPORT_DIR / f"profit_{VERSION_TAG}_test_ad_diagnostics.csv"
    test_ad_diag.to_csv(test_ad_diag_path, index=False, encoding="utf-8-sig")
    print(f"[export] test A-D diagnostics: {test_ad_diag_path}")

    # 6. Export submissions for all strategies.
    submission_records = []
    final_submission_df = None
    final_submission_path = None

    spec_by_name = {spec.name: spec for spec in strategy_specs}

    for spec in strategy_specs:
        submission = make_submission_from_strategy(
            times=a_test_frame[datetime_col].values,
            a_pred=a_test_pred,
            d_pred=d_test_pred,
            strategy_spec=spec,
            test_ad_diag=test_ad_diag,
            datetime_col=datetime_col,
        )

        file_strategy_name = safe_filename(spec.name)
        submission_path = OUTPUT_SUB_DIR / f"output_{VERSION_TAG}_{file_strategy_name}.csv"
        submission.to_csv(submission_path, index=False, encoding="utf-8-sig")

        is_final = spec.name == final_strategy_name

        submission_records.append(
            {
                "version": VERSION_TAG,
                "strategy_name": spec.name,
                "strategy_type": spec.strategy_type,
                "submission_path": str(submission_path),
                "is_final": is_final,
                "tolerance_slots": spec.tolerance_slots,
                "conflict_slots": spec.conflict_slots,
                "boost_ratio": spec.boost_ratio,
                "boost_abs": spec.boost_abs,
                "choose_when_agree": spec.choose_when_agree,
            }
        )

        if is_final:
            final_submission_df = submission
            final_submission_path = submission_path

    submission_report_path = OUTPUT_REPORT_DIR / f"profit_{VERSION_TAG}_submission_report.csv"
    pd.DataFrame(submission_records).to_csv(submission_report_path, index=False, encoding="utf-8-sig")
    print(f"[export] submission report: {submission_report_path}")

    if final_submission_df is None:
        raise RuntimeError("Final submission was not generated.")

    best_path = OUTPUT_SUB_DIR / f"output_{VERSION_TAG}_best.csv"
    final_submission_df.to_csv(best_path, index=False, encoding="utf-8-sig")

    main_output_path = OUTPUT_SUB_DIR / "output.csv"
    final_submission_df.to_csv(main_output_path, index=False, encoding="utf-8-sig")

    print("=" * 90)
    print("[done] v4.1.3 A-D strategy fusion finished.")
    print(f"[version] {VERSION_TAG}")
    print(f"[select-final] strategy={final_strategy_name}")
    print(f"[select-final] mean_daily_profit={float(final_row['mean_daily_profit']):.6f}")
    print(f"[select-final] neg_days={int(final_row['neg_days'])}")
    print(f"[select-final] trade_days={int(final_row['trade_days'])}")
    print(f"[export] final source submission: {final_submission_path}")
    print(f"[export] best submission: {best_path}")
    print(f"[export] main output.csv: {main_output_path}")
    print(f"[export] reports dir: {OUTPUT_REPORT_DIR}")
    print("=" * 90)


if __name__ == "__main__":
    main()