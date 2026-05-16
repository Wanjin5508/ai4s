"""
Profit-Oriented Pipeline v4.1.1:
compact feature ablation for market logic features

核心问题：
    旧 baseline 的 115 个特征是否过多？
    完整 v4.1 market_logic 的 185 个特征是否过多？
    是否存在更少、更干净、更稳的 compact feature set？

实验组：
    R_legacy_115:
        当前旧 baseline，全量 legacy 特征，约 115 维，仅作为参考。

    F_full_market_185:
        当前完整 v4.1 market_logic，全量特征，约 185 维，仅作为完整特征参考。

    A_raw_forecast:
        只使用测试集可获得的原始预测边界条件列。

    B_raw_time:
        A + 最小时间特征。

    C_market_core_compact:
        B + 核心竞价空间 / 新能源比例 / 火电需求压力特征。

    D_market_rank_compact:
        C + 少量 market logic 日内 rank/top-bottom 特征。

    E_market_context_compact:
        C + 少量 market logic 日内 context 特征。

运行：
    python run_profit_v4_1_1_compact_feature_ablation.py

主要输出：
    outputs/reports/profit_v4_1_1_compact_model_level_results.csv
    outputs/reports/profit_v4_1_1_compact_feature_set_summary.csv
    outputs/reports/profit_v4_1_1_compact_daily_profit_selected.csv
    outputs/reports/profit_v4_1_1_compact_daily_profit_all_candidates.csv
    outputs/reports/profit_v4_1_1_compact_feature_columns.json
    outputs/reports/profit_v4_1_1_compact_feature_presence_report.csv
    outputs/reports/profit_v4_1_1_compact_submission_report.csv

    outputs/predictions/valid_predictions_v4_1_1_compact_<feature_set>.csv
    outputs/predictions/sklearn_baseline_output_v4_1_1_compact_<feature_set>.csv

    outputs/submissions/output_v4_1_1_compact_<feature_set>.csv
    outputs/submissions/output_v4_1_1_compact_best.csv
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
from src.energy_pipeline.features.market_logic import summarize_market_logic_features

# 复用 v3.1 中已经验证过的收益导向评估、模型候选和提交生成逻辑。
from run_profit_v3_1_hybrid_rerank import (
    CandidateResult,
    evaluate_prediction_candidate,
    make_model_builders,
    make_submission_from_pred,
    optimize_one_day_strategy,
)

warnings.filterwarnings("ignore")


# =========================
# 全局配置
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

# 风险调整选择：
# 如果某候选收益距离最高收益不超过 0.5%，优先选择负收益天数更少、特征数更少的方案。
PROFIT_TOLERANCE_RATIO = 0.005

EXPORT_ALL_CANDIDATE_DAILY = True


# =========================
# Compact feature group definitions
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

MARKET_RANK_BASE_COLS = [
    "bidding_space",
    "thermal_need_ratio",
    "zero_marginal_ratio",
]

RANK_SUFFIXES = [
    "daily_rank_pct",
    "is_daily_top8",
    "is_daily_bottom8",
]

MARKET_CONTEXT_BASE_COLS = [
    "bidding_space",
    "thermal_need_ratio",
    "zero_marginal_ratio",
]

# 只保留贴近 2 小时连续窗口的紧凑 context。
# 不保留 full v4.1 中所有 diff1/diff4/diff16/daily_mean。
COMPACT_CONTEXT_SUFFIXES = [
    "daily_z",
    "daily_range_pos",
    "diff8",
]


# =========================
# Data structures
# =========================

@dataclass
class FeatureSetSpec:
    name: str
    description: str
    use_market_logic: bool
    dataset: Any
    feature_cols: list[str]
    role: str


@dataclass
class FeatureSetEvalResult:
    feature_set: str
    description: str
    use_market_logic: bool
    role: str
    feature_cols: list[str]
    price_results: list[CandidateResult]
    best_by_profit: CandidateResult
    selected: CandidateResult
    val_preds: dict[str, np.ndarray]
    builders: dict[str, Any]
    dataset: Any


# =========================
# Config helpers
# =========================

def ensure_namespace(obj, attr_name: str):
    if not hasattr(obj, attr_name) or getattr(obj, attr_name) is None:
        setattr(obj, attr_name, SimpleNamespace())
    return getattr(obj, attr_name)


def set_market_logic_flags(config, enabled: bool):
    """
    控制 FeatureEngineer 是否生成 v4.1 market logic 特征。

    R_legacy_115 使用 enabled=False。
    其他 market/full/compact 组使用 enabled=True，然后脚本再做列过滤。
    """
    feature_flags = ensure_namespace(config, "feature_flags")

    feature_flags.use_market_logic_features = bool(enabled)
    feature_flags.use_market_logic_context_features = bool(enabled)
    feature_flags.use_market_logic_rank_features = bool(enabled)
    feature_flags.use_market_logic_interactions = bool(enabled)

    return config


def disable_nwp_for_v4_1_1(config):
    """
    v4.1.1 必须关闭 NWP。

    这一轮只分析旧特征、market logic 特征和 compact 特征。
    NWP 属于 v4.2，不能混入本轮消融。
    """
    feature_flags = ensure_namespace(config, "feature_flags")
    feature_flags.use_nwp_features = False
    feature_flags.enable_nwp_features = False
    feature_flags.use_nwp_slot_features = False
    feature_flags.enable_nwp = False
    feature_flags.disable_nwp_for_v4_1_1 = True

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
    """
    优先从 config.competition_features.raw_feature_cols 读取原始预测边界条件列。
    如果配置不存在，则使用 DEFAULT_RAW_FORECAST_COLS。
    """
    comp = getattr(config, "competition_features", None)
    if comp is None:
        return list(DEFAULT_RAW_FORECAST_COLS)

    raw_cols = getattr(comp, "raw_feature_cols", None)
    if raw_cols is None:
        return list(DEFAULT_RAW_FORECAST_COLS)

    return list(raw_cols)


# =========================
# Feature column helpers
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


def make_context_feature_cols(base_cols: list[str], suffixes: list[str]) -> list[str]:
    return [f"{col}_{suffix}" for col in base_cols for suffix in suffixes]


def export_feature_group_presence(
    groups: dict[str, list[str]],
    available_cols: list[str],
    path: Path,
) -> pd.DataFrame:
    records = []

    for group_name, requested_cols in groups.items():
        used_cols = only_existing(requested_cols, available_cols)
        missing_cols = [c for c in requested_cols if c not in available_cols]

        records.append(
            {
                "group": group_name,
                "requested_count": len(requested_cols),
                "used_count": len(used_cols),
                "missing_count": len(missing_cols),
                "missing_cols": "|".join(missing_cols),
            }
        )

    df = pd.DataFrame(records)
    df.to_csv(path, index=False, encoding="utf-8-sig")
    return df


def build_feature_set_specs(
    raw_config,
    legacy_dataset,
    market_dataset,
) -> tuple[list[FeatureSetSpec], dict[str, list[str]], pd.DataFrame]:
    """
    构造真正从少到多的 compact 特征阶梯。

    关键点：
    A/B/C/D/E 不默认包含 legacy 115 个特征。
    """
    raw_forecast_cols_requested = get_raw_forecast_cols_from_config(raw_config)

    legacy_available_cols = list(legacy_dataset.feature_cols)
    market_available_cols = list(market_dataset.feature_cols)

    raw_forecast_cols = only_existing(raw_forecast_cols_requested, market_available_cols)
    minimal_time_cols = only_existing(MINIMAL_TIME_COLS, market_available_cols)
    core_market_cols = only_existing(CORE_MARKET_COLS, market_available_cols)

    market_rank_cols_requested = make_rank_feature_cols(MARKET_RANK_BASE_COLS)
    market_rank_cols = only_existing(market_rank_cols_requested, market_available_cols)

    market_context_cols_requested = make_context_feature_cols(
        MARKET_CONTEXT_BASE_COLS,
        COMPACT_CONTEXT_SUFFIXES,
    )
    market_context_cols = only_existing(market_context_cols_requested, market_available_cols)

    specs = [
        FeatureSetSpec(
            name="R_legacy_115",
            description="Reference: original legacy baseline feature set",
            use_market_logic=False,
            dataset=legacy_dataset,
            feature_cols=list(legacy_dataset.feature_cols),
            role="reference_legacy",
        ),
        FeatureSetSpec(
            name="F_full_market_185",
            description="Reference: full v4.1 market logic feature set",
            use_market_logic=True,
            dataset=market_dataset,
            feature_cols=list(market_dataset.feature_cols),
            role="reference_full_market",
        ),
        FeatureSetSpec(
            name="A_raw_forecast",
            description="Compact A: raw forecast boundary-condition columns only",
            use_market_logic=True,
            dataset=market_dataset,
            feature_cols=dedupe_keep_order(raw_forecast_cols),
            role="compact",
        ),
        FeatureSetSpec(
            name="B_raw_time",
            description="Compact B: raw forecast + minimal time features",
            use_market_logic=True,
            dataset=market_dataset,
            feature_cols=dedupe_keep_order(raw_forecast_cols + minimal_time_cols),
            role="compact",
        ),
        FeatureSetSpec(
            name="C_market_core_compact",
            description="Compact C: raw forecast + time + core bidding-space features",
            use_market_logic=True,
            dataset=market_dataset,
            feature_cols=dedupe_keep_order(
                raw_forecast_cols + minimal_time_cols + core_market_cols
            ),
            role="compact",
        ),
        FeatureSetSpec(
            name="D_market_rank_compact",
            description="Compact D: C + compact market rank/top-bottom features",
            use_market_logic=True,
            dataset=market_dataset,
            feature_cols=dedupe_keep_order(
                raw_forecast_cols + minimal_time_cols + core_market_cols + market_rank_cols
            ),
            role="compact",
        ),
        FeatureSetSpec(
            name="E_market_context_compact",
            description="Compact E: C + compact market context features",
            use_market_logic=True,
            dataset=market_dataset,
            feature_cols=dedupe_keep_order(
                raw_forecast_cols + minimal_time_cols + core_market_cols + market_context_cols
            ),
            role="compact",
        ),
    ]

    feature_columns = {spec.name: spec.feature_cols for spec in specs}

    presence_groups = {
        "raw_forecast_cols": raw_forecast_cols_requested,
        "minimal_time_cols": MINIMAL_TIME_COLS,
        "core_market_cols": CORE_MARKET_COLS,
        "market_rank_cols": market_rank_cols_requested,
        "market_context_cols": market_context_cols_requested,
        "legacy_feature_cols": legacy_available_cols,
        "full_market_feature_cols": market_available_cols,
    }

    presence_path = OUTPUT_REPORT_DIR / "profit_v4_1_1_compact_feature_presence_report.csv"
    presence_df = export_feature_group_presence(
        groups=presence_groups,
        available_cols=market_available_cols,
        path=presence_path,
    )

    return specs, feature_columns, presence_df


# =========================
# Profit evaluation helpers
# =========================

def add_blend_candidates(
    price_results: list[CandidateResult],
    train_preds: dict[str, np.ndarray],
    val_preds: dict[str, np.ndarray],
    y_train: np.ndarray,
    y_val: np.ndarray,
    val_times,
) -> None:
    """
    沿用 v3.1 的 top2 / top3 融合候选逻辑。
    """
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
    """
    单个特征组内部的风险调整选模。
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


def sort_results_for_display(
    price_results: list[CandidateResult],
    selected: CandidateResult,
) -> list[CandidateResult]:
    by_profit = sorted(
        price_results,
        key=lambda r: (r.mean_daily_profit, -r.negative_profit_days),
        reverse=True,
    )
    return [selected] + [r for r in by_profit if r.name != selected.name]


def candidate_to_record(
    feature_set: str,
    description: str,
    role: str,
    feature_count: int,
    result: CandidateResult,
    selected_by_profit: bool,
    selected_risk_adjusted: bool,
) -> dict:
    return {
        "feature_set": feature_set,
        "description": description,
        "role": role,
        "feature_count": feature_count,
        "candidate_name": result.name,
        "kind": result.kind,
        "model_names": "|".join(result.model_names),
        "weights": "|".join([f"{w:.8f}" for w in result.weights]),
        "rmse": result.rmse,
        "mae": result.mae,
        "best_threshold": result.best_threshold,
        "val_profit": result.mean_daily_profit,
        "total_profit": result.total_profit,
        "trade_days": result.trade_days,
        "neg_days": result.negative_profit_days,
        "total_days": result.total_days,
        "oracle_mean_daily_profit": result.oracle_mean_daily_profit,
        "regret": result.regret,
        "selected_by_profit": selected_by_profit,
        "selected_risk_adjusted": selected_risk_adjusted,
    }


def backtest_daily_profit(
    times,
    y_true,
    y_pred,
    threshold: float,
    feature_set: str,
    candidate_name: str,
) -> pd.DataFrame:
    """
    生成每日收益明细。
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

        power, pred_profit, tc, td = optimize_one_day_strategy(
            g["pred_price"].values,
            min_predicted_profit=float(threshold),
            points_per_day=POINTS_PER_DAY,
            window_size=WINDOW_SIZE,
            power_abs=POWER_ABS,
        )

        actual_profit = float(np.sum(g["true_price"].values * power))
        traded = bool(np.any(power != 0))

        records.append(
            {
                "feature_set": feature_set,
                "candidate_name": candidate_name,
                "date": date,
                "actual_profit": actual_profit,
                "predicted_profit": float(pred_profit),
                "traded": traded,
                "negative_profit": bool(actual_profit < 0 and traded),
                "best_charge_start": int(tc),
                "best_discharge_start": int(td),
                "threshold": float(threshold),
            }
        )

    return pd.DataFrame(records)


def print_result_table(
    feature_set: str,
    results: list[CandidateResult],
    selected: CandidateResult,
) -> None:
    rows = []
    for r in results:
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

    df = pd.DataFrame(rows)

    print(f"\n========== v4.1.1 compact 收益导向评估: {feature_set} ==========")
    print(df.to_string(index=False))
    print("=================================================================\n")


# =========================
# Single feature-set evaluation
# =========================

def evaluate_feature_set(spec: FeatureSetSpec) -> FeatureSetEvalResult:
    dataset = spec.dataset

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
    print(f"[role] {spec.role}")
    print(f"[description] {spec.description}")
    print(f"[features] use_market_logic={spec.use_market_logic}")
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

    display_results = sort_results_for_display(price_results, selected)
    print_result_table(spec.name, display_results, selected)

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

    # 导出该特征组风险调整 selected 的验证集预测
    pred_df = dataset.valid_meta[[dataset.datetime_col, dataset.target_col]].copy()
    pred_df["feature_set"] = spec.name
    pred_df["candidate_name"] = selected.name
    pred_df["y_true"] = y_valid
    pred_df["y_pred"] = val_preds[selected.name]
    pred_df["error"] = pred_df["y_pred"] - pred_df["y_true"]

    pred_path = OUTPUT_PRED_DIR / f"valid_predictions_v4_1_1_compact_{spec.name}.csv"
    pred_df.to_csv(pred_path, index=False, encoding="utf-8-sig")
    print(f"[export] 验证集预测: {pred_path}")

    return FeatureSetEvalResult(
        feature_set=spec.name,
        description=spec.description,
        use_market_logic=spec.use_market_logic,
        role=spec.role,
        feature_cols=spec.feature_cols,
        price_results=price_results,
        best_by_profit=best_by_profit,
        selected=selected,
        val_preds=val_preds,
        builders=builders,
        dataset=dataset,
    )


# =========================
# Full train + test submission
# =========================

def train_full_and_export_submission(
    base_config,
    eval_result: FeatureSetEvalResult,
) -> tuple[pd.DataFrame, Path, Path]:
    cfg = copy.deepcopy(base_config)
    cfg = disable_nwp_for_v4_1_1(cfg)
    cfg = set_market_logic_flags(cfg, enabled=eval_result.use_market_logic)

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

    print(f"[full] 构建全量训练集和测试集特征: {eval_result.feature_set}")
    print(f"[full] selected candidate: {selected.name}")
    print(f"[full] feature_count={len(eval_result.feature_cols)}")

    builders = make_model_builders()

    test_pred = np.zeros(len(X_test), dtype=float)

    for model_name, weight in zip(selected.model_names, selected.weights):
        print(f"[full-price-train] {eval_result.feature_set} / {model_name} ...")
        model = builders[model_name]()
        model.fit(X_train, y_train)

        test_pred += float(weight) * np.asarray(model.predict(X_test), dtype=float)

    datetime_col = cfg.data.datetime_col
    target_col = cfg.data.target_col

    price_pred_df = pd.DataFrame(
        {
            datetime_col: full_bundle.test_frame[datetime_col].values,
            target_col: test_pred,
        }
    )

    price_path = OUTPUT_PRED_DIR / (
        f"sklearn_baseline_output_v4_1_1_compact_{eval_result.feature_set}.csv"
    )
    price_pred_df.to_csv(price_path, index=False, encoding="utf-8-sig")

    submission_df = make_submission_from_pred(
        times=full_bundle.test_frame[datetime_col].values,
        pred_price=test_pred,
        best_threshold=selected.best_threshold,
        datetime_col=datetime_col,
    )

    submission_path = OUTPUT_SUB_DIR / f"output_v4_1_1_compact_{eval_result.feature_set}.csv"
    submission_df.to_csv(submission_path, index=False, encoding="utf-8-sig")

    print(f"[export] 价格预测文件: {price_path}")
    print(f"[export] 提交文件: {submission_path}")

    return submission_df, submission_path, price_path


def select_best_feature_set(eval_results: list[FeatureSetEvalResult]) -> FeatureSetEvalResult:
    """
    在全部特征组之间做风险调整选择。

    这里不排除 R/F 参考组。
    因为如果 compact 全部明显更差，脚本应诚实选择 legacy/full。
    """
    max_profit = max(r.selected.mean_daily_profit for r in eval_results)
    tolerance = PROFIT_TOLERANCE_RATIO * abs(max_profit)

    near_best = [
        r for r in eval_results
        if max_profit - r.selected.mean_daily_profit <= tolerance
    ]

    return sorted(
        near_best,
        key=lambda r: (
            r.selected.negative_profit_days,
            -r.selected.mean_daily_profit,
            len(r.feature_cols),
            r.selected.rmse,
        ),
    )[0]


# =========================
# Main
# =========================

def main() -> None:
    print("=" * 90)
    print("Profit-Oriented Pipeline v4.1.1: compact feature ablation")
    print("=" * 90)
    print("[experiment] Goal: test whether legacy 115 / full 185 features introduce noise")
    print("[experiment] NWP features: disabled")
    print("[experiment] selection policy: risk-adjusted within 0.5% profit tolerance")
    print("=" * 90)

    raw_config = load_config(CONFIG_PATH)

    # 1. 构建 legacy dataset：关闭 market logic
    legacy_cfg = copy.deepcopy(raw_config)
    legacy_cfg = disable_nwp_for_v4_1_1(legacy_cfg)
    legacy_cfg = set_market_logic_flags(legacy_cfg, enabled=False)

    print("[data] 构建 legacy baseline validation dataset...")
    legacy_dataset = DataPipeline(legacy_cfg).build_validation_dataset()

    # 2. 构建 full market dataset：启用完整 market logic
    market_cfg = copy.deepcopy(raw_config)
    market_cfg = disable_nwp_for_v4_1_1(market_cfg)
    market_cfg = set_market_logic_flags(market_cfg, enabled=True)

    print("[data] 构建 full market validation dataset...")
    market_dataset = DataPipeline(market_cfg).build_validation_dataset()

    # 3. 导出 full market 特征摘要
    market_summary = summarize_market_logic_features(market_dataset.train_frame)
    market_summary_path = OUTPUT_REPORT_DIR / "profit_v4_1_1_compact_market_feature_summary.csv"
    market_summary.to_csv(market_summary_path, index=False, encoding="utf-8-sig")
    print(f"[export] market feature summary: {market_summary_path}")

    # 4. 构造 R/F/A/B/C/D/E 特征组
    feature_specs, feature_columns, presence_df = build_feature_set_specs(
        raw_config=raw_config,
        legacy_dataset=legacy_dataset,
        market_dataset=market_dataset,
    )

    feature_columns_path = OUTPUT_REPORT_DIR / "profit_v4_1_1_compact_feature_columns.json"
    with feature_columns_path.open("w", encoding="utf-8") as f:
        json.dump(feature_columns, f, ensure_ascii=False, indent=2)
    print(f"[export] feature columns json: {feature_columns_path}")

    print("\n========== v4.1.1 compact feature groups ==========")
    for spec in feature_specs:
        print(
            f"{spec.name}: role={spec.role}, feature_count={len(spec.feature_cols)}, "
            f"use_market_logic={spec.use_market_logic}, desc={spec.description}"
        )
    print("===================================================\n")

    # 5. 逐组训练和收益评估
    eval_results: list[FeatureSetEvalResult] = []

    model_level_records = []
    daily_selected_frames = []
    daily_all_candidate_frames = []

    for spec in feature_specs:
        result = evaluate_feature_set(spec)
        eval_results.append(result)

        for candidate in result.price_results:
            model_level_records.append(
                candidate_to_record(
                    feature_set=result.feature_set,
                    description=result.description,
                    role=result.role,
                    feature_count=len(result.feature_cols),
                    result=candidate,
                    selected_by_profit=(candidate.name == result.best_by_profit.name),
                    selected_risk_adjusted=(candidate.name == result.selected.name),
                )
            )

            if EXPORT_ALL_CANDIDATE_DAILY:
                daily_all_candidate_frames.append(
                    backtest_daily_profit(
                        times=result.dataset.valid_meta[result.dataset.datetime_col].values,
                        y_true=result.dataset.y_valid.to_numpy(dtype=float),
                        y_pred=result.val_preds[candidate.name],
                        threshold=candidate.best_threshold,
                        feature_set=result.feature_set,
                        candidate_name=candidate.name,
                    )
                )

        daily_selected_frames.append(
            backtest_daily_profit(
                times=result.dataset.valid_meta[result.dataset.datetime_col].values,
                y_true=result.dataset.y_valid.to_numpy(dtype=float),
                y_pred=result.val_preds[result.selected.name],
                threshold=result.selected.best_threshold,
                feature_set=result.feature_set,
                candidate_name=result.selected.name,
            )
        )

    # 6. 导出模型级结果
    model_level_df = pd.DataFrame(model_level_records)
    model_level_path = OUTPUT_REPORT_DIR / "profit_v4_1_1_compact_model_level_results.csv"
    model_level_df.to_csv(model_level_path, index=False, encoding="utf-8-sig")
    print(f"[export] model-level results: {model_level_path}")

    # 7. 导出每日收益
    daily_selected_df = pd.concat(daily_selected_frames, axis=0).reset_index(drop=True)
    daily_selected_path = OUTPUT_REPORT_DIR / "profit_v4_1_1_compact_daily_profit_selected.csv"
    daily_selected_df.to_csv(daily_selected_path, index=False, encoding="utf-8-sig")
    print(f"[export] selected daily profit: {daily_selected_path}")

    if EXPORT_ALL_CANDIDATE_DAILY and daily_all_candidate_frames:
        daily_all_df = pd.concat(daily_all_candidate_frames, axis=0).reset_index(drop=True)
        daily_all_path = OUTPUT_REPORT_DIR / "profit_v4_1_1_compact_daily_profit_all_candidates.csv"
        daily_all_df.to_csv(daily_all_path, index=False, encoding="utf-8-sig")
        print(f"[export] all-candidate daily profit: {daily_all_path}")

    # 8. 特征组 summary
    reference = {r.feature_set: r for r in eval_results}

    legacy_profit = reference["R_legacy_115"].selected.mean_daily_profit
    full_market_profit = reference["F_full_market_185"].selected.mean_daily_profit
    raw_time_profit = reference["B_raw_time"].selected.mean_daily_profit

    legacy_neg = reference["R_legacy_115"].selected.negative_profit_days
    full_market_neg = reference["F_full_market_185"].selected.negative_profit_days
    raw_time_neg = reference["B_raw_time"].selected.negative_profit_days

    summary_rows = []

    for result in eval_results:
        selected = result.selected
        best_profit = result.best_by_profit

        summary_rows.append(
            {
                "created_at": datetime.now().isoformat(timespec="seconds"),
                "feature_set": result.feature_set,
                "description": result.description,
                "role": result.role,
                "use_market_logic": result.use_market_logic,
                "feature_count": len(result.feature_cols),

                "best_by_profit_name": best_profit.name,
                "best_by_profit_val_profit": best_profit.mean_daily_profit,
                "best_by_profit_neg_days": best_profit.negative_profit_days,
                "best_by_profit_threshold": best_profit.best_threshold,

                "selected_name": selected.name,
                "selected_kind": selected.kind,
                "selected_model_names": "|".join(selected.model_names),
                "selected_weights": "|".join([f"{w:.8f}" for w in selected.weights]),
                "selected_rmse": selected.rmse,
                "selected_mae": selected.mae,
                "selected_best_threshold": selected.best_threshold,
                "selected_val_profit": selected.mean_daily_profit,
                "selected_total_profit": selected.total_profit,
                "selected_trade_days": selected.trade_days,
                "selected_neg_days": selected.negative_profit_days,
                "selected_total_days": selected.total_days,
                "selected_regret": selected.regret,

                "delta_vs_legacy_115": selected.mean_daily_profit - legacy_profit,
                "delta_vs_full_market_185": selected.mean_daily_profit - full_market_profit,
                "delta_vs_raw_time": selected.mean_daily_profit - raw_time_profit,

                "neg_delta_vs_legacy_115": selected.negative_profit_days - legacy_neg,
                "neg_delta_vs_full_market_185": selected.negative_profit_days - full_market_neg,
                "neg_delta_vs_raw_time": selected.negative_profit_days - raw_time_neg,

                "profit_loss_vs_best_by_profit": (
                    best_profit.mean_daily_profit - selected.mean_daily_profit
                ),
                "neg_days_delta_vs_best_by_profit": (
                    selected.negative_profit_days - best_profit.negative_profit_days
                ),
            }
        )

    summary_df = pd.DataFrame(summary_rows)

    best_feature_result = select_best_feature_set(eval_results)
    summary_df["selected_final_feature_set"] = (
        summary_df["feature_set"] == best_feature_result.feature_set
    )

    summary_path = OUTPUT_REPORT_DIR / "profit_v4_1_1_compact_feature_set_summary.csv"
    summary_df.to_csv(summary_path, index=False, encoding="utf-8-sig")
    print(f"[export] feature-set summary: {summary_path}")

    print("\n========== v4.1.1 compact feature-set summary ==========")
    print(summary_df.to_string(index=False))
    print("========================================================\n")

    # 9. 为每组导出测试集提交
    submission_records = []
    final_submission_df = None
    final_submission_path = None

    for result in eval_results:
        submission_df, submission_path, price_path = train_full_and_export_submission(
            base_config=raw_config,
            eval_result=result,
        )

        is_final = result.feature_set == best_feature_result.feature_set

        submission_records.append(
            {
                "feature_set": result.feature_set,
                "role": result.role,
                "feature_count": len(result.feature_cols),
                "selected_candidate": result.selected.name,
                "selected_val_profit": result.selected.mean_daily_profit,
                "selected_neg_days": result.selected.negative_profit_days,
                "submission_path": str(submission_path),
                "price_prediction_path": str(price_path),
                "is_final": is_final,
            }
        )

        if is_final:
            final_submission_df = submission_df
            final_submission_path = submission_path

    submission_report_df = pd.DataFrame(submission_records)
    submission_report_path = OUTPUT_REPORT_DIR / "profit_v4_1_1_compact_submission_report.csv"
    submission_report_df.to_csv(submission_report_path, index=False, encoding="utf-8-sig")
    print(f"[export] submission report: {submission_report_path}")

    # 10. 导出 best 和 output.csv
    if final_submission_df is None:
        raise RuntimeError("没有生成 final submission。")

    best_path = OUTPUT_SUB_DIR / "output_v4_1_1_compact_best.csv"
    final_submission_df.to_csv(best_path, index=False, encoding="utf-8-sig")

    main_output_path = OUTPUT_SUB_DIR / "output.csv"
    final_submission_df.to_csv(main_output_path, index=False, encoding="utf-8-sig")

    print("=" * 90)
    print("[done] v4.1.1 compact feature ablation finished.")
    print(f"[select-final] final feature set: {best_feature_result.feature_set}")
    print(f"[select-final] final role: {best_feature_result.role}")
    print(f"[select-final] final candidate: {best_feature_result.selected.name}")
    print(f"[select-final] selected val_profit: {best_feature_result.selected.mean_daily_profit:.6f}")
    print(f"[select-final] selected neg_days: {best_feature_result.selected.negative_profit_days}")
    print(f"[select-final] feature_count: {len(best_feature_result.feature_cols)}")
    print(f"[export] final source submission: {final_submission_path}")
    print(f"[export] best submission: {best_path}")
    print(f"[export] main output.csv: {main_output_path}")
    print(f"[export] reports dir: {OUTPUT_REPORT_DIR}")
    print("=" * 90)


if __name__ == "__main__":
    main()