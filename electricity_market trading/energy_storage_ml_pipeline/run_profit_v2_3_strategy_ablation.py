"""
Profit-Oriented Pipeline v2_3:
strategy ablation around v2 price prediction

核心目标：
    固定 v2 原版价格预测，只比较套利窗口选择策略。

原则：
    1. 不改特征；
    2. 不改模型；
    3. 不引入 NWP；
    4. 不引入 window rerank；
    5. 不做 A-D fusion；
    6. 只替换 optimize_one_day_strategy() 对应的窗口选择逻辑；
    7. 每个策略单独做 threshold search；
    8. 输出每日窗口差异，避免只看 mean_daily_profit。

策略组：
    S0_full_search
        v2 原始全范围搜索。

    S1_ranking_q25_q75
    S2_ranking_q30_q70
    S3_ranking_q20_q80
        价格排名策略，只在低分位充电、高分位放电。

    S4_regime_soft
        Regime 感知，失败时 fallback 到全范围搜索。

    S5_regime_hard
        Regime 感知，不 fallback，仅诊断，不建议自动提交。

    S6_regime_ranking_soft
        Regime + Ranking，失败时 fallback。

    S7_regime_ranking_hard
        Regime + Ranking，不 fallback，仅诊断。

    S8_confidence_full_search_regime
        原始全搜索 + regime-only confidence filter。

    S9_confidence_ranking_regime
        Ranking + regime-only confidence filter。

    S10_confidence_regime_ranking_regime
        Regime + Ranking + regime-only confidence filter。

    S11_confidence_regime_ranking_month_regime
        Regime + Ranking + month-regime confidence filter，仅诊断。

输出：
    outputs/reports/profit_v2_3_price_model_results.csv
    outputs/reports/profit_v2_3_strategy_summary.csv
    outputs/reports/profit_v2_3_daily_strategy_profit.csv
    outputs/reports/profit_v2_3_strategy_window_comparison.csv
    outputs/reports/profit_v2_3_submission_report.csv
    outputs/reports/profit_v2_3_valid_price_prediction.csv
    outputs/reports/profit_v2_3_test_price_prediction.csv
    outputs/reports/profit_v2_3_test_strategy_diagnostics.csv

    outputs/submissions/output_v2_3_<strategy_name>.csv
    outputs/submissions/output_v2_3_best.csv
    outputs/submissions/output.csv

运行：
    python run_profit_v2_3_strategy_ablation.py
"""

from __future__ import annotations

import json
import re
import warnings
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import run_profit_v2 as v2

from strategy_regime_and_ranking import (
    POINTS_PER_DAY,
    WINDOW_SIZE,
    POWER_ABS,
    window_sums,
    make_power_array,
    best_pair_in_candidates,
    classify_regime,
    optimize_regime_aware,
    optimize_ranking_based,
    optimize_combined,
)

warnings.filterwarnings("ignore")


# =========================
# Global config
# =========================

VERSION_TAG = "v2_3"

OUTPUT_PRED_DIR = Path("outputs/predictions")
OUTPUT_SUB_DIR = Path("outputs/submissions")
OUTPUT_REPORT_DIR = Path("outputs/reports")

OUTPUT_PRED_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_SUB_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_REPORT_DIR.mkdir(parents=True, exist_ok=True)

# 策略最终选择阈值：
# 如果新策略收益略高但窗口变化极端，仍然不自动覆盖 v2 原始策略。
MAX_DIFF_DAYS_VS_FULL_SEARCH_FOR_AUTO_SELECT = 20
MAX_TRADE_DAY_DROP_FOR_AUTO_SELECT = 8

# threshold 网格规模。不要过密，避免策略层再次严重过拟合。
THRESHOLD_GRID_SIZE = 35


# =========================
# Data structures
# =========================

@dataclass
class StrategySpec:
    name: str
    base_strategy: str
    description: str
    charge_percentile: float = 0.25
    discharge_percentile: float = 0.75
    fallback_to_full: bool = True
    confidence_key_mode: str | None = None
    min_expected_profit: float = 1500.0
    max_loss_probability: float = 0.25
    min_samples: int = 8
    diagnostic_only: bool = False


@dataclass
class StrategyThresholdResult:
    strategy_name: str
    threshold: float
    mean_daily_profit: float
    total_profit: float
    trade_days: int
    neg_days: int
    skipped_days: int
    total_days: int


@dataclass
class PriceModelBundle:
    selected: v2.CandidateResult
    results: list[v2.CandidateResult]
    train_pred: np.ndarray
    valid_pred: np.ndarray
    train_part: pd.DataFrame
    val_part: pd.DataFrame
    df_train_full: pd.DataFrame
    df_test_full: pd.DataFrame
    full_train_pred: np.ndarray
    test_pred: np.ndarray
    datetime_col: str
    target_col: str


# =========================
# Utility
# =========================

def safe_filename(name: str) -> str:
    name = str(name)
    name = re.sub(r"[^0-9a-zA-Z_一-龥]+", "_", name)
    name = re.sub(r"_+", "_", name).strip("_")
    return name


def get_season(month: int) -> str:
    if month in (12, 1, 2):
        return "winter"
    if month in (3, 4, 5):
        return "spring"
    if month in (6, 7, 8):
        return "summer"
    return "autumn"


def build_boundary_features(day_df: pd.DataFrame) -> dict:
    """
    从日级边界条件构造 Regime 辅助特征。
    这些特征只用于 classify_regime 的可选修正，不进入模型。
    """
    eps = 1e-6

    load_mean = float(day_df["系统负荷预测值"].mean()) if "系统负荷预测值" in day_df else np.nan
    wind_mean = float(day_df["风电预测值"].mean()) if "风电预测值" in day_df else np.nan
    pv_mean = float(day_df["光伏预测值"].mean()) if "光伏预测值" in day_df else np.nan

    if not np.isfinite(load_mean) or abs(load_mean) < eps:
        load_mean = 1.0

    return {
        "wind_ratio": wind_mean / (abs(load_mean) + eps) if np.isfinite(wind_mean) else 0.3,
        "pv_ratio": pv_mean / (abs(load_mean) + eps) if np.isfinite(pv_mean) else 0.2,
    }


def decision_to_profit(true_prices: np.ndarray, power: np.ndarray) -> float:
    return float(np.sum(np.asarray(true_prices, dtype=float) * np.asarray(power, dtype=float)))


def get_day_meta(day_df: pd.DataFrame, datetime_col: str, pred_prices: np.ndarray) -> dict:
    ts = pd.to_datetime(day_df[datetime_col].iloc[0])
    bf = build_boundary_features(day_df)

    regime = classify_regime(pred_prices, bf)

    return {
        "date": ts.date(),
        "month": int(ts.month),
        "season": get_season(int(ts.month)),
        "boundary_features": bf,
        "regime": regime.name,
    }


# =========================
# Strategy implementations
# =========================

def optimize_regime_hard(
    pred_prices: np.ndarray,
    min_pred_profit: float,
    boundary_features: dict | None = None,
) -> tuple[np.ndarray, float, int, int]:
    """
    Regime hard：
    只在 regime 候选空间内搜索，不 fallback。
    """
    pred = np.asarray(pred_prices, dtype=float)
    zero = np.zeros(POINTS_PER_DAY, dtype=int)

    if len(pred) != POINTS_PER_DAY:
        return zero, 0.0, -1, -1

    regime = classify_regime(pred, boundary_features)
    ws = window_sums(pred)

    tc, td, pred_profit = best_pair_in_candidates(
        ws,
        regime.charge_slots,
        regime.discharge_slots,
    )

    if tc >= 0 and pred_profit > min_pred_profit:
        return make_power_array(tc, td), float(pred_profit), int(tc), int(td)

    return zero, 0.0, -1, -1


def optimize_regime_ranking_hard_or_soft(
    pred_prices: np.ndarray,
    min_pred_profit: float,
    month: int,
    boundary_features: dict | None,
    fallback_to_full: bool,
) -> tuple[np.ndarray, float, int, int]:
    """
    Regime + Ranking：
    先用 regime 缩小候选，再在 regime 内用窗口均值排名筛选候选。
    fallback_to_full=True 时，若 regime-ranking 内失败，则退回全范围搜索。
    """
    pred = np.asarray(pred_prices, dtype=float)
    zero = np.zeros(POINTS_PER_DAY, dtype=int)

    if len(pred) != POINTS_PER_DAY:
        return zero, 0.0, -1, -1

    regime = classify_regime(pred, boundary_features)
    ws = window_sums(pred)

    regime_slots = sorted(set(regime.charge_slots) | set(regime.discharge_slots))
    regime_window_means = {
        s: ws[s] / WINDOW_SIZE
        for s in regime_slots
        if 0 <= s <= 88
    }

    if regime_window_means:
        values = np.asarray(list(regime_window_means.values()), dtype=float)
        low_th = float(np.quantile(values, 0.30))
        high_th = float(np.quantile(values, 0.70))

        charge_slots = [
            s for s in regime.charge_slots
            if 0 <= s <= 80 and regime_window_means.get(s, np.inf) <= low_th
        ]

        discharge_slots = [
            s for s in regime.discharge_slots
            if WINDOW_SIZE <= s <= 88 and regime_window_means.get(s, -np.inf) >= high_th
        ]

        if not charge_slots:
            charge_slots = [s for s in regime.charge_slots if 0 <= s <= 80]
        if not discharge_slots:
            discharge_slots = [s for s in regime.discharge_slots if WINDOW_SIZE <= s <= 88]
    else:
        charge_slots = [s for s in regime.charge_slots if 0 <= s <= 80]
        discharge_slots = [s for s in regime.discharge_slots if WINDOW_SIZE <= s <= 88]

    tc, td, pred_profit = best_pair_in_candidates(ws, charge_slots, discharge_slots)

    if tc >= 0 and pred_profit > min_pred_profit:
        return make_power_array(tc, td), float(pred_profit), int(tc), int(td)

    if fallback_to_full:
        tc, td, pred_profit = best_pair_in_candidates(
            ws,
            list(range(0, 81)),
            list(range(WINDOW_SIZE, 89)),
        )
        if tc >= 0 and pred_profit > min_pred_profit:
            return make_power_array(tc, td), float(pred_profit), int(tc), int(td)

    return zero, 0.0, -1, -1


def optimize_by_strategy(
    pred_prices: np.ndarray,
    min_pred_profit: float,
    strategy: StrategySpec,
    day_meta: dict,
    confidence_filter: "SimpleConfidenceFilter | None" = None,
) -> tuple[np.ndarray, float, int, int, dict]:
    """
    统一策略入口。

    返回：
        power, pred_profit, tc, td, info
    """
    pred = np.asarray(pred_prices, dtype=float)
    zero = np.zeros(POINTS_PER_DAY, dtype=int)

    regime_name = day_meta.get("regime")
    month = int(day_meta.get("month"))
    season = day_meta.get("season")
    bf = day_meta.get("boundary_features")

    info = {
        "regime": regime_name,
        "confidence_should_trade": True,
        "confidence_expected_profit": np.nan,
        "confidence_loss_prob": np.nan,
        "confidence_sample_count": np.nan,
        "decision_reason": "trade",
    }

    if confidence_filter is not None:
        should, exp_profit, loss_prob, n = confidence_filter.should_trade(
            month=month,
            season=season,
            regime_name=regime_name,
        )
        info["confidence_should_trade"] = bool(should)
        info["confidence_expected_profit"] = exp_profit
        info["confidence_loss_prob"] = loss_prob
        info["confidence_sample_count"] = n

        if not should:
            info["decision_reason"] = "confidence_skip"
            return zero, 0.0, -1, -1, info

    if strategy.base_strategy == "full_search":
        power, pred_profit, tc, td = v2.optimize_one_day_strategy(
            pred,
            min_predicted_profit=min_pred_profit,
            points_per_day=POINTS_PER_DAY,
            window_size=WINDOW_SIZE,
            power_abs=POWER_ABS,
        )

    elif strategy.base_strategy == "ranking":
        power, pred_profit, tc, td = optimize_ranking_based(
            pred,
            min_pred_profit=min_pred_profit,
            charge_percentile=strategy.charge_percentile,
            discharge_percentile=strategy.discharge_percentile,
            fallback_to_full=strategy.fallback_to_full,
        )

    elif strategy.base_strategy == "regime_soft":
        power, pred_profit, tc, td = optimize_regime_aware(
            pred,
            min_pred_profit=min_pred_profit,
            boundary_features=bf,
        )

    elif strategy.base_strategy == "regime_hard":
        power, pred_profit, tc, td = optimize_regime_hard(
            pred,
            min_pred_profit=min_pred_profit,
            boundary_features=bf,
        )

    elif strategy.base_strategy == "regime_ranking_soft":
        power, pred_profit, tc, td = optimize_regime_ranking_hard_or_soft(
            pred,
            min_pred_profit=min_pred_profit,
            month=month,
            boundary_features=bf,
            fallback_to_full=True,
        )

    elif strategy.base_strategy == "regime_ranking_hard":
        power, pred_profit, tc, td = optimize_regime_ranking_hard_or_soft(
            pred,
            min_pred_profit=min_pred_profit,
            month=month,
            boundary_features=bf,
            fallback_to_full=False,
        )

    else:
        raise ValueError(f"Unknown base_strategy: {strategy.base_strategy}")

    if tc < 0:
        info["decision_reason"] = "below_threshold_or_no_window"

    return power, float(pred_profit), int(tc), int(td), info


# =========================
# Confidence filter
# =========================

class SimpleConfidenceFilter:
    """
    v2_3 内部使用的轻量 ConfidenceFilter。

    与上传模块中的 ConfidenceFilter 不同：
    - 支持 regime / month_regime / season_regime 三种 key；
    - fit 输入为已计算好的 daily strategy profit；
    - 避免在验证集上 fit，防止泄漏。
    """

    def __init__(
        self,
        key_mode: str = "regime",
        min_expected_profit: float = 1500.0,
        max_loss_probability: float = 0.25,
        min_samples: int = 8,
    ):
        self.key_mode = key_mode
        self.min_expected_profit = float(min_expected_profit)
        self.max_loss_probability = float(max_loss_probability)
        self.min_samples = int(min_samples)
        self.profits_by_key: dict[str, list[float]] = {}

    def make_key(self, month: int, season: str, regime_name: str) -> str:
        if self.key_mode == "regime":
            return str(regime_name)

        if self.key_mode == "month_regime":
            return f"{int(month):02d}_{regime_name}"

        if self.key_mode == "season_regime":
            return f"{season}_{regime_name}"

        raise ValueError(f"Unknown confidence key_mode: {self.key_mode}")

    def fit(self, daily_df: pd.DataFrame) -> "SimpleConfidenceFilter":
        self.profits_by_key = {}

        for _, row in daily_df.iterrows():
            key = self.make_key(
                month=int(row["month"]),
                season=str(row["season"]),
                regime_name=str(row["regime"]),
            )
            self.profits_by_key.setdefault(key, []).append(float(row["actual_profit"]))

        return self

    def should_trade(
        self,
        month: int,
        season: str,
        regime_name: str,
    ) -> tuple[bool, float, float, int]:
        key = self.make_key(month=month, season=season, regime_name=regime_name)
        profits = self.profits_by_key.get(key, [])

        if len(profits) < self.min_samples:
            return True, np.nan, np.nan, len(profits)

        arr = np.asarray(profits, dtype=float)
        expected = float(np.mean(arr))
        loss_prob = float(np.mean(arr < 0))

        should = (
            expected >= self.min_expected_profit
            and loss_prob <= self.max_loss_probability
        )

        return bool(should), expected, loss_prob, len(arr)


# =========================
# Strategy specs
# =========================

def make_strategy_specs() -> list[StrategySpec]:
    return [
        StrategySpec(
            name="S0_full_search",
            base_strategy="full_search",
            description="Original v2 full window search.",
        ),
        StrategySpec(
            name="S1_ranking_q25_q75",
            base_strategy="ranking",
            description="Ranking strategy: charge bottom 25%, discharge top 25%.",
            charge_percentile=0.25,
            discharge_percentile=0.75,
            fallback_to_full=True,
        ),
        StrategySpec(
            name="S2_ranking_q30_q70",
            base_strategy="ranking",
            description="Ranking strategy: charge bottom 30%, discharge top 30%.",
            charge_percentile=0.30,
            discharge_percentile=0.70,
            fallback_to_full=True,
        ),
        StrategySpec(
            name="S3_ranking_q20_q80",
            base_strategy="ranking",
            description="Ranking strategy: charge bottom 20%, discharge top 20%.",
            charge_percentile=0.20,
            discharge_percentile=0.80,
            fallback_to_full=True,
        ),
        StrategySpec(
            name="S4_regime_soft",
            base_strategy="regime_soft",
            description="Regime-aware strategy with full-search fallback.",
            fallback_to_full=True,
        ),
        StrategySpec(
            name="S5_regime_hard",
            base_strategy="regime_hard",
            description="Regime-aware strategy without fallback; diagnostic only.",
            fallback_to_full=False,
            diagnostic_only=True,
        ),
        StrategySpec(
            name="S6_regime_ranking_soft",
            base_strategy="regime_ranking_soft",
            description="Regime + ranking with full-search fallback.",
            fallback_to_full=True,
        ),
        StrategySpec(
            name="S7_regime_ranking_hard",
            base_strategy="regime_ranking_hard",
            description="Regime + ranking without fallback; diagnostic only.",
            fallback_to_full=False,
            diagnostic_only=True,
        ),
        StrategySpec(
            name="S8_confidence_full_search_regime",
            base_strategy="full_search",
            description="Full search + regime-only confidence filter.",
            confidence_key_mode="regime",
            min_expected_profit=1500.0,
            max_loss_probability=0.25,
            min_samples=8,
        ),
        StrategySpec(
            name="S9_confidence_ranking_regime",
            base_strategy="ranking",
            description="Ranking q25/q75 + regime-only confidence filter.",
            charge_percentile=0.25,
            discharge_percentile=0.75,
            fallback_to_full=True,
            confidence_key_mode="regime",
            min_expected_profit=1500.0,
            max_loss_probability=0.25,
            min_samples=8,
        ),
        StrategySpec(
            name="S10_confidence_regime_ranking_regime",
            base_strategy="regime_ranking_soft",
            description="Regime + ranking + regime-only confidence filter.",
            fallback_to_full=True,
            confidence_key_mode="regime",
            min_expected_profit=1500.0,
            max_loss_probability=0.25,
            min_samples=8,
        ),
        StrategySpec(
            name="S11_confidence_regime_ranking_month_regime",
            base_strategy="regime_ranking_soft",
            description="Regime + ranking + month-regime confidence filter; diagnostic only.",
            fallback_to_full=True,
            confidence_key_mode="month_regime",
            min_expected_profit=1500.0,
            max_loss_probability=0.25,
            min_samples=5,
            diagnostic_only=True,
        ),
    ]


# =========================
# Price model training
# =========================

def add_blend_candidates(
    results: list[v2.CandidateResult],
    train_preds: dict[str, np.ndarray],
    val_preds: dict[str, np.ndarray],
    y_train: np.ndarray,
    y_val: np.ndarray,
    val_times,
) -> None:
    single_sorted = sorted(
        [r for r in results if r.kind == "single"],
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

        result = v2.evaluate_prediction_candidate(
            name=name,
            kind="blend",
            model_names=model_names,
            weights=weights_arr.tolist(),
            val_times=val_times,
            y_val=y_val,
            y_pred=blend_val,
        )
        results.append(result)

    if len(single_sorted) >= 2:
        top2 = [single_sorted[0].name, single_sorted[1].name]
        add_blend_candidate("blend_top2_equal", top2, [0.5, 0.5])
        add_blend_candidate("blend_top2_70_30", top2, [0.7, 0.3])

    if len(single_sorted) >= 3:
        top3 = [single_sorted[0].name, single_sorted[1].name, single_sorted[2].name]
        profits = np.asarray([max(r.mean_daily_profit, 1e-6) for r in single_sorted[:3]], dtype=float)
        weights = profits / profits.sum()

        add_blend_candidate("blend_top3_equal", top3, [1.0, 1.0, 1.0])
        add_blend_candidate("blend_top3_profit_weighted", top3, weights.tolist())


def select_by_v2_rule(results: list[v2.CandidateResult]) -> v2.CandidateResult:
    return sorted(
        results,
        key=lambda r: (r.mean_daily_profit, -r.negative_profit_days),
        reverse=True,
    )[0]


def train_v2_price_model() -> PriceModelBundle:
    config = v2.load_config()

    datetime_col = v2.get_nested(config, ["data", "datetime_col"], "times")
    target_col = v2.get_nested(config, ["data", "target_col"], "A")
    val_ratio = float(v2.get_nested(config, ["split", "validation_ratio"], 0.2))

    print("[data] 加载 v2 数据...")
    df_train_raw, df_test_raw = v2.load_data(config)

    print("[features] 构建 v2 validation 特征...")
    df_train_base = v2.build_basic_features(df_train_raw, datetime_col)

    train_part_base, val_part_base = v2.split_by_complete_days(
        df_train_base,
        datetime_col=datetime_col,
        val_ratio=val_ratio,
    )

    profile_for_val = v2.fit_price_profile(train_part_base, target_col)
    train_part = v2.apply_price_profile(train_part_base, profile_for_val)
    val_part = v2.apply_price_profile(val_part_base, profile_for_val)

    features = v2.get_model_features(config)

    X_train, fill_values = v2.prepare_matrix(train_part, features)
    y_train = train_part[target_col].values

    X_val, _ = v2.prepare_matrix(val_part, features, fill_values=fill_values)
    y_val = val_part[target_col].values
    val_times = val_part[datetime_col].values

    builders = v2.make_model_builders()

    train_preds: dict[str, np.ndarray] = {}
    val_preds: dict[str, np.ndarray] = {}
    results: list[v2.CandidateResult] = []

    print(f"[price-model] 候选模型: {list(builders.keys())}")

    for name, builder in builders.items():
        print(f"[price-train] {name} ...")

        model = builder()
        model.fit(X_train, y_train)

        train_pred = np.asarray(model.predict(X_train), dtype=float)
        val_pred = np.asarray(model.predict(X_val), dtype=float)

        train_preds[name] = train_pred
        val_preds[name] = val_pred

        result = v2.evaluate_prediction_candidate(
            name=name,
            kind="single",
            model_names=[name],
            weights=[1.0],
            val_times=val_times,
            y_val=y_val,
            y_pred=val_pred,
        )

        results.append(result)

        print(
            f"  -> rmse={result.rmse:.6f}, mae={result.mae:.6f}, "
            f"best_th={result.best_threshold:.2f}, "
            f"val_profit={result.mean_daily_profit:.6f}, "
            f"trade_days={result.trade_days}, "
            f"neg_days={result.negative_profit_days}"
        )

    add_blend_candidates(
        results=results,
        train_preds=train_preds,
        val_preds=val_preds,
        y_train=y_train,
        y_val=y_val,
        val_times=val_times,
    )

    results = sorted(
        results,
        key=lambda r: (r.mean_daily_profit, -r.negative_profit_days),
        reverse=True,
    )

    selected = select_by_v2_rule(results)

    print("\n========== v2_3 price model selection ==========")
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
    print(pd.DataFrame(rows).to_string(index=False))
    print("================================================\n")

    print(
        f"[select-price] selected={selected.name}, "
        f"val_profit={selected.mean_daily_profit:.6f}, "
        f"neg_days={selected.negative_profit_days}, "
        f"threshold={selected.best_threshold:.6f}"
    )

    # 全量训练 + 测试集推理
    print("[full] 构建 v2 full train/test 特征...")

    df_train_full = v2.build_basic_features(df_train_raw, datetime_col)
    profile_full = v2.fit_price_profile(df_train_full, target_col)
    df_train_full = v2.apply_price_profile(df_train_full, profile_full)

    df_test_full = v2.build_basic_features(df_test_raw, datetime_col)
    df_test_full = v2.apply_price_profile(df_test_full, profile_full)

    X_full, full_fill_values = v2.prepare_matrix(df_train_full, features)
    y_full = df_train_full[target_col].values

    X_test, _ = v2.prepare_matrix(df_test_full, features, fill_values=full_fill_values)

    full_train_pred = np.zeros(len(df_train_full), dtype=float)
    test_pred = np.zeros(len(df_test_full), dtype=float)

    for model_name, weight in zip(selected.model_names, selected.weights):
        print(f"[full-price-train] {model_name} ...")
        model = builders[model_name]()
        model.fit(X_full, y_full)

        full_train_pred += float(weight) * np.asarray(model.predict(X_full), dtype=float)
        test_pred += float(weight) * np.asarray(model.predict(X_test), dtype=float)

    price_result_df = pd.DataFrame([r.__dict__ for r in results])
    price_result_df["selected"] = price_result_df["name"] == selected.name
    price_result_path = OUTPUT_REPORT_DIR / f"profit_{VERSION_TAG}_price_model_results.csv"
    price_result_df.to_csv(price_result_path, index=False, encoding="utf-8-sig")
    print(f"[export] price model results: {price_result_path}")

    valid_pred_df = val_part[[datetime_col, target_col]].copy()
    valid_pred_df["pred"] = val_preds[selected.name]
    valid_pred_path = OUTPUT_REPORT_DIR / f"profit_{VERSION_TAG}_valid_price_prediction.csv"
    valid_pred_df.to_csv(valid_pred_path, index=False, encoding="utf-8-sig")
    print(f"[export] valid price prediction: {valid_pred_path}")

    test_pred_df = df_test_full[[datetime_col]].copy()
    test_pred_df[target_col] = test_pred
    test_pred_path = OUTPUT_REPORT_DIR / f"profit_{VERSION_TAG}_test_price_prediction.csv"
    test_pred_df.to_csv(test_pred_path, index=False, encoding="utf-8-sig")
    print(f"[export] test price prediction: {test_pred_path}")

    return PriceModelBundle(
        selected=selected,
        results=results,
        train_pred=train_preds[selected.name],
        valid_pred=val_preds[selected.name],
        train_part=train_part,
        val_part=val_part,
        df_train_full=df_train_full,
        df_test_full=df_test_full,
        full_train_pred=full_train_pred,
        test_pred=test_pred,
        datetime_col=datetime_col,
        target_col=target_col,
    )


# =========================
# Strategy evaluation
# =========================

def evaluate_strategy_daily(
    frame: pd.DataFrame,
    pred_price: np.ndarray,
    true_price: np.ndarray | None,
    datetime_col: str,
    target_col: str,
    strategy: StrategySpec,
    threshold: float,
    confidence_filter: SimpleConfidenceFilter | None,
    price_source: str,
    dataset_role: str,
) -> pd.DataFrame:
    tmp = frame.copy().sort_values(datetime_col).reset_index(drop=True)
    tmp["__pred__"] = np.asarray(pred_price, dtype=float)
    tmp["date_tmp"] = pd.to_datetime(tmp[datetime_col]).dt.date

    if true_price is not None:
        tmp["__true__"] = np.asarray(true_price, dtype=float)
    else:
        tmp["__true__"] = np.nan

    records = []

    for date, g in tmp.groupby("date_tmp", sort=True):
        if len(g) != POINTS_PER_DAY:
            continue

        pred = g["__pred__"].values.astype(float)
        meta = get_day_meta(g, datetime_col, pred)

        power, pred_profit, tc, td, info = optimize_by_strategy(
            pred_prices=pred,
            min_pred_profit=float(threshold),
            strategy=strategy,
            day_meta=meta,
            confidence_filter=confidence_filter,
        )

        if true_price is not None:
            actual_profit = decision_to_profit(g["__true__"].values.astype(float), power)
        else:
            actual_profit = np.nan

        traded = bool(np.any(power != 0))

        records.append(
            {
                "version": VERSION_TAG,
                "price_source": price_source,
                "dataset_role": dataset_role,
                "strategy_name": strategy.name,
                "base_strategy": strategy.base_strategy,
                "date": date,
                "month": int(meta["month"]),
                "season": str(meta["season"]),
                "regime": str(meta["regime"]),

                "actual_profit": actual_profit,
                "predicted_profit": float(pred_profit),
                "traded": traded,
                "negative_profit": bool(actual_profit < 0 and traded) if np.isfinite(actual_profit) else False,
                "tc": int(tc),
                "td": int(td),
                "threshold": float(threshold),

                "confidence_key_mode": strategy.confidence_key_mode,
                "confidence_should_trade": info["confidence_should_trade"],
                "confidence_expected_profit": info["confidence_expected_profit"],
                "confidence_loss_prob": info["confidence_loss_prob"],
                "confidence_sample_count": info["confidence_sample_count"],
                "decision_reason": info["decision_reason"],

                "charge_percentile": strategy.charge_percentile,
                "discharge_percentile": strategy.discharge_percentile,
                "fallback_to_full": strategy.fallback_to_full,
                "diagnostic_only": strategy.diagnostic_only,
            }
        )

    return pd.DataFrame(records)


def build_threshold_grid_from_strategy_daily(daily_df: pd.DataFrame) -> np.ndarray:
    vals = daily_df["predicted_profit"].values.astype(float)
    vals = vals[np.isfinite(vals)]
    vals = vals[vals > 0]

    if len(vals) == 0:
        return np.array([0.0])

    max_profit = float(np.max(vals))
    percentiles = np.nanpercentile(vals, [5, 10, 15, 20, 25, 30, 40, 50, 60, 70, 80, 85, 90])

    grid = np.unique(
        np.concatenate(
            [
                np.array([0.0]),
                np.linspace(0.0, 0.95 * max_profit, THRESHOLD_GRID_SIZE),
                percentiles,
            ]
        )
    )

    grid = grid[np.isfinite(grid)]
    grid = np.maximum(grid, 0.0)
    return np.sort(grid)


def fit_confidence_filter_for_strategy(
    train_frame: pd.DataFrame,
    train_pred: np.ndarray,
    datetime_col: str,
    target_col: str,
    strategy: StrategySpec,
) -> SimpleConfidenceFilter | None:
    if strategy.confidence_key_mode is None:
        return None

    # 用同一个 base strategy，但不启用 confidence，threshold=0，统计训练段历史收益。
    base_strategy = StrategySpec(
        name=f"{strategy.name}__fit_base",
        base_strategy=strategy.base_strategy,
        description="base strategy for confidence fitting",
        charge_percentile=strategy.charge_percentile,
        discharge_percentile=strategy.discharge_percentile,
        fallback_to_full=strategy.fallback_to_full,
        confidence_key_mode=None,
        diagnostic_only=True,
    )

    daily_train = evaluate_strategy_daily(
        frame=train_frame,
        pred_price=train_pred,
        true_price=train_frame[target_col].values,
        datetime_col=datetime_col,
        target_col=target_col,
        strategy=base_strategy,
        threshold=0.0,
        confidence_filter=None,
        price_source="P0_v2_original",
        dataset_role="confidence_train",
    )

    cf = SimpleConfidenceFilter(
        key_mode=strategy.confidence_key_mode,
        min_expected_profit=strategy.min_expected_profit,
        max_loss_probability=strategy.max_loss_probability,
        min_samples=strategy.min_samples,
    )

    cf.fit(daily_train)
    return cf


def search_best_threshold_for_strategy(
    bundle: PriceModelBundle,
    strategy: StrategySpec,
    confidence_filter: SimpleConfidenceFilter | None,
) -> tuple[StrategyThresholdResult, pd.DataFrame, pd.DataFrame]:
    """
    对一个策略做 threshold search。

    返回：
        best_result
        best_daily_df
        all_threshold_results_df
    """
    # 先用 threshold=-inf 获取该策略每一天的理论 pred_profit 分布，用于构造网格。
    daily_for_grid = evaluate_strategy_daily(
        frame=bundle.val_part,
        pred_price=bundle.valid_pred,
        true_price=bundle.val_part[bundle.target_col].values,
        datetime_col=bundle.datetime_col,
        target_col=bundle.target_col,
        strategy=strategy,
        threshold=-np.inf,
        confidence_filter=confidence_filter,
        price_source="P0_v2_original",
        dataset_role="validation",
    )

    grid = build_threshold_grid_from_strategy_daily(daily_for_grid)

    # 强制加入 v2 原版 selected threshold，保证 S0 可复现。
    grid = np.unique(np.concatenate([grid, np.array([float(bundle.selected.best_threshold)])]))
    grid = np.sort(np.maximum(grid, 0.0))

    threshold_records = []
    daily_by_threshold: dict[float, pd.DataFrame] = {}

    for th in grid:
        daily = evaluate_strategy_daily(
            frame=bundle.val_part,
            pred_price=bundle.valid_pred,
            true_price=bundle.val_part[bundle.target_col].values,
            datetime_col=bundle.datetime_col,
            target_col=bundle.target_col,
            strategy=strategy,
            threshold=float(th),
            confidence_filter=confidence_filter,
            price_source="P0_v2_original",
            dataset_role="validation",
        )

        total_profit = float(daily["actual_profit"].sum()) if len(daily) else 0.0
        mean_profit = float(daily["actual_profit"].mean()) if len(daily) else 0.0
        trade_days = int(daily["traded"].sum()) if len(daily) else 0
        neg_days = int(daily["negative_profit"].sum()) if len(daily) else 0
        total_days = int(len(daily))
        skipped_days = int(total_days - trade_days)

        threshold_records.append(
            {
                "strategy_name": strategy.name,
                "threshold": float(th),
                "mean_daily_profit": mean_profit,
                "total_profit": total_profit,
                "trade_days": trade_days,
                "neg_days": neg_days,
                "skipped_days": skipped_days,
                "total_days": total_days,
            }
        )

        daily_by_threshold[float(th)] = daily

    threshold_df = pd.DataFrame(threshold_records).sort_values(
        ["mean_daily_profit", "neg_days"],
        ascending=[False, True],
    ).reset_index(drop=True)

    best_row = threshold_df.iloc[0]

    best = StrategyThresholdResult(
        strategy_name=strategy.name,
        threshold=float(best_row["threshold"]),
        mean_daily_profit=float(best_row["mean_daily_profit"]),
        total_profit=float(best_row["total_profit"]),
        trade_days=int(best_row["trade_days"]),
        neg_days=int(best_row["neg_days"]),
        skipped_days=int(best_row["skipped_days"]),
        total_days=int(best_row["total_days"]),
    )

    best_daily = daily_by_threshold[best.threshold]

    return best, best_daily, threshold_df


def compare_strategy_windows(
    ref_daily: pd.DataFrame,
    cur_daily: pd.DataFrame,
    strategy_name: str,
) -> pd.DataFrame:
    ref = ref_daily.copy()
    cur = cur_daily.copy()

    ref = ref.rename(
        columns={
            "tc": "ref_tc",
            "td": "ref_td",
            "actual_profit": "ref_actual_profit",
            "predicted_profit": "ref_predicted_profit",
            "traded": "ref_traded",
        }
    )

    cur = cur.rename(
        columns={
            "tc": "cur_tc",
            "td": "cur_td",
            "actual_profit": "cur_actual_profit",
            "predicted_profit": "cur_predicted_profit",
            "traded": "cur_traded",
        }
    )

    merged = pd.merge(
        ref[
            [
                "date",
                "ref_tc",
                "ref_td",
                "ref_actual_profit",
                "ref_predicted_profit",
                "ref_traded",
            ]
        ],
        cur[
            [
                "date",
                "cur_tc",
                "cur_td",
                "cur_actual_profit",
                "cur_predicted_profit",
                "cur_traded",
            ]
        ],
        on="date",
        how="outer",
    )

    merged["version"] = VERSION_TAG
    merged["strategy_name"] = strategy_name

    merged["charge_start_diff"] = merged["cur_tc"] - merged["ref_tc"]
    merged["discharge_start_diff"] = merged["cur_td"] - merged["ref_td"]

    merged["same_charge_start"] = merged["charge_start_diff"] == 0
    merged["same_discharge_start"] = merged["discharge_start_diff"] == 0
    merged["same_window"] = merged["same_charge_start"] & merged["same_discharge_start"]
    merged["different_vs_full_search"] = ~merged["same_window"]

    merged["actual_profit_diff_vs_full_search"] = (
        merged["cur_actual_profit"] - merged["ref_actual_profit"]
    )

    return merged


# =========================
# Test submission
# =========================

def make_submission_from_strategy(
    frame: pd.DataFrame,
    pred_price: np.ndarray,
    datetime_col: str,
    strategy: StrategySpec,
    threshold: float,
    confidence_filter: SimpleConfidenceFilter | None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    tmp = frame.copy().sort_values(datetime_col).reset_index(drop=True)
    tmp["__pred__"] = np.asarray(pred_price, dtype=float)
    tmp["date_tmp"] = pd.to_datetime(tmp[datetime_col]).dt.date

    outputs = []
    diagnostics = []

    for date, g in tmp.groupby("date_tmp", sort=True):
        if len(g) != POINTS_PER_DAY:
            continue

        pred = g["__pred__"].values.astype(float)
        meta = get_day_meta(g, datetime_col, pred)

        power, pred_profit, tc, td, info = optimize_by_strategy(
            pred_prices=pred,
            min_pred_profit=float(threshold),
            strategy=strategy,
            day_meta=meta,
            confidence_filter=confidence_filter,
        )

        day_out = pd.DataFrame(
            {
                datetime_col: g[datetime_col].values,
                "实时价格": pred,
                "power": power,
            }
        )
        outputs.append(day_out)

        diagnostics.append(
            {
                "version": VERSION_TAG,
                "strategy_name": strategy.name,
                "date": date,
                "month": int(meta["month"]),
                "season": str(meta["season"]),
                "regime": str(meta["regime"]),
                "predicted_profit": float(pred_profit),
                "traded": bool(np.any(power != 0)),
                "tc": int(tc),
                "td": int(td),
                "threshold": float(threshold),
                "confidence_key_mode": strategy.confidence_key_mode,
                "confidence_should_trade": info["confidence_should_trade"],
                "confidence_expected_profit": info["confidence_expected_profit"],
                "confidence_loss_prob": info["confidence_loss_prob"],
                "confidence_sample_count": info["confidence_sample_count"],
                "decision_reason": info["decision_reason"],
            }
        )

    if outputs:
        submission = pd.concat(outputs, axis=0).reset_index(drop=True)
    else:
        submission = pd.DataFrame(columns=[datetime_col, "实时价格", "power"])

    diag = pd.DataFrame(diagnostics)
    return submission, diag


def fit_test_confidence_filter(
    bundle: PriceModelBundle,
    strategy: StrategySpec,
) -> SimpleConfidenceFilter | None:
    if strategy.confidence_key_mode is None:
        return None

    base_strategy = StrategySpec(
        name=f"{strategy.name}__full_fit_base",
        base_strategy=strategy.base_strategy,
        description="base strategy for test confidence fitting",
        charge_percentile=strategy.charge_percentile,
        discharge_percentile=strategy.discharge_percentile,
        fallback_to_full=strategy.fallback_to_full,
        confidence_key_mode=None,
        diagnostic_only=True,
    )

    daily_full = evaluate_strategy_daily(
        frame=bundle.df_train_full,
        pred_price=bundle.full_train_pred,
        true_price=bundle.df_train_full[bundle.target_col].values,
        datetime_col=bundle.datetime_col,
        target_col=bundle.target_col,
        strategy=base_strategy,
        threshold=0.0,
        confidence_filter=None,
        price_source="P0_v2_original_full",
        dataset_role="confidence_full_train",
    )

    cf = SimpleConfidenceFilter(
        key_mode=strategy.confidence_key_mode,
        min_expected_profit=strategy.min_expected_profit,
        max_loss_probability=strategy.max_loss_probability,
        min_samples=strategy.min_samples,
    )

    cf.fit(daily_full)
    return cf


# =========================
# Final selection
# =========================

def select_final_strategy(summary_df: pd.DataFrame) -> str:
    """
    保守选择：
    只有满足以下条件才允许覆盖 S0：
      - 非 diagnostic_only；
      - mean_daily_profit >= S0；
      - neg_days <= S0；
      - trade_days 不比 S0 少太多；
      - 与 S0 窗口差异不超过上限。
    """
    ref = summary_df[summary_df["strategy_name"] == "S0_full_search"].iloc[0]

    ref_profit = float(ref["mean_daily_profit"])
    ref_neg = int(ref["neg_days"])
    ref_trade_days = int(ref["trade_days"])

    candidates = summary_df[
        (~summary_df["diagnostic_only"])
        & (summary_df["mean_daily_profit"] >= ref_profit)
        & (summary_df["neg_days"] <= ref_neg)
        & (summary_df["trade_days"] >= ref_trade_days - MAX_TRADE_DAY_DROP_FOR_AUTO_SELECT)
        & (summary_df["different_days_vs_full_search"] <= MAX_DIFF_DAYS_VS_FULL_SEARCH_FOR_AUTO_SELECT)
    ].copy()

    if len(candidates) == 0:
        return "S0_full_search"

    candidates = candidates.sort_values(
        ["mean_daily_profit", "neg_days", "different_days_vs_full_search"],
        ascending=[False, True, True],
    )

    return str(candidates.iloc[0]["strategy_name"])


# =========================
# Main
# =========================

def main() -> None:
    print("=" * 90)
    print("Profit-Oriented Pipeline v2_3: strategy ablation around v2")
    print("=" * 90)
    print("[experiment] Fixed price source: v2 original selected model")
    print("[experiment] Only strategy changes: full search / ranking / regime / confidence")
    print("[experiment] No feature change, no model change")
    print("=" * 90)

    bundle = train_v2_price_model()

    strategies = make_strategy_specs()

    print("\n========== v2_3 strategy specs ==========")
    for s in strategies:
        print(
            f"{s.name}: base={s.base_strategy}, conf={s.confidence_key_mode}, "
            f"diagnostic_only={s.diagnostic_only}, desc={s.description}"
        )
    print("=========================================\n")

    # 1. Validation strategy evaluation
    confidence_by_strategy: dict[str, SimpleConfidenceFilter | None] = {}
    best_by_strategy: dict[str, StrategyThresholdResult] = {}
    daily_by_strategy: dict[str, pd.DataFrame] = {}
    threshold_frames = []

    for strategy in strategies:
        print("=" * 90)
        print(f"[strategy] {strategy.name}")
        print(f"[strategy] {strategy.description}")
        print("=" * 90)

        cf = fit_confidence_filter_for_strategy(
            train_frame=bundle.train_part,
            train_pred=bundle.train_pred,
            datetime_col=bundle.datetime_col,
            target_col=bundle.target_col,
            strategy=strategy,
        )
        confidence_by_strategy[strategy.name] = cf

        best, best_daily, threshold_df = search_best_threshold_for_strategy(
            bundle=bundle,
            strategy=strategy,
            confidence_filter=cf,
        )

        best_by_strategy[strategy.name] = best
        daily_by_strategy[strategy.name] = best_daily

        threshold_df["version"] = VERSION_TAG
        threshold_df["base_strategy"] = strategy.base_strategy
        threshold_df["confidence_key_mode"] = strategy.confidence_key_mode
        threshold_frames.append(threshold_df)

        print(
            f"[strategy-select] {strategy.name}: "
            f"threshold={best.threshold:.6f}, "
            f"mean_profit={best.mean_daily_profit:.6f}, "
            f"trade_days={best.trade_days}, "
            f"neg_days={best.neg_days}, "
            f"skipped_days={best.skipped_days}"
        )

    threshold_all_df = pd.concat(threshold_frames, axis=0).reset_index(drop=True)
    threshold_path = OUTPUT_REPORT_DIR / f"profit_{VERSION_TAG}_strategy_threshold_results.csv"
    threshold_all_df.to_csv(threshold_path, index=False, encoding="utf-8-sig")
    print(f"[export] strategy threshold results: {threshold_path}")

    # 2. Window comparison against S0
    ref_daily = daily_by_strategy["S0_full_search"]

    comparison_frames = []
    for strategy in strategies:
        comp = compare_strategy_windows(
            ref_daily=ref_daily,
            cur_daily=daily_by_strategy[strategy.name],
            strategy_name=strategy.name,
        )
        comparison_frames.append(comp)

    comparison_df = pd.concat(comparison_frames, axis=0).reset_index(drop=True)
    comparison_path = OUTPUT_REPORT_DIR / f"profit_{VERSION_TAG}_strategy_window_comparison.csv"
    comparison_df.to_csv(comparison_path, index=False, encoding="utf-8-sig")
    print(f"[export] strategy window comparison: {comparison_path}")

    # 3. Daily strategy profit
    daily_all_df = pd.concat(
        list(daily_by_strategy.values()),
        axis=0,
    ).reset_index(drop=True)

    daily_profit_path = OUTPUT_REPORT_DIR / f"profit_{VERSION_TAG}_daily_strategy_profit.csv"
    daily_all_df.to_csv(daily_profit_path, index=False, encoding="utf-8-sig")
    print(f"[export] daily strategy profit: {daily_profit_path}")

    # 4. Strategy summary
    summary_rows = []
    ref_best = best_by_strategy["S0_full_search"]

    for strategy in strategies:
        best = best_by_strategy[strategy.name]
        daily = daily_by_strategy[strategy.name]

        comp = comparison_df[comparison_df["strategy_name"] == strategy.name]
        diff_days = int(comp["different_vs_full_search"].sum())
        same_days = int((~comp["different_vs_full_search"]).sum())
        total_profit_diff = float(comp["actual_profit_diff_vs_full_search"].sum())

        regime_counts = daily["regime"].value_counts().to_dict()
        source_reason_counts = daily["decision_reason"].value_counts().to_dict()

        summary_rows.append(
            {
                "created_at": datetime.now().isoformat(timespec="seconds"),
                "version": VERSION_TAG,
                "price_source": "P0_v2_original",
                "strategy_name": strategy.name,
                "base_strategy": strategy.base_strategy,
                "description": strategy.description,
                "diagnostic_only": strategy.diagnostic_only,

                "threshold": best.threshold,
                "mean_daily_profit": best.mean_daily_profit,
                "total_profit": best.total_profit,
                "trade_days": best.trade_days,
                "neg_days": best.neg_days,
                "skipped_days": best.skipped_days,
                "total_days": best.total_days,

                "delta_profit_vs_full_search": best.mean_daily_profit - ref_best.mean_daily_profit,
                "delta_neg_days_vs_full_search": best.neg_days - ref_best.neg_days,
                "delta_trade_days_vs_full_search": best.trade_days - ref_best.trade_days,

                "same_days_vs_full_search": same_days,
                "different_days_vs_full_search": diff_days,
                "actual_profit_diff_sum_vs_full_search": total_profit_diff,

                "charge_percentile": strategy.charge_percentile,
                "discharge_percentile": strategy.discharge_percentile,
                "fallback_to_full": strategy.fallback_to_full,
                "confidence_key_mode": strategy.confidence_key_mode,
                "min_expected_profit": strategy.min_expected_profit,
                "max_loss_probability": strategy.max_loss_probability,
                "min_samples": strategy.min_samples,

                "regime_distribution_json": json.dumps(regime_counts, ensure_ascii=False),
                "decision_reason_distribution_json": json.dumps(source_reason_counts, ensure_ascii=False),
            }
        )

    summary_df = pd.DataFrame(summary_rows)

    final_strategy_name = select_final_strategy(summary_df)
    summary_df["selected_final_strategy"] = summary_df["strategy_name"] == final_strategy_name

    summary_path = OUTPUT_REPORT_DIR / f"profit_{VERSION_TAG}_strategy_summary.csv"
    summary_df.to_csv(summary_path, index=False, encoding="utf-8-sig")
    print(f"[export] strategy summary: {summary_path}")

    print("\n========== v2_3 strategy summary ==========")
    print(
        summary_df.sort_values(
            ["mean_daily_profit", "neg_days"],
            ascending=[False, True],
        ).to_string(index=False)
    )
    print("==========================================\n")

    print(f"[select-final] final strategy: {final_strategy_name}")

    # 5. Test submissions
    submission_records = []
    test_diag_frames = []

    strategy_by_name = {s.name: s for s in strategies}

    final_submission = None
    final_submission_path = None

    for strategy in strategies:
        # 测试集使用全量训练数据拟合 confidence filter。
        test_cf = fit_test_confidence_filter(bundle, strategy)

        best = best_by_strategy[strategy.name]

        submission_df, test_diag = make_submission_from_strategy(
            frame=bundle.df_test_full,
            pred_price=bundle.test_pred,
            datetime_col=bundle.datetime_col,
            strategy=strategy,
            threshold=best.threshold,
            confidence_filter=test_cf,
        )

        test_diag["price_source"] = "P0_v2_original"
        test_diag["threshold"] = best.threshold
        test_diag_frames.append(test_diag)

        submission_path = OUTPUT_SUB_DIR / f"output_{VERSION_TAG}_{safe_filename(strategy.name)}.csv"
        submission_df.to_csv(submission_path, index=False, encoding="utf-8-sig")

        is_final = strategy.name == final_strategy_name

        submission_records.append(
            {
                "version": VERSION_TAG,
                "price_source": "P0_v2_original",
                "strategy_name": strategy.name,
                "base_strategy": strategy.base_strategy,
                "threshold": best.threshold,
                "mean_daily_profit_validation": best.mean_daily_profit,
                "neg_days_validation": best.neg_days,
                "trade_days_validation": best.trade_days,
                "submission_path": str(submission_path),
                "is_final": is_final,
            }
        )

        if is_final:
            final_submission = submission_df
            final_submission_path = submission_path

    test_diag_df = pd.concat(test_diag_frames, axis=0).reset_index(drop=True)
    test_diag_path = OUTPUT_REPORT_DIR / f"profit_{VERSION_TAG}_test_strategy_diagnostics.csv"
    test_diag_df.to_csv(test_diag_path, index=False, encoding="utf-8-sig")
    print(f"[export] test strategy diagnostics: {test_diag_path}")

    submission_report_df = pd.DataFrame(submission_records)
    submission_report_path = OUTPUT_REPORT_DIR / f"profit_{VERSION_TAG}_submission_report.csv"
    submission_report_df.to_csv(submission_report_path, index=False, encoding="utf-8-sig")
    print(f"[export] submission report: {submission_report_path}")

    if final_submission is None:
        raise RuntimeError("No final submission generated.")

    best_path = OUTPUT_SUB_DIR / f"output_{VERSION_TAG}_best.csv"
    final_submission.to_csv(best_path, index=False, encoding="utf-8-sig")

    main_output_path = OUTPUT_SUB_DIR / "output.csv"
    final_submission.to_csv(main_output_path, index=False, encoding="utf-8-sig")

    final_row = summary_df[summary_df["strategy_name"] == final_strategy_name].iloc[0]

    print("=" * 90)
    print("[done] v2_3 strategy ablation finished.")
    print(f"[select-final] strategy={final_strategy_name}")
    print(f"[select-final] validation mean_daily_profit={float(final_row['mean_daily_profit']):.6f}")
    print(f"[select-final] validation neg_days={int(final_row['neg_days'])}")
    print(f"[select-final] validation trade_days={int(final_row['trade_days'])}")
    print(f"[export] final source submission: {final_submission_path}")
    print(f"[export] best submission: {best_path}")
    print(f"[export] main output.csv: {main_output_path}")
    print(f"[export] reports dir: {OUTPUT_REPORT_DIR}")
    print("=" * 90)


if __name__ == "__main__":
    main()