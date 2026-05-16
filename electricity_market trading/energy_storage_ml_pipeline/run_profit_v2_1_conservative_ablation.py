"""
Profit-Oriented Pipeline v2_1:
conservative feature ablation around v2

目标：
    以线上最高分 v2 为中心，做保守、小步、可解释的增量实验。

原则：
    1. 复用 run_profit_v2.py 的核心逻辑；
    2. 不引入 NWP；
    3. 不引入 window rerank；
    4. 不引入 A-D fusion；
    5. 不引入复杂 risk filter；
    6. 每次只检验一类特征变化；
    7. 始终保留 V2_0_original 作为线上 5252 基准。

实验组：
    V2_0_original:
        完整复现 v2 原始 115 特征。

    V2_1_no_price_profile:
        去掉 price_profile_* 历史价格画像特征。

    V2_1_no_diff_features:
        去掉 diff1 / diff4 / diff8 / diff16 特征。

    V2_1_no_rank_features:
        去掉 daily_rank_pct / is_daily_top8 / is_daily_bottom8 特征。

    V2_1_no_interaction_features:
        去掉交互特征。

    V2_1_add_bidding_space_plus_tie:
        在 v2 原始特征基础上，只额外加入一个竞价空间特征：
        bidding_space_plus_tie = load - wind_solar - hydro + tie - non_market

    V2_1_add_bidding_space_minus_tie:
        在 v2 原始特征基础上，只额外加入一个联络线反号竞价空间特征：
        bidding_space_minus_tie = load - wind_solar - hydro - tie - non_market

    V2_1_add_both_bidding_spaces:
        同时加入 plus_tie 和 minus_tie 两个竞价空间候选，交给模型选择。

输出：
    outputs/reports/profit_v2_1_model_level_results.csv
    outputs/reports/profit_v2_1_feature_set_summary.csv
    outputs/reports/profit_v2_1_daily_profit_selected.csv
    outputs/reports/profit_v2_1_feature_columns.json
    outputs/reports/profit_v2_1_submission_report.csv
    outputs/reports/profit_v2_1_test_window_comparison.csv

    outputs/predictions/sklearn_baseline_output_v2_1_<feature_set>.csv
    outputs/submissions/output_v2_1_<feature_set>.csv
    outputs/submissions/output_v2_1_best.csv
    outputs/submissions/output.csv

运行：
    python run_profit_v2_1_conservative_ablation.py
"""

from __future__ import annotations

import copy
import json
import re
import warnings
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# 复用 v2 已经验证过的核心函数，避免重新实现导致不可比。
import run_profit_v2 as v2

warnings.filterwarnings("ignore")


# =========================
# 全局配置
# =========================

VERSION_TAG = "v2_1"

OUTPUT_PRED_DIR = Path("outputs/predictions")
OUTPUT_SUB_DIR = Path("outputs/submissions")
OUTPUT_REPORT_DIR = Path("outputs/reports")

OUTPUT_PRED_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_SUB_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_REPORT_DIR.mkdir(parents=True, exist_ok=True)

POINTS_PER_DAY = v2.POINTS_PER_DAY
WINDOW_SIZE = v2.WINDOW_SIZE
POWER_ABS = v2.POWER_ABS

# 保守选择规则：
# 新方案必须同时满足：
# 1. 验证收益不低于 v2 原版；
# 2. 负收益天数不高于 v2 原版；
# 3. 测试集窗口与 v2 原版差异天数不能过多。
MAX_DIFF_DAYS_VS_ORIGINAL = 12


# =========================
# 数据结构
# =========================

@dataclass
class FeatureSetSpec:
    name: str
    description: str
    feature_cols: list[str]
    change_type: str


@dataclass
class FeatureSetResult:
    spec: FeatureSetSpec
    selected: v2.CandidateResult
    best_by_profit: v2.CandidateResult
    all_results: list[v2.CandidateResult]
    val_pred_by_candidate: dict[str, np.ndarray]
    train_pred_by_candidate: dict[str, np.ndarray]
    valid_daily_profit: pd.DataFrame
    test_submission: pd.DataFrame
    test_price_pred: np.ndarray
    test_window_summary: pd.DataFrame


# =========================
# 特征辅助函数
# =========================

def safe_filename(name: str) -> str:
    name = str(name)
    name = re.sub(r"[^0-9a-zA-Z_一-龥]+", "_", name)
    name = re.sub(r"_+", "_", name).strip("_")
    return name


def dedupe_keep_order(cols: list[str]) -> list[str]:
    seen = set()
    output = []
    for col in cols:
        if col not in seen:
            seen.add(col)
            output.append(col)
    return output


def add_light_bidding_space_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    只新增极少数竞价空间候选特征，不扩展 context/rank/interaction。

    注意：
    - plus_tie 来自我们之前的竞价空间推导；
    - minus_tie 用于验证联络线符号是否应该与 v2 旧 supply_demand_gap 更接近；
    - 不在这里加入比例、rank、diff，避免重走 v4.1 过度扩展路径。
    """
    out = df.copy()

    load = out["系统负荷预测值"].astype(float)
    wind_solar = out["风光总加预测值"].astype(float)
    tie = out["联络线预测值"].astype(float)
    hydro = out["水电预测值"].astype(float)
    non_market = out["非市场化机组预测值"].astype(float)

    out["bidding_space_plus_tie"] = (
        load
        - wind_solar
        - hydro
        + tie
        - non_market
    )

    out["bidding_space_minus_tie"] = (
        load
        - wind_solar
        - hydro
        - tie
        - non_market
    )

    return out


def get_interaction_feature_names() -> list[str]:
    return [
        "net_load_x_slot_sin",
        "net_load_x_slot_cos",
        "renewable_ratio_x_slot_sin",
        "renewable_ratio_x_slot_cos",
        "supply_gap_x_is_peak_hour",
    ]


def is_price_profile_feature(col: str) -> bool:
    return col.startswith("price_profile_")


def is_diff_feature(col: str) -> bool:
    return (
        col.endswith("_diff1")
        or col.endswith("_diff4")
        or col.endswith("_diff8")
        or col.endswith("_diff16")
    )


def is_rank_feature(col: str) -> bool:
    return (
        col.endswith("_daily_rank_pct")
        or col.endswith("_is_daily_top8")
        or col.endswith("_is_daily_bottom8")
    )


def is_interaction_feature(col: str) -> bool:
    return col in set(get_interaction_feature_names())


def build_feature_set_specs(base_features: list[str]) -> list[FeatureSetSpec]:
    original = list(base_features)

    no_price_profile = [
        c for c in original
        if not is_price_profile_feature(c)
    ]

    no_diff = [
        c for c in original
        if not is_diff_feature(c)
    ]

    no_rank = [
        c for c in original
        if not is_rank_feature(c)
    ]

    no_interaction = [
        c for c in original
        if not is_interaction_feature(c)
    ]

    specs = [
        FeatureSetSpec(
            name="V2_0_original",
            description="Original v2 full feature set; online score baseline around 5252",
            feature_cols=original,
            change_type="reference",
        ),
        FeatureSetSpec(
            name="V2_1_no_price_profile",
            description="Remove price_profile_* features from v2",
            feature_cols=no_price_profile,
            change_type="remove_price_profile",
        ),
        FeatureSetSpec(
            name="V2_1_no_diff_features",
            description="Remove diff1/diff4/diff8/diff16 features from v2",
            feature_cols=no_diff,
            change_type="remove_diff",
        ),
        FeatureSetSpec(
            name="V2_1_no_rank_features",
            description="Remove daily rank/top8/bottom8 features from v2",
            feature_cols=no_rank,
            change_type="remove_rank",
        ),
        FeatureSetSpec(
            name="V2_1_no_interaction_features",
            description="Remove interaction features from v2",
            feature_cols=no_interaction,
            change_type="remove_interaction",
        ),
        FeatureSetSpec(
            name="V2_1_add_bidding_space_plus_tie",
            description="Original v2 + bidding_space_plus_tie only",
            feature_cols=dedupe_keep_order(original + ["bidding_space_plus_tie"]),
            change_type="add_bidding_space_plus_tie",
        ),
        FeatureSetSpec(
            name="V2_1_add_bidding_space_minus_tie",
            description="Original v2 + bidding_space_minus_tie only",
            feature_cols=dedupe_keep_order(original + ["bidding_space_minus_tie"]),
            change_type="add_bidding_space_minus_tie",
        ),
        FeatureSetSpec(
            name="V2_1_add_both_bidding_spaces",
            description="Original v2 + plus/minus tie bidding-space candidates",
            feature_cols=dedupe_keep_order(
                original + ["bidding_space_plus_tie", "bidding_space_minus_tie"]
            ),
            change_type="add_both_bidding_spaces",
        ),
    ]

    return specs


# =========================
# 评估辅助函数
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
        profits = np.array([max(r.mean_daily_profit, 1e-6) for r in single_sorted[:3]])
        weights = profits / profits.sum()

        add_blend_candidate("blend_top3_equal", top3, [1.0, 1.0, 1.0])
        add_blend_candidate("blend_top3_profit_weighted", top3, weights.tolist())


def select_by_v2_rule(results: list[v2.CandidateResult]) -> v2.CandidateResult:
    """
    完全沿用 v2 的选择逻辑：
    先按 mean_daily_profit 降序；
    收益相同或接近时，negative_profit_days 少的优先。
    """
    return sorted(
        results,
        key=lambda r: (r.mean_daily_profit, -r.negative_profit_days),
        reverse=True,
    )[0]


def evaluate_daily_profit(
    times,
    true_price,
    pred_price,
    threshold: float,
    feature_set: str,
    candidate_name: str,
) -> pd.DataFrame:
    df = pd.DataFrame(
        {
            "times": pd.to_datetime(times),
            "true_price": np.asarray(true_price, dtype=float),
            "pred_price": np.asarray(pred_price, dtype=float),
        }
    ).sort_values("times").reset_index(drop=True)

    df["date"] = df["times"].dt.date
    records = []

    for date, g in df.groupby("date", sort=True):
        if len(g) != POINTS_PER_DAY:
            continue

        power, pred_profit, tc, td = v2.optimize_one_day_strategy(
            g["pred_price"].values,
            min_predicted_profit=threshold,
            points_per_day=POINTS_PER_DAY,
            window_size=WINDOW_SIZE,
            power_abs=POWER_ABS,
        )

        actual_profit = float(np.sum(g["true_price"].values * power))
        traded = bool(np.any(power != 0))

        records.append(
            {
                "version": VERSION_TAG,
                "feature_set": feature_set,
                "candidate_name": candidate_name,
                "date": date,
                "actual_profit": actual_profit,
                "predicted_profit": float(pred_profit),
                "traded": traded,
                "negative_profit": bool(actual_profit < 0 and traded),
                "charge_start": int(tc),
                "discharge_start": int(td),
                "threshold": float(threshold),
            }
        )

    return pd.DataFrame(records)


def extract_test_window_summary(
    submission_df: pd.DataFrame,
    datetime_col: str,
    feature_set: str,
) -> pd.DataFrame:
    df = submission_df.copy()
    df[datetime_col] = pd.to_datetime(df[datetime_col])
    df["date"] = df[datetime_col].dt.date
    df["slot"] = df[datetime_col].dt.hour * 4 + df[datetime_col].dt.minute // 15

    records = []

    for date, g in df.groupby("date", sort=True):
        charge_slots = g.loc[g["power"] < 0, "slot"].tolist()
        discharge_slots = g.loc[g["power"] > 0, "slot"].tolist()

        if charge_slots:
            charge_start = int(min(charge_slots))
            charge_count = int(len(charge_slots))
        else:
            charge_start = -1
            charge_count = 0

        if discharge_slots:
            discharge_start = int(min(discharge_slots))
            discharge_count = int(len(discharge_slots))
        else:
            discharge_start = -1
            discharge_count = 0

        predicted_profit = float(np.sum(g["实时价格"].values * g["power"].values))

        records.append(
            {
                "version": VERSION_TAG,
                "feature_set": feature_set,
                "date": date,
                "charge_start": charge_start,
                "discharge_start": discharge_start,
                "charge_count": charge_count,
                "discharge_count": discharge_count,
                "predicted_profit_submission": predicted_profit,
                "traded": bool(charge_count > 0 or discharge_count > 0),
            }
        )

    return pd.DataFrame(records)


def compare_windows_vs_reference(
    reference_window: pd.DataFrame,
    current_window: pd.DataFrame,
    current_feature_set: str,
) -> pd.DataFrame:
    ref = reference_window.copy()
    cur = current_window.copy()

    ref = ref.rename(
        columns={
            "charge_start": "ref_charge_start",
            "discharge_start": "ref_discharge_start",
            "predicted_profit_submission": "ref_predicted_profit_submission",
            "traded": "ref_traded",
        }
    )

    cur = cur.rename(
        columns={
            "charge_start": "cur_charge_start",
            "discharge_start": "cur_discharge_start",
            "predicted_profit_submission": "cur_predicted_profit_submission",
            "traded": "cur_traded",
        }
    )

    merged = pd.merge(
        ref[
            [
                "date",
                "ref_charge_start",
                "ref_discharge_start",
                "ref_predicted_profit_submission",
                "ref_traded",
            ]
        ],
        cur[
            [
                "date",
                "cur_charge_start",
                "cur_discharge_start",
                "cur_predicted_profit_submission",
                "cur_traded",
            ]
        ],
        on="date",
        how="outer",
    )

    merged["version"] = VERSION_TAG
    merged["feature_set"] = current_feature_set

    merged["charge_start_diff"] = merged["cur_charge_start"] - merged["ref_charge_start"]
    merged["discharge_start_diff"] = merged["cur_discharge_start"] - merged["ref_discharge_start"]

    merged["same_charge_start"] = merged["charge_start_diff"] == 0
    merged["same_discharge_start"] = merged["discharge_start_diff"] == 0
    merged["same_window"] = merged["same_charge_start"] & merged["same_discharge_start"]
    merged["different_vs_v2_original"] = ~merged["same_window"]

    merged["predicted_profit_diff_vs_ref"] = (
        merged["cur_predicted_profit_submission"]
        - merged["ref_predicted_profit_submission"]
    )

    return merged


# =========================
# 单个 feature set 运行
# =========================

def run_one_feature_set(
    spec: FeatureSetSpec,
    train_part: pd.DataFrame,
    val_part: pd.DataFrame,
    df_train_full: pd.DataFrame,
    df_test_full: pd.DataFrame,
    datetime_col: str,
    target_col: str,
) -> FeatureSetResult:
    print("=" * 90)
    print(f"[feature-set] {spec.name}")
    print(f"[change] {spec.change_type}")
    print(f"[description] {spec.description}")
    print(f"[features] feature_count={len(spec.feature_cols)}")
    print("=" * 90)

    missing_train = [c for c in spec.feature_cols if c not in train_part.columns]
    missing_val = [c for c in spec.feature_cols if c not in val_part.columns]
    missing_full = [c for c in spec.feature_cols if c not in df_train_full.columns]
    missing_test = [c for c in spec.feature_cols if c not in df_test_full.columns]

    if missing_train or missing_val or missing_full or missing_test:
        raise KeyError(
            f"{spec.name}: 特征列缺失。"
            f"missing_train={missing_train}, missing_val={missing_val}, "
            f"missing_full={missing_full}, missing_test={missing_test}"
        )

    bad = [c for c in spec.feature_cols if "实际值" in c]
    if bad:
        raise ValueError(f"{spec.name}: 模型特征中不允许包含实际值列: {bad}")

    X_train, fill_values = v2.prepare_matrix(train_part, spec.feature_cols)
    y_train = train_part[target_col].values

    X_val, _ = v2.prepare_matrix(val_part, spec.feature_cols, fill_values=fill_values)
    y_val = val_part[target_col].values
    val_times = val_part[datetime_col].values

    print(f"[split] train: {X_train.shape}, val: {X_val.shape}")

    builders = v2.make_model_builders()
    print(f"[model] 候选模型: {list(builders.keys())}")

    fitted_models: dict[str, Any] = {}
    train_preds: dict[str, np.ndarray] = {}
    val_preds: dict[str, np.ndarray] = {}
    results: list[v2.CandidateResult] = []

    for name, builder in builders.items():
        print(f"[train] {spec.name} / {name} ...")
        model = builder()
        model.fit(X_train, y_train)

        train_pred = np.asarray(model.predict(X_train), dtype=float)
        val_pred = np.asarray(model.predict(X_val), dtype=float)

        fitted_models[name] = model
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

    print("\n========== v2_1 收益导向评估结果 ==========")
    display_rows = []
    for r in results:
        display_rows.append(
            {
                "name": r.name,
                "kind": r.kind,
                "rmse": r.rmse,
                "mae": r.mae,
                "best_th": r.best_threshold,
                "val_profit": r.mean_daily_profit,
                "trade_days": r.trade_days,
                "neg_days": r.negative_profit_days,
                "regret": r.regret,
            }
        )
    print(pd.DataFrame(display_rows).to_string(index=False))
    print("==========================================\n")

    selected = select_by_v2_rule(results)
    best_by_profit = results[0]

    print(f"[select] {spec.name}: {selected.name}")
    print(f"[select] kind={selected.kind}, models={selected.model_names}, weights={selected.weights}")
    print(f"[select] val_profit={selected.mean_daily_profit:.6f}, neg_days={selected.negative_profit_days}")
    print(f"[select] threshold={selected.best_threshold:.6f}")

    # 验证集每日收益记录
    selected_val_pred = val_preds[selected.name]
    valid_daily = evaluate_daily_profit(
        times=val_times,
        true_price=y_val,
        pred_price=selected_val_pred,
        threshold=selected.best_threshold,
        feature_set=spec.name,
        candidate_name=selected.name,
    )

    # 全量训练 + 测试集预测
    X_full, full_fill_values = v2.prepare_matrix(df_train_full, spec.feature_cols)
    y_full = df_train_full[target_col].values

    X_test, _ = v2.prepare_matrix(df_test_full, spec.feature_cols, fill_values=full_fill_values)

    full_test_preds: dict[str, np.ndarray] = {}

    for model_name in selected.model_names:
        print(f"[full-train] {spec.name} / {model_name} ...")
        model = builders[model_name]()
        model.fit(X_full, y_full)
        full_test_preds[model_name] = np.asarray(model.predict(X_test), dtype=float)

    y_test_pred = np.zeros(len(df_test_full), dtype=float)
    for model_name, weight in zip(selected.model_names, selected.weights):
        y_test_pred += float(weight) * full_test_preds[model_name]

    price_pred_df = pd.DataFrame(
        {
            datetime_col: df_test_full[datetime_col].values,
            target_col: y_test_pred,
        }
    )

    price_path = OUTPUT_PRED_DIR / f"sklearn_baseline_output_{VERSION_TAG}_{safe_filename(spec.name)}.csv"
    price_pred_df.to_csv(price_path, index=False, encoding="utf-8-sig")
    print(f"[export] 价格预测文件: {price_path}")

    submission_df = v2.make_submission_from_pred(
        times=df_test_full[datetime_col].values,
        pred_price=y_test_pred,
        best_threshold=selected.best_threshold,
        datetime_col=datetime_col,
    )

    submission_path = OUTPUT_SUB_DIR / f"output_{VERSION_TAG}_{safe_filename(spec.name)}.csv"
    submission_df.to_csv(submission_path, index=False, encoding="utf-8-sig")
    print(f"[export] 提交文件: {submission_path}")

    test_window_summary = extract_test_window_summary(
        submission_df=submission_df,
        datetime_col=datetime_col,
        feature_set=spec.name,
    )

    return FeatureSetResult(
        spec=spec,
        selected=selected,
        best_by_profit=best_by_profit,
        all_results=results,
        val_pred_by_candidate=val_preds,
        train_pred_by_candidate=train_preds,
        valid_daily_profit=valid_daily,
        test_submission=submission_df,
        test_price_pred=y_test_pred,
        test_window_summary=test_window_summary,
    )


# =========================
# 最终选择
# =========================

def select_conservative_final(
    summary_df: pd.DataFrame,
) -> str:
    """
    保守最终选择：
    1. 默认 V2_0_original；
    2. 新方案必须验证收益 >= V2_0_original；
    3. 负收益天数 <= V2_0_original；
    4. 测试集决策与 V2_0_original 差异天数 <= MAX_DIFF_DAYS_VS_ORIGINAL；
    5. 在满足条件的候选中，按 val_profit 降序、neg_days 升序选择。
    """
    original = summary_df[summary_df["feature_set"] == "V2_0_original"].iloc[0]

    original_profit = float(original["selected_val_profit"])
    original_neg_days = int(original["selected_neg_days"])

    candidates = summary_df[
        (summary_df["selected_val_profit"] >= original_profit)
        & (summary_df["selected_neg_days"] <= original_neg_days)
        & (summary_df["different_days_vs_v2_original"] <= MAX_DIFF_DAYS_VS_ORIGINAL)
    ].copy()

    if len(candidates) == 0:
        return "V2_0_original"

    candidates = candidates.sort_values(
        ["selected_val_profit", "selected_neg_days", "different_days_vs_v2_original"],
        ascending=[False, True, True],
    )

    return str(candidates.iloc[0]["feature_set"])


# =========================
# 主流程
# =========================

def main() -> None:
    print("=" * 90)
    print("Profit-Oriented Pipeline v2_1: conservative ablation around v2")
    print("=" * 90)
    print("[experiment] Reference: V2_0_original, online score baseline around 5252")
    print("[experiment] No NWP, no rerank, no fusion strategy, no complex risk filter")
    print("[experiment] All output files are tagged with v2_1")
    print("=" * 90)

    config = v2.load_config()

    datetime_col = v2.get_nested(config, ["data", "datetime_col"], "times")
    target_col = v2.get_nested(config, ["data", "target_col"], "A")
    val_ratio = float(v2.get_nested(config, ["split", "validation_ratio"], 0.2))

    # 1. 数据读取
    df_train_raw, df_test_raw = v2.load_data(config)

    # 2. 构造 v2 基础特征，并加入轻量 bidding-space 候选列
    print("[features] 构建 v2 基础特征...")
    df_train_base = v2.build_basic_features(df_train_raw, datetime_col)
    df_train_base = add_light_bidding_space_features(df_train_base)

    train_part_base, val_part_base = v2.split_by_complete_days(
        df_train_base,
        datetime_col=datetime_col,
        val_ratio=val_ratio,
    )

    # 验证阶段 price profile 只能从 train_part 拟合
    profile_for_val = v2.fit_price_profile(train_part_base, target_col)
    train_part = v2.apply_price_profile(train_part_base, profile_for_val)
    val_part = v2.apply_price_profile(val_part_base, profile_for_val)

    # 全量训练/测试阶段
    print("[features] 构建 v2 全量训练与测试特征...")
    df_train_full = v2.build_basic_features(df_train_raw, datetime_col)
    df_train_full = add_light_bidding_space_features(df_train_full)

    profile_full = v2.fit_price_profile(df_train_full, target_col)
    df_train_full = v2.apply_price_profile(df_train_full, profile_full)

    df_test_full = v2.build_basic_features(df_test_raw, datetime_col)
    df_test_full = add_light_bidding_space_features(df_test_full)
    df_test_full = v2.apply_price_profile(df_test_full, profile_full)

    base_features = v2.get_model_features(config)

    feature_specs = build_feature_set_specs(base_features)

    feature_columns = {
        spec.name: spec.feature_cols
        for spec in feature_specs
    }

    feature_columns_path = OUTPUT_REPORT_DIR / f"profit_{VERSION_TAG}_feature_columns.json"
    with feature_columns_path.open("w", encoding="utf-8") as f:
        json.dump(feature_columns, f, ensure_ascii=False, indent=2)
    print(f"[export] feature columns json: {feature_columns_path}")

    print("\n========== v2_1 feature sets ==========")
    for spec in feature_specs:
        print(
            f"{spec.name}: feature_count={len(spec.feature_cols)}, "
            f"change={spec.change_type}, desc={spec.description}"
        )
    print("=======================================\n")

    # 3. 逐组实验
    results_by_name: dict[str, FeatureSetResult] = {}
    model_level_records = []
    daily_profit_frames = []

    for spec in feature_specs:
        result = run_one_feature_set(
            spec=spec,
            train_part=train_part,
            val_part=val_part,
            df_train_full=df_train_full,
            df_test_full=df_test_full,
            datetime_col=datetime_col,
            target_col=target_col,
        )

        results_by_name[spec.name] = result
        daily_profit_frames.append(result.valid_daily_profit)

        for candidate in result.all_results:
            model_level_records.append(
                {
                    "version": VERSION_TAG,
                    "feature_set": spec.name,
                    "change_type": spec.change_type,
                    "feature_count": len(spec.feature_cols),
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
                    "oracle_mean_daily_profit": candidate.oracle_mean_daily_profit,
                    "regret": candidate.regret,
                    "selected": candidate.name == result.selected.name,
                    "best_by_profit": candidate.name == result.best_by_profit.name,
                }
            )

    # 4. 导出模型级结果
    model_level_df = pd.DataFrame(model_level_records)
    model_level_path = OUTPUT_REPORT_DIR / f"profit_{VERSION_TAG}_model_level_results.csv"
    model_level_df.to_csv(model_level_path, index=False, encoding="utf-8-sig")
    print(f"[export] model-level results: {model_level_path}")

    # 5. 导出验证集每日收益
    daily_profit_df = pd.concat(daily_profit_frames, axis=0).reset_index(drop=True)
    daily_profit_path = OUTPUT_REPORT_DIR / f"profit_{VERSION_TAG}_daily_profit_selected.csv"
    daily_profit_df.to_csv(daily_profit_path, index=False, encoding="utf-8-sig")
    print(f"[export] selected daily profit: {daily_profit_path}")

    # 6. 测试集窗口对比
    reference_windows = results_by_name["V2_0_original"].test_window_summary
    comparison_frames = []

    for name, result in results_by_name.items():
        comp = compare_windows_vs_reference(
            reference_window=reference_windows,
            current_window=result.test_window_summary,
            current_feature_set=name,
        )
        comparison_frames.append(comp)

    window_comparison_df = pd.concat(comparison_frames, axis=0).reset_index(drop=True)

    window_comparison_path = OUTPUT_REPORT_DIR / f"profit_{VERSION_TAG}_test_window_comparison.csv"
    window_comparison_df.to_csv(window_comparison_path, index=False, encoding="utf-8-sig")
    print(f"[export] test window comparison: {window_comparison_path}")

    # 7. feature-set summary
    summary_rows = []
    original_result = results_by_name["V2_0_original"]
    original_profit = original_result.selected.mean_daily_profit
    original_neg_days = original_result.selected.negative_profit_days

    for name, result in results_by_name.items():
        window_comp = window_comparison_df[window_comparison_df["feature_set"] == name]
        different_days = int(window_comp["different_vs_v2_original"].sum())
        same_days = int((~window_comp["different_vs_v2_original"]).sum())

        test_trade_days = int(result.test_window_summary["traded"].sum())
        test_total_days = int(len(result.test_window_summary))

        charge_starts = result.test_window_summary.loc[
            result.test_window_summary["traded"], "charge_start"
        ]
        discharge_starts = result.test_window_summary.loc[
            result.test_window_summary["traded"], "discharge_start"
        ]

        summary_rows.append(
            {
                "created_at": datetime.now().isoformat(timespec="seconds"),
                "version": VERSION_TAG,
                "feature_set": name,
                "change_type": result.spec.change_type,
                "description": result.spec.description,
                "feature_count": len(result.spec.feature_cols),

                "selected_name": result.selected.name,
                "selected_kind": result.selected.kind,
                "selected_model_names": "|".join(result.selected.model_names),
                "selected_weights": "|".join([f"{w:.8f}" for w in result.selected.weights]),
                "selected_rmse": result.selected.rmse,
                "selected_mae": result.selected.mae,
                "selected_threshold": result.selected.best_threshold,
                "selected_val_profit": result.selected.mean_daily_profit,
                "selected_total_profit": result.selected.total_profit,
                "selected_trade_days": result.selected.trade_days,
                "selected_neg_days": result.selected.negative_profit_days,
                "selected_regret": result.selected.regret,

                "delta_val_profit_vs_v2_original": result.selected.mean_daily_profit - original_profit,
                "delta_neg_days_vs_v2_original": result.selected.negative_profit_days - original_neg_days,

                "test_trade_days": test_trade_days,
                "test_total_days": test_total_days,
                "test_charge_start_mean": float(charge_starts.mean()) if len(charge_starts) else np.nan,
                "test_charge_start_median": float(charge_starts.median()) if len(charge_starts) else np.nan,
                "test_discharge_start_mean": float(discharge_starts.mean()) if len(discharge_starts) else np.nan,
                "test_discharge_start_median": float(discharge_starts.median()) if len(discharge_starts) else np.nan,

                "same_days_vs_v2_original": same_days,
                "different_days_vs_v2_original": different_days,
                "max_allowed_diff_days_vs_v2_original": MAX_DIFF_DAYS_VS_ORIGINAL,
            }
        )

    summary_df = pd.DataFrame(summary_rows)

    final_feature_set = select_conservative_final(summary_df)
    summary_df["selected_final_feature_set"] = summary_df["feature_set"] == final_feature_set

    summary_path = OUTPUT_REPORT_DIR / f"profit_{VERSION_TAG}_feature_set_summary.csv"
    summary_df.to_csv(summary_path, index=False, encoding="utf-8-sig")
    print(f"[export] feature-set summary: {summary_path}")

    print("\n========== v2_1 feature-set summary ==========")
    print(summary_df.to_string(index=False))
    print("==============================================\n")

    # 8. submission report
    submission_records = []
    for name, result in results_by_name.items():
        submission_records.append(
            {
                "version": VERSION_TAG,
                "feature_set": name,
                "change_type": result.spec.change_type,
                "feature_count": len(result.spec.feature_cols),
                "selected_candidate": result.selected.name,
                "selected_val_profit": result.selected.mean_daily_profit,
                "selected_neg_days": result.selected.negative_profit_days,
                "submission_path": str(
                    OUTPUT_SUB_DIR / f"output_{VERSION_TAG}_{safe_filename(name)}.csv"
                ),
                "is_final": name == final_feature_set,
            }
        )

    submission_report_df = pd.DataFrame(submission_records)
    submission_report_path = OUTPUT_REPORT_DIR / f"profit_{VERSION_TAG}_submission_report.csv"
    submission_report_df.to_csv(submission_report_path, index=False, encoding="utf-8-sig")
    print(f"[export] submission report: {submission_report_path}")

    # 9. 导出 final 与 output.csv
    final_submission = results_by_name[final_feature_set].test_submission

    best_path = OUTPUT_SUB_DIR / f"output_{VERSION_TAG}_best.csv"
    final_submission.to_csv(best_path, index=False, encoding="utf-8-sig")

    main_output_path = OUTPUT_SUB_DIR / "output.csv"
    final_submission.to_csv(main_output_path, index=False, encoding="utf-8-sig")

    print("=" * 90)
    print("[done] v2_1 conservative ablation finished.")
    print(f"[select-final] final feature set: {final_feature_set}")
    print(f"[select-final] output: {best_path}")
    print(f"[select-final] main output.csv: {main_output_path}")
    print(f"[export] reports dir: {OUTPUT_REPORT_DIR}")
    print("=" * 90)


if __name__ == "__main__":
    main()