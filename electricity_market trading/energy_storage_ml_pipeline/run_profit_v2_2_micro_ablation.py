"""
Profit-Oriented Pipeline v2_2:
micro ablation around v2 rank / interaction features

目标：
    在 v2 原版框架上做小步、可解释、低漂移的微消融实验。

背景：
    v2_1 整组删除 rank / interaction 虽然提高了离线验证收益，
    但测试集窗口与 v2 原版差异过大，存在明显线上风险。
    v2_2 不再整组删除，而是逐个删除更小的特征子组。

实验原则：
    1. 保留 V2_0_original 作为线上最强 baseline；
    2. 每个实验只删除一个小特征子组；
    3. 不引入 NWP；
    4. 不引入 window rerank；
    5. 不引入 A-D fusion；
    6. 不引入复杂 risk filter；
    7. 同时评估 free model selection 和 fixed gbr_strong；
    8. 重点观察测试集窗口相对 v2 原版的变化天数。

实验组：
    V2_0_original

    Rank 微消融：
        V2_2_remove_load_rank
        V2_2_remove_wind_solar_rank
        V2_2_remove_net_load_rank
        V2_2_remove_supply_gap_rank
        V2_2_remove_renewable_ratio_rank

    Interaction 微消融：
        V2_2_remove_net_load_slot_interaction
        V2_2_remove_renewable_slot_interaction
        V2_2_remove_supply_gap_peak_interaction

    轻量组合：
        V2_2_remove_renewable_rank_and_supply_gap_peak
        V2_2_remove_supply_gap_rank_and_peak_interaction

输出：
    outputs/reports/profit_v2_2_model_level_results.csv
    outputs/reports/profit_v2_2_feature_set_summary.csv
    outputs/reports/profit_v2_2_daily_profit_selected.csv
    outputs/reports/profit_v2_2_test_window_comparison.csv
    outputs/reports/profit_v2_2_feature_columns.json
    outputs/reports/profit_v2_2_submission_report.csv

    outputs/predictions/sklearn_baseline_output_v2_2_<feature_set>__<selection_mode>.csv
    outputs/submissions/output_v2_2_<feature_set>__<selection_mode>.csv
    outputs/submissions/output_v2_2_best.csv
    outputs/submissions/output.csv

运行：
    python run_profit_v2_2_micro_ablation.py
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

warnings.filterwarnings("ignore")


# =========================
# Global config
# =========================

VERSION_TAG = "v2_2"

OUTPUT_PRED_DIR = Path("outputs/predictions")
OUTPUT_SUB_DIR = Path("outputs/submissions")
OUTPUT_REPORT_DIR = Path("outputs/reports")

OUTPUT_PRED_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_SUB_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_REPORT_DIR.mkdir(parents=True, exist_ok=True)

POINTS_PER_DAY = v2.POINTS_PER_DAY
WINDOW_SIZE = v2.WINDOW_SIZE
POWER_ABS = v2.POWER_ABS

# 保守选择条件：
# 只有当新方案验证收益不低于原版、负收益天数不高于原版、测试集窗口漂移足够小时，才允许覆盖 output.csv。
MAX_DIFF_DAYS_VS_ORIGINAL = 8

# 允许轻微收益提升但窗口变化较大时仅作为探索候选，不自动选择。
REFERENCE_FEATURE_SET = "V2_0_original"
REFERENCE_SELECTION_MODE = "free"


# =========================
# Data structures
# =========================

@dataclass
class FeatureSetSpec:
    name: str
    description: str
    feature_cols: list[str]
    removed_cols: list[str]
    change_type: str


@dataclass
class CandidateEval:
    feature_set: str
    selection_mode: str
    selected: v2.CandidateResult
    best_by_profit: v2.CandidateResult
    all_results: list[v2.CandidateResult]
    val_pred_by_candidate: dict[str, np.ndarray]
    valid_daily_profit: pd.DataFrame
    test_submission: pd.DataFrame
    test_price_pred: np.ndarray
    test_window_summary: pd.DataFrame


# =========================
# Feature helpers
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


def rank_cols_for(base_col: str) -> list[str]:
    return [
        f"{base_col}_daily_rank_pct",
        f"{base_col}_is_daily_top8",
        f"{base_col}_is_daily_bottom8",
    ]


def remove_cols(base_features: list[str], cols_to_remove: list[str]) -> list[str]:
    remove_set = set(cols_to_remove)
    return [c for c in base_features if c not in remove_set]


def build_feature_set_specs(base_features: list[str]) -> list[FeatureSetSpec]:
    """
    v2_2 微消融：
    不再整组删除 rank 或 interaction，而是逐个子组删除。
    """
    original = list(base_features)

    groups: list[tuple[str, str, list[str], str]] = [
        (
            "V2_0_original",
            "Original v2 full feature set; current online best baseline",
            [],
            "reference",
        ),

        # rank micro ablation
        (
            "V2_2_remove_load_rank",
            "Remove rank/top-bottom features of 系统负荷预测值 only",
            rank_cols_for("系统负荷预测值"),
            "remove_one_rank_group",
        ),
        (
            "V2_2_remove_wind_solar_rank",
            "Remove rank/top-bottom features of 风光总加预测值 only",
            rank_cols_for("风光总加预测值"),
            "remove_one_rank_group",
        ),
        (
            "V2_2_remove_net_load_rank",
            "Remove rank/top-bottom features of net_load_pred only",
            rank_cols_for("net_load_pred"),
            "remove_one_rank_group",
        ),
        (
            "V2_2_remove_supply_gap_rank",
            "Remove rank/top-bottom features of supply_demand_gap only",
            rank_cols_for("supply_demand_gap"),
            "remove_one_rank_group",
        ),
        (
            "V2_2_remove_renewable_ratio_rank",
            "Remove rank/top-bottom features of renewable_ratio only",
            rank_cols_for("renewable_ratio"),
            "remove_one_rank_group",
        ),

        # interaction micro ablation
        (
            "V2_2_remove_net_load_slot_interaction",
            "Remove net_load_pred x slot_sin/cos interactions only",
            [
                "net_load_x_slot_sin",
                "net_load_x_slot_cos",
            ],
            "remove_one_interaction_group",
        ),
        (
            "V2_2_remove_renewable_slot_interaction",
            "Remove renewable_ratio x slot_sin/cos interactions only",
            [
                "renewable_ratio_x_slot_sin",
                "renewable_ratio_x_slot_cos",
            ],
            "remove_one_interaction_group",
        ),
        (
            "V2_2_remove_supply_gap_peak_interaction",
            "Remove supply_demand_gap x is_peak_hour interaction only",
            [
                "supply_gap_x_is_peak_hour",
            ],
            "remove_one_interaction_group",
        ),

        # small combinations, still conservative
        (
            "V2_2_remove_renewable_rank_and_supply_gap_peak",
            "Remove renewable_ratio rank group + supply_gap peak interaction",
            rank_cols_for("renewable_ratio") + ["supply_gap_x_is_peak_hour"],
            "remove_small_combo",
        ),
        (
            "V2_2_remove_supply_gap_rank_and_peak_interaction",
            "Remove supply_demand_gap rank group + supply_gap peak interaction",
            rank_cols_for("supply_demand_gap") + ["supply_gap_x_is_peak_hour"],
            "remove_small_combo",
        ),
    ]

    specs: list[FeatureSetSpec] = []

    for name, desc, removed, change_type in groups:
        actually_removed = [c for c in removed if c in original]
        feature_cols = remove_cols(original, actually_removed)

        specs.append(
            FeatureSetSpec(
                name=name,
                description=desc,
                feature_cols=feature_cols,
                removed_cols=actually_removed,
                change_type=change_type,
            )
        )

    return specs


# =========================
# Evaluation helpers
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
    return sorted(
        results,
        key=lambda r: (r.mean_daily_profit, -r.negative_profit_days),
        reverse=True,
    )[0]


def select_fixed_gbr_strong(results: list[v2.CandidateResult]) -> v2.CandidateResult:
    """
    固定模型族测试：
    尽量固定为 v2 原版中常见的 gbr_strong，避免模型切换导致测试窗口大漂移。
    """
    for r in results:
        if r.name == "gbr_strong" and r.kind == "single":
            return r

    raise RuntimeError("找不到 gbr_strong 结果，无法进行 fixed_gbr_strong 对照。")


def evaluate_daily_profit(
    times,
    true_price,
    pred_price,
    threshold: float,
    feature_set: str,
    candidate_name: str,
    selection_mode: str,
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
                "selection_mode": selection_mode,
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
    selection_mode: str,
) -> pd.DataFrame:
    df = submission_df.copy()
    df[datetime_col] = pd.to_datetime(df[datetime_col])
    df["date"] = df[datetime_col].dt.date
    df["slot"] = df[datetime_col].dt.hour * 4 + df[datetime_col].dt.minute // 15

    records = []

    for date, g in df.groupby("date", sort=True):
        charge_slots = g.loc[g["power"] < 0, "slot"].tolist()
        discharge_slots = g.loc[g["power"] > 0, "slot"].tolist()

        charge_start = int(min(charge_slots)) if charge_slots else -1
        discharge_start = int(min(discharge_slots)) if discharge_slots else -1

        charge_count = int(len(charge_slots))
        discharge_count = int(len(discharge_slots))

        predicted_profit = float(np.sum(g["实时价格"].values * g["power"].values))

        records.append(
            {
                "version": VERSION_TAG,
                "feature_set": feature_set,
                "selection_mode": selection_mode,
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
    feature_set: str,
    selection_mode: str,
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
    merged["feature_set"] = feature_set
    merged["selection_mode"] = selection_mode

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
# Single feature-set run
# =========================

def fit_models_for_feature_set(
    spec: FeatureSetSpec,
    train_part: pd.DataFrame,
    val_part: pd.DataFrame,
    datetime_col: str,
    target_col: str,
) -> tuple[
    list[v2.CandidateResult],
    dict[str, np.ndarray],
    dict[str, np.ndarray],
    dict[str, Any],
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    missing_train = [c for c in spec.feature_cols if c not in train_part.columns]
    missing_val = [c for c in spec.feature_cols if c not in val_part.columns]

    if missing_train or missing_val:
        raise KeyError(
            f"{spec.name}: 特征列缺失。missing_train={missing_train}, missing_val={missing_val}"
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

    return results, train_preds, val_preds, fitted_models, y_train, y_val, val_times


def train_full_and_make_submission(
    spec: FeatureSetSpec,
    selected: v2.CandidateResult,
    df_train_full: pd.DataFrame,
    df_test_full: pd.DataFrame,
    datetime_col: str,
    target_col: str,
    selection_mode: str,
) -> tuple[pd.DataFrame, np.ndarray]:
    missing_full = [c for c in spec.feature_cols if c not in df_train_full.columns]
    missing_test = [c for c in spec.feature_cols if c not in df_test_full.columns]

    if missing_full or missing_test:
        raise KeyError(
            f"{spec.name}: 全量训练/测试特征缺失。"
            f"missing_full={missing_full}, missing_test={missing_test}"
        )

    X_full, fill_values = v2.prepare_matrix(df_train_full, spec.feature_cols)
    y_full = df_train_full[target_col].values

    X_test, _ = v2.prepare_matrix(df_test_full, spec.feature_cols, fill_values=fill_values)

    builders = v2.make_model_builders()
    full_test_preds: dict[str, np.ndarray] = {}

    for model_name in selected.model_names:
        print(f"[full-train] {spec.name} / {selection_mode} / {model_name} ...")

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

    price_path = (
        OUTPUT_PRED_DIR
        / f"sklearn_baseline_output_{VERSION_TAG}_{safe_filename(spec.name)}__{selection_mode}.csv"
    )
    price_pred_df.to_csv(price_path, index=False, encoding="utf-8-sig")
    print(f"[export] 价格预测文件: {price_path}")

    submission_df = v2.make_submission_from_pred(
        times=df_test_full[datetime_col].values,
        pred_price=y_test_pred,
        best_threshold=selected.best_threshold,
        datetime_col=datetime_col,
    )

    submission_path = (
        OUTPUT_SUB_DIR
        / f"output_{VERSION_TAG}_{safe_filename(spec.name)}__{selection_mode}.csv"
    )
    submission_df.to_csv(submission_path, index=False, encoding="utf-8-sig")
    print(f"[export] 提交文件: {submission_path}")

    return submission_df, y_test_pred


def run_one_spec(
    spec: FeatureSetSpec,
    train_part: pd.DataFrame,
    val_part: pd.DataFrame,
    df_train_full: pd.DataFrame,
    df_test_full: pd.DataFrame,
    datetime_col: str,
    target_col: str,
) -> list[CandidateEval]:
    print("=" * 90)
    print(f"[feature-set] {spec.name}")
    print(f"[change] {spec.change_type}")
    print(f"[description] {spec.description}")
    print(f"[features] feature_count={len(spec.feature_cols)}")
    print(f"[removed] {spec.removed_cols}")
    print("=" * 90)

    results, train_preds, val_preds, fitted_models, y_train, y_val, val_times = fit_models_for_feature_set(
        spec=spec,
        train_part=train_part,
        val_part=val_part,
        datetime_col=datetime_col,
        target_col=target_col,
    )

    print("\n========== v2_2 收益导向评估结果 ==========")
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

    best_by_profit = results[0]

    selections: dict[str, v2.CandidateResult] = {
        "free": select_by_v2_rule(results),
        "fixed_gbr_strong": select_fixed_gbr_strong(results),
    }

    evals: list[CandidateEval] = []

    for selection_mode, selected in selections.items():
        print(f"[select] {spec.name} / {selection_mode}: {selected.name}")
        print(f"[select] kind={selected.kind}, models={selected.model_names}, weights={selected.weights}")
        print(f"[select] val_profit={selected.mean_daily_profit:.6f}, neg_days={selected.negative_profit_days}")
        print(f"[select] threshold={selected.best_threshold:.6f}")

        selected_val_pred = val_preds[selected.name]

        valid_daily = evaluate_daily_profit(
            times=val_times,
            true_price=y_val,
            pred_price=selected_val_pred,
            threshold=selected.best_threshold,
            feature_set=spec.name,
            candidate_name=selected.name,
            selection_mode=selection_mode,
        )

        submission_df, y_test_pred = train_full_and_make_submission(
            spec=spec,
            selected=selected,
            df_train_full=df_train_full,
            df_test_full=df_test_full,
            datetime_col=datetime_col,
            target_col=target_col,
            selection_mode=selection_mode,
        )

        test_window_summary = extract_test_window_summary(
            submission_df=submission_df,
            datetime_col=datetime_col,
            feature_set=spec.name,
            selection_mode=selection_mode,
        )

        evals.append(
            CandidateEval(
                feature_set=spec.name,
                selection_mode=selection_mode,
                selected=selected,
                best_by_profit=best_by_profit,
                all_results=results,
                val_pred_by_candidate=val_preds,
                valid_daily_profit=valid_daily,
                test_submission=submission_df,
                test_price_pred=y_test_pred,
                test_window_summary=test_window_summary,
            )
        )

    return evals


# =========================
# Final selection
# =========================

def select_conservative_final(summary_df: pd.DataFrame) -> tuple[str, str]:
    """
    保守选择：
    默认返回原始 V2_0_original/free。

    新方案必须：
        - 验证收益 >= 原版；
        - 负收益天数 <= 原版；
        - 测试窗口不同天数 <= MAX_DIFF_DAYS_VS_ORIGINAL；
        - 选择模式优先 fixed_gbr_strong，其次 free。
    """
    ref = summary_df[
        (summary_df["feature_set"] == REFERENCE_FEATURE_SET)
        & (summary_df["selection_mode"] == REFERENCE_SELECTION_MODE)
    ].iloc[0]

    ref_profit = float(ref["selected_val_profit"])
    ref_neg = int(ref["selected_neg_days"])

    candidates = summary_df[
        (summary_df["selected_val_profit"] >= ref_profit)
        & (summary_df["selected_neg_days"] <= ref_neg)
        & (summary_df["different_days_vs_v2_original"] <= MAX_DIFF_DAYS_VS_ORIGINAL)
    ].copy()

    if len(candidates) == 0:
        return REFERENCE_FEATURE_SET, REFERENCE_SELECTION_MODE

    candidates["selection_mode_priority"] = candidates["selection_mode"].map(
        {
            "fixed_gbr_strong": 0,
            "free": 1,
        }
    ).fillna(9)

    candidates = candidates.sort_values(
        [
            "selected_val_profit",
            "selected_neg_days",
            "different_days_vs_v2_original",
            "selection_mode_priority",
        ],
        ascending=[False, True, True, True],
    )

    row = candidates.iloc[0]
    return str(row["feature_set"]), str(row["selection_mode"])


# =========================
# Main
# =========================

def main() -> None:
    print("=" * 90)
    print("Profit-Oriented Pipeline v2_2: micro ablation around v2")
    print("=" * 90)
    print("[experiment] Reference: V2_0_original")
    print("[experiment] Micro ablation: one rank/interaction subgroup at a time")
    print("[experiment] Selection modes: free and fixed_gbr_strong")
    print("[experiment] No NWP, no rerank, no fusion strategy, no complex risk filter")
    print("=" * 90)

    config = v2.load_config()

    datetime_col = v2.get_nested(config, ["data", "datetime_col"], "times")
    target_col = v2.get_nested(config, ["data", "target_col"], "A")
    val_ratio = float(v2.get_nested(config, ["split", "validation_ratio"], 0.2))

    # 1. Load data
    df_train_raw, df_test_raw = v2.load_data(config)

    # 2. Build v2 feature frames
    print("[features] 构建 v2 基础特征...")
    df_train_base = v2.build_basic_features(df_train_raw, datetime_col)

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
    profile_full = v2.fit_price_profile(df_train_full, target_col)
    df_train_full = v2.apply_price_profile(df_train_full, profile_full)

    df_test_full = v2.build_basic_features(df_test_raw, datetime_col)
    df_test_full = v2.apply_price_profile(df_test_full, profile_full)

    base_features = v2.get_model_features(config)

    feature_specs = build_feature_set_specs(base_features)

    feature_columns = {
        spec.name: {
            "feature_cols": spec.feature_cols,
            "removed_cols": spec.removed_cols,
            "description": spec.description,
            "change_type": spec.change_type,
        }
        for spec in feature_specs
    }

    feature_columns_path = OUTPUT_REPORT_DIR / f"profit_{VERSION_TAG}_feature_columns.json"
    with feature_columns_path.open("w", encoding="utf-8") as f:
        json.dump(feature_columns, f, ensure_ascii=False, indent=2)
    print(f"[export] feature columns json: {feature_columns_path}")

    print("\n========== v2_2 feature sets ==========")
    for spec in feature_specs:
        print(
            f"{spec.name}: feature_count={len(spec.feature_cols)}, "
            f"removed={len(spec.removed_cols)}, change={spec.change_type}"
        )
        if spec.removed_cols:
            print(f"  removed_cols={spec.removed_cols}")
    print("=======================================\n")

    # 3. Run experiments
    evals_by_key: dict[tuple[str, str], CandidateEval] = {}
    model_level_records = []
    daily_profit_frames = []

    for spec in feature_specs:
        evals = run_one_spec(
            spec=spec,
            train_part=train_part,
            val_part=val_part,
            df_train_full=df_train_full,
            df_test_full=df_test_full,
            datetime_col=datetime_col,
            target_col=target_col,
        )

        for ev in evals:
            key = (ev.feature_set, ev.selection_mode)
            evals_by_key[key] = ev
            daily_profit_frames.append(ev.valid_daily_profit)

        # model-level records are independent of selection mode
        # but we add selected markers for both modes for readability
        free_selected = evals_by_key[(spec.name, "free")].selected
        fixed_selected = evals_by_key[(spec.name, "fixed_gbr_strong")].selected

        for candidate in evals[0].all_results:
            model_level_records.append(
                {
                    "version": VERSION_TAG,
                    "feature_set": spec.name,
                    "change_type": spec.change_type,
                    "feature_count": len(spec.feature_cols),
                    "removed_cols": "|".join(spec.removed_cols),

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

                    "selected_free": candidate.name == free_selected.name,
                    "selected_fixed_gbr_strong": candidate.name == fixed_selected.name,
                }
            )

    # 4. Export model-level results
    model_level_df = pd.DataFrame(model_level_records)
    model_level_path = OUTPUT_REPORT_DIR / f"profit_{VERSION_TAG}_model_level_results.csv"
    model_level_df.to_csv(model_level_path, index=False, encoding="utf-8-sig")
    print(f"[export] model-level results: {model_level_path}")

    # 5. Export daily profit
    daily_profit_df = pd.concat(daily_profit_frames, axis=0).reset_index(drop=True)
    daily_profit_path = OUTPUT_REPORT_DIR / f"profit_{VERSION_TAG}_daily_profit_selected.csv"
    daily_profit_df.to_csv(daily_profit_path, index=False, encoding="utf-8-sig")
    print(f"[export] selected daily profit: {daily_profit_path}")

    # 6. Test window comparison
    reference_eval = evals_by_key[(REFERENCE_FEATURE_SET, REFERENCE_SELECTION_MODE)]
    reference_windows = reference_eval.test_window_summary

    comparison_frames = []

    for (feature_set, selection_mode), ev in evals_by_key.items():
        comp = compare_windows_vs_reference(
            reference_window=reference_windows,
            current_window=ev.test_window_summary,
            feature_set=feature_set,
            selection_mode=selection_mode,
        )
        comparison_frames.append(comp)

    window_comparison_df = pd.concat(comparison_frames, axis=0).reset_index(drop=True)
    window_comparison_path = OUTPUT_REPORT_DIR / f"profit_{VERSION_TAG}_test_window_comparison.csv"
    window_comparison_df.to_csv(window_comparison_path, index=False, encoding="utf-8-sig")
    print(f"[export] test window comparison: {window_comparison_path}")

    # 7. Summary
    ref_selected = reference_eval.selected
    ref_profit = ref_selected.mean_daily_profit
    ref_neg = ref_selected.negative_profit_days

    summary_rows = []

    for (feature_set, selection_mode), ev in evals_by_key.items():
        spec = next(s for s in feature_specs if s.name == feature_set)

        window_comp = window_comparison_df[
            (window_comparison_df["feature_set"] == feature_set)
            & (window_comparison_df["selection_mode"] == selection_mode)
        ]

        different_days = int(window_comp["different_vs_v2_original"].sum())
        same_days = int((~window_comp["different_vs_v2_original"]).sum())

        test_trade_days = int(ev.test_window_summary["traded"].sum())
        test_total_days = int(len(ev.test_window_summary))

        charge_starts = ev.test_window_summary.loc[
            ev.test_window_summary["traded"], "charge_start"
        ]
        discharge_starts = ev.test_window_summary.loc[
            ev.test_window_summary["traded"], "discharge_start"
        ]

        summary_rows.append(
            {
                "created_at": datetime.now().isoformat(timespec="seconds"),
                "version": VERSION_TAG,
                "feature_set": feature_set,
                "selection_mode": selection_mode,
                "change_type": spec.change_type,
                "description": spec.description,
                "feature_count": len(spec.feature_cols),
                "removed_count": len(spec.removed_cols),
                "removed_cols": "|".join(spec.removed_cols),

                "selected_name": ev.selected.name,
                "selected_kind": ev.selected.kind,
                "selected_model_names": "|".join(ev.selected.model_names),
                "selected_weights": "|".join([f"{w:.8f}" for w in ev.selected.weights]),
                "selected_rmse": ev.selected.rmse,
                "selected_mae": ev.selected.mae,
                "selected_threshold": ev.selected.best_threshold,
                "selected_val_profit": ev.selected.mean_daily_profit,
                "selected_total_profit": ev.selected.total_profit,
                "selected_trade_days": ev.selected.trade_days,
                "selected_neg_days": ev.selected.negative_profit_days,
                "selected_regret": ev.selected.regret,

                "delta_val_profit_vs_v2_original": ev.selected.mean_daily_profit - ref_profit,
                "delta_neg_days_vs_v2_original": ev.selected.negative_profit_days - ref_neg,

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

    final_feature_set, final_selection_mode = select_conservative_final(summary_df)

    summary_df["selected_final_feature_set"] = (
        (summary_df["feature_set"] == final_feature_set)
        & (summary_df["selection_mode"] == final_selection_mode)
    )

    summary_path = OUTPUT_REPORT_DIR / f"profit_{VERSION_TAG}_feature_set_summary.csv"
    summary_df.to_csv(summary_path, index=False, encoding="utf-8-sig")
    print(f"[export] feature-set summary: {summary_path}")

    print("\n========== v2_2 feature-set summary ==========")
    print(summary_df.to_string(index=False))
    print("==============================================\n")

    # 8. Submission report
    submission_records = []
    for (feature_set, selection_mode), ev in evals_by_key.items():
        submission_records.append(
            {
                "version": VERSION_TAG,
                "feature_set": feature_set,
                "selection_mode": selection_mode,
                "change_type": next(s.change_type for s in feature_specs if s.name == feature_set),
                "feature_count": len(next(s.feature_cols for s in feature_specs if s.name == feature_set)),
                "selected_candidate": ev.selected.name,
                "selected_val_profit": ev.selected.mean_daily_profit,
                "selected_neg_days": ev.selected.negative_profit_days,
                "submission_path": str(
                    OUTPUT_SUB_DIR
                    / f"output_{VERSION_TAG}_{safe_filename(feature_set)}__{selection_mode}.csv"
                ),
                "is_final": (
                    feature_set == final_feature_set
                    and selection_mode == final_selection_mode
                ),
            }
        )

    submission_report_df = pd.DataFrame(submission_records)
    submission_report_path = OUTPUT_REPORT_DIR / f"profit_{VERSION_TAG}_submission_report.csv"
    submission_report_df.to_csv(submission_report_path, index=False, encoding="utf-8-sig")
    print(f"[export] submission report: {submission_report_path}")

    # 9. Export final output
    final_eval = evals_by_key[(final_feature_set, final_selection_mode)]
    final_submission = final_eval.test_submission

    best_path = OUTPUT_SUB_DIR / f"output_{VERSION_TAG}_best.csv"
    final_submission.to_csv(best_path, index=False, encoding="utf-8-sig")

    main_output_path = OUTPUT_SUB_DIR / "output.csv"
    final_submission.to_csv(main_output_path, index=False, encoding="utf-8-sig")

    print("=" * 90)
    print("[done] v2_2 micro ablation finished.")
    print(f"[select-final] final feature set: {final_feature_set}")
    print(f"[select-final] final selection mode: {final_selection_mode}")
    print(f"[select-final] output: {best_path}")
    print(f"[select-final] main output.csv: {main_output_path}")
    print(f"[export] reports dir: {OUTPUT_REPORT_DIR}")
    print("=" * 90)


if __name__ == "__main__":
    main()