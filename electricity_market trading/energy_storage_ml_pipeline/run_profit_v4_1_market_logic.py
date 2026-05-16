"""
Profit-Oriented Pipeline v4.1:
market logic features + price-only profit validation

用途：
1. 在正式 pipeline 的 FeatureEngineer 中启用/关闭 v4.1 市场逻辑特征；
2. 对比 baseline feature set 与 market_logic feature set 的验证收益；
3. 沿用 v3.1 的收益导向价格模型选择逻辑；
4. 暂不引入 NWP；
5. 暂不修改候选窗口生成策略；
6. 输出 baseline / v4.1 / final 三份提交文件。

运行：
    python run_profit_v4_1_market_logic.py

输出：
    outputs/predictions/sklearn_baseline_output_v4_1.csv
    outputs/submissions/output_v4_1_baseline.csv
    outputs/submissions/output_v4_1_market_logic.csv
    outputs/submissions/output_v4_1_final.csv
    outputs/submissions/output.csv
    outputs/reports/profit_v4_1_feature_ablation.csv
    outputs/reports/profit_v4_1_price_model_selection_baseline.csv
    outputs/reports/profit_v4_1_price_model_selection_market_logic.csv
    outputs/reports/profit_v4_1_feature_summary_market_logic.csv
"""

from __future__ import annotations

import copy
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.energy_pipeline.config import load_config
from src.energy_pipeline.data.pipeline import DataPipeline
from src.energy_pipeline.features.market_logic import summarize_market_logic_features

# 复用 v3.1 中已经验证过的收益导向评估工具，避免复制大段策略代码。
from run_profit_v3_1_hybrid_rerank import (
    CandidateResult,
    evaluate_prediction_candidate,
    make_model_builders,
    make_submission_from_pred,
)

warnings.filterwarnings("ignore")


CONFIG_PATH = Path("configs/config.yaml")

OUTPUT_PRED_DIR = Path("outputs/predictions")
OUTPUT_SUB_DIR = Path("outputs/submissions")
OUTPUT_REPORT_DIR = Path("outputs/reports")

OUTPUT_PRED_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_SUB_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_REPORT_DIR.mkdir(parents=True, exist_ok=True)


@dataclass
class FeatureSetResult:
    feature_set: str
    use_market_logic: bool
    dataset: Any
    best_price: CandidateResult
    price_results: list[CandidateResult]
    builders: dict
    feature_summary: pd.DataFrame | None


def set_market_logic_flags(config, enabled: bool):
    """
    修改配置中的 v4.1 feature flags。

    注意：
    使用 deepcopy 后再修改，不影响原始 config。
    """
    if not hasattr(config, "feature_flags"):
        from types import SimpleNamespace

        config.feature_flags = SimpleNamespace()

    config.feature_flags.use_market_logic_features = bool(enabled)
    config.feature_flags.use_market_logic_context_features = bool(enabled)
    config.feature_flags.use_market_logic_rank_features = bool(enabled)
    config.feature_flags.use_market_logic_interactions = bool(enabled)

    return config


def print_price_results_v4(feature_set: str, results: list[CandidateResult]) -> None:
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
                "regret": r.regret,
            }
        )

    df = pd.DataFrame(rows).sort_values("val_profit", ascending=False)

    print(f"\n========== v4.1 价格模型收益导向评估: {feature_set} ==========")
    print(df.to_string(index=False))
    print("===========================================================\n")


def add_blend_candidates(
    price_results: list[CandidateResult],
    train_preds: dict[str, np.ndarray],
    val_preds: dict[str, np.ndarray],
    y_train: np.ndarray,
    y_val: np.ndarray,
    val_times,
) -> None:
    """
    复用 v3.1 的 top2 / top3 blend 思路。

    注意：
    该函数会原地修改 price_results、train_preds、val_preds。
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


def run_one_feature_set(config, feature_set: str, use_market_logic: bool) -> FeatureSetResult:
    cfg = copy.deepcopy(config)
    cfg = set_market_logic_flags(cfg, enabled=use_market_logic)

    print("=" * 90)
    print(f"[feature-set] {feature_set}")
    print(f"[features-v4.1] market logic features: {'enabled' if use_market_logic else 'disabled'}")
    if use_market_logic:
        print("[features-v4.1] bidding_space formula: load - wind_solar - hydro + tie - non_market")
    print("=" * 90)

    data_pipeline = DataPipeline(cfg)

    print("[data] 构建训练/验证数据集...")
    dataset = data_pipeline.build_validation_dataset()

    print(f"[split] train: {dataset.X_train.shape}, val: {dataset.X_valid.shape}")
    print(f"[features] price model 特征数量: {len(dataset.feature_cols)}")

    bad = [c for c in dataset.feature_cols if "实际值" in c]
    if bad:
        raise ValueError(f"模型特征中不允许包含实际值列: {bad}")
    print("[features] 安全检查通过：显式特征，不包含实际值列。")

    feature_summary = None
    if use_market_logic:
        feature_summary = summarize_market_logic_features(dataset.train_frame)
        feature_summary.to_csv(
            OUTPUT_REPORT_DIR / "profit_v4_1_feature_summary_market_logic.csv",
            index=False,
            encoding="utf-8-sig",
        )

        if len(feature_summary) > 0:
            bs = feature_summary[feature_summary["feature"] == "bidding_space"]
            zm = feature_summary[feature_summary["feature"] == "zero_marginal_ratio"]

            if len(bs) > 0:
                row = bs.iloc[0]
                print(
                    "[features-v4.1] bidding_space range: "
                    f"min={row['min']:.6f}, p50={row['p50']:.6f}, max={row['max']:.6f}"
                )

            if len(zm) > 0:
                row = zm.iloc[0]
                print(
                    "[features-v4.1] zero_marginal_ratio range: "
                    f"min={row['min']:.6f}, p50={row['p50']:.6f}, max={row['max']:.6f}"
                )

            missing_max = float(feature_summary["missing_ratio"].max())
            print(f"[features-v4.1] market feature max missing ratio: {missing_max:.6f}")

    X_train = dataset.X_train
    y_train = dataset.y_train.to_numpy(dtype=float)
    X_val = dataset.X_valid
    y_val = dataset.y_valid.to_numpy(dtype=float)
    val_times = dataset.valid_meta[dataset.datetime_col].values

    builders = make_model_builders()
    print(f"[price-model] 候选模型: {list(builders.keys())}")

    train_preds: dict[str, np.ndarray] = {}
    val_preds: dict[str, np.ndarray] = {}
    price_results: list[CandidateResult] = []

    for name, builder in builders.items():
        print(f"[price-train] {feature_set} / {name} ...")

        model = builder()
        model.fit(X_train, y_train)

        train_pred = np.asarray(model.predict(X_train), dtype=float)
        val_pred = np.asarray(model.predict(X_val), dtype=float)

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

    add_blend_candidates(
        price_results=price_results,
        train_preds=train_preds,
        val_preds=val_preds,
        y_train=y_train,
        y_val=y_val,
        val_times=val_times,
    )

    # v4.1 风险调整选模：
    # 如果某个候选的收益距离最高收益不超过 0.5%，则优先选择负收益天数更少的候选。
    # 这样可以避免为了很小的验证集收益提升，选择更高风险的策略。
    max_profit = max(r.mean_daily_profit for r in price_results)
    profit_tolerance = 0.005 * abs(max_profit)

    near_best_results = [
        r for r in price_results
        if max_profit - r.mean_daily_profit <= profit_tolerance
    ]

    near_best_results = sorted(
        near_best_results,
        key=lambda r: (
            r.negative_profit_days,
            -r.mean_daily_profit,
            r.rmse,
        ),
    )

    best_risk_adjusted = near_best_results[0]

    # 仍然保留完整排序表，但把风险调整后的候选放到第一位，方便后续逻辑使用。
    price_results = [best_risk_adjusted] + [
        r for r in sorted(
            price_results,
            key=lambda r: (r.mean_daily_profit, -r.negative_profit_days),
            reverse=True,
        )
        if r.name != best_risk_adjusted.name
    ]

    print_price_results_v4(feature_set, price_results)

    report_path = OUTPUT_REPORT_DIR / f"profit_v4_1_price_model_selection_{feature_set}.csv"
    pd.DataFrame([r.__dict__ for r in price_results]).to_csv(
        report_path,
        index=False,
        encoding="utf-8-sig",
    )

    best_price = price_results[0]

    print(f"[select-price] feature_set={feature_set}")
    print(f"[select-price] 最佳价格候选: {best_price.name}")
    print(f"[select-price] 类型: {best_price.kind}, 组成: {best_price.model_names}, 权重: {best_price.weights}")
    print(f"[select-price] 验证收益: {best_price.mean_daily_profit:.6f}, threshold={best_price.best_threshold:.6f}")

    return FeatureSetResult(
        feature_set=feature_set,
        use_market_logic=use_market_logic,
        dataset=dataset,
        best_price=best_price,
        price_results=price_results,
        builders=builders,
        feature_summary=feature_summary,
    )


def train_full_and_export_submission(config, result: FeatureSetResult, output_tag: str):
    """
    使用指定 feature set 的最佳模型，在全量训练集上重训并生成测试集提交。
    """
    cfg = copy.deepcopy(config)
    cfg = set_market_logic_flags(cfg, enabled=result.use_market_logic)

    print(f"[full] 构建全量训练集和测试集特征: {result.feature_set}")
    data_pipeline = DataPipeline(cfg)
    full_bundle = data_pipeline.build_full_train_and_test()

    best_price = result.best_price
    builders = result.builders

    full_train_preds: dict[str, np.ndarray] = {}
    full_test_preds: dict[str, np.ndarray] = {}

    for model_name in best_price.model_names:
        print(f"[full-price-train] {result.feature_set} / {model_name} ...")
        model = builders[model_name]()
        model.fit(full_bundle.X_train, full_bundle.y_train)

        full_train_preds[model_name] = np.asarray(model.predict(full_bundle.X_train), dtype=float)
        full_test_preds[model_name] = np.asarray(model.predict(full_bundle.X_test), dtype=float)

    test_pred = np.zeros(len(full_bundle.X_test), dtype=float)
    for model_name, weight in zip(best_price.model_names, best_price.weights):
        test_pred += float(weight) * full_test_preds[model_name]

    datetime_col = cfg.data.datetime_col
    target_col = cfg.data.target_col

    price_pred_df = pd.DataFrame(
        {
            datetime_col: full_bundle.test_frame[datetime_col].values,
            target_col: test_pred,
        }
    )

    price_path = OUTPUT_PRED_DIR / f"sklearn_baseline_output_{output_tag}.csv"
    price_pred_df.to_csv(price_path, index=False, encoding="utf-8-sig")
    print(f"[export] 价格预测文件: {price_path}")

    submission = make_submission_from_pred(
        times=full_bundle.test_frame[datetime_col].values,
        pred_price=test_pred,
        best_threshold=best_price.best_threshold,
        datetime_col=datetime_col,
    )

    sub_path = OUTPUT_SUB_DIR / f"output_{output_tag}.csv"
    submission.to_csv(sub_path, index=False, encoding="utf-8-sig")
    print(f"[export] 提交文件: {sub_path}")

    return submission, sub_path, price_path


def main() -> None:
    print("=" * 90)
    print("Profit-Oriented Pipeline v4.1: market logic features + price-only profit validation")
    print("=" * 90)

    config = load_config(CONFIG_PATH)

    # 1. baseline feature set：关闭 v4.1 市场逻辑特征
    baseline_result = run_one_feature_set(
        config=config,
        feature_set="baseline",
        use_market_logic=False,
    )

    # 2. market_logic feature set：开启 v4.1 市场逻辑特征
    market_result = run_one_feature_set(
        config=config,
        feature_set="market_logic",
        use_market_logic=True,
    )

    # 3. ablation 对比
    ablation_rows = []
    for r in [baseline_result, market_result]:
        ablation_rows.append(
            {
                "feature_set": r.feature_set,
                "use_market_logic": r.use_market_logic,
                "best_model": r.best_price.name,
                "kind": r.best_price.kind,
                "model_names": "|".join(r.best_price.model_names),
                "weights": "|".join([f"{w:.6f}" for w in r.best_price.weights]),
                "rmse": r.best_price.rmse,
                "mae": r.best_price.mae,
                "best_threshold": r.best_price.best_threshold,
                "val_profit": r.best_price.mean_daily_profit,
                "trade_days": r.best_price.trade_days,
                "neg_days": r.best_price.negative_profit_days,
                "regret": r.best_price.regret,
            }
        )

    ablation_df = pd.DataFrame(ablation_rows)
    baseline_profit = float(
        ablation_df.loc[ablation_df["feature_set"] == "baseline", "val_profit"].iloc[0]
    )
    ablation_df["delta_vs_baseline"] = ablation_df["val_profit"] - baseline_profit

    ablation_path = OUTPUT_REPORT_DIR / "profit_v4_1_feature_ablation.csv"
    ablation_df.to_csv(ablation_path, index=False, encoding="utf-8-sig")

    print("\n========== v4.1 feature ablation ==========")
    print(ablation_df.to_string(index=False))
    print("===========================================\n")

    print(f"[export] v4.1 ablation 报告: {ablation_path}")

    # 4. 分别导出 baseline 与 market_logic 提交
    baseline_submission, baseline_path, _ = train_full_and_export_submission(
        config=config,
        result=baseline_result,
        output_tag="v4_1_baseline",
    )

    market_submission, market_path, market_price_path = train_full_and_export_submission(
        config=config,
        result=market_result,
        output_tag="v4_1_market_logic",
    )

    # 5. 根据验证收益选择 final
    if market_result.best_price.mean_daily_profit >= baseline_result.best_price.mean_daily_profit:
        final_mode = "market_logic"
        final_submission = market_submission
        final_source_path = market_path
    else:
        final_mode = "baseline"
        final_submission = baseline_submission
        final_source_path = baseline_path

    final_path = OUTPUT_SUB_DIR / "output_v4_1_final.csv"
    final_submission.to_csv(final_path, index=False, encoding="utf-8-sig")

    # 为了兼容竞赛提交习惯，同时导出 output.csv
    main_path = OUTPUT_SUB_DIR / "output.csv"
    final_submission.to_csv(main_path, index=False, encoding="utf-8-sig")

    print(f"[select-final] v4.1 主提交使用: {final_mode}")
    print(f"[select-final] 来源文件: {final_source_path}")
    print(f"[export] v4.1 final 提交文件: {final_path}")
    print(f"[export] 兼容主提交文件: {main_path}")

    print("=" * 90)
    print("[done] v4.1 market logic experiment finished.")
    print(f"baseline 对照: {baseline_path}")
    print(f"market_logic 对照: {market_path}")
    print(f"v4.1 final: {final_path}")
    print(f"主提交 output.csv: {main_path}")
    print(f"价格预测文件: {market_price_path}")
    print(f"报告目录: {OUTPUT_REPORT_DIR}")
    print("=" * 90)


if __name__ == "__main__":
    main()