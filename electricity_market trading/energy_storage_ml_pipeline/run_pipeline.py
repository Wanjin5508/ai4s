"""
项目主入口。

职责：
1. 读取 configs/config.yaml；
2. 构建训练/验证数据集；
3. 根据 profit_pipeline.algorithm 选择运行模式；
4. 支持 legacy_rmse、v2_price_only、v3_window_rerank、v3_1_hybrid_rerank；
5. 统一导出价格预测、收益报告、对照提交和最终 output.csv。

设计原则：
- 预测层和策略层解耦：价格模型只输出实时价格预测；策略模块负责窗口搜索和 power；
- 最小侵入：保留原有 Trainer/Evaluator/FixedWindowDailySpreadStrategy 流程作为 legacy_rmse；
- 可插拔：新增价格模型只改 config.models + 注册模型；新增窗口 rerank 模型只改
  config.window_models + 注册模型；新增策略时扩展 optimization 模块。
"""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import pandas as pd

from src.energy_pipeline.config import load_config
from src.energy_pipeline.data.pipeline import DataPipeline
from src.energy_pipeline.models.registry import register_builtin_models
from src.energy_pipeline.optimization.strategy import FixedWindowDailySpreadStrategy
from src.energy_pipeline.optimization.threshold_search import search_best_threshold
from src.energy_pipeline.optimization.window_rerank import WindowRerankSelector
from src.energy_pipeline.reporting.exporter import ExperimentExporter
from src.energy_pipeline.training.evaluator import Evaluator
from src.energy_pipeline.training.profit_selection import ProfitPriceSelector
from src.energy_pipeline.training.trainer import Trainer
from src.energy_pipeline.utils.config_utils import get_config, get_model_cfg_by_name, namespace_to_dict
from src.energy_pipeline.utils.logging import get_logger


CONFIG_PATH = Path("configs/config.yaml")


def main() -> None:
    logger = get_logger(__name__)
    config = load_config(CONFIG_PATH)

    logger.info("注册模型...")
    register_builtin_models()

    algorithm = str(get_config(config, "profit_pipeline.algorithm", "legacy_rmse"))
    logger.info("运行模式: %s", algorithm)

    if algorithm == "legacy_rmse":
        run_legacy_rmse_pipeline(config)
    elif algorithm in {"v2_price_only", "v3_window_rerank", "v3_1_hybrid_rerank"}:
        run_profit_pipeline(config, algorithm)
    else:
        raise ValueError(
            "未知 profit_pipeline.algorithm。可选: "
            "legacy_rmse, v2_price_only, v3_window_rerank, v3_1_hybrid_rerank"
        )


def run_legacy_rmse_pipeline(config) -> None:
    """保留原始管线行为：先按 evaluation.select_by 选价格模型，再搜索收益阈值。"""
    logger = get_logger("legacy_rmse")
    data_pipeline = DataPipeline(config)
    trainer = Trainer(config)
    evaluator = Evaluator(config)
    exporter = ExperimentExporter(config)

    logger.info("构建训练/验证数据集...")
    dataset = data_pipeline.build_validation_dataset()
    log_nwp_dataset_check(
        logger=logger,
        config=config,
        dataset=dataset,
        name="validation",
    )

    logger.info("训练所有 enabled 模型...")
    trained_models = trainer.fit_all(dataset)

    logger.info("评估所有模型...")
    evaluation_result = evaluator.evaluate_all(trained_models, dataset)
    exporter.export_evaluation(evaluation_result)

    best_model_name = evaluation_result.best_model_name
    logger.info("最佳模型: %s", best_model_name)

    datetime_col = config.data.datetime_col
    target_col = config.data.target_col
    prediction_col = config.backtest.prediction_col
    strategy_params = namespace_to_dict(config.backtest.strategy_params) or {}

    logger.info("在验证集上搜索收益阈值...")
    best_prediction_frame = evaluation_result.best_prediction_frame.copy()
    if prediction_col not in best_prediction_frame.columns:
        best_prediction_frame[prediction_col] = best_prediction_frame["y_pred"]

    best_threshold, threshold_result = search_best_threshold(
        prediction_frame=best_prediction_frame,
        datetime_col=datetime_col,
        target_col=target_col,
        prediction_col=prediction_col,
        points_per_day=int(strategy_params.get("points_per_day", 96)),
        charge_window_size=int(strategy_params.get("charge_window_size", 8)),
        discharge_window_size=int(strategy_params.get("discharge_window_size", 8)),
        power_abs=int(strategy_params.get("power_abs", 1000)),
    )
    exporter.export_threshold_search(threshold_result)
    exporter.export_best_threshold(best_threshold)

    logger.info("构建全量训练集和测试集...")
    full_bundle = data_pipeline.build_full_train_and_test()
    log_nwp_full_bundle_check(
        logger=logger,
        config=config,
        full_bundle=full_bundle,
    )

    best_model_cfg = get_model_cfg_by_name(config, best_model_name, section="models")
    best_model_params = namespace_to_dict(getattr(best_model_cfg, "params", {})) or {}

    logger.info("使用全量训练集重训最佳模型...")
    final_model = trainer.fit_one(
        model_name=f"{best_model_name}_full",
        class_key=best_model_cfg.class_key,
        params=best_model_params,
        X=full_bundle.X_train,
        y=full_bundle.y_train,
        save_path=Path(config.paths.model_dir) / f"{best_model_name}_full.joblib",
    )

    logger.info("预测测试集价格...")
    y_test_pred = final_model.predict(full_bundle.X_test)
    export_price_and_price_only_submission(
        config=config,
        exporter=exporter,
        test_frame=full_bundle.test_frame,
        test_pred=y_test_pred.values,
        threshold=best_threshold,
        price_filename="sklearn_baseline_output.csv",
        submission_filename="output.csv",
    )

    logger.info("legacy_rmse 管线运行完成。")


def run_profit_pipeline(config, algorithm: str) -> None:
    """运行 v2/v3/v3.1 收益导向统一管线。"""
    logger = get_logger("profit_pipeline")
    exporter = ExperimentExporter(config)

    compare_enabled = bool(get_config(config, "profit_pipeline.compare_feature_sets.enabled", False))
    compare_names = _config_to_list(
        get_config(config, "profit_pipeline.compare_feature_sets.names", []),
        "profit_pipeline.compare_feature_sets.names",
    )
    if algorithm == "v2_price_only" and compare_enabled and compare_names:
        run_feature_compare_price_only_pipeline(
            config=config,
            exporter=exporter,
            feature_set_names=compare_names,
        )
        return

    data_pipeline = DataPipeline(config)

    datetime_col = config.data.datetime_col
    target_col = config.data.target_col

    logger.info("构建训练/验证数据集...")
    dataset = data_pipeline.build_validation_dataset()
    log_nwp_dataset_check(
        logger=logger,
        config=config,
        dataset=dataset,
        name="validation",
    )

    cv_datasets = None
    if bool(get_config(config, "profit_pipeline.validation.rolling.enabled", False)):
        logger.info("构建 rolling validation 数据集，用于收益稳定性选择...")
        cv_datasets = data_pipeline.build_rolling_validation_datasets()
        logger.info("rolling validation 折数: %s", len(cv_datasets))

    # =========================
    # 1. v2: 收益导向价格 backbone 选择
    # =========================
    price_selector = ProfitPriceSelector(config)
    price_result = price_selector.fit_select(dataset, cv_datasets=cv_datasets)
    best_price = price_result.best

    price_selection_df = pd.DataFrame([asdict(r) for r in price_result.candidates])
    exporter.export_dataframe(price_selection_df, "reports", "profit_price_model_selection.csv")
    if price_result.cv_report is not None:
        exporter.export_dataframe(price_result.cv_report, "reports", "profit_price_model_selection_cv_detail.csv")
    exporter.export_json({"best_price_candidate": asdict(best_price)}, "reports", "best_price_candidate.json")

    # v2 模式只做 price-only，不做 window rerank。
    do_window = algorithm in {"v3_window_rerank", "v3_1_hybrid_rerank"}
    if algorithm == "v3_window_rerank":
        config.window_rerank.enable_hybrid_residual = False
    elif algorithm == "v3_1_hybrid_rerank":
        config.window_rerank.enable_hybrid_residual = True

    window_selection = None
    train_candidates = None
    valid_candidates = None

    if do_window:
        # =========================
        # 2. v3/v3.1: 构造验证阶段 top-k 候选并训练 reranker
        # =========================
        logger.info("生成验证阶段 train/valid top-k window candidates...")
        window_selector = WindowRerankSelector(config)
        train_candidates = window_selector.build_candidates(
            frame=dataset.train_frame,
            pred_price=price_result.train_predictions[best_price.name],
            datetime_col=datetime_col,
            target_col=target_col,
        )
        valid_candidates = window_selector.build_candidates(
            frame=dataset.valid_frame,
            pred_price=price_result.valid_predictions[best_price.name],
            datetime_col=datetime_col,
            target_col=target_col,
        )

        exporter.export_dataframe(train_candidates.head(2000), "reports", "window_train_candidates_sample.csv")
        exporter.export_dataframe(valid_candidates, "reports", "window_valid_candidates.csv")

        window_selection = window_selector.fit_select(
            train_candidates=train_candidates,
            valid_candidates=valid_candidates,
            price_only=best_price,
        )

        if window_selection.pure_results:
            exporter.export_dataframe(
                pd.DataFrame([asdict(r) for r in window_selection.pure_results]),
                "reports",
                "profit_window_rerank_selection.csv",
            )
        if window_selection.hybrid_results:
            exporter.export_dataframe(
                pd.DataFrame([asdict(r) for r in window_selection.hybrid_results]),
                "reports",
                "profit_hybrid_residual_selection.csv",
            )
        exporter.export_json(
            {
                "final_mode": window_selection.final_mode,
                "final_score": window_selection.final_score,
                "best_window": asdict(window_selection.best_window) if window_selection.best_window else None,
                "best_hybrid": asdict(window_selection.best_hybrid) if window_selection.best_hybrid else None,
            },
            "reports",
            "final_strategy_selection.json",
        )

    # =========================
    # 3. 全量重训价格 backbone + 测试集预测
    # =========================
    logger.info("构建全量训练集和测试集...")
    full_bundle = data_pipeline.build_full_train_and_test()
    log_nwp_full_bundle_check(
        logger=logger,
        config=config,
        full_bundle=full_bundle,
    )

    logger.info("全量重训价格 backbone...")
    refit_price = price_selector.refit_candidate(
        candidate=best_price,
        bundle=full_bundle,
        save_dir=Path(config.paths.model_dir),
    )

    price_only_submission = export_price_and_price_only_submission(
        config=config,
        exporter=exporter,
        test_frame=full_bundle.test_frame,
        test_pred=refit_price.test_prediction,
        threshold=best_price.best_threshold,
        price_filename="sklearn_baseline_output.csv",
        submission_filename="output_price_only.csv" if do_window else "output.csv",
    )

    if not do_window:
        logger.info("v2_price_only 管线运行完成。")
        return

    assert window_selection is not None
    window_selector = WindowRerankSelector(config)

    # =========================
    # 4. 全量候选 + full/test rerank 推理
    # =========================
    logger.info("生成全量训练集与测试集 top-k window candidates...")
    full_train_candidates = window_selector.build_candidates(
        frame=full_bundle.train_frame,
        pred_price=refit_price.train_prediction,
        datetime_col=datetime_col,
        target_col=target_col,
    )
    test_candidates = window_selector.build_candidates(
        frame=full_bundle.test_frame,
        pred_price=refit_price.test_prediction,
        datetime_col=datetime_col,
        target_col=None,
    )

    feature_cols = window_selection.window_feature_cols
    missing_full = [c for c in feature_cols if c not in full_train_candidates.columns]
    missing_test = [c for c in feature_cols if c not in test_candidates.columns]
    if missing_full or missing_test:
        raise KeyError(f"window 特征列不一致。full 缺失={missing_full}, test 缺失={missing_test}")

    rerank_submission = None
    hybrid_submission = None

    test_gate_prob = None
    if bool(get_config(config, "trade_gate.enabled", False)):
        logger.info("全量重训 trade/no-trade gate，并预测测试候选盈利概率...")
        test_gate_prob, _ = window_selector.refit_predict_trade_gate(
            train_candidates=full_train_candidates,
            test_candidates=test_candidates,
            feature_cols=feature_cols,
        )
        gate_report = test_candidates[["date", "tc", "td", "price_pred_profit"]].copy()
        gate_report["gate_profit_prob"] = test_gate_prob
        exporter.export_dataframe(gate_report, "reports", "window_test_gate_probabilities.csv")

    if window_selection.best_window is not None:
        logger.info("全量重训 pure window rerank: %s", window_selection.best_window.window_model_name)
        test_window_pred, _ = window_selector.refit_predict_window(
            selected_model_name=window_selection.best_window.window_model_name,
            train_candidates=full_train_candidates,
            test_candidates=test_candidates,
            feature_cols=feature_cols,
            target_mode="target_profit",
        )
        rerank_submission = window_selector.make_submission(
            test_frame=full_bundle.test_frame,
            test_candidates=test_candidates,
            window_score=test_window_pred,
            threshold=window_selection.best_window.best_threshold,
            pred_price=refit_price.test_prediction,
            datetime_col=datetime_col,
            gate_probability=test_gate_prob,
        )
        exporter.export_power_submission(rerank_submission, "output_window_rerank.csv")

    if window_selection.best_hybrid is not None:
        logger.info("全量重训 hybrid residual rerank: %s", window_selection.best_hybrid.window_model_name)
        residual_pred, _ = window_selector.refit_predict_window(
            selected_model_name=window_selection.best_hybrid.window_model_name,
            train_candidates=full_train_candidates,
            test_candidates=test_candidates,
            feature_cols=feature_cols,
            target_mode="residual_profit",
        )
        hybrid_score = (
            test_candidates["price_pred_profit"].values.astype(float)
            + float(window_selection.best_hybrid.alpha) * residual_pred
        )
        hybrid_submission = window_selector.make_submission(
            test_frame=full_bundle.test_frame,
            test_candidates=test_candidates,
            window_score=hybrid_score,
            threshold=window_selection.best_hybrid.best_threshold,
            pred_price=refit_price.test_prediction,
            datetime_col=datetime_col,
            gate_probability=test_gate_prob,
        )
        exporter.export_power_submission(hybrid_submission, "output_hybrid_residual.csv")

    # =========================
    # 5. 主提交文件选择
    # =========================
    if window_selection.final_mode == "hybrid_residual":
        if hybrid_submission is None:
            raise RuntimeError("final_mode=hybrid_residual，但 hybrid_submission 未生成。")
        main_submission = hybrid_submission
    elif window_selection.final_mode == "window_rerank":
        if rerank_submission is None:
            raise RuntimeError("final_mode=window_rerank，但 rerank_submission 未生成。")
        main_submission = rerank_submission
    else:
        main_submission = price_only_submission

    exporter.export_power_submission(main_submission, "output.csv")
    logger.info("收益导向管线运行完成。最终提交: outputs/submissions/output.csv")


def run_feature_compare_price_only_pipeline(
    config,
    exporter: ExperimentExporter,
    feature_set_names: list[str],
) -> None:
    """在正式 pipeline 中对多个 compact feature preset 做收益导向选模，并可选生成按天融合提交。"""
    logger = get_logger("profit_pipeline.feature_compare")
    original_feature_set_name = str(get_config(config, "profit_pipeline.feature_set_name", "full"))
    datetime_col = config.data.datetime_col
    nwp_enabled = bool(get_config(config, "nwp.enabled", False))

    logger.info(
        "feature compare 启动: nwp.enabled=%s, feature_sets=%s",
        nwp_enabled,
        feature_set_names,
    )
    if not nwp_enabled:
        logger.info("当前为非气象实验：compact preset 不会包含 NWP 特征。")

    results: dict[str, dict] = {}
    summary_rows: list[dict] = []

    for feature_set_name in feature_set_names:
        config.profit_pipeline.feature_set_name = feature_set_name
        logger.info("运行 feature_set=%s", feature_set_name)

        data_pipeline = DataPipeline(config)
        dataset = data_pipeline.build_validation_dataset()
        log_nwp_dataset_check(logger=logger, config=config, dataset=dataset, name=f"validation_{feature_set_name}")

        cv_datasets = None
        if bool(get_config(config, "profit_pipeline.validation.rolling.enabled", False)):
            cv_datasets = data_pipeline.build_rolling_validation_datasets()
            logger.info("%s rolling validation 折数: %s", feature_set_name, len(cv_datasets))

        price_selector = ProfitPriceSelector(config)
        price_result = price_selector.fit_select(dataset, cv_datasets=cv_datasets)
        best_price = price_result.best

        safe_name = _safe_feature_set_name(feature_set_name)
        exporter.export_dataframe(
            pd.DataFrame([asdict(r) for r in price_result.candidates]),
            "reports",
            f"profit_price_model_selection_{safe_name}.csv",
        )
        if price_result.cv_report is not None:
            exporter.export_dataframe(
                price_result.cv_report,
                "reports",
                f"profit_price_model_selection_cv_detail_{safe_name}.csv",
            )
        exporter.export_json(
            {"feature_set_name": feature_set_name, "best_price_candidate": asdict(best_price)},
            "reports",
            f"best_price_candidate_{safe_name}.json",
        )

        full_bundle = data_pipeline.build_full_train_and_test()
        log_nwp_full_bundle_check(logger=logger, config=config, full_bundle=full_bundle)
        refit_price = price_selector.refit_candidate(
            candidate=best_price,
            bundle=full_bundle,
            save_dir=Path(config.paths.model_dir),
        )

        submission = export_price_and_price_only_submission(
            config=config,
            exporter=exporter,
            test_frame=full_bundle.test_frame,
            test_pred=refit_price.test_prediction,
            threshold=best_price.best_threshold,
            price_filename=f"sklearn_baseline_output_{safe_name}.csv",
            submission_filename=f"output_price_only_{safe_name}.csv",
        )

        results[feature_set_name] = {
            "dataset": dataset,
            "price_result": price_result,
            "best_price": best_price,
            "full_bundle": full_bundle,
            "refit_price": refit_price,
            "submission": submission,
        }
        summary_rows.append(
            {
                "feature_set_name": feature_set_name,
                "feature_count": len(dataset.feature_cols),
                "selected_model": best_price.name,
                "selected_kind": best_price.kind,
                "best_threshold": best_price.best_threshold,
                "mean_daily_profit": best_price.mean_daily_profit,
                "negative_profit_days": best_price.negative_profit_days,
                "trade_days": best_price.trade_days,
                "rmse": best_price.rmse,
                "mae": best_price.mae,
                "stability_score": best_price.stability_score,
                "cv_mean_daily_profit": best_price.cv_mean_daily_profit,
                "cv_std_daily_profit": best_price.cv_std_daily_profit,
                "cv_mean_negative_profit_days": best_price.cv_mean_negative_profit_days,
            }
        )

    exporter.export_dataframe(
        pd.DataFrame(summary_rows).sort_values(
            ["mean_daily_profit", "negative_profit_days"],
            ascending=[False, True],
        ),
        "reports",
        "profit_feature_set_comparison.csv",
    )

    final_submission = None
    selected_feature_set = select_best_feature_set_from_summary(config, summary_rows)
    final_label = selected_feature_set
    day_ensemble_enabled = bool(get_config(config, "profit_pipeline.day_ensemble.enabled", False))
    if day_ensemble_enabled:
        preferred_feature_set = str(
            get_config(config, "profit_pipeline.day_ensemble.preferred_feature_set", feature_set_names[0])
        )
        fallback_feature_set = str(
            get_config(config, "profit_pipeline.day_ensemble.fallback_feature_set", feature_set_names[-1])
        )
        if preferred_feature_set in results and fallback_feature_set in results:
            final_submission, ensemble_summary = build_day_ensemble_submission(
                preferred_name=preferred_feature_set,
                preferred_submission=results[preferred_feature_set]["submission"],
                fallback_name=fallback_feature_set,
                fallback_submission=results[fallback_feature_set]["submission"],
                datetime_col=datetime_col,
                min_predicted_profit_lift_abs=float(
                    get_config(config, "profit_pipeline.day_ensemble.min_predicted_profit_lift_abs", 0.0)
                ),
                min_predicted_profit_lift_ratio=float(
                    get_config(config, "profit_pipeline.day_ensemble.min_predicted_profit_lift_ratio", 1.0)
                ),
            )
            exporter.export_dataframe(
                ensemble_summary,
                "reports",
                "profit_day_ensemble_selection.csv",
            )
            exporter.export_power_submission(final_submission, "output_day_ensemble.csv")
            final_label = f"day_ensemble_{preferred_feature_set}_vs_{fallback_feature_set}"

    if final_submission is None:
        final_submission = results[final_label]["submission"]

    exporter.export_power_submission(final_submission, "output.csv")
    exporter.export_json(
        {
            "selected_feature_set": final_label,
            "candidate_feature_sets": feature_set_names,
            "day_ensemble_enabled": day_ensemble_enabled,
        },
        "reports",
        "final_feature_set_selection.json",
    )
    logger.info("feature compare price-only 管线运行完成。最终提交: outputs/submissions/output.csv")
    config.profit_pipeline.feature_set_name = original_feature_set_name


def build_day_ensemble_submission(
    preferred_name: str,
    preferred_submission: pd.DataFrame,
    fallback_name: str,
    fallback_submission: pd.DataFrame,
    datetime_col: str,
    min_predicted_profit_lift_abs: float = 0.0,
    min_predicted_profit_lift_ratio: float = 1.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """按天在两套 price-only 提交之间做选择，优先保留稳健方案，只在机会足够大时切到激进方案。"""
    preferred_df = preferred_submission.copy()
    fallback_df = fallback_submission.copy()
    preferred_df[datetime_col] = pd.to_datetime(preferred_df[datetime_col])
    fallback_df[datetime_col] = pd.to_datetime(fallback_df[datetime_col])

    preferred_df["date"] = preferred_df[datetime_col].dt.date
    fallback_df["date"] = fallback_df[datetime_col].dt.date

    preferred_daily = (
        preferred_df.groupby("date", as_index=False)["predicted_day_profit"]
        .first()
        .rename(columns={"predicted_day_profit": "preferred_predicted_day_profit"})
    )
    fallback_daily = (
        fallback_df.groupby("date", as_index=False)["predicted_day_profit"]
        .first()
        .rename(columns={"predicted_day_profit": "fallback_predicted_day_profit"})
    )
    selection = pd.merge(preferred_daily, fallback_daily, on="date", how="inner")
    selection["choose_preferred"] = (
        selection["preferred_predicted_day_profit"]
        >= selection["fallback_predicted_day_profit"] * float(min_predicted_profit_lift_ratio)
        + float(min_predicted_profit_lift_abs)
    )
    selection["selected_feature_set"] = selection["choose_preferred"].map(
        {True: preferred_name, False: fallback_name}
    )

    merged = pd.merge(
        preferred_df,
        fallback_df,
        on=[datetime_col, "date"],
        how="inner",
        suffixes=("_preferred", "_fallback"),
    )
    merged = pd.merge(selection[["date", "selected_feature_set"]], merged, on="date", how="inner")

    use_preferred = merged["selected_feature_set"] == preferred_name
    output = pd.DataFrame(
        {
            datetime_col: merged[datetime_col],
            "实时价格": merged["实时价格_preferred"].where(use_preferred, merged["实时价格_fallback"]),
            "power": merged["power_preferred"].where(use_preferred, merged["power_fallback"]),
            "predicted_day_profit": merged["predicted_day_profit_preferred"].where(
                use_preferred,
                merged["predicted_day_profit_fallback"],
            ),
        }
    ).sort_values(datetime_col).reset_index(drop=True)

    return output, selection.sort_values("date").reset_index(drop=True)


def _safe_feature_set_name(name: str) -> str:
    return (
        str(name)
        .replace("/", "_")
        .replace("\\", "_")
        .replace(" ", "_")
    )


def select_best_feature_set_from_summary(config, summary_rows: list[dict]) -> str:
    if not summary_rows:
        raise RuntimeError("feature set comparison 为空，无法选择最终提交。")

    rows = [dict(r) for r in summary_rows]
    rolling_use = bool(get_config(config, "profit_pipeline.validation.rolling.use_for_selection", False))
    guard_enabled = bool(
        get_config(config, "profit_pipeline.validation.rolling.selection_guard.enabled", True)
    )
    max_drop_abs = float(
        get_config(config, "profit_pipeline.validation.rolling.selection_guard.max_main_val_profit_drop_abs", 250.0)
    )
    max_drop_ratio = float(
        get_config(config, "profit_pipeline.validation.rolling.selection_guard.max_main_val_profit_drop_ratio", 0.03)
    )

    profit_sorted = sorted(
        rows,
        key=lambda r: (float(r["mean_daily_profit"]), -int(r["negative_profit_days"])),
        reverse=True,
    )
    profit_best = profit_sorted[0]

    if not rolling_use or not any(r.get("stability_score") is not None for r in rows):
        return str(profit_best["feature_set_name"])

    stability_sorted = sorted(
        rows,
        key=lambda r: (
            -float("inf") if r.get("stability_score") is None else float(r["stability_score"]),
            float(r["mean_daily_profit"]),
            -int(r["negative_profit_days"]),
        ),
        reverse=True,
    )
    stability_best = stability_sorted[0]

    if not guard_enabled:
        return str(stability_best["feature_set_name"])

    profit_gap = float(profit_best["mean_daily_profit"]) - float(stability_best["mean_daily_profit"])
    ratio_gap = profit_gap / (abs(float(profit_best["mean_daily_profit"])) + 1e-6)
    if profit_gap > max_drop_abs or ratio_gap > max_drop_ratio:
        return str(profit_best["feature_set_name"])
    return str(stability_best["feature_set_name"])

def _config_to_list(value, field_name: str) -> list[str]:
    """
    将 YAML 配置项安全转换成 list[str]。

    兼容：
    - list
    - tuple
    - str
    - dict
    - SimpleNamespace

    目的：
    避免 config.yaml 写法稍有变化时，debug 或特征列解析直接崩溃。
    """
    if value is None:
        return []

    if isinstance(value, list):
        return [str(x) for x in value]

    if isinstance(value, tuple):
        return [str(x) for x in value]

    if isinstance(value, str):
        return [value]

    if isinstance(value, dict):
        return [str(k) for k in value.keys()]

    if hasattr(value, "__dict__"):
        return [str(k) for k in vars(value).keys()]

    raise TypeError(
        f"{field_name} 必须是 list / tuple / str / dict / SimpleNamespace，"
        f"但当前类型是 {type(value)}"
    )


def get_configured_nwp_feature_cols(config) -> list[str]:
    """
    返回真正进入模型的 NWP 特征列。

    注意：
    - 不用前缀猜测；
    - 只读取 config.competition_features.nwp_slot_feature_cols；
    - 如果 nwp.enabled=false，则返回空列表；
    - 自动追加 nwp_missing_flag。
    """
    nwp_cfg = getattr(config, "nwp", None)
    nwp_enabled = bool(getattr(nwp_cfg, "enabled", False)) if nwp_cfg is not None else False

    if not nwp_enabled:
        return []

    raw_cols = getattr(
        config.competition_features,
        "nwp_slot_feature_cols",
        [],
    )

    cols = _config_to_list(
        raw_cols,
        "competition_features.nwp_slot_feature_cols",
    )

    cols.append("nwp_missing_flag")

    # 去重，保持顺序
    return list(dict.fromkeys(cols))


def log_nwp_dataset_check(logger, config, dataset, name: str) -> None:
    """
    检查验证阶段 DatasetBundle 中 NWP 特征是否进入模型矩阵。
    """
    nwp_cols = get_configured_nwp_feature_cols(config)

    existing_feature_cols = [c for c in nwp_cols if c in dataset.feature_cols]
    train_existing = [c for c in nwp_cols if c in dataset.X_train.columns]
    valid_existing = [c for c in nwp_cols if c in dataset.X_valid.columns]

    logger.info(
        "[NWP-CHECK] %s feature_cols=%d, configured_nwp_cols=%d, existing_nwp_cols=%d",
        name,
        len(dataset.feature_cols),
        len(nwp_cols),
        len(existing_feature_cols),
    )

    logger.info(
        "[NWP-CHECK] %s configured nwp cols: %s",
        name,
        nwp_cols,
    )

    logger.info(
        "[NWP-CHECK] %s X_train=%s, X_valid=%s, train_nwp_cols=%d, valid_nwp_cols=%d",
        name,
        dataset.X_train.shape,
        dataset.X_valid.shape,
        len(train_existing),
        len(valid_existing),
    )

    missing_in_feature_cols = [c for c in nwp_cols if c not in dataset.feature_cols]
    missing_in_train = [c for c in nwp_cols if c not in dataset.X_train.columns]
    missing_in_valid = [c for c in nwp_cols if c not in dataset.X_valid.columns]

    if missing_in_feature_cols:
        logger.warning(
            "[NWP-CHECK] %s NWP cols missing in feature_cols: %s",
            name,
            missing_in_feature_cols,
        )

    if missing_in_train or missing_in_valid:
        logger.warning(
            "[NWP-CHECK] %s NWP cols missing in matrices: train_missing=%s, valid_missing=%s",
            name,
            missing_in_train,
            missing_in_valid,
        )

    if "nwp_missing_flag" in dataset.train_frame.columns:
        logger.info(
            "[NWP-CHECK] %s train nwp_missing_flag_mean=%.4f",
            name,
            float(dataset.train_frame["nwp_missing_flag"].mean()),
        )

    if "nwp_missing_flag" in dataset.valid_frame.columns:
        logger.info(
            "[NWP-CHECK] %s valid nwp_missing_flag_mean=%.4f",
            name,
            float(dataset.valid_frame["nwp_missing_flag"].mean()),
        )


def log_nwp_full_bundle_check(logger, config, full_bundle) -> None:
    """
    检查全量训练 + 测试阶段 NWP 特征是否进入模型矩阵。
    """
    nwp_cols = get_configured_nwp_feature_cols(config)

    existing_feature_cols = [c for c in nwp_cols if c in full_bundle.feature_cols]
    train_existing = [c for c in nwp_cols if c in full_bundle.X_train.columns]
    test_existing = [c for c in nwp_cols if c in full_bundle.X_test.columns]

    logger.info(
        "[NWP-CHECK] full feature_cols=%d, configured_nwp_cols=%d, existing_nwp_cols=%d",
        len(full_bundle.feature_cols),
        len(nwp_cols),
        len(existing_feature_cols),
    )

    logger.info(
        "[NWP-CHECK] full configured nwp cols: %s",
        nwp_cols,
    )

    logger.info(
        "[NWP-CHECK] full X_train=%s, X_test=%s, train_nwp_cols=%d, test_nwp_cols=%d",
        full_bundle.X_train.shape,
        full_bundle.X_test.shape,
        len(train_existing),
        len(test_existing),
    )

    missing_in_feature_cols = [c for c in nwp_cols if c not in full_bundle.feature_cols]
    missing_in_train = [c for c in nwp_cols if c not in full_bundle.X_train.columns]
    missing_in_test = [c for c in nwp_cols if c not in full_bundle.X_test.columns]

    if missing_in_feature_cols:
        logger.warning(
            "[NWP-CHECK] full NWP cols missing in feature_cols: %s",
            missing_in_feature_cols,
        )

    if missing_in_train or missing_in_test:
        logger.warning(
            "[NWP-CHECK] full NWP cols missing in matrices: train_missing=%s, test_missing=%s",
            missing_in_train,
            missing_in_test,
        )

    if "nwp_missing_flag" in full_bundle.train_frame.columns:
        logger.info(
            "[NWP-CHECK] full train nwp_missing_flag_mean=%.4f",
            float(full_bundle.train_frame["nwp_missing_flag"].mean()),
        )

    if "nwp_missing_flag" in full_bundle.test_frame.columns:
        logger.info(
            "[NWP-CHECK] test nwp_missing_flag_mean=%.4f",
            float(full_bundle.test_frame["nwp_missing_flag"].mean()),
        )

def export_price_and_price_only_submission(
    config,
    exporter: ExperimentExporter,
    test_frame: pd.DataFrame,
    test_pred,
    threshold: float,
    price_filename: str,
    submission_filename: str,
) -> pd.DataFrame:
    """导出预测价格文件，并用 fixed-window price-only 策略生成提交。"""
    datetime_col = config.data.datetime_col
    target_col = config.data.target_col
    prediction_col = config.backtest.prediction_col
    strategy_params = namespace_to_dict(config.backtest.strategy_params) or {}

    price_pred_df = pd.DataFrame({datetime_col: test_frame[datetime_col].values, target_col: test_pred})
    exporter.export_price_prediction_for_submission(price_pred_df, filename=price_filename)

    strategy_input = pd.DataFrame({datetime_col: test_frame[datetime_col].values, prediction_col: test_pred})
    strategy = FixedWindowDailySpreadStrategy(
        datetime_col=datetime_col,
        prediction_col=prediction_col,
        points_per_day=int(strategy_params.get("points_per_day", 96)),
        charge_window_size=int(strategy_params.get("charge_window_size", 8)),
        discharge_window_size=int(strategy_params.get("discharge_window_size", 8)),
        power_abs=int(strategy_params.get("power_abs", 1000)),
        min_predicted_profit=float(threshold),
    )
    submission_df = strategy.generate_actions(strategy_input)
    exporter.export_power_submission(submission_df, filename=submission_filename)
    return submission_df


if __name__ == "__main__":
    main()
