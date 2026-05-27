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
import re
from types import SimpleNamespace

import numpy as np
import pandas as pd

from src.energy_pipeline.config import load_config
from src.energy_pipeline.analysis.calendar_regime_report import build_calendar_regime_reports
from src.energy_pipeline.analysis.feature_selection_report import build_feature_selection_reports
from src.energy_pipeline.data.pipeline import DataPipeline
from src.energy_pipeline.models.registry import ModelRegistry, register_builtin_models
from src.energy_pipeline.optimization.global_similar_day import GlobalSimilarDayStrategy
from src.energy_pipeline.optimization.holiday_template import HolidayTemplateStrategy
from src.energy_pipeline.optimization.strategy import FixedWindowDailySpreadStrategy
from src.energy_pipeline.optimization.threshold_search import search_best_threshold
from src.energy_pipeline.optimization.window_quantile import WindowQuantileSelector
from src.energy_pipeline.optimization.window_rerank import WindowRerankSelector
from src.energy_pipeline.optimization.window_template import WindowTemplateSelector
from src.energy_pipeline.optimization.window_utility import WindowUtilitySelector
from src.energy_pipeline.reporting.exporter import ExperimentExporter
from src.energy_pipeline.training.daily_decision import DailyDecisionGate
from src.energy_pipeline.training.evaluator import Evaluator
from src.energy_pipeline.training.profit_selection import ProfitPriceSelector
from src.energy_pipeline.training.trainer import Trainer
from src.energy_pipeline.training.window_decision import WindowDecisionSelector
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
    export_feature_selection_reports_if_enabled(config, exporter, dataset)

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
    data_pipeline = DataPipeline(config)
    exporter = ExperimentExporter(config)

    datetime_col = config.data.datetime_col
    target_col = config.data.target_col

    logger.info("构建训练/验证数据集...")
    dataset = data_pipeline.build_validation_dataset()
    export_feature_selection_reports_if_enabled(config, exporter, dataset)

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
    if do_window:
        enabled_window_models = [
            getattr(model_cfg, "name", "<unnamed>")
            for model_cfg in getattr(config, "window_models", [])
            if bool(getattr(model_cfg, "enabled", False))
        ]
        if not enabled_window_models:
            raise RuntimeError(
                f"{algorithm} 需要至少启用一个 window_models；否则不会真正训练窗口 rerank。"
            )
        logger.info(
            "window rerank 生效: algorithm=%s, hybrid_residual=%s, window_models=%s",
            algorithm,
            bool(get_config(config, "window_rerank.enable_hybrid_residual", False)),
            enabled_window_models,
        )

    window_selection = None
    train_candidates = None
    valid_candidates = None

    if do_window:
        # =========================
        # 2. v3/v3.1: 构造验证阶段 top-k 候选并训练 reranker
        # =========================
        logger.info("生成验证阶段 train/valid top-k window candidates...")
        window_selector = WindowRerankSelector(config)
        if bool(get_config(config, "window_rerank.use_oof_train_candidates", True)):
            logger.info("使用 OOF 价格预测生成 train window candidates，降低 rerank 训练分布偏差...")
            train_price_for_window = price_selector.predict_oof_candidate(best_price, dataset)
        else:
            logger.info("使用 in-sample 价格预测生成 train window candidates。")
            train_price_for_window = price_result.train_predictions[best_price.name]

        aux_window_models = get_window_aux_price_model_names(config)
        aux_train_predictions: dict[str, np.ndarray] = {}
        aux_valid_predictions: dict[str, np.ndarray] = {}
        if aux_window_models:
            logger.info("构建深度模型窗口辅助信号: %s", aux_window_models)
            use_aux_oof = bool(get_config(config, "window_rerank.deep_window_signals.use_oof_train_predictions", True))
            aux_oof_mode = str(get_config(config, "window_rerank.deep_window_signals.oof_mode", "expanding")).lower()
            for model_name in aux_window_models:
                if model_name not in price_result.valid_predictions:
                    raise KeyError(f"deep_window_signals 模型未产生验证预测: {model_name}")
                aux_valid_predictions[model_name] = price_result.valid_predictions[model_name]
                if use_aux_oof:
                    if aux_oof_mode == "expanding":
                        aux_train_predictions[model_name] = price_selector.predict_expanding_oof_model(model_name, dataset)
                    elif aux_oof_mode == "blocked":
                        aux_train_predictions[model_name] = price_selector.predict_oof_model(model_name, dataset)
                    else:
                        raise ValueError(f"未知 deep_window_signals.oof_mode: {aux_oof_mode}")
                else:
                    if model_name not in price_result.train_predictions:
                        raise KeyError(f"deep_window_signals 模型未产生训练预测: {model_name}")
                    aux_train_predictions[model_name] = price_result.train_predictions[model_name]

        train_frame_for_window = add_price_disagreement_context(
            dataset.train_frame,
            price_result.train_predictions,
            best_price.model_names,
            datetime_col,
        )
        train_frame_for_window = add_aux_price_signal_context(
            train_frame_for_window,
            aux_train_predictions,
            aux_window_models,
            datetime_col,
        )
        valid_frame_for_window = add_price_disagreement_context(
            dataset.valid_frame,
            price_result.valid_predictions,
            best_price.model_names,
            datetime_col,
        )
        valid_frame_for_window = add_aux_price_signal_context(
            valid_frame_for_window,
            aux_valid_predictions,
            aux_window_models,
            datetime_col,
        )
        train_candidates = window_selector.build_candidates(
            frame=train_frame_for_window,
            pred_price=train_price_for_window,
            datetime_col=datetime_col,
            target_col=target_col,
        )
        valid_candidates = window_selector.build_candidates(
            frame=valid_frame_for_window,
            pred_price=price_result.valid_predictions[best_price.name],
            datetime_col=datetime_col,
            target_col=target_col,
        )

        exporter.export_dataframe(
            compact_window_candidate_report(config, train_candidates, sample_kind="train"),
            "reports",
            "window_train_candidates_sample.csv",
        )
        exporter.export_dataframe(
            compact_window_candidate_report(config, valid_candidates, sample_kind="valid"),
            "reports",
            "window_valid_candidates.csv",
        )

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

    logger.info("全量重训价格 backbone...")
    refit_price = price_selector.refit_candidate(
        candidate=best_price,
        bundle=full_bundle,
        save_dir=Path(config.paths.model_dir),
    )

    daily_decision_enabled = bool(get_config(config, "daily_decision.enabled", False))
    window_decision_enabled = bool(get_config(config, "window_decision.enabled", False))
    window_utility_enabled = bool(get_config(config, "window_utility.enabled", False))
    window_utility_apply_to_main = window_utility_enabled and bool(
        get_config(config, "window_utility.apply_to_main", False)
    )
    window_quantile_enabled = bool(get_config(config, "window_quantile.enabled", False))
    window_quantile_apply_to_main = window_quantile_enabled and bool(
        get_config(config, "window_quantile.apply_to_main", False)
    )
    window_template_enabled = bool(get_config(config, "window_template.enabled", False))
    window_template_apply_to_main = window_template_enabled and bool(
        get_config(config, "window_template.apply_to_main", False)
    )
    holiday_template_enabled = bool(get_config(config, "holiday_template_strategy.enabled", False))
    global_similar_day_enabled = bool(get_config(config, "global_similar_day.enabled", False))
    global_similar_day_apply_to_main = global_similar_day_enabled and bool(
        get_config(config, "global_similar_day.apply_to_main", False)
    )
    holiday_template_apply_to_main = holiday_template_enabled and bool(
        get_config(config, "holiday_template_strategy.apply_to_main", True)
    )
    if daily_decision_enabled and window_decision_enabled:
        raise ValueError("daily_decision 与 window_decision 不应同时启用；请一次只跑一个策略层实验。")
    if window_utility_enabled and do_window:
        raise ValueError("window_utility 当前只支持 v2_price_only；请关闭 v3/v3.1 后再运行 WU-A。")
    if window_quantile_enabled and do_window:
        raise ValueError("window_quantile 当前只支持 v2_price_only；请关闭 v3/v3.1 后再运行 WQ-A。")
    if window_template_enabled and do_window:
        raise ValueError("window_template 当前只支持 v2_price_only；请关闭 v3/v3.1 后再运行 TEMPLATE-A。")
    enabled_window_experiments = [
        name
        for name, enabled in [
            ("window_utility", window_utility_enabled),
            ("window_quantile", window_quantile_enabled),
            ("window_template", window_template_enabled),
        ]
        if enabled
    ]
    if len(enabled_window_experiments) > 1:
        raise ValueError(f"窗口策略层实验一次只跑一个，当前同时启用: {enabled_window_experiments}")
    if window_utility_apply_to_main and (
        daily_decision_enabled
        or window_decision_enabled
        or window_quantile_apply_to_main
        or window_template_apply_to_main
        or holiday_template_apply_to_main
        or global_similar_day_apply_to_main
    ):
        raise ValueError("window_utility.apply_to_main=true 时不应与其他会改写 output.csv 的策略层同时启用。")
    if window_quantile_apply_to_main and (
        daily_decision_enabled
        or window_decision_enabled
        or window_template_apply_to_main
        or holiday_template_apply_to_main
        or global_similar_day_apply_to_main
    ):
        raise ValueError("window_quantile.apply_to_main=true 时不应与其他会改写 output.csv 的策略层同时启用。")
    if window_template_apply_to_main and (
        daily_decision_enabled
        or window_decision_enabled
        or holiday_template_apply_to_main
        or global_similar_day_apply_to_main
    ):
        raise ValueError("window_template.apply_to_main=true 时不应与其他会改写 output.csv 的策略层同时启用。")
    if holiday_template_enabled and (daily_decision_enabled or window_decision_enabled or do_window):
        raise ValueError("holiday_template_strategy 当前只支持 v2_price_only，且不应与 daily/window 决策层同时启用。")
    if global_similar_day_apply_to_main and (daily_decision_enabled or window_decision_enabled or do_window or holiday_template_enabled):
        raise ValueError("global_similar_day.apply_to_main=true 时不应与 daily/window/holiday/v3 策略层同时启用。")

    price_only_submission = export_price_and_price_only_submission(
        config=config,
        exporter=exporter,
        test_frame=full_bundle.test_frame,
        test_pred=refit_price.test_prediction,
        threshold=best_price.best_threshold,
        price_filename="sklearn_baseline_output.csv",
        submission_filename=(
            "output_price_only.csv"
            if (
                do_window
                or daily_decision_enabled
                or window_decision_enabled
                or window_utility_apply_to_main
                or window_quantile_apply_to_main
                or window_template_apply_to_main
                or holiday_template_apply_to_main
                or global_similar_day_apply_to_main
            )
            else "output.csv"
        ),
    )
    export_calendar_regime_reports_if_enabled(
        config=config,
        exporter=exporter,
        dataset=dataset,
        valid_price_pred=price_result.valid_predictions[best_price.name],
        full_bundle=full_bundle,
        test_price_pred=refit_price.test_prediction,
        price_threshold=float(best_price.best_threshold),
        candidate_name=best_price.name,
    )

    if daily_decision_enabled and do_window:
        logger.warning("daily_decision 当前只接入 v2_price_only；v3/v3.1 模式下暂不改写最终提交。")
    elif daily_decision_enabled:
        logger.info("运行 e16 daily_decision trade gate...")
        use_oof_price = bool(get_config(config, "daily_decision.use_oof_train_price_predictions", True))
        if use_oof_price:
            logger.info("daily_decision 使用 OOF 价格预测构造训练日级诊断，避免 in-sample gate 过拟合。")
            decision_train_price = price_selector.predict_oof_candidate(best_price, dataset)
            full_oof_bundle = SimpleNamespace(
                train_frame=full_bundle.train_frame,
                X_train=full_bundle.X_train,
                y_train=full_bundle.y_train,
                datetime_col=datetime_col,
            )
            decision_full_train_price = price_selector.predict_oof_candidate(best_price, full_oof_bundle)
        else:
            logger.info("daily_decision 使用 in-sample 价格预测构造训练日级诊断。")
            decision_train_price = price_result.train_predictions[best_price.name]
            decision_full_train_price = refit_price.train_prediction

        daily_decision_result = DailyDecisionGate(config).fit_select_apply(
            dataset=dataset,
            train_price_pred=decision_train_price,
            valid_price_pred=price_result.valid_predictions[best_price.name],
            full_bundle=full_bundle,
            full_train_price_pred=decision_full_train_price,
            test_price_pred=refit_price.test_prediction,
            price_threshold=best_price.best_threshold,
            price_only_submission=price_only_submission,
        )
        exporter.export_dataframe(
            daily_decision_result.train_labels,
            "reports",
            "daily_decision_train_labels.csv",
        )
        exporter.export_dataframe(
            daily_decision_result.valid_predictions,
            "reports",
            "daily_decision_valid_predictions.csv",
        )
        exporter.export_dataframe(
            daily_decision_result.test_predictions,
            "reports",
            "daily_decision_test_predictions.csv",
        )
        exporter.export_dataframe(
            daily_decision_result.threshold_report,
            "reports",
            "daily_decision_threshold_search.csv",
        )
        exporter.export_json(
            daily_decision_result.summary,
            "reports",
            "daily_decision_summary.json",
        )
        exporter.export_power_submission(daily_decision_result.candidate_submission, "output_daily_decision_gate.csv")
        exporter.export_power_submission(daily_decision_result.final_submission, "output.csv")
        logger.info(
            "daily_decision 完成: applied_to_main=%s, best_th=%.3f, selected_th=%s",
            daily_decision_result.applied_to_main,
            daily_decision_result.best_threshold,
            daily_decision_result.selected_threshold,
        )

    if window_decision_enabled and do_window:
        logger.warning("window_decision 当前只接入 v2_price_only；v3/v3.1 模式下暂不改写最终提交。")
    elif window_decision_enabled:
        window_experiment = str(get_config(config, "window_decision.experiment", "window_decision"))
        logger.info("运行 %s window_decision candidate classifier...", window_experiment)
        use_oof_price = bool(get_config(config, "window_decision.candidates.use_oof_train_candidates", True))
        if use_oof_price:
            logger.info("window_decision 使用 OOF 价格预测构造训练候选，避免候选分类器学习 in-sample 价格曲线。")
            decision_train_price = price_selector.predict_oof_candidate(best_price, dataset)
            full_oof_bundle = SimpleNamespace(
                train_frame=full_bundle.train_frame,
                X_train=full_bundle.X_train,
                y_train=full_bundle.y_train,
                datetime_col=datetime_col,
            )
            decision_full_train_price = price_selector.predict_oof_candidate(best_price, full_oof_bundle)
        else:
            logger.info("window_decision 使用 in-sample 价格预测构造训练候选。")
            decision_train_price = price_result.train_predictions[best_price.name]
            decision_full_train_price = refit_price.train_prediction

        window_decision_result = WindowDecisionSelector(config).fit_select_apply(
            dataset=dataset,
            train_price_pred=decision_train_price,
            valid_price_pred=price_result.valid_predictions[best_price.name],
            full_bundle=full_bundle,
            full_train_price_pred=decision_full_train_price,
            test_price_pred=refit_price.test_prediction,
            price_threshold=best_price.best_threshold,
            price_only_submission=price_only_submission,
            base_valid_mean_daily_profit=best_price.mean_daily_profit,
            base_valid_trade_days=best_price.trade_days,
            base_valid_negative_days=best_price.negative_profit_days,
        )
        exporter.export_dataframe(
            window_decision_result.train_candidates,
            "reports",
            "window_decision_train_candidates.csv",
        )
        exporter.export_dataframe(
            window_decision_result.valid_candidates,
            "reports",
            "window_decision_valid_candidates.csv",
        )
        exporter.export_dataframe(
            window_decision_result.test_candidates,
            "reports",
            "window_decision_test_candidates.csv",
        )
        exporter.export_dataframe(
            window_decision_result.selection_report,
            "reports",
            "window_decision_selection.csv",
        )
        exporter.export_json(
            window_decision_result.summary,
            "reports",
            "window_decision_summary.json",
        )
        exporter.export_power_submission(window_decision_result.candidate_submission, "output_window_decision.csv")
        exporter.export_power_submission(window_decision_result.final_submission, "output.csv")
        logger.info(
            "window_decision 完成: applied_to_main=%s, best_alpha=%.3f, selected_alpha=%s",
            window_decision_result.applied_to_main,
            window_decision_result.best_alpha,
            window_decision_result.selected_alpha,
        )

    if window_utility_enabled:
        experiment = str(get_config(config, "window_utility.experiment", "WU-A"))
        logger.info("运行 %s window_utility 窗口均值/排序策略实验...", experiment)
        utility_result = WindowUtilitySelector(config).fit_select_apply(
            dataset=dataset,
            full_bundle=full_bundle,
            valid_price_pred=price_result.valid_predictions[best_price.name],
            full_train_price_pred=refit_price.train_prediction,
            test_price_pred=refit_price.test_prediction,
            price_threshold=best_price.best_threshold,
            base_candidate_name=best_price.name,
        )
        exporter.export_dataframe(
            utility_result.validation_summary,
            "reports",
            "window_utility_validation_summary.csv",
        )
        exporter.export_dataframe(
            utility_result.valid_daily,
            "reports",
            "window_utility_valid_daily.csv",
        )
        exporter.export_dataframe(
            utility_result.test_daily,
            "reports",
            "window_utility_test_daily.csv",
        )
        exporter.export_json(
            utility_result.summary,
            "reports",
            "window_utility_summary.json",
        )
        for filename, submission in utility_result.submissions.items():
            exporter.export_power_submission(submission, filename)
        if window_utility_apply_to_main:
            best_filename = utility_result.summary["exported_files"][0] if utility_result.summary["exported_files"] else ""
            if not best_filename:
                raise RuntimeError("window_utility.apply_to_main=true，但没有生成候选提交。")
            exporter.export_power_submission(utility_result.submissions[best_filename], "output.csv")
        logger.info(
            "window_utility 完成: best=%s, delta_vs_base=%.3f, exported=%s",
            utility_result.summary["best_method"],
            utility_result.summary["best_delta_vs_base"],
            utility_result.summary["exported_files"],
        )

    if window_quantile_enabled:
        experiment = str(get_config(config, "window_quantile.experiment", "WQ-A"))
        logger.info("运行 %s window_quantile 充电低分位/放电高分位策略实验...", experiment)
        quantile_result = WindowQuantileSelector(config).fit_select_apply(
            dataset=dataset,
            full_bundle=full_bundle,
            valid_price_pred=price_result.valid_predictions[best_price.name],
            full_train_price_pred=refit_price.train_prediction,
            test_price_pred=refit_price.test_prediction,
            price_threshold=best_price.best_threshold,
            base_candidate_name=best_price.name,
        )
        exporter.export_dataframe(
            quantile_result.validation_summary,
            "reports",
            "window_quantile_validation_summary.csv",
        )
        exporter.export_dataframe(
            quantile_result.valid_daily,
            "reports",
            "window_quantile_valid_daily.csv",
        )
        exporter.export_dataframe(
            quantile_result.test_daily,
            "reports",
            "window_quantile_test_daily.csv",
        )
        exporter.export_json(
            quantile_result.summary,
            "reports",
            "window_quantile_summary.json",
        )
        for filename, submission in quantile_result.submissions.items():
            exporter.export_power_submission(submission, filename)
        if window_quantile_apply_to_main:
            best_filename = (
                quantile_result.summary["exported_files"][0]
                if quantile_result.summary["exported_files"]
                else ""
            )
            if not best_filename:
                raise RuntimeError("window_quantile.apply_to_main=true，但没有生成候选提交。")
            exporter.export_power_submission(quantile_result.submissions[best_filename], "output.csv")
        logger.info(
            "window_quantile 完成: best=%s, delta_vs_base=%.3f, exported=%s",
            quantile_result.summary["best_method"],
            quantile_result.summary["best_delta_vs_base"],
            quantile_result.summary["exported_files"],
        )

    if window_template_enabled:
        experiment = str(get_config(config, "window_template.experiment", "TEMPLATE-A"))
        logger.info("运行 %s window_template oracle 窗口模板约束实验...", experiment)
        template_result = WindowTemplateSelector(config).fit_select_apply(
            dataset=dataset,
            full_bundle=full_bundle,
            valid_price_pred=price_result.valid_predictions[best_price.name],
            test_price_pred=refit_price.test_prediction,
            price_threshold=best_price.best_threshold,
            base_candidate_name=best_price.name,
        )
        exporter.export_dataframe(
            template_result.validation_summary,
            "reports",
            "window_template_validation_summary.csv",
        )
        exporter.export_dataframe(
            template_result.template_pool,
            "reports",
            "window_template_pool.csv",
        )
        exporter.export_dataframe(
            template_result.template_train_daily,
            "reports",
            "window_template_train_daily.csv",
        )
        exporter.export_dataframe(
            template_result.valid_daily,
            "reports",
            "window_template_valid_daily.csv",
        )
        exporter.export_dataframe(
            template_result.test_daily,
            "reports",
            "window_template_test_daily.csv",
        )
        exporter.export_json(
            template_result.summary,
            "reports",
            "window_template_summary.json",
        )
        for filename, submission in template_result.submissions.items():
            exporter.export_power_submission(submission, filename)
        if window_template_apply_to_main:
            best_filename = (
                template_result.summary["exported_files"][0]
                if template_result.summary["exported_files"]
                else ""
            )
            if not best_filename:
                raise RuntimeError("window_template.apply_to_main=true，但没有生成候选提交。")
            exporter.export_power_submission(template_result.submissions[best_filename], "output.csv")
        logger.info(
            "window_template 完成: best=%s, delta_vs_base=%.3f, exported=%s",
            template_result.summary["best_method"],
            template_result.summary["best_delta_vs_base"],
            template_result.summary["exported_files"],
        )

    if holiday_template_enabled:
        holiday_experiment = str(get_config(config, "holiday_template_strategy.experiment", "HOL-T-A"))
        logger.info("运行 %s holiday_template_strategy，按历史节假日真实价格覆盖测试节假日 power...", holiday_experiment)
        holiday_result = HolidayTemplateStrategy(config).fit_apply(
            train_frame=full_bundle.train_frame,
            base_submission=price_only_submission,
            test_frame=full_bundle.test_frame,
        )
        exporter.export_dataframe(
            holiday_result.segment_report,
            "reports",
            "holiday_template_segment_report.csv",
        )
        exporter.export_dataframe(
            holiday_result.day_report,
            "reports",
            "holiday_template_day_report.csv",
        )
        if holiday_result.candidate_report is not None:
            exporter.export_dataframe(
                holiday_result.candidate_report,
                "reports",
                "holiday_similarity_candidate_report.csv",
            )
        exporter.export_json(
            holiday_result.summary,
            "reports",
            "holiday_template_summary.json",
        )
        holiday_output_filename = str(
            get_config(config, "holiday_template_strategy.output_filename", "output_holiday_template.csv")
        )
        exporter.export_power_submission(holiday_result.submission, holiday_output_filename)
        if holiday_template_apply_to_main:
            exporter.export_power_submission(holiday_result.submission, "output.csv")
        logger.info(
            "holiday_template_strategy 完成: overridden_days=%s, changed_power_rows=%s, apply_to_main=%s",
            holiday_result.summary["overridden_days"],
            holiday_result.summary["changed_power_rows"],
            holiday_result.summary["apply_to_main"],
        )

    if global_similar_day_enabled:
        experiment = str(get_config(config, "global_similar_day.experiment", "GSD-A"))
        logger.info("运行 %s global_similar_day，相似日只生成候选窗口和置信度信号...", experiment)
        global_result = GlobalSimilarDayStrategy(config).fit_generate(
            train_frame=full_bundle.train_frame,
            test_frame=full_bundle.test_frame,
            base_submission=price_only_submission,
        )
        exporter.export_dataframe(
            global_result.daily_signals,
            "reports",
            "global_similar_day_daily_signals.csv",
        )
        exporter.export_dataframe(
            global_result.candidate_report,
            "reports",
            "global_similar_day_candidates.csv",
        )
        exporter.export_dataframe(
            global_result.gate_report,
            "reports",
            "global_similar_day_gate_report.csv",
        )
        exporter.export_dataframe(
            global_result.confidence_report,
            "reports",
            "global_similar_day_confidence_report.csv",
        )
        if global_result.risk_gate_report is not None and not global_result.risk_gate_report.empty:
            exporter.export_dataframe(
                global_result.risk_gate_report,
                "reports",
                "global_similar_day_risk_gate_report.csv",
            )
        if global_result.profile_blend_report is not None and not global_result.profile_blend_report.empty:
            exporter.export_dataframe(
                global_result.profile_blend_report,
                "reports",
                "global_similar_day_profile_blend_report.csv",
            )
        exporter.export_json(
            global_result.summary,
            "reports",
            "global_similar_day_summary.json",
        )
        if global_result.candidate_submissions:
            for output_filename, submission in global_result.candidate_submissions.items():
                exporter.export_power_submission(submission, output_filename)
        if global_result.candidate_submission is not None:
            output_filename = str(
                get_config(config, "global_similar_day.output_filename", "output_global_similar_day.csv")
            )
            exporter.export_power_submission(global_result.candidate_submission, output_filename)
            if global_similar_day_apply_to_main:
                exporter.export_power_submission(global_result.candidate_submission, "output.csv")
        logger.info(
            "global_similar_day 完成: test_days=%s, candidate_rows=%s, replace_days=%s, apply_to_main=%s",
            global_result.summary["test_days"],
            global_result.summary["candidate_rows"],
            global_result.summary["replace_days"],
            global_result.summary["apply_to_main"],
        )

    strategy_exports = run_strategy_experiment_exports(
        config=config,
        exporter=exporter,
        price_selector=price_selector,
        price_result=price_result,
        full_bundle=full_bundle,
        best_price=best_price,
        best_refit=refit_price,
        best_submission=price_only_submission,
        logger=logger,
    )
    if strategy_exports:
        logger.info("策略层实验导出完成: %s 个 backbone", len(strategy_exports))

    if not do_window:
        logger.info("v2_price_only 管线运行完成。")
        return

    assert window_selection is not None
    window_selector = WindowRerankSelector(config)

    # =========================
    # 4. 全量候选 + full/test rerank 推理
    # =========================
    logger.info("生成全量训练集与测试集 top-k window candidates...")
    aux_window_models = get_window_aux_price_model_names(config)
    aux_full_train_predictions: dict[str, np.ndarray] = {}
    aux_test_predictions: dict[str, np.ndarray] = {}
    if aux_window_models:
        logger.info("全量重训深度模型窗口辅助信号: %s", aux_window_models)
        aux_full_train_predictions, aux_test_predictions = fit_predict_aux_price_models(
            config=config,
            model_names=aux_window_models,
            full_bundle=full_bundle,
            logger=logger,
        )

    full_train_frame_for_window = add_price_disagreement_context(
        full_bundle.train_frame,
        refit_price.component_train_predictions,
        best_price.model_names,
        datetime_col,
    )
    full_train_frame_for_window = add_aux_price_signal_context(
        full_train_frame_for_window,
        aux_full_train_predictions,
        aux_window_models,
        datetime_col,
    )
    test_frame_for_window = add_price_disagreement_context(
        full_bundle.test_frame,
        refit_price.component_test_predictions,
        best_price.model_names,
        datetime_col,
    )
    test_frame_for_window = add_aux_price_signal_context(
        test_frame_for_window,
        aux_test_predictions,
        aux_window_models,
        datetime_col,
    )
    full_train_candidates = window_selector.build_candidates(
        frame=full_train_frame_for_window,
        pred_price=refit_price.train_prediction,
        datetime_col=datetime_col,
        target_col=target_col,
    )
    test_candidates = window_selector.build_candidates(
        frame=test_frame_for_window,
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
            day_risk_threshold=window_selection.best_window.day_risk_threshold,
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
            day_risk_threshold=window_selection.best_hybrid.day_risk_threshold,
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


def export_feature_selection_reports_if_enabled(config, exporter: ExperimentExporter, dataset) -> None:
    """导出静态特征筛选报告，不改变训练矩阵。

    这是特征精简阶段的第一步：先观察缺失率、近零方差、训练/验证漂移、目标相关性
    和高相关冗余对，再用 YAML allowlist/blocklist/topK 做可复现实验。报告本身不
    训练模型，也不决定删哪些特征。
    """
    if not bool(get_config(config, "feature_selection.report.enabled", False)):
        return
    X_train_raw = dataset.train_frame[dataset.feature_cols].replace([np.inf, -np.inf], np.nan)
    X_valid_raw = dataset.valid_frame[dataset.feature_cols].replace([np.inf, -np.inf], np.nan)
    reports = build_feature_selection_reports(
        X_train=X_train_raw,
        y_train=dataset.y_train,
        X_valid=X_valid_raw,
        y_valid=dataset.y_valid,
        config=config,
    )
    exporter.export_dataframe(reports.quality, "reports", "feature_quality_report.csv")
    exporter.export_dataframe(reports.correlations, "reports", "feature_correlation_report.csv")
    exporter.export_dataframe(reports.group_summary, "reports", "feature_group_summary.csv")


def export_calendar_regime_reports_if_enabled(
    config,
    exporter: ExperimentExporter,
    dataset,
    valid_price_pred,
    full_bundle,
    test_price_pred,
    price_threshold: float,
    candidate_name: str,
) -> None:
    """导出 CAL-A 日期 regime 诊断报告，不改变提交文件。

    CAL-A 只使用日期可推导字段，例如 month/dayofweek/month_start。
    它不引入官方节假日表，也不训练模型，目标是在进入日级 gate 前先判断
    052 price-only 的收益和 regret 是否存在明显日期分层。
    """
    if not bool(get_config(config, "calendar_regime.enabled", False)):
        return
    reports = build_calendar_regime_reports(
        config=config,
        valid_frame=dataset.valid_frame,
        valid_price_pred=valid_price_pred,
        test_frame=full_bundle.test_frame,
        test_price_pred=test_price_pred,
        price_threshold=float(price_threshold),
        candidate_name=str(candidate_name),
    )
    exporter.export_dataframe(reports.valid_daily, "reports", "calendar_regime_valid_daily.csv")
    exporter.export_dataframe(reports.valid_group_report, "reports", "calendar_regime_valid_group_report.csv")
    exporter.export_dataframe(reports.test_daily, "reports", "calendar_regime_test_daily.csv")
    exporter.export_dataframe(reports.test_group_profile, "reports", "calendar_regime_test_group_profile.csv")
    exporter.export_json(reports.summary, "reports", "calendar_regime_summary.json")


def run_strategy_experiment_exports(
    config,
    exporter: ExperimentExporter,
    price_selector: ProfitPriceSelector,
    price_result,
    full_bundle,
    best_price,
    best_refit,
    best_submission: pd.DataFrame,
    logger,
) -> dict[str, dict[str, pd.DataFrame]]:
    """导出 A/B/C 策略层实验产物。

    这个阶段只在 `strategy_experiments.enabled=true` 时运行，默认不改变主提交
    `output.csv`。目标是把 18_5500 策略分析中的前三类实验工程化：

    A. 多 backbone price-only 提交：同一份 full train/test 下导出多个价格候选；
    B. top-percent trade filter：只保留高置信交易日，其余日期 power 置零；
    C. day-level ensemble：每天在多个 backbone 策略之间选择置信度最高的一份。

    所有产物都通过 ExperimentExporter 进入 experiment 目录，便于线上分数回填。
    """
    if not bool(get_config(config, "strategy_experiments.enabled", False)):
        return {}

    candidate_list = select_strategy_experiment_candidates(config, price_result.candidates, best_price)
    if not candidate_list:
        logger.warning("strategy_experiments 已启用，但没有可导出的候选。")
        return {}

    logger.info("运行策略层 A/B/C 实验导出，候选数=%s", len(candidate_list))
    exported: dict[str, dict[str, pd.DataFrame]] = {}

    for candidate in candidate_list:
        safe_name = safe_filename(candidate.name)
        if candidate.name == best_price.name:
            test_pred = np.asarray(best_refit.test_prediction, dtype=float)
            submission = best_submission.copy()
        else:
            logger.info("策略实验全量重训候选: %s", candidate.name)
            refit = price_selector.refit_candidate(
                candidate=candidate,
                bundle=full_bundle,
                save_dir=None,
            )
            test_pred = np.asarray(refit.test_prediction, dtype=float)
            submission = build_price_only_submission(
                config=config,
                test_frame=full_bundle.test_frame,
                test_pred=test_pred,
                threshold=float(candidate.best_threshold),
            )

        if bool(get_config(config, "strategy_experiments.multi_backbone.export_submissions", True)):
            exporter.export_power_submission(submission, f"output_backbone_{safe_name}.csv")

        diagnostics = build_daily_strategy_diagnostics(
            config=config,
            test_frame=full_bundle.test_frame,
            test_pred=test_pred,
            threshold=float(candidate.best_threshold),
            candidate_name=candidate.name,
        )
        exporter.export_dataframe(diagnostics, "reports", f"strategy_daily_{safe_name}.csv")

        exported[candidate.name] = {
            "submission": submission,
            "diagnostics": diagnostics,
        }

    if bool(get_config(config, "strategy_experiments.top_percent.enabled", False)):
        export_top_percent_variants(config, exporter, exported)

    if bool(get_config(config, "strategy_experiments.day_ensemble.enabled", False)):
        export_day_ensemble_variants(config, exporter, exported)

    summary = build_strategy_experiment_summary(exported)
    exporter.export_dataframe(summary, "reports", "strategy_experiment_summary.csv")
    return exported


def select_strategy_experiment_candidates(config, candidates: list, best_price) -> list:
    """按配置选择 A/C 实验要导出的 price backbone 候选。"""
    by_name = {candidate.name: candidate for candidate in candidates}
    selected = []
    seen = set()

    if bool(get_config(config, "strategy_experiments.multi_backbone.include_best", True)):
        selected.append(best_price)
        seen.add(best_price.name)

    for name in list(get_config(config, "strategy_experiments.multi_backbone.names", [])):
        if name in by_name and name not in seen:
            selected.append(by_name[name])
            seen.add(name)

    if bool(get_config(config, "strategy_experiments.multi_backbone.include_profit_tie_candidates", False)):
        for candidate in select_profit_tie_candidates(config, candidates, best_price):
            if candidate.name not in seen:
                selected.append(candidate)
                seen.add(candidate.name)

    top_k = int(get_config(config, "strategy_experiments.multi_backbone.top_k", 0))
    if top_k > 0:
        for candidate in candidates[:top_k]:
            if candidate.name not in seen:
                selected.append(candidate)
                seen.add(candidate.name)

    return selected


def select_profit_tie_candidates(config, candidates: list, best_price) -> list:
    """返回与 best_price 验证收益近似打平的候选。

    该函数用于策略导出，不改变主 `output.csv` 的选择。它复用
    profit_selection.tie_break 的容忍区间，让接近候选进入 experiment 目录，
    后续可以结合线上提交次数决定是否提交。
    """
    top_profit = max(float(candidate.mean_daily_profit) for candidate in candidates)
    tol_abs = float(get_config(config, "profit_pipeline.price_selection.tie_break.profit_tie_tolerance_abs", 0.0))
    tol_ratio = float(get_config(config, "profit_pipeline.price_selection.tie_break.profit_tie_tolerance_ratio", 0.0))
    tolerance = max(0.0, tol_abs, abs(top_profit) * max(0.0, tol_ratio))
    if tolerance <= 0:
        return []

    return [
        candidate
        for candidate in candidates
        if top_profit - float(candidate.mean_daily_profit) <= tolerance
    ]


def build_price_only_submission(config, test_frame: pd.DataFrame, test_pred, threshold: float) -> pd.DataFrame:
    """生成 price-only 策略明细，不做文件导出。"""
    datetime_col = config.data.datetime_col
    prediction_col = config.backtest.prediction_col
    strategy_params = namespace_to_dict(config.backtest.strategy_params) or {}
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
    return strategy.generate_actions(strategy_input)


def build_daily_strategy_diagnostics(
    config,
    test_frame: pd.DataFrame,
    test_pred,
    threshold: float,
    candidate_name: str,
) -> pd.DataFrame:
    """计算测试集每一天的策略置信度诊断。

    这些诊断不使用真实价格，可直接用于提交阶段：
    - predicted_day_profit: 该模型预测曲线下的最优窗口收益；
    - top2_margin: 最优窗口和次优窗口的预测收益差；
    - margin_ratio: margin / abs(predicted_day_profit)；
    - confidence_score: top-percent filter 和 day ensemble 使用的默认置信度。
    """
    datetime_col = config.data.datetime_col
    strategy_params = namespace_to_dict(config.backtest.strategy_params) or {}
    points_per_day = int(strategy_params.get("points_per_day", 96))
    charge_window_size = int(strategy_params.get("charge_window_size", 8))
    discharge_window_size = int(strategy_params.get("discharge_window_size", 8))
    power_abs = int(strategy_params.get("power_abs", 1000))

    tmp = pd.DataFrame({datetime_col: pd.to_datetime(test_frame[datetime_col].values), "pred_price": test_pred})
    tmp = tmp.sort_values(datetime_col).reset_index(drop=True)
    tmp["date"] = tmp[datetime_col].dt.date

    records = []
    for date, group in tmp.groupby("date", sort=True):
        prices = group["pred_price"].to_numpy(dtype=float)
        if len(prices) != points_per_day:
            continue

        window_df = enumerate_daily_window_profits(
            prices=prices,
            points_per_day=points_per_day,
            charge_window_size=charge_window_size,
            discharge_window_size=discharge_window_size,
            power_abs=power_abs,
        )
        if len(window_df) == 0:
            continue
        best = window_df.iloc[0]
        second_profit = float(window_df.iloc[1]["predicted_profit"]) if len(window_df) > 1 else 0.0
        best_profit = float(best["predicted_profit"])
        margin = best_profit - second_profit
        margin_ratio = margin / (abs(best_profit) + 1e-6)
        should_trade = best_profit > float(threshold)
        confidence_score = best_profit * max(margin_ratio, 0.0) if should_trade else 0.0

        records.append(
            {
                "candidate_name": candidate_name,
                "date": date,
                "predicted_day_profit": best_profit,
                "second_best_profit": second_profit,
                "top2_margin": margin,
                "margin_ratio": margin_ratio,
                "confidence_score": confidence_score,
                "threshold": float(threshold),
                "should_trade_by_threshold": bool(should_trade),
                "best_charge_start": int(best["tc"]),
                "best_discharge_start": int(best["td"]),
                "mean_pred_price": float(np.mean(prices)),
                "std_pred_price": float(np.std(prices)),
                "min_pred_price": float(np.min(prices)),
                "max_pred_price": float(np.max(prices)),
            }
        )

    return pd.DataFrame(records)


def enumerate_daily_window_profits(
    prices: np.ndarray,
    points_per_day: int,
    charge_window_size: int,
    discharge_window_size: int,
    power_abs: int,
) -> pd.DataFrame:
    prices = np.asarray(prices, dtype=float)
    if len(prices) != int(points_per_day):
        return pd.DataFrame(columns=["tc", "td", "predicted_profit"])

    cumsum = np.concatenate([[0.0], np.cumsum(prices)])
    charge_window_sum = cumsum[charge_window_size:] - cumsum[:-charge_window_size]
    discharge_window_sum = cumsum[discharge_window_size:] - cumsum[:-discharge_window_size]

    rows = []
    max_charge_start = points_per_day - charge_window_size - discharge_window_size
    max_discharge_start = points_per_day - discharge_window_size
    for tc in range(0, max_charge_start + 1):
        first_discharge_start = tc + charge_window_size
        for td in range(first_discharge_start, max_discharge_start + 1):
            profit = float(power_abs) * (
                float(discharge_window_sum[td]) - float(charge_window_sum[tc])
            )
            rows.append({"tc": int(tc), "td": int(td), "predicted_profit": profit})
    return pd.DataFrame(rows).sort_values("predicted_profit", ascending=False).reset_index(drop=True)


def export_top_percent_variants(config, exporter: ExperimentExporter, exported: dict[str, dict[str, pd.DataFrame]]) -> None:
    """导出 B 实验：只交易置信度排名靠前的日期。"""
    percents = list(get_config(config, "strategy_experiments.top_percent.keep_percents", [60, 70, 80, 90, 100]))
    metric = str(get_config(config, "strategy_experiments.top_percent.metric", "confidence_score"))

    records = []
    for candidate_name, payload in exported.items():
        submission = payload["submission"]
        diagnostics = payload["diagnostics"]
        if len(diagnostics) == 0 or metric not in diagnostics.columns:
            continue
        for percent in percents:
            filtered, keep_dates = filter_submission_by_top_percent(
                config=config,
                submission=submission,
                diagnostics=diagnostics,
                percent=float(percent),
                metric=metric,
            )
            safe_name = safe_filename(candidate_name)
            filename = f"output_top{int(percent):03d}_{safe_name}.csv"
            exporter.export_power_submission(filtered, filename)
            records.append(
                {
                    "candidate_name": candidate_name,
                    "filename": filename,
                    "keep_percent": float(percent),
                    "metric": metric,
                    "kept_days": len(keep_dates),
                    "total_days": int(diagnostics["date"].nunique()),
                    "nonzero_rows": int((filtered["power"] != 0).sum()),
                }
            )

    if records:
        exporter.export_dataframe(pd.DataFrame(records), "reports", "strategy_top_percent_exports.csv")


def filter_submission_by_top_percent(
    config,
    submission: pd.DataFrame,
    diagnostics: pd.DataFrame,
    percent: float,
    metric: str,
) -> tuple[pd.DataFrame, set]:
    datetime_col = config.data.datetime_col
    total_days = int(diagnostics["date"].nunique())
    keep_n = int(np.ceil(total_days * max(0.0, min(float(percent), 100.0)) / 100.0))
    ranked = diagnostics.sort_values(metric, ascending=False)
    keep_dates = set(ranked.head(keep_n)["date"].tolist())

    output = submission.copy()
    output[datetime_col] = pd.to_datetime(output[datetime_col])
    date_series = output[datetime_col].dt.date
    output.loc[~date_series.isin(keep_dates), "power"] = 0
    return output, keep_dates


def export_day_ensemble_variants(config, exporter: ExperimentExporter, exported: dict[str, dict[str, pd.DataFrame]]) -> None:
    """导出 C 实验：每天选择置信度最高的 backbone 策略。"""
    metric = str(get_config(config, "strategy_experiments.day_ensemble.metric", "confidence_score"))
    keep_percents = list(get_config(config, "strategy_experiments.day_ensemble.keep_percents", [100]))
    if len(exported) < 2:
        return

    ensemble, selection = build_day_ensemble_submission(config, exported, metric=metric)
    exporter.export_dataframe(selection, "reports", "strategy_day_ensemble_selection.csv")

    pseudo_diag = selection.rename(columns={"selected_confidence": metric})[["date", metric]].copy()
    for percent in keep_percents:
        filtered, keep_dates = filter_submission_by_top_percent(
            config=config,
            submission=ensemble,
            diagnostics=pseudo_diag,
            percent=float(percent),
            metric=metric,
        )
        filename = f"output_day_ensemble_top{int(percent):03d}.csv"
        exporter.export_power_submission(filtered, filename)

    exporter.export_power_submission(ensemble, "output_day_ensemble.csv")


def build_day_ensemble_submission(
    config,
    exported: dict[str, dict[str, pd.DataFrame]],
    metric: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    datetime_col = config.data.datetime_col
    all_diag = []
    for candidate_name, payload in exported.items():
        diag = payload["diagnostics"].copy()
        if metric not in diag.columns:
            continue
        diag["candidate_name"] = candidate_name
        all_diag.append(diag)
    if not all_diag:
        raise ValueError(f"day ensemble 找不到 metric={metric} 的 diagnostics。")

    diag_all = pd.concat(all_diag, axis=0, ignore_index=True)
    selected = (
        diag_all.sort_values(["date", metric], ascending=[True, False])
        .groupby("date", as_index=False)
        .head(1)
        .reset_index(drop=True)
    )

    outputs = []
    records = []
    for _, row in selected.iterrows():
        candidate_name = row["candidate_name"]
        submission = exported[candidate_name]["submission"].copy()
        submission[datetime_col] = pd.to_datetime(submission[datetime_col])
        day = row["date"]
        day_rows = submission[submission[datetime_col].dt.date == day].copy()
        outputs.append(day_rows)
        records.append(
            {
                "date": day,
                "selected_candidate": candidate_name,
                "selected_confidence": float(row[metric]),
                "predicted_day_profit": float(row.get("predicted_day_profit", np.nan)),
                "top2_margin": float(row.get("top2_margin", np.nan)),
                "margin_ratio": float(row.get("margin_ratio", np.nan)),
            }
        )

    if not outputs:
        raise ValueError("day ensemble 没有生成任何日期。")
    ensemble = pd.concat(outputs, axis=0).sort_values(datetime_col).reset_index(drop=True)
    return ensemble, pd.DataFrame(records)


def build_strategy_experiment_summary(exported: dict[str, dict[str, pd.DataFrame]]) -> pd.DataFrame:
    rows = []
    for candidate_name, payload in exported.items():
        submission = payload["submission"]
        diagnostics = payload["diagnostics"]
        rows.append(
            {
                "candidate_name": candidate_name,
                "days": int(diagnostics["date"].nunique()) if len(diagnostics) else 0,
                "mean_predicted_day_profit": float(diagnostics["predicted_day_profit"].mean()) if len(diagnostics) else 0.0,
                "mean_top2_margin": float(diagnostics["top2_margin"].mean()) if len(diagnostics) else 0.0,
                "mean_confidence_score": float(diagnostics["confidence_score"].mean()) if len(diagnostics) else 0.0,
                "nonzero_rows": int((submission["power"] != 0).sum()) if "power" in submission.columns else 0,
            }
        )
    return pd.DataFrame(rows)


def safe_filename(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(name)).strip("_")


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


def compact_window_candidate_report(config, candidates: pd.DataFrame, sample_kind: str) -> pd.DataFrame:
    """生成轻量 window candidate 诊断报告。

    NH-v4 之后，候选表会包含每条辅助价格曲线的窗口统计、天气统计、日内统计等
    大量列；把完整 candidates 放进 submission experiment 目录会让一次实验膨胀
    到几十 MB。训练和推理仍使用完整特征，这里只压缩归档报告，不改变模型输入。
    """
    if len(candidates) == 0:
        return candidates.copy()

    report_cfg_path = f"window_rerank.report.{sample_kind}"
    max_rows = int(get_config(config, f"{report_cfg_path}.max_rows", 600 if sample_kind == "train" else 1200))
    top_per_day = int(get_config(config, f"{report_cfg_path}.top_per_day", 10 if sample_kind == "valid" else 0))

    core_cols = [
        "date",
        "tc",
        "td",
        "candidate_rank_by_price",
        "candidate_rank_in_pool",
        "gap_slots",
        "charge_hour",
        "discharge_hour",
        "dayofweek",
        "month",
        "price_pred_profit",
        "price_pred_profit_gap_to_best",
        "price_pred_profit_ratio_to_best",
        "target_profit",
        "charge_pred_price_sum",
        "discharge_pred_price_sum",
        "charge_low_rank",
        "discharge_high_rank",
        "rank_combo_score",
        "spread_zscore",
        "recall_source_count",
        "risk_model_disagreement",
    ]
    prefix_cols = [
        "recall_from_",
        "aux_price_",
        "risk_",
        "day_risk_",
    ]
    keep_cols = [
        col
        for col in candidates.columns
        if col in core_cols or any(str(col).startswith(prefix) for prefix in prefix_cols)
    ]
    report = candidates[keep_cols].copy()

    if top_per_day > 0 and "date" in report.columns and "candidate_rank_by_price" in report.columns:
        report = (
            report.sort_values(["date", "candidate_rank_by_price"], ascending=[True, True])
            .groupby("date", group_keys=False)
            .head(top_per_day)
        )
    elif "candidate_rank_by_price" in report.columns:
        sort_cols = ["date", "candidate_rank_by_price"] if "date" in report.columns else ["candidate_rank_by_price"]
        report = report.sort_values(sort_cols)

    if max_rows > 0 and len(report) > max_rows:
        report = report.head(max_rows)
    return report.reset_index(drop=True)


def get_window_aux_price_model_names(config) -> list[str]:
    """读取 NH-v4 等窗口辅助价格信号模型。

    这些模型必须在 `models` 中 enabled=true，先在 price selection 阶段产出
    out-of-sample valid 预测；随后它们不会直接改变 price backbone，而是以
    `aux_price_*` 曲线列进入 window candidate 特征，用于候选排序/置信度建模。
    """
    if not bool(get_config(config, "window_rerank.deep_window_signals.enabled", False)):
        return []
    names = list(get_config(config, "window_rerank.deep_window_signals.model_names", []))
    return [str(name) for name in names if str(name).strip()]


def aux_price_column_name(model_name: str) -> str:
    safe_name = re.sub(r"[^0-9A-Za-z_]+", "_", str(model_name)).strip("_")
    return f"aux_price_{safe_name}"


def add_aux_price_signal_context(
    frame: pd.DataFrame,
    prediction_map: dict[str, np.ndarray],
    model_names: list[str],
    datetime_col: str,
) -> pd.DataFrame:
    """把深度模型价格预测作为 window rerank 辅助曲线注入 frame。

    NH-v4 的原则是：N-HiTS 不直接参与最终价格曲线融合，不改变
    `price_pred_profit` 的主排序基准；它只生成 `aux_price_*` 曲线，后续
    `WindowRerankSelector` 会为同一候选窗口计算 N-HiTS 预测收益、与 ML
    预测收益的差距、排名差异和方向一致性。
    """
    output = frame.copy()
    if not model_names:
        return output
    output[datetime_col] = pd.to_datetime(output[datetime_col])
    for model_name in model_names:
        if model_name not in prediction_map:
            raise KeyError(f"缺少窗口辅助模型预测: {model_name}")
        pred = np.asarray(prediction_map[model_name], dtype=float)
        if len(pred) != len(output):
            raise ValueError(f"{model_name} 辅助预测长度不一致: {len(pred)} != {len(output)}")
        output[aux_price_column_name(model_name)] = pred
    return output


def fit_predict_aux_price_models(
    config,
    model_names: list[str],
    full_bundle,
    logger,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """全量重训窗口辅助价格模型，并预测 full/test。

    这些预测只用于 window candidate 特征，不参与 price backbone refit，也不会
    覆盖 `output_price_only.csv` 的实时价格列。
    """
    full_train_predictions: dict[str, np.ndarray] = {}
    test_predictions: dict[str, np.ndarray] = {}
    for model_name in model_names:
        model_cfg = get_model_cfg_by_name(config, model_name, section="models")
        if not getattr(model_cfg, "enabled", False):
            raise ValueError(f"window_rerank.deep_window_signals 引用了 disabled 模型: {model_name}")
        params = namespace_to_dict(getattr(model_cfg, "params", {})) or {}
        logger.info("全量重训窗口辅助价格模型: %s", model_name)
        model = ModelRegistry.create(model_cfg.class_key, f"{model_name}_window_aux_full", params=params)
        model.fit(full_bundle.X_train, full_bundle.y_train)
        full_train_predictions[model_name] = np.asarray(model.predict(full_bundle.X_train), dtype=float)
        test_predictions[model_name] = np.asarray(model.predict(full_bundle.X_test), dtype=float)
    return full_train_predictions, test_predictions


def add_price_disagreement_context(
    frame: pd.DataFrame,
    prediction_map: dict[str, np.ndarray],
    model_names: list[str],
    datetime_col: str,
) -> pd.DataFrame:
    """给 frame 注入日级风险控制使用的模型分歧信号。

    risk_model_disagreement 表示价格 backbone 组件模型在每个时间点的预测标准差。
    它只作为 day risk gate 的输入，不进入 window rerank 模型训练：
    - 如果 backbone 是 blend，多组件预测分歧越大，说明价格曲线不确定性越高；
    - 如果 backbone 是单模型，分歧不可观测，退化为 0，不影响现有逻辑。

    该信号可在验证集和测试集同时获得，因此是可部署风险信号。
    """
    output = frame.copy()
    preds = [
        np.asarray(prediction_map[name], dtype=float)
        for name in model_names
        if name in prediction_map
    ]
    if len(preds) >= 2:
        stacked = np.vstack(preds)
        disagreement = np.std(stacked, axis=0)
    else:
        disagreement = np.zeros(len(output), dtype=float)

    if len(disagreement) != len(output):
        raise ValueError(
            f"risk_model_disagreement 长度不一致: {len(disagreement)} != {len(output)}"
        )
    output[datetime_col] = pd.to_datetime(output[datetime_col])
    output["risk_model_disagreement"] = disagreement
    return output


if __name__ == "__main__":
    main()
