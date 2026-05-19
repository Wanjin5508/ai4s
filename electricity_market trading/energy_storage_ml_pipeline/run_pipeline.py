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

import numpy as np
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
        if bool(get_config(config, "window_rerank.use_oof_train_candidates", True)):
            logger.info("使用 OOF 价格预测生成 train window candidates，降低 rerank 训练分布偏差...")
            train_price_for_window = price_selector.predict_oof_candidate(best_price, dataset)
        else:
            logger.info("使用 in-sample 价格预测生成 train window candidates。")
            train_price_for_window = price_result.train_predictions[best_price.name]

        train_frame_for_window = dataset.train_frame.copy()
        valid_frame_for_window = add_price_disagreement_context(
            dataset.valid_frame,
            price_result.valid_predictions,
            best_price.model_names,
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
    full_train_frame_for_window = add_price_disagreement_context(
        full_bundle.train_frame,
        refit_price.component_train_predictions,
        best_price.model_names,
        datetime_col,
    )
    test_frame_for_window = add_price_disagreement_context(
        full_bundle.test_frame,
        refit_price.component_test_predictions,
        best_price.model_names,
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
