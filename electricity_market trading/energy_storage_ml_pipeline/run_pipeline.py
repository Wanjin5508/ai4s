"""
项目主入口。

职责：
1. 读取配置；
2. 构建验证数据集；
3. 训练并评估所有 enabled 模型；
4. 选择最佳模型；
5. 用验证集预测结果搜索收益阈值；
6. 使用全量训练集重训最佳模型；
7. 对测试集预测实时价格；
8. 根据预测价格生成最终提交文件 output.csv。

本文件不依赖命令行参数，默认读取 configs/config.yaml。
"""

from pathlib import Path

import pandas as pd

from src.energy_pipeline.config import load_config
from src.energy_pipeline.data.pipeline import DataPipeline
from src.energy_pipeline.models.registry import register_builtin_models
from src.energy_pipeline.optimization.strategy import FixedWindowDailySpreadStrategy
from src.energy_pipeline.optimization.threshold_search import search_best_threshold
from src.energy_pipeline.reporting.exporter import ExperimentExporter
from src.energy_pipeline.training.evaluator import Evaluator
from src.energy_pipeline.training.trainer import Trainer
from src.energy_pipeline.utils.logging import get_logger


CONFIG_PATH = Path("configs/config.yaml")


def _namespace_to_dict(obj):
    """
    将 SimpleNamespace 递归转换为 dict。

    注意：
    必须保留 None。
    YAML 中 max_depth: null 应该传给 sklearn 为 None，
    不能被错误转换为 {}。
    """
    if obj is None:
        return None

    if isinstance(obj, dict):
        return {k: _namespace_to_dict(v) for k, v in obj.items()}

    if isinstance(obj, list):
        return [_namespace_to_dict(v) for v in obj]

    if hasattr(obj, "__dict__"):
        return {k: _namespace_to_dict(v) for k, v in vars(obj).items()}

    return obj


def _get_model_cfg_by_name(config, model_name: str):
    for model_cfg in config.models:
        if model_cfg.name == model_name:
            return model_cfg
    raise KeyError(f"找不到模型配置: {model_name}")


def main() -> None:
    logger = get_logger(__name__)

    config = load_config(CONFIG_PATH)

    logger.info("注册模型...")
    register_builtin_models()

    data_pipeline = DataPipeline(config)
    trainer = Trainer(config)
    evaluator = Evaluator(config)
    exporter = ExperimentExporter(config)

    # =========================
    # 1. 验证集训练和评估
    # =========================
    logger.info("构建训练/验证数据集...")
    dataset = data_pipeline.build_validation_dataset()

    logger.info("训练所有 enabled 模型...")
    trained_models = trainer.fit_all(dataset)

    logger.info("评估所有模型...")
    evaluation_result = evaluator.evaluate_all(trained_models, dataset)
    exporter.export_evaluation(evaluation_result)

    best_model_name = evaluation_result.best_model_name
    logger.info("最佳模型: %s", best_model_name)

    # =========================
    # 2. 收益阈值搜索
    # =========================
    logger.info("在验证集上搜索收益阈值...")

    best_prediction_frame = evaluation_result.best_prediction_frame.copy()

    # 保证 threshold_search 看到的是统一列名。
    datetime_col = config.data.datetime_col
    target_col = config.data.target_col
    prediction_col = config.backtest.prediction_col

    if prediction_col not in best_prediction_frame.columns:
        # evaluator 默认生成 y_pred。
        best_prediction_frame[prediction_col] = best_prediction_frame["y_pred"]

    strategy_params = _namespace_to_dict(config.backtest.strategy_params)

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

    logger.info("最佳 min_predicted_profit: %.4f", best_threshold)

    # =========================
    # 3. 全量重训 + 测试集推理
    # =========================
    logger.info("构建全量训练集和测试集...")
    full_bundle = data_pipeline.build_full_train_and_test()

    best_model_cfg = _get_model_cfg_by_name(config, best_model_name)
    best_model_params = _namespace_to_dict(getattr(best_model_cfg, "params", {}))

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

    price_pred_df = pd.DataFrame(
        {
            datetime_col: full_bundle.test_frame[datetime_col].values,
            target_col: y_test_pred.values,
        }
    )

    exporter.export_price_prediction_for_submission(
        price_pred_df,
        filename="sklearn_baseline_output.csv",
    )

    # =========================
    # 4. 根据预测价格生成提交策略
    # =========================
    logger.info("根据测试集预测价格生成提交策略...")

    strategy_input = pd.DataFrame(
        {
            datetime_col: full_bundle.test_frame[datetime_col].values,
            prediction_col: y_test_pred.values,
        }
    )

    strategy = FixedWindowDailySpreadStrategy(
        datetime_col=datetime_col,
        prediction_col=prediction_col,
        points_per_day=int(strategy_params.get("points_per_day", 96)),
        charge_window_size=int(strategy_params.get("charge_window_size", 8)),
        discharge_window_size=int(strategy_params.get("discharge_window_size", 8)),
        power_abs=int(strategy_params.get("power_abs", 1000)),
        min_predicted_profit=best_threshold,
    )

    submission_df = strategy.generate_actions(strategy_input)

    exporter.export_power_submission(
        submission_df,
        filename="output.csv",
    )

    logger.info("管线运行完成。")
    logger.info("价格预测文件: outputs/predictions/sklearn_baseline_output.csv")
    logger.info("提交文件: outputs/submissions/output.csv")


if __name__ == "__main__":
    main()