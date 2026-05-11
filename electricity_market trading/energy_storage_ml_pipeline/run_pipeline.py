"""
项目主入口。

该文件负责串联完整实验流程：
1. 读取配置；
2. 构建训练/验证数据；
3. 按配置训练多个可插拔模型；
4. 评估模型并导出预测结果；
5. 使用最佳模型预测结果执行储能收益回测。

本文件刻意不依赖命令行参数，而是默认读取 configs/config.yaml。
这符合 Notebook/竞赛/团队协作场景下“配置文件即实验定义”的工作方式。
"""

from pathlib import Path

from src.energy_pipeline.config import load_config
from src.energy_pipeline.data.pipeline import DataPipeline
from src.energy_pipeline.models.registry import register_builtin_models
from src.energy_pipeline.training.trainer import Trainer
from src.energy_pipeline.training.evaluator import Evaluator
from src.energy_pipeline.optimization.backtester import Backtester
from src.energy_pipeline.reporting.exporter import ExperimentExporter
from src.energy_pipeline.utils.logging import get_logger


CONFIG_PATH = Path("configs/config.yaml")


def main() -> None:
    logger = get_logger(__name__)
    config = load_config(CONFIG_PATH)

    logger.info("Registering built-in models...")
    register_builtin_models()

    logger.info("Building dataset...")
    data_pipeline = DataPipeline(config)
    dataset = data_pipeline.build()

    logger.info("Training enabled models...")
    trainer = Trainer(config)
    trained_models = trainer.fit_all(dataset)

    logger.info("Evaluating models...")
    evaluator = Evaluator(config)
    evaluation_result = evaluator.evaluate_all(trained_models, dataset)

    logger.info("Exporting predictions and metrics...")
    exporter = ExperimentExporter(config)
    exporter.export_evaluation(evaluation_result)

    if config.backtest.enabled:
        logger.info("Running backtest with best model...")
        best_prediction_frame = evaluation_result.best_prediction_frame
        backtester = Backtester(config)
        backtest_result = backtester.run(best_prediction_frame)
        exporter.export_backtest(backtest_result)
        logger.info("Backtest finished. Total profit: %.4f", backtest_result.total_profit)

    logger.info("Pipeline finished.")


if __name__ == "__main__":
    main()
