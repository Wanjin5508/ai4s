"""
实验结果导出模块。

职责：
- 导出模型评估指标；
- 导出每个模型的验证集预测结果；
- 导出最佳模型名称；
- 导出回测明细和回测汇总。

与其他模块的联动：
- Evaluator 生成 EvaluationResult；
- Backtester 生成 BacktestResult；
- run_pipeline.py 统一调用 ExperimentExporter 持久化实验结果。
"""

from __future__ import annotations

from pathlib import Path
import json

from ..optimization.backtester import BacktestResult
from ..training.evaluator import EvaluationResult


class ExperimentExporter:
    def __init__(self, config):
        self.config = config
        self.output_dir = Path(config.paths.output_dir)
        self.prediction_dir = Path(config.paths.prediction_dir)
        self.report_dir = Path(config.paths.report_dir)
        self.backtest_dir = Path(config.paths.backtest_dir)

        for path in [self.output_dir, self.prediction_dir, self.report_dir, self.backtest_dir]:
            path.mkdir(parents=True, exist_ok=True)

    def export_evaluation(self, result: EvaluationResult) -> None:
        result.metrics_frame.to_csv(self.report_dir / "model_metrics.csv", index=False)

        for evaluation in result.evaluations:
            safe_name = evaluation.model_name.replace("/", "_")
            evaluation.prediction_frame.to_csv(
                self.prediction_dir / f"{safe_name}_valid_predictions.csv",
                index=False,
            )

        with (self.report_dir / "best_model.json").open("w", encoding="utf-8") as f:
            json.dump({"best_model_name": result.best_model_name}, f, indent=2)

    def export_backtest(self, result: BacktestResult) -> None:
        result.detail_frame.to_csv(self.backtest_dir / "backtest_detail.csv", index=False)

        summary = {
            "total_profit": result.total_profit,
            "total_charged_mwh": result.total_charged_mwh,
            "total_discharged_mwh": result.total_discharged_mwh,
            "final_soc_mwh": result.final_soc_mwh,
        }

        with (self.backtest_dir / "backtest_summary.json").open("w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
