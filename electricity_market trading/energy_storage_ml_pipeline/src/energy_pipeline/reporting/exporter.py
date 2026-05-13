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
        self.submission_dir = Path(config.paths.submission_dir)

        for path in [
            self.output_dir, 
            self.prediction_dir, 
            self.report_dir, 
            self.backtest_dir, 
            self.submission_dir
            ]:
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
            
    def export_threshold_search(self, threshold_result) -> None:
        self.report_dir.mkdir(parents=True, exist_ok=True)
        threshold_result.to_csv(
            self.report_dir / "threshold_search.csv",
            index=False,
        )


    def export_price_prediction_for_submission(
        self,
        prediction_df,
        filename: str = "sklearn_baseline_output.csv",
    ) -> None:
        self.prediction_dir.mkdir(parents=True, exist_ok=True)
        prediction_df.to_csv(
            self.prediction_dir / filename,
            index=False,
        )


    def export_power_submission(
        self,
        submission_df,
        filename: str = "output.csv",
    ) -> None:
        """
        导出最终提交文件。

        输出格式：
        - times
        - 实时价格
        - power

        其中：
        - times 来自测试集时间戳；
        - 实时价格 实际上是模型预测出来的实时价格；
        - power 是根据预测价格生成的充放电策略。
        """
        required_cols = [
            self.config.data.datetime_col,
            "实时价格",
            "power",
        ]

        missing_cols = [
            col for col in required_cols
            if col not in submission_df.columns
        ]

        if missing_cols:
            raise KeyError(f"提交结果缺少必要列: {missing_cols}")

        output = submission_df[required_cols].copy()

        output.to_csv(
            self.submission_dir / filename,
            index=False,
        )


    def export_best_threshold(self, best_threshold: float) -> None:
        import json

        self.report_dir.mkdir(parents=True, exist_ok=True)

        with (self.report_dir / "best_threshold.json").open("w", encoding="utf-8") as f:
            json.dump(
                {"best_threshold": float(best_threshold)},
                f,
                ensure_ascii=False,
                indent=2,
            )
