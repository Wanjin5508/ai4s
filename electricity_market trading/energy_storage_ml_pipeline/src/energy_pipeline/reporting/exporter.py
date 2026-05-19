"""
实验结果导出模块。

职责：
- 导出模型评估指标、验证集预测、阈值搜索和收益导向选模结果；
- 导出 price-only / window-rerank / hybrid-residual 对照提交；
- 保证最终 output.csv 始终符合竞赛提交格式：times、实时价格、power。
"""

from __future__ import annotations

from dataclasses import asdict, is_dataclass
from pathlib import Path
import json
from typing import TYPE_CHECKING, Any

import pandas as pd

if TYPE_CHECKING:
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
        self.model_dir = Path(config.paths.model_dir)

        for path in [
            self.output_dir,
            self.prediction_dir,
            self.report_dir,
            self.backtest_dir,
            self.submission_dir,
            self.model_dir,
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
        self.export_json({"best_model_name": result.best_model_name}, "reports", "best_model.json")

    def export_backtest(self, result: BacktestResult) -> None:
        result.detail_frame.to_csv(self.backtest_dir / "backtest_detail.csv", index=False)
        summary = {
            "total_profit": result.total_profit,
            "total_charged_mwh": result.total_charged_mwh,
            "total_discharged_mwh": result.total_discharged_mwh,
            "final_soc_mwh": result.final_soc_mwh,
        }
        self.export_json(summary, "backtests", "backtest_summary.json")

    def export_threshold_search(self, threshold_result) -> None:
        threshold_result.to_csv(self.report_dir / "threshold_search.csv", index=False)

    def export_best_threshold(self, best_threshold: float) -> None:
        self.export_json({"best_threshold": float(best_threshold)}, "reports", "best_threshold.json")

    def export_price_prediction_for_submission(self, prediction_df, filename: str = "sklearn_baseline_output.csv") -> None:
        prediction_df.to_csv(self.prediction_dir / filename, index=False)

    def export_power_submission(self, submission_df, filename: str = "output.csv") -> None:
        """导出最终提交文件。

        输出格式固定为：
        - times / config.data.datetime_col
        - 实时价格：模型预测出来的实时价格
        - power：充放电功率，负数表示充电，正数表示放电
        """
        required_cols = [self.config.data.datetime_col, "实时价格", "power"]
        missing_cols = [col for col in required_cols if col not in submission_df.columns]
        if missing_cols:
            raise KeyError(f"提交结果缺少必要列: {missing_cols}")
        output = submission_df[required_cols].copy()
        output.to_csv(self.submission_dir / filename, index=False)

    def export_dataframe(self, df: pd.DataFrame, subdir: str, filename: str) -> None:
        directory = self._resolve_dir(subdir)
        directory.mkdir(parents=True, exist_ok=True)
        df.to_csv(directory / filename, index=False, encoding="utf-8-sig")

    def export_json(self, obj: dict[str, Any], subdir: str, filename: str) -> None:
        directory = self._resolve_dir(subdir)
        directory.mkdir(parents=True, exist_ok=True)
        with (directory / filename).open("w", encoding="utf-8") as f:
            json.dump(self._jsonable(obj), f, ensure_ascii=False, indent=2)

    def _resolve_dir(self, subdir: str) -> Path:
        mapping = {
            "outputs": self.output_dir,
            "predictions": self.prediction_dir,
            "reports": self.report_dir,
            "backtests": self.backtest_dir,
            "submissions": self.submission_dir,
            "models": self.model_dir,
        }
        return mapping.get(subdir, self.output_dir / subdir)

    def _jsonable(self, obj: Any) -> Any:
        if is_dataclass(obj):
            return self._jsonable(asdict(obj))
        if isinstance(obj, dict):
            return {str(k): self._jsonable(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [self._jsonable(v) for v in obj]
        if hasattr(obj, "item"):
            return obj.item()
        return obj
