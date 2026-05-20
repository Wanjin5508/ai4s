"""
模型评估模块。

职责：
- 对每个已训练模型在验证集上生成预测；
- 计算 RMSE、MAE、MAPE 等指标；
- 根据配置中的 select_by 选择最佳模型；
- 生成可供回测使用的 best_prediction_frame。

与其他模块的联动：
- Trainer 输出 TrainedModel 列表；
- DataPipeline 输出 DatasetBundle；
- ExperimentExporter 导出本模块生成的指标与预测；
- legacy_rmse 模式会把 best_prediction_frame 交给阈值搜索模块做收益回测。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error

from ..data.splitter import DatasetBundle
from .trainer import TrainedModel


@dataclass
class ModelEvaluation:
    model_name: str
    metrics: dict[str, float]
    prediction_frame: pd.DataFrame


@dataclass
class EvaluationResult:
    evaluations: list[ModelEvaluation]
    metrics_frame: pd.DataFrame
    best_model_name: str
    best_prediction_frame: pd.DataFrame


class Evaluator:
    def __init__(self, config):
        self.config = config

    def evaluate_all(
        self,
        trained_models: list[TrainedModel],
        dataset: DatasetBundle,
    ) -> EvaluationResult:
        evaluations: list[ModelEvaluation] = []

        for trained in trained_models:
            y_pred = trained.model.predict(dataset.X_valid)
            metrics = self._compute_metrics(dataset.y_valid, y_pred)

            prediction_frame = dataset.valid_meta.copy()
            prediction_frame["model_name"] = trained.name
            prediction_frame["y_true"] = dataset.y_valid.to_numpy()
            prediction_frame["y_pred"] = y_pred.to_numpy()
            prediction_frame["error"] = prediction_frame["y_pred"] - prediction_frame["y_true"]

            evaluations.append(
                ModelEvaluation(
                    model_name=trained.name,
                    metrics=metrics,
                    prediction_frame=prediction_frame,
                )
            )

        metrics_frame = pd.DataFrame(
            [{"model_name": e.model_name, **e.metrics} for e in evaluations]
        )

        select_by = self.config.evaluation.select_by
        lower_is_better = self.config.evaluation.lower_is_better
        metrics_frame = metrics_frame.sort_values(select_by, ascending=lower_is_better)

        best_model_name = str(metrics_frame.iloc[0]["model_name"])
        best_eval = next(e for e in evaluations if e.model_name == best_model_name)

        return EvaluationResult(
            evaluations=evaluations,
            metrics_frame=metrics_frame,
            best_model_name=best_model_name,
            best_prediction_frame=best_eval.prediction_frame,
        )

    def _compute_metrics(self, y_true: pd.Series, y_pred: pd.Series) -> dict[str, float]:
        result: dict[str, float] = {}

        metric_names = set(self.config.evaluation.metrics)

        y_true_arr = y_true.to_numpy()
        y_pred_arr = y_pred.to_numpy()

        if "rmse" in metric_names:
            mse = mean_squared_error(y_true_arr, y_pred_arr)
            result["rmse"] = float(np.sqrt(mse))

        if "mae" in metric_names:
            result["mae"] = float(mean_absolute_error(y_true_arr, y_pred_arr))

        if "mape" in metric_names:
            denominator = np.maximum(np.abs(y_true_arr), 1e-8)
            result["mape"] = float(np.mean(np.abs((y_true_arr - y_pred_arr) / denominator)))

        return result
