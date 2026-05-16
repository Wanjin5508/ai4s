"""
收益导向价格模型选择模块。

本模块把原先 v2 脚本中的核心逻辑纳入标准数据管线，并增加 A 方案：
rolling / walk-forward validation 稳定性选择。

核心能力：
1. 对 config.models 中 enabled=true 的价格模型逐一训练；
2. 每个模型都在验证集上预测实时价格；
3. 对每个预测结果搜索最优套利阈值；
4. 按验证集 mean_daily_profit，而不是单纯按 RMSE，选择价格 backbone；
5. 可选构造 top-k 模型融合候选；
6. 可选在多折 rolling validation 上重估候选稳定性，按
   cv_mean_daily_profit - std_penalty * cv_std_daily_profit - neg_day_penalty * cv_neg_days
   选择更稳的 backbone。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error

from ..data.pipeline import FullTrainTestBundle
from ..data.splitter import DatasetBundle
from ..models.base import BasePriceModel
from ..models.registry import ModelRegistry
from ..optimization.threshold_search import (
    backtest_thresholds,
    build_threshold_grid,
    optimize_one_day_strategy,
)
from ..utils.config_utils import get_config, get_model_cfg_by_name, namespace_to_dict
from ..utils.logging import get_logger


@dataclass
class PriceCandidateResult:
    """单个价格候选的验证结果。

    kind:
        single 表示单模型；blend 表示多个单模型预测的线性融合。
    model_names:
        对应 config.models 中的 name。全量重训时会根据这些名字重新创建组件模型。
    weights:
        与 model_names 一一对应。single 模型固定为 [1.0]。
    best_threshold:
        在主验证集上搜索到的最优 min_predicted_profit。
    mean_daily_profit:
        该候选在主验证集真实价格上回测得到的平均日收益。
    stability_score:
        若启用 rolling validation，则是跨折稳定性惩罚后的选择指标。
    """

    name: str
    kind: str
    model_names: list[str]
    weights: list[float]
    rmse: float
    mae: float
    best_threshold: float
    mean_daily_profit: float
    total_profit: float
    trade_days: int
    negative_profit_days: int
    total_days: int
    oracle_mean_daily_profit: float
    regret: float
    cv_mean_daily_profit: float | None = None
    cv_std_daily_profit: float | None = None
    cv_mean_negative_profit_days: float | None = None
    cv_mean_trade_days: float | None = None
    stability_score: float | None = None


@dataclass
class PriceSelectionResult:
    """价格 backbone 选择结果。"""

    best: PriceCandidateResult
    candidates: list[PriceCandidateResult]
    trained_models: dict[str, BasePriceModel]
    train_predictions: dict[str, np.ndarray]
    valid_predictions: dict[str, np.ndarray]
    cv_report: pd.DataFrame | None = None


@dataclass
class RefitPriceResult:
    """全量重训后的价格 backbone 推理结果。"""

    candidate: PriceCandidateResult
    models: dict[str, BasePriceModel]
    train_prediction: np.ndarray
    test_prediction: np.ndarray


class ProfitPriceSelector:
    """收益导向价格模型选择器。"""

    def __init__(self, config: Any):
        self.config = config
        self.logger = get_logger(self.__class__.__name__)

    def fit_select(
        self,
        dataset: DatasetBundle,
        cv_datasets: list[DatasetBundle] | None = None,
    ) -> PriceSelectionResult:
        """训练所有启用价格模型，并按验证集套利收益选出最优 backbone。

        参数：
        - dataset: 主验证折。下游 window rerank 仍使用这一个折生成候选，保证原管线行为稳定。
        - cv_datasets: 可选 rolling folds。若配置 use_for_selection=true，会用跨折稳定性重排候选。
        """
        trained_models: dict[str, BasePriceModel] = {}
        train_predictions: dict[str, np.ndarray] = {}
        valid_predictions: dict[str, np.ndarray] = {}
        candidates: list[PriceCandidateResult] = []

        datetime_col = dataset.datetime_col
        target_col = dataset.target_col
        strategy_cfg = self._strategy_params()

        for model_cfg in self.config.models:
            if not getattr(model_cfg, "enabled", False):
                self.logger.info("跳过 disabled 价格模型: %s", model_cfg.name)
                continue

            params = namespace_to_dict(getattr(model_cfg, "params", {})) or {}
            self.logger.info("训练价格模型: %s (%s)", model_cfg.name, model_cfg.class_key)
            model = ModelRegistry.create(model_cfg.class_key, model_cfg.name, params=params)
            model.fit(dataset.X_train, dataset.y_train)

            train_pred = np.asarray(model.predict(dataset.X_train), dtype=float)
            valid_pred = np.asarray(model.predict(dataset.X_valid), dtype=float)

            trained_models[model_cfg.name] = model
            train_predictions[model_cfg.name] = train_pred
            valid_predictions[model_cfg.name] = valid_pred

            result = self.evaluate_candidate(
                name=model_cfg.name,
                kind="single",
                model_names=[model_cfg.name],
                weights=[1.0],
                val_times=dataset.valid_frame[datetime_col].values,
                y_val=dataset.y_valid.to_numpy(dtype=float),
                y_pred=valid_pred,
                strategy_cfg=strategy_cfg,
                target_col=target_col,
                datetime_col=datetime_col,
            )
            candidates.append(result)
            self.logger.info(
                "  -> rmse=%.6f, mae=%.6f, best_th=%.2f, val_profit=%.6f, trade_days=%s, neg_days=%s",
                result.rmse,
                result.mae,
                result.best_threshold,
                result.mean_daily_profit,
                result.trade_days,
                result.negative_profit_days,
            )

        if not candidates:
            raise RuntimeError("没有可用的价格模型。请检查 config.models 中 enabled=true 的模型。")

        if bool(get_config(self.config, "profit_pipeline.price_selection.include_blends", True)):
            self._add_blend_candidates(
                candidates=candidates,
                train_predictions=train_predictions,
                valid_predictions=valid_predictions,
                dataset=dataset,
                strategy_cfg=strategy_cfg,
            )

        cv_report = None
        if cv_datasets and bool(get_config(self.config, "profit_pipeline.validation.rolling.enabled", False)):
            cv_report = self._score_candidates_on_rolling_cv(candidates, cv_datasets, strategy_cfg)
            self._attach_cv_scores(candidates, cv_report)

        candidates = self._sort_candidates(candidates)
        best = candidates[0]

        self.logger.info("最佳价格 backbone: %s", best.name)
        self.logger.info("组成模型: %s, 权重: %s", best.model_names, best.weights)
        self.logger.info(
            "验证收益: %.6f, threshold=%.6f, stability_score=%s",
            best.mean_daily_profit,
            best.best_threshold,
            None if best.stability_score is None else round(best.stability_score, 6),
        )

        return PriceSelectionResult(
            best=best,
            candidates=candidates,
            trained_models=trained_models,
            train_predictions=train_predictions,
            valid_predictions=valid_predictions,
            cv_report=cv_report,
        )

    def refit_candidate(
        self,
        candidate: PriceCandidateResult,
        bundle: FullTrainTestBundle,
        save_dir: str | Path | None = None,
    ) -> RefitPriceResult:
        """按选中的候选配置在全量训练集上重训，并生成 full/test 价格预测。"""
        full_train_preds: dict[str, np.ndarray] = {}
        full_test_preds: dict[str, np.ndarray] = {}
        models: dict[str, BasePriceModel] = {}

        for model_name in candidate.model_names:
            model_cfg = get_model_cfg_by_name(self.config, model_name, section="models")
            params = namespace_to_dict(getattr(model_cfg, "params", {})) or {}
            self.logger.info("全量重训价格模型: %s", model_name)
            model = ModelRegistry.create(model_cfg.class_key, f"{model_name}_full", params=params)
            model.fit(bundle.X_train, bundle.y_train)

            if save_dir is not None:
                model.save(Path(save_dir) / f"{model_name}_full.joblib")

            models[model_name] = model
            full_train_preds[model_name] = np.asarray(model.predict(bundle.X_train), dtype=float)
            full_test_preds[model_name] = np.asarray(model.predict(bundle.X_test), dtype=float)

        train_prediction = np.zeros(len(bundle.X_train), dtype=float)
        test_prediction = np.zeros(len(bundle.X_test), dtype=float)
        for model_name, weight in zip(candidate.model_names, candidate.weights):
            train_prediction += float(weight) * full_train_preds[model_name]
            test_prediction += float(weight) * full_test_preds[model_name]

        return RefitPriceResult(
            candidate=candidate,
            models=models,
            train_prediction=train_prediction,
            test_prediction=test_prediction,
        )

    def evaluate_candidate(
        self,
        name: str,
        kind: str,
        model_names: list[str],
        weights: list[float],
        val_times: np.ndarray,
        y_val: np.ndarray,
        y_pred: np.ndarray,
        strategy_cfg: dict[str, Any],
        target_col: str,
        datetime_col: str,
    ) -> PriceCandidateResult:
        threshold_grid = build_threshold_grid(
            times=val_times,
            pred_price=y_pred,
            datetime_col=datetime_col,
            prediction_col="__pred__",
            points_per_day=int(strategy_cfg["points_per_day"]),
            charge_window_size=int(strategy_cfg["charge_window_size"]),
            discharge_window_size=int(strategy_cfg["discharge_window_size"]),
            power_abs=int(strategy_cfg["power_abs"]),
            max_profit_ratio=float(get_config(self.config, "profit_pipeline.price_selection.threshold_max_profit_ratio", 0.95)),
            num_linear=int(get_config(self.config, "profit_pipeline.price_selection.threshold_num_linear", 45)),
            percentiles=list(get_config(self.config, "profit_pipeline.price_selection.threshold_percentiles", [10,20,30,40,50,60,70,80,85,90,95])),
        )

        pred_frame = pd.DataFrame({datetime_col: pd.to_datetime(val_times), target_col: y_val, "__pred__": y_pred})
        threshold_result = backtest_thresholds(
            prediction_frame=pred_frame,
            threshold_grid=threshold_grid,
            datetime_col=datetime_col,
            target_col=target_col,
            prediction_col="__pred__",
            points_per_day=int(strategy_cfg["points_per_day"]),
            charge_window_size=int(strategy_cfg["charge_window_size"]),
            discharge_window_size=int(strategy_cfg["discharge_window_size"]),
            power_abs=int(strategy_cfg["power_abs"]),
        )
        if len(threshold_result) == 0:
            raise RuntimeError(f"{name} 没有有效阈值搜索结果。")

        best = threshold_result.iloc[0]
        oracle = self._oracle_profit(val_times, y_val, datetime_col, strategy_cfg)
        mse = mean_squared_error(y_val, y_pred)
        return PriceCandidateResult(
            name=name,
            kind=kind,
            model_names=model_names,
            weights=weights,
            rmse=float(np.sqrt(mse)),
            mae=float(mean_absolute_error(y_val, y_pred)),
            best_threshold=float(best["threshold"]),
            mean_daily_profit=float(best["mean_daily_profit"]),
            total_profit=float(best["total_profit"]),
            trade_days=int(best["trade_days"]),
            negative_profit_days=int(best.get("negative_profit_days", 0)),
            total_days=int(best["total_days"]),
            oracle_mean_daily_profit=float(oracle["mean_daily_profit"]),
            regret=float(oracle["mean_daily_profit"] - best["mean_daily_profit"]),
        )

    def _add_blend_candidates(
        self,
        candidates: list[PriceCandidateResult],
        train_predictions: dict[str, np.ndarray],
        valid_predictions: dict[str, np.ndarray],
        dataset: DatasetBundle,
        strategy_cfg: dict[str, Any],
    ) -> None:
        single_sorted = self._sort_candidates([c for c in candidates if c.kind == "single"])
        blend_names = list(get_config(
            self.config,
            "profit_pipeline.price_selection.blend_candidates",
            ["blend_top2_equal", "blend_top2_70_30", "blend_top3_equal", "blend_top3_profit_weighted"],
        ))

        def add_blend(name: str, model_names: list[str], weights: list[float]) -> None:
            weights_arr = np.asarray(weights, dtype=float)
            weights_arr = weights_arr / weights_arr.sum()
            blend_train = np.zeros(len(dataset.X_train), dtype=float)
            blend_valid = np.zeros(len(dataset.X_valid), dtype=float)
            for m, w in zip(model_names, weights_arr):
                blend_train += float(w) * train_predictions[m]
                blend_valid += float(w) * valid_predictions[m]

            train_predictions[name] = blend_train
            valid_predictions[name] = blend_valid
            result = self.evaluate_candidate(
                name=name,
                kind="blend",
                model_names=model_names,
                weights=weights_arr.tolist(),
                val_times=dataset.valid_frame[dataset.datetime_col].values,
                y_val=dataset.y_valid.to_numpy(dtype=float),
                y_pred=blend_valid,
                strategy_cfg=strategy_cfg,
                target_col=dataset.target_col,
                datetime_col=dataset.datetime_col,
            )
            candidates.append(result)
            self.logger.info("融合候选 %s -> val_profit=%.6f", name, result.mean_daily_profit)

        if len(single_sorted) >= 2:
            top2 = [single_sorted[0].name, single_sorted[1].name]
            if "blend_top2_equal" in blend_names:
                add_blend("blend_top2_equal", top2, [0.5, 0.5])
            if "blend_top2_70_30" in blend_names:
                add_blend("blend_top2_70_30", top2, [0.7, 0.3])

        if len(single_sorted) >= 3:
            top3 = [single_sorted[0].name, single_sorted[1].name, single_sorted[2].name]
            if "blend_top3_equal" in blend_names:
                add_blend("blend_top3_equal", top3, [1.0, 1.0, 1.0])
            if "blend_top3_profit_weighted" in blend_names:
                profits = np.array([max(r.mean_daily_profit, 1e-6) for r in single_sorted[:3]], dtype=float)
                add_blend("blend_top3_profit_weighted", top3, (profits / profits.sum()).tolist())

    def _score_candidates_on_rolling_cv(
        self,
        candidates: list[PriceCandidateResult],
        cv_datasets: list[DatasetBundle],
        strategy_cfg: dict[str, Any],
    ) -> pd.DataFrame:
        """在 rolling folds 上复训并评估主验证折产生的候选结构。"""
        rows: list[dict[str, Any]] = []
        enabled_model_cfgs = [cfg for cfg in self.config.models if getattr(cfg, "enabled", False)]

        for fold_idx, fold in enumerate(cv_datasets, start=1):
            self.logger.info("rolling validation fold %s/%s: %s", fold_idx, len(cv_datasets), fold.fold_name)
            fold_train_preds: dict[str, np.ndarray] = {}
            fold_valid_preds: dict[str, np.ndarray] = {}

            for model_cfg in enabled_model_cfgs:
                params = namespace_to_dict(getattr(model_cfg, "params", {})) or {}
                model = ModelRegistry.create(model_cfg.class_key, f"{model_cfg.name}_{fold.fold_name}", params=params)
                model.fit(fold.X_train, fold.y_train)
                fold_train_preds[model_cfg.name] = np.asarray(model.predict(fold.X_train), dtype=float)
                fold_valid_preds[model_cfg.name] = np.asarray(model.predict(fold.X_valid), dtype=float)

            for cand in candidates:
                # 只评估组件模型在该折可用的候选。理论上均可用；这里做保护，方便后续禁用模型。
                if any(m not in fold_valid_preds for m in cand.model_names):
                    continue
                pred = np.zeros(len(fold.X_valid), dtype=float)
                for model_name, weight in zip(cand.model_names, cand.weights):
                    pred += float(weight) * fold_valid_preds[model_name]
                result = self.evaluate_candidate(
                    name=cand.name,
                    kind=cand.kind,
                    model_names=cand.model_names,
                    weights=cand.weights,
                    val_times=fold.valid_frame[fold.datetime_col].values,
                    y_val=fold.y_valid.to_numpy(dtype=float),
                    y_pred=pred,
                    strategy_cfg=strategy_cfg,
                    target_col=fold.target_col,
                    datetime_col=fold.datetime_col,
                )
                rows.append({"fold_name": fold.fold_name, **result.__dict__})

        return pd.DataFrame(rows)

    def _attach_cv_scores(self, candidates: list[PriceCandidateResult], cv_report: pd.DataFrame) -> None:
        if cv_report is None or len(cv_report) == 0:
            return
        std_penalty = float(get_config(self.config, "profit_pipeline.validation.rolling.std_penalty", 0.25))
        neg_day_penalty = float(get_config(self.config, "profit_pipeline.validation.rolling.negative_day_penalty", 200.0))
        grouped = cv_report.groupby("name")
        stats = grouped.agg(
            cv_mean_daily_profit=("mean_daily_profit", "mean"),
            cv_std_daily_profit=("mean_daily_profit", "std"),
            cv_mean_negative_profit_days=("negative_profit_days", "mean"),
            cv_mean_trade_days=("trade_days", "mean"),
        ).reset_index()
        stats["cv_std_daily_profit"] = stats["cv_std_daily_profit"].fillna(0.0)
        stats["stability_score"] = (
            stats["cv_mean_daily_profit"]
            - std_penalty * stats["cv_std_daily_profit"]
            - neg_day_penalty * stats["cv_mean_negative_profit_days"]
        )
        by_name = {row["name"]: row for _, row in stats.iterrows()}
        for cand in candidates:
            row = by_name.get(cand.name)
            if row is None:
                continue
            cand.cv_mean_daily_profit = float(row["cv_mean_daily_profit"])
            cand.cv_std_daily_profit = float(row["cv_std_daily_profit"])
            cand.cv_mean_negative_profit_days = float(row["cv_mean_negative_profit_days"])
            cand.cv_mean_trade_days = float(row["cv_mean_trade_days"])
            cand.stability_score = float(row["stability_score"])

    def _sort_candidates(self, candidates: list[PriceCandidateResult]) -> list[PriceCandidateResult]:
        select_by = str(get_config(self.config, "profit_pipeline.price_selection.select_by", "mean_daily_profit"))
        rolling_use = bool(get_config(self.config, "profit_pipeline.validation.rolling.use_for_selection", False))
        if rolling_use and any(c.stability_score is not None for c in candidates):
            guarded = self._sort_candidates_with_stability_guard(candidates)
            if guarded is not None:
                return guarded
            select_by = "stability_score"

        if select_by == "stability_score":
            return sorted(
                candidates,
                key=lambda r: (
                    -np.inf if r.stability_score is None else r.stability_score,
                    r.mean_daily_profit,
                    -r.negative_profit_days,
                ),
                reverse=True,
            )
        if select_by == "mean_daily_profit":
            return sorted(candidates, key=lambda r: (r.mean_daily_profit, -r.negative_profit_days), reverse=True)
        if select_by == "rmse":
            return sorted(candidates, key=lambda r: r.rmse)
        if select_by == "mae":
            return sorted(candidates, key=lambda r: r.mae)
        raise ValueError(f"未知价格候选选择指标: {select_by}")

    def _sort_candidates_with_stability_guard(
        self,
        candidates: list[PriceCandidateResult],
    ) -> list[PriceCandidateResult] | None:
        """rolling 选择保护：
        若稳定性最优候选在主验证集收益上明显落后 raw best，则退回 raw best。
        """
        valid = [c for c in candidates if c.stability_score is not None]
        if not valid:
            return None

        stability_sorted = sorted(
            candidates,
            key=lambda r: (
                -np.inf if r.stability_score is None else r.stability_score,
                r.mean_daily_profit,
                -r.negative_profit_days,
            ),
            reverse=True,
        )
        profit_sorted = sorted(
            candidates,
            key=lambda r: (r.mean_daily_profit, -r.negative_profit_days),
            reverse=True,
        )

        stability_best = stability_sorted[0]
        profit_best = profit_sorted[0]

        guard_enabled = bool(
            get_config(self.config, "profit_pipeline.validation.rolling.selection_guard.enabled", True)
        )
        if not guard_enabled:
            return stability_sorted

        max_drop_abs = float(
            get_config(self.config, "profit_pipeline.validation.rolling.selection_guard.max_main_val_profit_drop_abs", 250.0)
        )
        max_drop_ratio = float(
            get_config(self.config, "profit_pipeline.validation.rolling.selection_guard.max_main_val_profit_drop_ratio", 0.03)
        )

        profit_gap = float(profit_best.mean_daily_profit - stability_best.mean_daily_profit)
        ratio_gap = profit_gap / (abs(float(profit_best.mean_daily_profit)) + 1e-6)
        if profit_gap > max_drop_abs or ratio_gap > max_drop_ratio:
            reordered = [profit_best] + [c for c in stability_sorted if c.name != profit_best.name]
            self.logger.info(
                "rolling selection guard 生效: raw_best=%s(%.4f) 替代 stability_best=%s(%.4f), gap=%.4f, ratio=%.4f",
                profit_best.name,
                profit_best.mean_daily_profit,
                stability_best.name,
                stability_best.mean_daily_profit,
                profit_gap,
                ratio_gap,
            )
            return reordered

        return stability_sorted

    def _strategy_params(self) -> dict[str, Any]:
        params = namespace_to_dict(get_config(self.config, "backtest.strategy_params", {})) or {}
        return {
            "points_per_day": int(params.get("points_per_day", 96)),
            "charge_window_size": int(params.get("charge_window_size", 8)),
            "discharge_window_size": int(params.get("discharge_window_size", 8)),
            "power_abs": int(params.get("power_abs", 1000)),
        }

    def _oracle_profit(
        self,
        times: np.ndarray,
        true_price: np.ndarray,
        datetime_col: str,
        strategy_cfg: dict[str, Any],
    ) -> dict[str, float]:
        df = pd.DataFrame({datetime_col: pd.to_datetime(times), "true": np.asarray(true_price, dtype=float)})
        df = df.sort_values(datetime_col).reset_index(drop=True)
        df["date"] = df[datetime_col].dt.date
        daily = []
        for _, group in df.groupby("date", sort=True):
            if len(group) != int(strategy_cfg["points_per_day"]):
                continue
            power, _, _, _ = optimize_one_day_strategy(
                group["true"].values,
                points_per_day=int(strategy_cfg["points_per_day"]),
                charge_window_size=int(strategy_cfg["charge_window_size"]),
                discharge_window_size=int(strategy_cfg["discharge_window_size"]),
                power_abs=int(strategy_cfg["power_abs"]),
                min_predicted_profit=0.0,
            )
            daily.append(float(np.sum(group["true"].values * power)))
        return {
            "mean_daily_profit": float(np.mean(daily)) if daily else 0.0,
            "total_profit": float(np.sum(daily)) if daily else 0.0,
            "total_days": float(len(daily)),
        }
