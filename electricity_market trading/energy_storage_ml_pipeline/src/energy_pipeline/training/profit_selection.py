"""
收益导向价格模型选择模块。

本模块把原先 v2 脚本中的核心逻辑纳入标准数据管线，并增加 A 方案：
rolling / walk-forward validation 稳定性选择。

核心能力：
1. 对 config.models 中 enabled=true 的价格模型逐一训练；
2. 每个模型都在验证集上预测实时价格；
3. 对每个预测结果搜索最优套利阈值；
4. 按验证集 mean_daily_profit，而不是单纯按 RMSE，选择价格 backbone；
   当候选收益近似打平时，使用稳定性、线上历史优先级和模型简单性做 tie-break，
   避免被验证集上的几个收益点差异误导；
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
    component_train_predictions: dict[str, np.ndarray]
    component_test_predictions: dict[str, np.ndarray]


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
        force_candidate_name = str(
            get_config(self.config, "profit_pipeline.price_selection.force_candidate_name", "")
        ).strip()
        if force_candidate_name:
            by_name = {candidate.name: candidate for candidate in candidates}
            if force_candidate_name not in by_name:
                raise KeyError(
                    "profit_pipeline.price_selection.force_candidate_name="
                    f"{force_candidate_name} 未出现在价格候选中，请检查模型和 custom_blends 开关。"
                )
            forced = by_name[force_candidate_name]
            candidates = [forced] + [candidate for candidate in candidates if candidate.name != force_candidate_name]
            best = forced
            self.logger.info("按配置固定价格 backbone: %s", force_candidate_name)
        else:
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
            component_train_predictions=full_train_preds,
            component_test_predictions=full_test_preds,
        )

    def predict_oof_candidate(
        self,
        candidate: PriceCandidateResult,
        dataset: DatasetBundle,
    ) -> np.ndarray:
        """为选中的价格 candidate 生成训练集 OOF 预测。

        OOF(out-of-fold) 的目的不是提高价格模型本身，而是修正 window rerank
        训练数据的分布。

        旧逻辑中，train_candidates 使用的是：
        1. 价格模型在 dataset.X_train / dataset.y_train 上训练；
        2. 同一个模型再回头预测 dataset.X_train；
        3. 用这些 in-sample 价格生成窗口候选并训练 window_profit_model。

        这会带来一个结构性问题：训练候选的 price_pred_profit 来自“见过答案”的
        价格模型，通常过于平滑、排序过于乐观；而 valid/test 候选来自真正的
        out-of-sample 价格预测。于是 rerank 模型训练时看到的是理想化价格骨架，
        推理时面对的是更 noisy 的价格骨架，容易把验证集小收益学成线上过拟合。

        OOF 逻辑改为：
        - 按日期把训练集切成 n 个连续 fold；
        - 对每个 fold，用其他日期训练价格模型；
        - 只预测该 fold；
        - 拼回整段训练集预测。

        这样每个训练时间点的价格预测都来自“没有用该时间点标签训练过”的模型。
        它更接近 valid/test 的生成方式，因此用它构造 train_candidates 时，窗口
        rerank 学到的是“带真实预测误差的候选窗口分布”，而不是 in-sample 幻觉。

        这里使用 blocked OOF 而不是纯 expanding OOF，是因为最终测试预测会使用
        2025 全量训练集重训；blocked OOF 在每折中使用除当前块外的其余日期，
        既保证当前块 out-of-sample，又尽量保持训练样本量接近最终模型。
        """
        folds = self._build_oof_date_folds(dataset)
        if not folds:
            raise RuntimeError("无法生成 OOF fold，请检查 window_rerank.oof 配置和训练日期数量。")

        component_oof: dict[str, np.ndarray] = {}
        for model_name in candidate.model_names:
            component_oof[model_name] = self._predict_oof_single_model(model_name, dataset, folds)

        pred = np.zeros(len(dataset.X_train), dtype=float)
        for model_name, weight in zip(candidate.model_names, candidate.weights):
            pred += float(weight) * component_oof[model_name]

        if not np.all(np.isfinite(pred)):
            raise RuntimeError(f"{candidate.name} 的 OOF 预测包含非有限值。")

        self.logger.info(
            "已生成 OOF 训练预测: candidate=%s, folds=%s, rows=%s",
            candidate.name,
            len(folds),
            len(pred),
        )
        return pred

    def predict_oof_model(self, model_name: str, dataset: DatasetBundle) -> np.ndarray:
        """为单个已配置模型生成训练集 OOF 预测。

        这个接口主要给策略层辅助信号使用。例如 NH-v4 中，N-HiTS 不直接参与
        price backbone 融合，而是作为 window rerank 的候选级置信度/排序信号。
        若训练候选使用 in-sample N-HiTS 预测，rerank 会看到过于理想的深度模型
        曲线；因此这里复用 blocked OOF，让训练候选上的辅助信号也接近
        valid/test 的 out-of-sample 分布。
        """
        folds = self._build_oof_date_folds(dataset)
        if not folds:
            raise RuntimeError("无法生成 OOF fold，请检查 window_rerank.oof 配置和训练日期数量。")
        pred = self._predict_oof_single_model(model_name, dataset, folds)
        if not np.all(np.isfinite(pred)):
            raise RuntimeError(f"{model_name} 的 OOF 预测包含非有限值。")
        self.logger.info(
            "已生成单模型 OOF 训练预测: model=%s, folds=%s, rows=%s",
            model_name,
            len(folds),
            len(pred),
        )
        return pred

    def predict_expanding_oof_model(self, model_name: str, dataset: DatasetBundle) -> np.ndarray:
        """为依赖历史序列的模型生成时间安全的 expanding OOF 预测。

        普通 blocked OOF 会用“除当前块外”的所有日期训练模型；对树模型这是
        可接受的 out-of-sample 近似。但对 `nhits_history_price` 这类依赖历史 A
        的模型，如果训练集中包含验证块之后的日期，模型预测验证块时保存的历史尾部
        可能来自未来日期，形成时间方向泄漏。

        expanding OOF 改为：
        - 每个验证块只使用该块之前的日期训练；
        - 前 `min_train_days` 天没有足够历史，仅用第一个 expanding 模型回填；
        - 回填只影响训练候选早期样本，不使用未来验证/测试标签。
        """
        model_cfg = get_model_cfg_by_name(self.config, model_name, section="models")
        params = namespace_to_dict(getattr(model_cfg, "params", {})) or {}
        datetime_col = dataset.datetime_col
        dates = pd.to_datetime(dataset.train_frame[datetime_col]).dt.date
        unique_dates = np.array(sorted(dates.unique()))
        n_folds = int(get_config(self.config, "window_rerank.deep_window_signals.expanding_oof.n_folds", 5))
        min_train_days = int(get_config(self.config, "window_rerank.deep_window_signals.expanding_oof.min_train_days", 180))
        min_train_days = max(1, min(min_train_days, max(1, len(unique_dates) - 1)))
        valid_dates_all = unique_dates[min_train_days:]
        if len(valid_dates_all) == 0:
            raise RuntimeError(f"{model_name} expanding OOF 无可用验证日期。")

        fold_dates = [arr for arr in np.array_split(valid_dates_all, max(1, n_folds)) if len(arr) > 0]
        pred = np.full(len(dataset.X_train), np.nan, dtype=float)

        first_model: BasePriceModel | None = None
        for fold_idx, valid_dates in enumerate(fold_dates, start=1):
            first_valid_date = valid_dates[0]
            train_mask = dates < first_valid_date
            valid_mask = dates.isin(set(valid_dates))
            train_idx = np.where(train_mask.to_numpy())[0]
            valid_idx = np.where(valid_mask.to_numpy())[0]
            if len(train_idx) == 0 or len(valid_idx) == 0:
                continue
            self.logger.info(
                "Expanding OOF 价格预测: model=%s fold=%s/%s train_rows=%s valid_rows=%s",
                model_name,
                fold_idx,
                len(fold_dates),
                len(train_idx),
                len(valid_idx),
            )
            model = ModelRegistry.create(
                model_cfg.class_key,
                f"{model_name}_expanding_oof_{fold_idx}",
                params=params,
            )
            model.fit(dataset.X_train.iloc[train_idx], dataset.y_train.iloc[train_idx])
            pred[valid_idx] = np.asarray(model.predict(dataset.X_train.iloc[valid_idx]), dtype=float)
            if first_model is None:
                first_model = model

        missing_idx = np.where(np.isnan(pred))[0]
        if len(missing_idx) > 0:
            if first_model is None:
                raise RuntimeError(f"{model_name} expanding OOF 没有训练出任何 fold。")
            self.logger.info(
                "Expanding OOF 早期样本回填: model=%s rows=%s。该段位于 min_train_days 之前，仅用于训练候选特征。",
                model_name,
                len(missing_idx),
            )
            pred[missing_idx] = np.asarray(first_model.predict(dataset.X_train.iloc[missing_idx]), dtype=float)

        if not np.all(np.isfinite(pred)):
            raise RuntimeError(f"{model_name} 的 expanding OOF 预测包含非有限值。")
        self.logger.info(
            "已生成 expanding OOF 训练预测: model=%s, folds=%s, rows=%s",
            model_name,
            len(fold_dates),
            len(pred),
        )
        return pred

    def _build_oof_date_folds(self, dataset: DatasetBundle) -> list[tuple[np.ndarray, np.ndarray]]:
        """按日期生成 blocked OOF folds，返回 train_idx/valid_idx。"""
        n_folds = int(get_config(self.config, "window_rerank.oof.n_folds", 5))
        n_folds = max(2, n_folds)
        datetime_col = dataset.datetime_col
        dates = pd.to_datetime(dataset.train_frame[datetime_col]).dt.date
        unique_dates = np.array(sorted(dates.unique()))
        if len(unique_dates) < n_folds:
            n_folds = max(2, len(unique_dates))

        fold_dates = [arr for arr in np.array_split(unique_dates, n_folds) if len(arr) > 0]
        folds: list[tuple[np.ndarray, np.ndarray]] = []
        all_idx = np.arange(len(dataset.train_frame))
        for valid_dates in fold_dates:
            valid_mask = dates.isin(set(valid_dates)).to_numpy()
            train_idx = all_idx[~valid_mask]
            valid_idx = all_idx[valid_mask]
            if len(train_idx) == 0 or len(valid_idx) == 0:
                continue
            folds.append((train_idx, valid_idx))
        return folds

    def _predict_oof_single_model(
        self,
        model_name: str,
        dataset: DatasetBundle,
        folds: list[tuple[np.ndarray, np.ndarray]],
    ) -> np.ndarray:
        model_cfg = get_model_cfg_by_name(self.config, model_name, section="models")
        params = namespace_to_dict(getattr(model_cfg, "params", {})) or {}
        pred = np.full(len(dataset.X_train), np.nan, dtype=float)

        for fold_idx, (train_idx, valid_idx) in enumerate(folds, start=1):
            self.logger.info(
                "OOF 价格预测: model=%s fold=%s/%s train_rows=%s valid_rows=%s",
                model_name,
                fold_idx,
                len(folds),
                len(train_idx),
                len(valid_idx),
            )
            model = ModelRegistry.create(
                model_cfg.class_key,
                f"{model_name}_oof_{fold_idx}",
                params=params,
            )
            model.fit(dataset.X_train.iloc[train_idx], dataset.y_train.iloc[train_idx])
            pred[valid_idx] = np.asarray(model.predict(dataset.X_train.iloc[valid_idx]), dtype=float)

        missing = int(np.isnan(pred).sum())
        if missing > 0:
            raise RuntimeError(f"{model_name} 的 OOF 预测缺失 {missing} 行。")
        return pred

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
            if name in train_predictions:
                self.logger.warning("跳过重复融合候选: %s", name)
                return
            missing = [m for m in model_names if m not in train_predictions or m not in valid_predictions]
            if missing:
                self.logger.warning("跳过融合候选 %s，缺少组件预测: %s", name, missing)
                return
            weights_arr = np.asarray(weights, dtype=float)
            if len(weights_arr) != len(model_names):
                raise ValueError(f"融合候选 {name} 的 weights 数量与 model_names 不一致。")
            if not np.all(np.isfinite(weights_arr)) or float(weights_arr.sum()) <= 0:
                raise ValueError(f"融合候选 {name} 的 weights 非法: {weights}")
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

        custom_blends = list(get_config(self.config, "profit_pipeline.price_selection.custom_blends", []))
        for blend_cfg in custom_blends:
            blend = namespace_to_dict(blend_cfg) or {}
            if not bool(blend.get("enabled", False)):
                continue
            name = str(blend.get("name", ""))
            model_names = list(blend.get("model_names", []))
            weights = list(blend.get("weights", []))
            if not name or not model_names or not weights:
                raise ValueError(f"custom_blends 配置不完整: {blend}")
            add_blend(name, model_names, weights)

        auto_weight_blends = list(get_config(self.config, "profit_pipeline.price_selection.auto_weight_blends", []))
        for blend_cfg in auto_weight_blends:
            blend = namespace_to_dict(blend_cfg) or {}
            if not bool(blend.get("enabled", False)):
                continue
            self._add_auto_weight_blend_candidates(blend, add_blend)

    def _add_auto_weight_blend_candidates(self, blend: dict[str, Any], add_blend) -> None:
        """按配置自动展开 ML/DL 融合权重候选。

        深度模型小权重实验经常会因为权重过小而回退到原始 ML backbone。
        这个配置项把“要扫描哪些 DL 权重”从代码中抽出来：先固定一组基础 ML
        模型及其相对权重，再让目标模型在给定网格中占 1%、3%、5%、10%、
        20%、30%、40%、50% 等比例。每个权重都会成为普通 blend candidate，继续
        复用现有验证集收益排序、rolling stability 和导出逻辑。
        """
        name_prefix = str(blend.get("name_prefix") or blend.get("name") or "auto_weight_blend")
        base_model_names = [str(name) for name in list(blend.get("base_model_names", []))]
        target_model_name = str(blend.get("target_model_name", ""))
        target_weight_grid = [float(value) for value in list(blend.get("target_weight_grid", []))]
        if not name_prefix or not base_model_names or not target_model_name or not target_weight_grid:
            raise ValueError(f"auto_weight_blends 配置不完整: {blend}")

        base_weights = list(blend.get("base_weights", []))
        if base_weights:
            base_weights_arr = np.asarray(base_weights, dtype=float)
            if len(base_weights_arr) != len(base_model_names):
                raise ValueError(f"auto_weight_blends {name_prefix} 的 base_weights 数量与 base_model_names 不一致。")
            if not np.all(np.isfinite(base_weights_arr)) or float(base_weights_arr.sum()) <= 0:
                raise ValueError(f"auto_weight_blends {name_prefix} 的 base_weights 非法: {base_weights}")
            base_weights_arr = base_weights_arr / base_weights_arr.sum()
        else:
            base_weights_arr = np.full(len(base_model_names), 1.0 / len(base_model_names), dtype=float)

        for target_weight in target_weight_grid:
            if not np.isfinite(target_weight) or target_weight < 0.0 or target_weight >= 1.0:
                raise ValueError(
                    f"auto_weight_blends {name_prefix} 的 target_weight 必须位于 [0, 1)，当前={target_weight}"
                )
            ml_total_weight = 1.0 - float(target_weight)
            weights = (base_weights_arr * ml_total_weight).tolist() + [float(target_weight)]
            model_names = base_model_names + [target_model_name]
            candidate_name = f"{name_prefix}_dl{self._weight_label(target_weight)}"
            add_blend(candidate_name, model_names, weights)

    @staticmethod
    def _weight_label(weight: float) -> str:
        pct = int(round(float(weight) * 100))
        if abs(float(weight) * 100 - pct) < 1e-9:
            return f"{pct:03d}"
        bps = int(round(float(weight) * 10000))
        return f"{bps:04d}bp"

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
            return self._sort_by_mean_daily_profit(candidates)
        if select_by == "rmse":
            return sorted(candidates, key=lambda r: r.rmse)
        if select_by == "mae":
            return sorted(candidates, key=lambda r: r.mae)
        raise ValueError(f"未知价格候选选择指标: {select_by}")

    def _sort_by_mean_daily_profit(self, candidates: list[PriceCandidateResult]) -> list[PriceCandidateResult]:
        """按验证收益排序，并在收益近似打平时启用保守 tie-break。

        为什么需要 tie-break：
        - `mean_daily_profit` 是在同一个验证集上完成阈值搜索和候选选择后的结果；
        - 当两个候选只差几十元/天甚至几元/天时，这个差异通常小于验证集噪声；
        - 直接选择最高值会放大 winner's curse，容易错过泛化更稳的候选。

        配置项：
        - `profit_tie_tolerance_abs`: 日均收益绝对容忍区间，例如 100；
        - `profit_tie_tolerance_ratio`: 相对容忍区间，例如 0.005 表示 0.5%；
        - `preferred_candidates`: 线上历史更可信的候选优先级，越靠前越优先。

        只有落在 best_profit - tolerance 以内的候选会进入 tie-break；其他候选仍然
        严格按验证收益排序。
        """
        raw_sorted = sorted(candidates, key=lambda r: (r.mean_daily_profit, -r.negative_profit_days), reverse=True)
        if not raw_sorted:
            return raw_sorted

        if not bool(get_config(self.config, "profit_pipeline.price_selection.tie_break.enabled", False)):
            return raw_sorted

        top_profit = float(raw_sorted[0].mean_daily_profit)
        tol_abs = float(get_config(self.config, "profit_pipeline.price_selection.tie_break.profit_tie_tolerance_abs", 0.0))
        tol_ratio = float(get_config(self.config, "profit_pipeline.price_selection.tie_break.profit_tie_tolerance_ratio", 0.0))
        tolerance = max(0.0, tol_abs, abs(top_profit) * max(0.0, tol_ratio))
        if tolerance <= 0:
            return raw_sorted

        near_ties = [
            candidate
            for candidate in raw_sorted
            if top_profit - float(candidate.mean_daily_profit) <= tolerance
        ]
        if len(near_ties) <= 1:
            return raw_sorted

        near_names = [candidate.name for candidate in near_ties]
        tie_sorted = sorted(near_ties, key=self._profit_tie_break_key, reverse=True)
        selected = tie_sorted[0]
        if selected.name != raw_sorted[0].name:
            self.logger.info(
                "收益候选近似打平，启用 tie-break: tolerance=%.6f, raw_best=%s(%.6f), "
                "selected=%s(%.6f), near=%s",
                tolerance,
                raw_sorted[0].name,
                raw_sorted[0].mean_daily_profit,
                selected.name,
                selected.mean_daily_profit,
                near_names,
            )
        else:
            self.logger.info(
                "收益候选近似打平但保持 raw best: tolerance=%.6f, selected=%s, near=%s",
                tolerance,
                selected.name,
                near_names,
            )

        near_name_set = {candidate.name for candidate in near_ties}
        rest = [candidate for candidate in raw_sorted if candidate.name not in near_name_set]
        return tie_sorted + rest

    def _profit_tie_break_key(self, candidate: PriceCandidateResult) -> tuple[float, ...]:
        """收益近似打平时的稳定性/历史/简单性排序键，数值越大越优先。"""
        preferred = list(get_config(self.config, "profit_pipeline.price_selection.tie_break.preferred_candidates", []))
        preferred_rank = 0.0
        if candidate.name in preferred:
            preferred_rank = float(len(preferred) - preferred.index(candidate.name))

        stability = candidate.stability_score
        stability_key = -np.inf if stability is None or not np.isfinite(float(stability)) else float(stability)
        cv_neg = candidate.cv_mean_negative_profit_days
        cv_neg_key = 0.0 if cv_neg is None or not np.isfinite(float(cv_neg)) else float(cv_neg)

        return (
            stability_key,
            preferred_rank,
            self._candidate_simplicity_score(candidate),
            -float(candidate.negative_profit_days),
            -cv_neg_key,
            -float(candidate.mae),
            -float(candidate.rmse),
            float(candidate.mean_daily_profit),
        )

    @staticmethod
    def _candidate_simplicity_score(candidate: PriceCandidateResult) -> float:
        """给近似打平候选一个简单性分数。

        分数只用于收益近似打平时的 tie-break，不会覆盖明显收益差距。
        规则偏向组件少、权重均匀、无深度模型的候选；这是因为小样本竞赛中，
        复杂候选在线下收益只小幅领先时，泛化风险通常更高。
        """
        if candidate.kind == "single":
            return 100.0

        n_models = max(1, len(candidate.model_names))
        score = 70.0 - 8.0 * n_models

        weights = np.asarray(candidate.weights, dtype=float)
        if len(weights) > 0 and np.all(np.isfinite(weights)):
            equal = np.full(len(weights), 1.0 / len(weights))
            score -= float(np.abs(weights - equal).sum())

        deep_markers = ("dlinear", "nhits", "torch", "patch", "timesnet")
        if any(any(marker in name.lower() for marker in deep_markers) for name in candidate.model_names):
            score -= 5.0

        return float(score)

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
