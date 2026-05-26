"""
窗口价值模型。

WU-A 的目标是修正“点价格回归”和“8 点窗口套利收益”之间的目标错位：

- price-only 先预测 96 个点价格，再在策略层对连续 8 点求和；
- 本模块直接学习“以当前 slot 为起点的未来 8 点窗口均价”和“该窗口在当天
  的相对高低排名”；
- 决策时仍遵守赛题约束：先充电、后放电，充放电窗口各连续 8 点。

它不同于 v3 window rerank：v3 学的是 (tc, td) 候选对收益，候选行之间高度
相关，有效样本更接近日数；WU-A 学的是 slot 级窗口价值，样本是 day*89，
目标也比单点价格更平滑，更接近储能套利真正关心的窗口均值。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from ..data.pipeline import FullTrainTestBundle
from ..data.splitter import DatasetBundle
from ..models.base import BasePriceModel
from ..models.registry import ModelRegistry
from ..utils.config_utils import get_config, namespace_to_dict
from ..utils.logging import get_logger


@dataclass
class WindowUtilityResult:
    """窗口价值实验结果。"""

    validation_summary: pd.DataFrame
    valid_daily: pd.DataFrame
    test_daily: pd.DataFrame
    submissions: dict[str, pd.DataFrame]
    summary: dict[str, Any]


class WindowUtilitySelector:
    """训练窗口均值/窗口排名模型，并导出 WU-A 候选策略。"""

    def __init__(self, config: Any):
        self.config = config
        self.logger = get_logger(self.__class__.__name__)
        self.datetime_col = config.data.datetime_col
        self.target_col = config.data.target_col
        self.strategy_cfg = self._strategy_params()
        self.points_per_day = int(self.strategy_cfg["points_per_day"])
        self.window_size = int(self.strategy_cfg["charge_window_size"])
        self.discharge_window_size = int(self.strategy_cfg["discharge_window_size"])
        if self.window_size != self.discharge_window_size:
            raise ValueError("window_utility 当前要求 charge/discharge window size 相同。")
        self.power_abs = int(self.strategy_cfg["power_abs"])

    def fit_select_apply(
        self,
        dataset: DatasetBundle,
        full_bundle: FullTrainTestBundle,
        valid_price_pred: np.ndarray,
        full_train_price_pred: np.ndarray,
        test_price_pred: np.ndarray,
        price_threshold: float,
        base_candidate_name: str,
    ) -> WindowUtilityResult:
        """训练验证折模型、选择阈值，然后全量重训并生成测试提交。"""
        mean_model = self._fit_window_model(
            name="window_utility_mean",
            cfg_path="window_utility.mean_model",
            frame=dataset.train_frame,
            X=dataset.X_train,
            target_kind="window_mean",
        )
        rank_model = self._fit_window_model(
            name="window_utility_rank",
            cfg_path="window_utility.rank_model",
            frame=dataset.train_frame,
            X=dataset.X_train,
            target_kind="window_rank",
        )

        valid_pred = self._predict_daily_signals(
            frame=dataset.valid_frame,
            X=dataset.X_valid,
            mean_model=mean_model,
            rank_model=rank_model,
            base_price_pred=valid_price_pred,
        )
        valid_eval = self._evaluate_validation(
            frame=dataset.valid_frame,
            daily_signals=valid_pred,
            base_price_pred=valid_price_pred,
            price_threshold=float(price_threshold),
        )

        full_mean_model = self._fit_window_model(
            name="window_utility_mean_full",
            cfg_path="window_utility.mean_model",
            frame=full_bundle.train_frame,
            X=full_bundle.X_train,
            target_kind="window_mean",
        )
        full_rank_model = self._fit_window_model(
            name="window_utility_rank_full",
            cfg_path="window_utility.rank_model",
            frame=full_bundle.train_frame,
            X=full_bundle.X_train,
            target_kind="window_rank",
        )
        test_pred = self._predict_daily_signals(
            frame=full_bundle.test_frame,
            X=full_bundle.X_test,
            mean_model=full_mean_model,
            rank_model=full_rank_model,
            base_price_pred=test_price_pred,
        )

        submissions: dict[str, pd.DataFrame] = {}
        test_daily_parts: list[pd.DataFrame] = []
        selected_rows = valid_eval.loc[valid_eval["selected_for_export"] == 1].copy()
        for _, row in selected_rows.iterrows():
            method = str(row["method"])
            alpha = None if pd.isna(row.get("alpha")) else float(row["alpha"])
            threshold = float(row["threshold"])
            filename = str(row["output_filename"])
            submission, daily = self._make_submission(
                frame=full_bundle.test_frame,
                daily_signals=test_pred,
                base_price_pred=test_price_pred,
                method=method,
                threshold=threshold,
                alpha=alpha,
                include_actual=False,
            )
            submissions[filename] = submission
            daily["output_filename"] = filename
            test_daily_parts.append(daily)

        valid_daily = self._collect_valid_daily_reports(
            frame=dataset.valid_frame,
            daily_signals=valid_pred,
            base_price_pred=valid_price_pred,
            validation_summary=valid_eval,
        )
        test_daily = pd.concat(test_daily_parts, ignore_index=True) if test_daily_parts else pd.DataFrame()

        best_row = valid_eval.sort_values("mean_daily_profit", ascending=False).iloc[0].to_dict()
        summary = {
            "experiment": str(get_config(self.config, "window_utility.experiment", "WU-A")),
            "base_candidate_name": base_candidate_name,
            "base_valid_mean_daily_profit": float(valid_eval["base_mean_daily_profit"].iloc[0]),
            "best_method": best_row.get("method"),
            "best_alpha": None if pd.isna(best_row.get("alpha")) else float(best_row.get("alpha")),
            "best_threshold": float(best_row.get("threshold", 0.0)),
            "best_mean_daily_profit": float(best_row.get("mean_daily_profit", 0.0)),
            "best_delta_vs_base": float(best_row.get("delta_vs_base", 0.0)),
            "exported_files": list(submissions),
        }
        return WindowUtilityResult(
            validation_summary=valid_eval,
            valid_daily=valid_daily,
            test_daily=test_daily,
            submissions=submissions,
            summary=summary,
        )

    def _fit_window_model(
        self,
        name: str,
        cfg_path: str,
        frame: pd.DataFrame,
        X: pd.DataFrame,
        target_kind: str,
    ) -> BasePriceModel:
        train_X, target = self._build_slot_training_matrix(frame, X, target_kind)
        class_key = str(get_config(self.config, f"{cfg_path}.class_key", "extra_trees"))
        params = namespace_to_dict(get_config(self.config, f"{cfg_path}.params", {})) or {}
        self.logger.info("训练窗口价值模型: %s target=%s rows=%s", name, target_kind, len(train_X))
        model = ModelRegistry.create(class_key, name, params=params)
        model.fit(train_X, pd.Series(target, index=train_X.index))
        return model

    def _build_slot_training_matrix(
        self,
        frame: pd.DataFrame,
        X: pd.DataFrame,
        target_kind: str,
    ) -> tuple[pd.DataFrame, np.ndarray]:
        frame_sorted, X_sorted = self._sort_frame_and_matrix(frame, X)
        target_frame = self._build_window_targets(frame_sorted)
        valid_mask = target_frame["window_mean_target"].notna().to_numpy()
        if target_kind == "window_mean":
            y = target_frame.loc[valid_mask, "window_mean_target"].to_numpy(dtype=float)
        elif target_kind == "window_rank":
            y = target_frame.loc[valid_mask, "window_rank_target"].to_numpy(dtype=float)
        else:
            raise ValueError(f"未知 window utility target_kind: {target_kind}")
        return X_sorted.loc[valid_mask].reset_index(drop=True), y

    def _build_window_targets(self, frame: pd.DataFrame) -> pd.DataFrame:
        output = frame[[self.datetime_col, self.target_col]].copy()
        output[self.datetime_col] = pd.to_datetime(output[self.datetime_col])
        output["date"] = output[self.datetime_col].dt.date
        output["slot"] = output.groupby("date").cumcount()
        output["window_mean_target"] = np.nan
        output["window_rank_target"] = np.nan

        max_start = self.points_per_day - self.window_size
        for _, day_df in output.groupby("date", sort=True):
            if len(day_df) != self.points_per_day:
                continue
            values = day_df[self.target_col].to_numpy(dtype=float)
            cumsum = np.concatenate([[0.0], np.cumsum(values)])
            means = (cumsum[self.window_size :] - cumsum[: -self.window_size]) / float(self.window_size)
            means = means[: max_start + 1]
            idx = day_df.index[: len(means)]
            output.loc[idx, "window_mean_target"] = means
            if len(means) > 1:
                ranks = pd.Series(means).rank(method="average", ascending=True).to_numpy(dtype=float)
                ranks = (ranks - 1.0) / float(len(means) - 1)
            else:
                ranks = np.zeros(len(means), dtype=float)
            output.loc[idx, "window_rank_target"] = ranks
        return output

    def _predict_daily_signals(
        self,
        frame: pd.DataFrame,
        X: pd.DataFrame,
        mean_model: BasePriceModel,
        rank_model: BasePriceModel,
        base_price_pred: np.ndarray,
    ) -> pd.DataFrame:
        frame_sorted, X_sorted = self._sort_frame_and_matrix(frame, X)
        base_price_pred = np.asarray(base_price_pred, dtype=float)
        order = pd.to_datetime(frame.reset_index(drop=True)[self.datetime_col]).sort_values().index.to_numpy()
        base_sorted = base_price_pred[order]
        mean_pred = np.asarray(mean_model.predict(X_sorted), dtype=float)
        rank_pred = np.asarray(rank_model.predict(X_sorted), dtype=float)
        rank_pred = np.clip(rank_pred, 0.0, 1.0)

        tmp = frame_sorted[[self.datetime_col]].copy()
        tmp[self.datetime_col] = pd.to_datetime(tmp[self.datetime_col])
        tmp["date"] = tmp[self.datetime_col].dt.date
        tmp["slot"] = tmp.groupby("date").cumcount()
        tmp["base_price_pred"] = base_sorted
        tmp["window_mean_pred"] = mean_pred
        tmp["window_rank_pred"] = rank_pred
        return tmp

    def _evaluate_validation(
        self,
        frame: pd.DataFrame,
        daily_signals: pd.DataFrame,
        base_price_pred: np.ndarray,
        price_threshold: float,
    ) -> pd.DataFrame:
        base_daily = self._evaluate_one_method(
            frame=frame,
            daily_signals=daily_signals,
            base_price_pred=base_price_pred,
            method="base_price_only",
            threshold=price_threshold,
            alpha=None,
            include_actual=True,
        )
        base_mean = float(base_daily["actual_profit"].mean()) if len(base_daily) else 0.0
        base_trade_days = int(base_daily["traded"].sum()) if len(base_daily) else 0
        base_neg_days = int(((base_daily["actual_profit"] < 0) & (base_daily["traded"] == 1)).sum()) if len(base_daily) else 0

        rows: list[dict[str, Any]] = []
        method_specs = [("window_mean", None), ("window_rank", None)]
        for alpha in list(get_config(self.config, "window_utility.blend_alpha_grid", [0.15, 0.25, 0.35])):
            method_specs.append(("window_mean_blend_052", float(alpha)))

        selected_by_method: dict[str, int] = {}
        for method, alpha in method_specs:
            candidate_daily = self._search_threshold(
                frame=frame,
                daily_signals=daily_signals,
                base_price_pred=base_price_pred,
                method=method,
                alpha=alpha,
            )
            best = candidate_daily.iloc[0].to_dict()
            key = method
            if method not in selected_by_method or best["mean_daily_profit"] > rows[selected_by_method[method]]["mean_daily_profit"]:
                selected_by_method[method] = len(rows)
            rows.append(
                {
                    "method": method,
                    "alpha": alpha,
                    "threshold": float(best["threshold"]),
                    "mean_daily_profit": float(best["mean_daily_profit"]),
                    "total_profit": float(best["total_profit"]),
                    "std_daily_profit": float(best["std_daily_profit"]),
                    "trade_days": int(best["trade_days"]),
                    "negative_profit_days": int(best["negative_profit_days"]),
                    "total_days": int(best["total_days"]),
                    "changed_window_days": int(best["changed_window_days"]),
                    "base_mean_daily_profit": base_mean,
                    "base_trade_days": base_trade_days,
                    "base_negative_profit_days": base_neg_days,
                    "delta_vs_base": float(best["mean_daily_profit"] - base_mean),
                    "selected_for_export": 0,
                    "output_filename": "",
                }
            )

        output_names = {
            "window_mean": "output_window_mean.csv",
            "window_rank": "output_window_rank.csv",
            "window_mean_blend_052": "output_window_mean_blend_052.csv",
        }
        for method, idx in selected_by_method.items():
            rows[idx]["selected_for_export"] = 1
            rows[idx]["output_filename"] = output_names[method]
        return pd.DataFrame(rows).sort_values(["mean_daily_profit", "delta_vs_base"], ascending=False).reset_index(drop=True)

    def _search_threshold(
        self,
        frame: pd.DataFrame,
        daily_signals: pd.DataFrame,
        base_price_pred: np.ndarray,
        method: str,
        alpha: float | None,
    ) -> pd.DataFrame:
        raw_daily = self._evaluate_one_method(
            frame=frame,
            daily_signals=daily_signals,
            base_price_pred=base_price_pred,
            method=method,
            threshold=-np.inf,
            alpha=alpha,
            include_actual=True,
        )
        if len(raw_daily) == 0:
            return pd.DataFrame([self._empty_threshold_row(0.0)])
        scores = raw_daily["score"].to_numpy(dtype=float)
        finite_scores = scores[np.isfinite(scores)]
        if len(finite_scores) == 0:
            thresholds = np.array([0.0])
        else:
            thresholds = np.unique(
                np.concatenate(
                    [
                        np.array([0.0]),
                        np.nanpercentile(finite_scores, [5, 10, 20, 30, 40, 50, 60, 70, 80, 90]),
                        np.linspace(0.0, max(1.0, float(np.nanmax(finite_scores))) * 0.95, 25),
                    ]
                )
            )
            thresholds = thresholds[np.isfinite(thresholds)]
        records = []
        base_tc = raw_daily["base_tc"].to_numpy(dtype=int)
        base_td = raw_daily["base_td"].to_numpy(dtype=int)
        for th in thresholds:
            traded = raw_daily["score"].to_numpy(dtype=float) > float(th)
            profits = np.where(traded, raw_daily["actual_profit"].to_numpy(dtype=float), 0.0)
            changed = traded & (
                (raw_daily["tc"].to_numpy(dtype=int) != base_tc)
                | (raw_daily["td"].to_numpy(dtype=int) != base_td)
            )
            records.append(
                {
                    "threshold": float(th),
                    "mean_daily_profit": float(np.mean(profits)),
                    "total_profit": float(np.sum(profits)),
                    "std_daily_profit": float(np.std(profits, ddof=0)),
                    "trade_days": int(np.sum(traded)),
                    "negative_profit_days": int(np.sum((profits < 0) & traded)),
                    "total_days": int(len(raw_daily)),
                    "changed_window_days": int(np.sum(changed)),
                }
            )
        return (
            pd.DataFrame(records)
            .sort_values(["mean_daily_profit", "negative_profit_days"], ascending=[False, True])
            .reset_index(drop=True)
        )

    def _evaluate_one_method(
        self,
        frame: pd.DataFrame,
        daily_signals: pd.DataFrame,
        base_price_pred: np.ndarray,
        method: str,
        threshold: float,
        alpha: float | None,
        include_actual: bool,
    ) -> pd.DataFrame:
        submission, daily = self._make_submission(
            frame=frame,
            daily_signals=daily_signals,
            base_price_pred=base_price_pred,
            method=method,
            threshold=threshold,
            alpha=alpha,
            include_actual=include_actual,
        )
        return daily

    def _make_submission(
        self,
        frame: pd.DataFrame,
        daily_signals: pd.DataFrame,
        base_price_pred: np.ndarray,
        method: str,
        threshold: float,
        alpha: float | None,
        include_actual: bool,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        frame_sorted, _ = self._sort_frame_and_matrix(frame, pd.DataFrame(index=range(len(frame))))
        signal = daily_signals.sort_values(self.datetime_col).reset_index(drop=True)
        base_price = signal["base_price_pred"].to_numpy(dtype=float)
        outputs: list[pd.DataFrame] = []
        daily_rows: list[dict[str, Any]] = []

        for date, day_df in signal.groupby("date", sort=True):
            if len(day_df) != self.points_per_day:
                continue
            idx = day_df.index.to_numpy()
            raw_day = frame_sorted.iloc[idx].copy()
            tc, td, score, base_tc, base_td = self._select_day_windows(day_df, method=method, alpha=alpha)
            power = np.zeros(self.points_per_day, dtype=int)
            traded = int(score > threshold)
            if traded:
                power[tc : tc + self.window_size] = -self.power_abs
                power[td : td + self.window_size] = self.power_abs
            actual_profit = np.nan
            if include_actual and self.target_col in raw_day.columns:
                actual_profit = float(np.sum(raw_day[self.target_col].to_numpy(dtype=float) * power))
            outputs.append(
                pd.DataFrame(
                    {
                        self.datetime_col: raw_day[self.datetime_col].values,
                        "实时价格": base_price[idx],
                        "power": power,
                    }
                )
            )
            daily_rows.append(
                {
                    "date": date,
                    "method": method,
                    "alpha": alpha,
                    "threshold": float(threshold),
                    "tc": int(tc),
                    "td": int(td),
                    "base_tc": int(base_tc),
                    "base_td": int(base_td),
                    "score": float(score),
                    "traded": traded,
                    "actual_profit": actual_profit,
                    "changed_vs_base": int((tc != base_tc or td != base_td) and traded),
                }
            )
        submission = pd.concat(outputs, ignore_index=True) if outputs else pd.DataFrame(columns=[self.datetime_col, "实时价格", "power"])
        return submission, pd.DataFrame(daily_rows)

    def _select_day_windows(self, day_df: pd.DataFrame, method: str, alpha: float | None) -> tuple[int, int, float, int, int]:
        base_prices = day_df["base_price_pred"].to_numpy(dtype=float)
        mean_pred = day_df["window_mean_pred"].to_numpy(dtype=float)
        rank_pred = day_df["window_rank_pred"].to_numpy(dtype=float)
        base_tc, base_td, base_score = self._best_pair_from_start_values(base_prices, score_kind="price")

        if method == "base_price_only":
            return base_tc, base_td, base_score, base_tc, base_td
        if method == "window_mean":
            tc, td, score = self._best_pair_from_start_values(mean_pred, score_kind="mean")
        elif method == "window_rank":
            tc, td, score = self._best_pair_from_start_values(rank_pred, score_kind="rank")
        elif method == "window_mean_blend_052":
            tc, td, score = self._best_blend_pair(base_prices, mean_pred, float(alpha or 0.0))
        else:
            raise ValueError(f"未知 window utility method: {method}")
        return tc, td, score, base_tc, base_td

    def _best_pair_from_start_values(self, values: np.ndarray, score_kind: str) -> tuple[int, int, float]:
        max_charge_start = self.points_per_day - self.window_size - self.discharge_window_size
        max_discharge_start = self.points_per_day - self.discharge_window_size
        best_tc = 0
        best_td = self.window_size
        best_score = -np.inf

        if score_kind == "price":
            cumsum = np.concatenate([[0.0], np.cumsum(values)])
            start_scores = cumsum[self.window_size :] - cumsum[: -self.window_size]
        else:
            start_scores = np.asarray(values, dtype=float)[: max_discharge_start + 1]

        for tc in range(0, max_charge_start + 1):
            for td in range(tc + self.window_size, max_discharge_start + 1):
                if score_kind == "rank":
                    score = float(start_scores[td] - start_scores[tc])
                elif score_kind == "mean":
                    score = float(self.power_abs * self.window_size * (start_scores[td] - start_scores[tc]))
                else:
                    score = float(self.power_abs * (start_scores[td] - start_scores[tc]))
                if score > best_score:
                    best_score = score
                    best_tc = tc
                    best_td = td
        return int(best_tc), int(best_td), float(best_score)

    def _best_blend_pair(self, base_prices: np.ndarray, mean_pred: np.ndarray, alpha: float) -> tuple[int, int, float]:
        max_charge_start = self.points_per_day - self.window_size - self.discharge_window_size
        max_discharge_start = self.points_per_day - self.discharge_window_size
        cumsum = np.concatenate([[0.0], np.cumsum(base_prices)])
        base_start_sum = cumsum[self.window_size :] - cumsum[: -self.window_size]
        mean_start = np.asarray(mean_pred, dtype=float)[: max_discharge_start + 1]
        best_tc = 0
        best_td = self.window_size
        best_score = -np.inf
        for tc in range(0, max_charge_start + 1):
            for td in range(tc + self.window_size, max_discharge_start + 1):
                base_profit = self.power_abs * float(base_start_sum[td] - base_start_sum[tc])
                mean_profit = self.power_abs * self.window_size * float(mean_start[td] - mean_start[tc])
                score = (1.0 - alpha) * base_profit + alpha * mean_profit
                if score > best_score:
                    best_score = score
                    best_tc = tc
                    best_td = td
        return int(best_tc), int(best_td), float(best_score)

    def _collect_valid_daily_reports(
        self,
        frame: pd.DataFrame,
        daily_signals: pd.DataFrame,
        base_price_pred: np.ndarray,
        validation_summary: pd.DataFrame,
    ) -> pd.DataFrame:
        parts = []
        for _, row in validation_summary.iterrows():
            if int(row["selected_for_export"]) != 1:
                continue
            _, daily = self._make_submission(
                frame=frame,
                daily_signals=daily_signals,
                base_price_pred=base_price_pred,
                method=str(row["method"]),
                threshold=float(row["threshold"]),
                alpha=None if pd.isna(row.get("alpha")) else float(row["alpha"]),
                include_actual=True,
            )
            daily["output_filename"] = str(row["output_filename"])
            parts.append(daily)
        return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()

    def _sort_frame_and_matrix(self, frame: pd.DataFrame, X: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        frame_reset = frame.reset_index(drop=True)
        X_reset = X.reset_index(drop=True)
        order = pd.to_datetime(frame_reset[self.datetime_col]).sort_values().index.to_numpy()
        return frame_reset.iloc[order].reset_index(drop=True), X_reset.iloc[order].reset_index(drop=True)

    def _empty_threshold_row(self, threshold: float) -> dict[str, Any]:
        return {
            "threshold": float(threshold),
            "mean_daily_profit": 0.0,
            "total_profit": 0.0,
            "std_daily_profit": 0.0,
            "trade_days": 0,
            "negative_profit_days": 0,
            "total_days": 0,
            "changed_window_days": 0,
        }

    def _strategy_params(self) -> dict[str, Any]:
        params = namespace_to_dict(get_config(self.config, "backtest.strategy_params", {})) or {}
        return {
            "points_per_day": int(params.get("points_per_day", 96)),
            "charge_window_size": int(params.get("charge_window_size", 8)),
            "discharge_window_size": int(params.get("discharge_window_size", 8)),
            "power_abs": int(params.get("power_abs", 1000)),
        }
