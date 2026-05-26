"""
窗口分位数模型。

WQ-A 继续沿用 102/WU-A 的“窗口价值”思路，但把目标从窗口均值点估计改成
非对称分位数：

- 充电窗口关心低价是否足够低，使用较低分位数模型，例如 q25；
- 放电窗口关心高价是否足够高，使用较高分位数模型，例如 q75；
- 策略分数为 discharge_q75(td) - charge_q25(tc)，比均值更贴近“找低谷和高峰”。

这不是风险过滤，也不是 v3 候选收益回归；它仍然生成每日一个合法充放电窗口，
但窗口选择依据更接近套利所需的上下沿价格。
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
from .window_utility import WindowUtilitySelector


@dataclass
class WindowQuantileResult:
    """窗口分位数实验结果。"""

    validation_summary: pd.DataFrame
    valid_daily: pd.DataFrame
    test_daily: pd.DataFrame
    submissions: dict[str, pd.DataFrame]
    summary: dict[str, Any]


class WindowQuantileSelector(WindowUtilitySelector):
    """训练充电侧低分位和放电侧高分位窗口模型，并导出 WQ-A 候选。"""

    def fit_select_apply(
        self,
        dataset: DatasetBundle,
        full_bundle: FullTrainTestBundle,
        valid_price_pred: np.ndarray,
        full_train_price_pred: np.ndarray,
        test_price_pred: np.ndarray,
        price_threshold: float,
        base_candidate_name: str,
    ) -> WindowQuantileResult:
        charge_model = self._fit_quantile_window_model(
            name="window_quantile_charge",
            cfg_path="window_quantile.charge_model",
            frame=dataset.train_frame,
            X=dataset.X_train,
            target_kind="window_mean",
            quantile=float(self._cfg("charge_quantile", 0.25)),
        )
        discharge_model = self._fit_quantile_window_model(
            name="window_quantile_discharge",
            cfg_path="window_quantile.discharge_model",
            frame=dataset.train_frame,
            X=dataset.X_train,
            target_kind="window_mean",
            quantile=float(self._cfg("discharge_quantile", 0.75)),
        )
        valid_pred = self._predict_quantile_daily_signals(
            frame=dataset.valid_frame,
            X=dataset.X_valid,
            charge_model=charge_model,
            discharge_model=discharge_model,
            base_price_pred=valid_price_pred,
        )
        valid_eval = self._evaluate_validation(
            frame=dataset.valid_frame,
            daily_signals=valid_pred,
            base_price_pred=valid_price_pred,
            price_threshold=float(price_threshold),
        )

        full_charge_model = self._fit_quantile_window_model(
            name="window_quantile_charge_full",
            cfg_path="window_quantile.charge_model",
            frame=full_bundle.train_frame,
            X=full_bundle.X_train,
            target_kind="window_mean",
            quantile=float(self._cfg("charge_quantile", 0.25)),
        )
        full_discharge_model = self._fit_quantile_window_model(
            name="window_quantile_discharge_full",
            cfg_path="window_quantile.discharge_model",
            frame=full_bundle.train_frame,
            X=full_bundle.X_train,
            target_kind="window_mean",
            quantile=float(self._cfg("discharge_quantile", 0.75)),
        )
        test_pred = self._predict_quantile_daily_signals(
            frame=full_bundle.test_frame,
            X=full_bundle.X_test,
            charge_model=full_charge_model,
            discharge_model=full_discharge_model,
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
            "experiment": str(self._cfg("experiment", "WQ-A")),
            "base_candidate_name": base_candidate_name,
            "charge_quantile": float(self._cfg("charge_quantile", 0.25)),
            "discharge_quantile": float(self._cfg("discharge_quantile", 0.75)),
            "base_valid_mean_daily_profit": float(valid_eval["base_mean_daily_profit"].iloc[0]),
            "best_method": best_row.get("method"),
            "best_alpha": None if pd.isna(best_row.get("alpha")) else float(best_row.get("alpha")),
            "best_threshold": float(best_row.get("threshold", 0.0)),
            "best_mean_daily_profit": float(best_row.get("mean_daily_profit", 0.0)),
            "best_delta_vs_base": float(best_row.get("delta_vs_base", 0.0)),
            "exported_files": list(submissions),
        }
        return WindowQuantileResult(
            validation_summary=valid_eval,
            valid_daily=valid_daily,
            test_daily=test_daily,
            submissions=submissions,
            summary=summary,
        )

    def _fit_quantile_window_model(
        self,
        name: str,
        cfg_path: str,
        frame: pd.DataFrame,
        X: pd.DataFrame,
        target_kind: str,
        quantile: float,
    ) -> BasePriceModel:
        """训练窗口分位数模型。

        `window_quantile.charge_quantile` / `discharge_quantile` 是实验语义上的
        控制开关；这里会把它同步写入底层 `GradientBoostingRegressor.alpha`，
        避免配置中分位数说明和实际模型参数不一致。
        """
        train_X, target = self._build_slot_training_matrix(frame, X, target_kind)
        class_key = str(get_config(self.config, f"{cfg_path}.class_key", "gradient_boosting"))
        params = namespace_to_dict(get_config(self.config, f"{cfg_path}.params", {})) or {}
        if class_key == "gradient_boosting" or str(params.get("loss", "")) == "quantile":
            params["loss"] = "quantile"
            params["alpha"] = float(quantile)
        self.logger.info(
            "训练窗口分位数模型: %s target=%s quantile=%.3f rows=%s",
            name,
            target_kind,
            quantile,
            len(train_X),
        )
        model = ModelRegistry.create(class_key, name, params=params)
        model.fit(train_X, pd.Series(target, index=train_X.index))
        return model

    def _predict_quantile_daily_signals(
        self,
        frame: pd.DataFrame,
        X: pd.DataFrame,
        charge_model,
        discharge_model,
        base_price_pred: np.ndarray,
    ) -> pd.DataFrame:
        frame_sorted, X_sorted = self._sort_frame_and_matrix(frame, X)
        base_price_pred = np.asarray(base_price_pred, dtype=float)
        order = pd.to_datetime(frame.reset_index(drop=True)[self.datetime_col]).sort_values().index.to_numpy()
        base_sorted = base_price_pred[order]
        charge_pred = np.asarray(charge_model.predict(X_sorted), dtype=float)
        discharge_pred = np.asarray(discharge_model.predict(X_sorted), dtype=float)

        tmp = frame_sorted[[self.datetime_col]].copy()
        tmp[self.datetime_col] = pd.to_datetime(tmp[self.datetime_col])
        tmp["date"] = tmp[self.datetime_col].dt.date
        tmp["slot"] = tmp.groupby("date").cumcount()
        tmp["base_price_pred"] = base_sorted
        tmp["charge_window_q_pred"] = charge_pred
        tmp["discharge_window_q_pred"] = discharge_pred
        tmp["quantile_spread_pred"] = discharge_pred - charge_pred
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
        method_specs: list[tuple[str, float | None]] = [("window_quantile", None)]
        for alpha in list(self._cfg("blend_alpha_grid", [0.05, 0.10, 0.15, 0.20])):
            method_specs.append(("window_quantile_blend_052", float(alpha)))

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
            if (
                method not in selected_by_method
                or best["mean_daily_profit"] > rows[selected_by_method[method]]["mean_daily_profit"]
            ):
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
            "window_quantile": "output_window_quantile.csv",
            "window_quantile_blend_052": "output_window_quantile_blend_052.csv",
        }
        for method, idx in selected_by_method.items():
            rows[idx]["selected_for_export"] = 1
            rows[idx]["output_filename"] = output_names[method]
        return pd.DataFrame(rows).sort_values(["mean_daily_profit", "delta_vs_base"], ascending=False).reset_index(drop=True)

    def _select_day_windows(
        self,
        day_df: pd.DataFrame,
        method: str,
        alpha: float | None,
    ) -> tuple[int, int, float, int, int]:
        base_prices = day_df["base_price_pred"].to_numpy(dtype=float)
        base_tc, base_td, base_score = self._best_pair_from_start_values(base_prices, score_kind="price")
        if method == "base_price_only":
            return base_tc, base_td, base_score, base_tc, base_td

        charge_q = day_df["charge_window_q_pred"].to_numpy(dtype=float)
        discharge_q = day_df["discharge_window_q_pred"].to_numpy(dtype=float)
        if method == "window_quantile":
            tc, td, score = self._best_quantile_pair(charge_q, discharge_q)
        elif method == "window_quantile_blend_052":
            tc, td, score = self._best_quantile_blend_pair(
                base_prices,
                charge_q,
                discharge_q,
                float(alpha or 0.0),
            )
        else:
            raise ValueError(f"未知 window quantile method: {method}")
        return tc, td, score, base_tc, base_td

    def _best_quantile_pair(self, charge_q: np.ndarray, discharge_q: np.ndarray) -> tuple[int, int, float]:
        max_charge_start = self.points_per_day - self.window_size - self.discharge_window_size
        max_discharge_start = self.points_per_day - self.discharge_window_size
        charge_start = np.asarray(charge_q, dtype=float)[: max_discharge_start + 1]
        discharge_start = np.asarray(discharge_q, dtype=float)[: max_discharge_start + 1]
        best_tc = 0
        best_td = self.window_size
        best_score = -np.inf
        for tc in range(0, max_charge_start + 1):
            for td in range(tc + self.window_size, max_discharge_start + 1):
                score = self.power_abs * self.window_size * float(discharge_start[td] - charge_start[tc])
                if score > best_score:
                    best_score = score
                    best_tc = tc
                    best_td = td
        return int(best_tc), int(best_td), float(best_score)

    def _best_quantile_blend_pair(
        self,
        base_prices: np.ndarray,
        charge_q: np.ndarray,
        discharge_q: np.ndarray,
        alpha: float,
    ) -> tuple[int, int, float]:
        max_charge_start = self.points_per_day - self.window_size - self.discharge_window_size
        max_discharge_start = self.points_per_day - self.discharge_window_size
        cumsum = np.concatenate([[0.0], np.cumsum(base_prices)])
        base_start_sum = cumsum[self.window_size :] - cumsum[: -self.window_size]
        charge_start = np.asarray(charge_q, dtype=float)[: max_discharge_start + 1]
        discharge_start = np.asarray(discharge_q, dtype=float)[: max_discharge_start + 1]
        best_tc = 0
        best_td = self.window_size
        best_score = -np.inf
        for tc in range(0, max_charge_start + 1):
            for td in range(tc + self.window_size, max_discharge_start + 1):
                base_profit = self.power_abs * float(base_start_sum[td] - base_start_sum[tc])
                quantile_profit = self.power_abs * self.window_size * float(discharge_start[td] - charge_start[tc])
                score = (1.0 - alpha) * base_profit + alpha * quantile_profit
                if score > best_score:
                    best_score = score
                    best_tc = tc
                    best_td = td
        return int(best_tc), int(best_td), float(best_score)

    def _cfg(self, key: str, default: Any) -> Any:
        from ..utils.config_utils import get_config

        return get_config(self.config, f"window_quantile.{key}", default)
