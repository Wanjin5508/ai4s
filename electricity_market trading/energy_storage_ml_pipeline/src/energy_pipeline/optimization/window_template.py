"""
Oracle window template strategy.

TEMPLATE-A is a constrained strategy-layer experiment after WU-A/WQ-A failed
to generalize. Instead of freely moving charge/discharge windows across all
96 slots, this module extracts a small pool of high-frequency oracle windows
from historical real prices and only lets the test strategy choose among those
templates.

The purpose is not to predict a more accurate 96-point price curve. It is to
reduce strategy variance: if a replacement window is not one of the historically
repeated profitable shapes, it should not override the strong 052 price-only
baseline.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from ..data.pipeline import FullTrainTestBundle
from ..data.splitter import DatasetBundle
from ..utils.config_utils import get_config
from .threshold_search import optimize_one_day_strategy
from .window_utility import WindowUtilitySelector


@dataclass
class WindowTemplateResult:
    """Window template experiment outputs."""

    validation_summary: pd.DataFrame
    template_pool: pd.DataFrame
    template_train_daily: pd.DataFrame
    valid_daily: pd.DataFrame
    test_daily: pd.DataFrame
    submissions: dict[str, pd.DataFrame]
    summary: dict[str, Any]


class WindowTemplateSelector(WindowUtilitySelector):
    """Build oracle window templates and export constrained replacement candidates."""

    def fit_select_apply(
        self,
        dataset: DatasetBundle,
        full_bundle: FullTrainTestBundle,
        valid_price_pred: np.ndarray,
        test_price_pred: np.ndarray,
        price_threshold: float,
        base_candidate_name: str,
    ) -> WindowTemplateResult:
        validation_pool, validation_train_daily = self._build_template_pool(
            dataset.train_frame,
            pool_source="validation_train",
        )
        valid_eval = self._evaluate_validation(
            frame=dataset.valid_frame,
            base_price_pred=valid_price_pred,
            template_pool=validation_pool,
            price_threshold=float(price_threshold),
        )

        full_pool, full_train_daily = self._build_template_pool(
            full_bundle.train_frame,
            pool_source="full_train",
        )
        submissions: dict[str, pd.DataFrame] = {}
        test_daily_parts: list[pd.DataFrame] = []
        selected_rows = valid_eval.loc[valid_eval["selected_for_export"] == 1].copy()
        for _, row in selected_rows.iterrows():
            method = str(row["method"])
            threshold = None if pd.isna(row.get("threshold")) else float(row["threshold"])
            margin = None if pd.isna(row.get("margin")) else float(row["margin"])
            filename = str(row["output_filename"])
            submission, daily = self._make_submission(
                frame=full_bundle.test_frame,
                base_price_pred=test_price_pred,
                template_pool=full_pool,
                method=method,
                threshold=threshold,
                margin=margin,
                price_threshold=float(price_threshold),
                include_actual=False,
            )
            submissions[filename] = submission
            daily["output_filename"] = filename
            test_daily_parts.append(daily)

        valid_daily_parts = []
        for _, row in selected_rows.iterrows():
            _, daily = self._make_submission(
                frame=dataset.valid_frame,
                base_price_pred=valid_price_pred,
                template_pool=validation_pool,
                method=str(row["method"]),
                threshold=None if pd.isna(row.get("threshold")) else float(row["threshold"]),
                margin=None if pd.isna(row.get("margin")) else float(row["margin"]),
                price_threshold=float(price_threshold),
                include_actual=True,
            )
            daily["output_filename"] = str(row["output_filename"])
            valid_daily_parts.append(daily)

        template_pool_report = pd.concat([validation_pool, full_pool], ignore_index=True)
        template_train_daily = pd.concat([validation_train_daily, full_train_daily], ignore_index=True)
        valid_daily = pd.concat(valid_daily_parts, ignore_index=True) if valid_daily_parts else pd.DataFrame()
        test_daily = pd.concat(test_daily_parts, ignore_index=True) if test_daily_parts else pd.DataFrame()

        best_row = valid_eval.sort_values("mean_daily_profit", ascending=False).iloc[0].to_dict()
        summary = {
            "experiment": str(self._cfg("experiment", "TEMPLATE-A")),
            "base_candidate_name": base_candidate_name,
            "slot_round": int(self._cfg("slot_round", 2)),
            "validation_template_count": int(len(validation_pool)),
            "full_template_count": int(len(full_pool)),
            "base_valid_mean_daily_profit": float(valid_eval["base_mean_daily_profit"].iloc[0]),
            "best_method": best_row.get("method"),
            "best_threshold": None if pd.isna(best_row.get("threshold")) else float(best_row.get("threshold")),
            "best_margin": None if pd.isna(best_row.get("margin")) else float(best_row.get("margin")),
            "best_mean_daily_profit": float(best_row.get("mean_daily_profit", 0.0)),
            "best_delta_vs_base": float(best_row.get("delta_vs_base", 0.0)),
            "exported_files": list(submissions),
        }
        return WindowTemplateResult(
            validation_summary=valid_eval,
            template_pool=template_pool_report,
            template_train_daily=template_train_daily,
            valid_daily=valid_daily,
            test_daily=test_daily,
            submissions=submissions,
            summary=summary,
        )

    def _build_template_pool(self, frame: pd.DataFrame, pool_source: str) -> tuple[pd.DataFrame, pd.DataFrame]:
        frame_sorted = self._prepare_frame(frame)
        daily_rows: list[dict[str, Any]] = []
        for date_value, day in frame_sorted.groupby("date", sort=True):
            if len(day) != self.points_per_day or self.target_col not in day.columns:
                continue
            prices = pd.to_numeric(day[self.target_col], errors="coerce").to_numpy(dtype=float)
            if np.isnan(prices).any():
                continue
            power, oracle_profit, oracle_tc, oracle_td = optimize_one_day_strategy(
                prices,
                points_per_day=self.points_per_day,
                charge_window_size=self.window_size,
                discharge_window_size=self.discharge_window_size,
                power_abs=self.power_abs,
                min_predicted_profit=0.0,
            )
            if oracle_tc < 0 or oracle_td < 0 or not np.any(power != 0):
                continue
            template_tc, template_td = self._quantize_template(int(oracle_tc), int(oracle_td))
            template_profit = self._profit_for_slots(prices, template_tc, template_td)
            daily_rows.append(
                {
                    "pool_source": pool_source,
                    "date": date_value,
                    "oracle_charge_start": int(oracle_tc),
                    "oracle_discharge_start": int(oracle_td),
                    "template_charge_start": int(template_tc),
                    "template_discharge_start": int(template_td),
                    "oracle_profit": float(oracle_profit),
                    "template_profit": float(template_profit),
                    "template_regret": float(oracle_profit - template_profit),
                    "oracle_charge_hour": self._slot_to_hour(int(oracle_tc)),
                    "oracle_discharge_hour": self._slot_to_hour(int(oracle_td)),
                    "template_charge_hour": self._slot_to_hour(int(template_tc)),
                    "template_discharge_hour": self._slot_to_hour(int(template_td)),
                }
            )
        daily = pd.DataFrame(daily_rows)
        if daily.empty:
            raise ValueError("window_template 未能从训练集构建任何 oracle 窗口模板。")

        grouped = []
        total_days = int(daily["date"].nunique())
        for (tc, td), part in daily.groupby(["template_charge_start", "template_discharge_start"], sort=True):
            grouped.append(
                {
                    "pool_source": pool_source,
                    "template_id": f"tc{int(tc):02d}_td{int(td):02d}",
                    "charge_start": int(tc),
                    "discharge_start": int(td),
                    "charge_hour": self._slot_to_hour(int(tc)),
                    "discharge_hour": self._slot_to_hour(int(td)),
                    "support_days": int(len(part)),
                    "support_ratio": float(len(part) / max(total_days, 1)),
                    "mean_template_profit": float(part["template_profit"].mean()),
                    "median_template_profit": float(part["template_profit"].median()),
                    "mean_oracle_profit": float(part["oracle_profit"].mean()),
                    "mean_template_regret": float(part["template_regret"].mean()),
                    "negative_profit_days": int((part["template_profit"] < 0).sum()),
                    "first_date": str(part["date"].min()),
                    "last_date": str(part["date"].max()),
                }
            )
        pool = pd.DataFrame(grouped)
        min_support_days = int(self._cfg("min_support_days", 3))
        pool = pool.loc[pool["support_days"] >= min_support_days].copy()
        if pool.empty:
            pool = pd.DataFrame(grouped).sort_values(
                ["support_days", "mean_template_profit"],
                ascending=[False, False],
            )
        pool = self._select_top_templates(pool)
        return pool.reset_index(drop=True), daily.reset_index(drop=True)

    def _evaluate_validation(
        self,
        frame: pd.DataFrame,
        base_price_pred: np.ndarray,
        template_pool: pd.DataFrame,
        price_threshold: float,
    ) -> pd.DataFrame:
        base_daily = self._evaluate_daily(
            frame=frame,
            base_price_pred=base_price_pred,
            template_pool=template_pool,
            method="base_price_only",
            threshold=None,
            margin=None,
            price_threshold=price_threshold,
            include_actual=True,
        )
        base_mean = float(base_daily["actual_profit"].mean()) if len(base_daily) else 0.0
        base_trade_days = int(base_daily["traded"].sum()) if len(base_daily) else 0
        base_neg_days = int(((base_daily["actual_profit"] < 0) & (base_daily["traded"] == 1)).sum()) if len(base_daily) else 0

        rows: list[dict[str, Any]] = []
        if bool(self._cfg("include_template_only", True)):
            best = self._search_template_thresholds(
                frame=frame,
                base_price_pred=base_price_pred,
                template_pool=template_pool,
                price_threshold=price_threshold,
            ).iloc[0].to_dict()
            rows.append(
                self._summary_row(
                    method="window_template",
                    best=best,
                    base_mean=base_mean,
                    base_trade_days=base_trade_days,
                    base_neg_days=base_neg_days,
                    output_filename=str(self._cfg("template_output_filename", "output_window_template.csv")),
                )
            )

        if bool(self._cfg("include_gated_052", True)):
            best = self._search_template_gate_margins(
                frame=frame,
                base_price_pred=base_price_pred,
                template_pool=template_pool,
                price_threshold=price_threshold,
            ).iloc[0].to_dict()
            rows.append(
                self._summary_row(
                    method="window_template_gated_052",
                    best=best,
                    base_mean=base_mean,
                    base_trade_days=base_trade_days,
                    base_neg_days=base_neg_days,
                    output_filename=str(self._cfg("gated_output_filename", "output_window_template_gated_052.csv")),
                )
            )

        if not rows:
            raise ValueError("window_template 至少需要启用 include_template_only 或 include_gated_052。")
        return pd.DataFrame(rows).sort_values(["mean_daily_profit", "delta_vs_base"], ascending=False).reset_index(drop=True)

    def _search_template_thresholds(
        self,
        frame: pd.DataFrame,
        base_price_pred: np.ndarray,
        template_pool: pd.DataFrame,
        price_threshold: float,
    ) -> pd.DataFrame:
        raw = self._evaluate_daily(
            frame=frame,
            base_price_pred=base_price_pred,
            template_pool=template_pool,
            method="window_template",
            threshold=-np.inf,
            margin=None,
            price_threshold=price_threshold,
            include_actual=True,
        )
        scores = raw["template_predicted_profit"].to_numpy(dtype=float)
        finite = scores[np.isfinite(scores)]
        if len(finite) == 0:
            thresholds = np.array([0.0])
        else:
            thresholds = np.unique(
                np.concatenate(
                    [
                        np.array([0.0]),
                        np.nanpercentile(finite, [5, 10, 20, 30, 40, 50, 60, 70]),
                        np.asarray(self._cfg("extra_threshold_grid", []), dtype=float),
                    ]
                )
            )
            thresholds = thresholds[np.isfinite(thresholds)]
        rows = []
        for threshold in thresholds:
            daily = self._evaluate_daily(
                frame=frame,
                base_price_pred=base_price_pred,
                template_pool=template_pool,
                method="window_template",
                threshold=float(threshold),
                margin=None,
                price_threshold=price_threshold,
                include_actual=True,
            )
            rows.append(self._daily_metrics(daily, threshold=float(threshold), margin=np.nan))
        return pd.DataFrame(rows).sort_values(["mean_daily_profit", "negative_profit_days"], ascending=[False, True]).reset_index(drop=True)

    def _search_template_gate_margins(
        self,
        frame: pd.DataFrame,
        base_price_pred: np.ndarray,
        template_pool: pd.DataFrame,
        price_threshold: float,
    ) -> pd.DataFrame:
        margins = [float(v) for v in self._cfg("gate_margin_grid", [0.0, 250.0, 500.0, 1000.0, 1500.0])]
        rows = []
        for margin in margins:
            daily = self._evaluate_daily(
                frame=frame,
                base_price_pred=base_price_pred,
                template_pool=template_pool,
                method="window_template_gated_052",
                threshold=None,
                margin=float(margin),
                price_threshold=price_threshold,
                include_actual=True,
            )
            rows.append(self._daily_metrics(daily, threshold=np.nan, margin=float(margin)))
        return pd.DataFrame(rows).sort_values(["mean_daily_profit", "negative_profit_days"], ascending=[False, True]).reset_index(drop=True)

    def _make_submission(
        self,
        frame: pd.DataFrame,
        base_price_pred: np.ndarray,
        template_pool: pd.DataFrame,
        method: str,
        threshold: float | None,
        margin: float | None,
        price_threshold: float,
        include_actual: bool,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        daily = self._evaluate_daily(
            frame=frame,
            base_price_pred=base_price_pred,
            template_pool=template_pool,
            method=method,
            threshold=threshold,
            margin=margin,
            price_threshold=price_threshold,
            include_actual=include_actual,
        )
        prepared = self._prepare_frame_with_pred(frame, base_price_pred)
        outputs = []
        for date_value, row in daily.set_index("date").iterrows():
            day = prepared.loc[prepared["date"] == date_value]
            if len(day) != self.points_per_day:
                continue
            power = self._power_from_slots(int(row["tc"]), int(row["td"])) if int(row["traded"]) else np.zeros(self.points_per_day, dtype=int)
            outputs.append(
                pd.DataFrame(
                    {
                        self.datetime_col: day[self.datetime_col].values,
                        "实时价格": day["base_price_pred"].to_numpy(dtype=float),
                        "power": power,
                    }
                )
            )
        submission = pd.concat(outputs, ignore_index=True) if outputs else pd.DataFrame(columns=[self.datetime_col, "实时价格", "power"])
        return submission, daily

    def _evaluate_daily(
        self,
        frame: pd.DataFrame,
        base_price_pred: np.ndarray,
        template_pool: pd.DataFrame,
        method: str,
        threshold: float | None,
        margin: float | None,
        price_threshold: float,
        include_actual: bool,
    ) -> pd.DataFrame:
        prepared = self._prepare_frame_with_pred(frame, base_price_pred)
        rows: list[dict[str, Any]] = []
        for date_value, day in prepared.groupby("date", sort=True):
            if len(day) != self.points_per_day:
                continue
            pred = day["base_price_pred"].to_numpy(dtype=float)
            base_power, base_pred_profit, base_tc, base_td = optimize_one_day_strategy(
                pred,
                points_per_day=self.points_per_day,
                charge_window_size=self.window_size,
                discharge_window_size=self.discharge_window_size,
                power_abs=self.power_abs,
                min_predicted_profit=price_threshold,
            )
            template = self._best_template_for_day(pred, template_pool)
            template_tc = int(template["charge_start"])
            template_td = int(template["discharge_start"])
            template_pred_profit = float(template["template_predicted_profit"])

            chosen_source = "base_price_only"
            tc = int(base_tc)
            td = int(base_td)
            score = float(base_pred_profit)
            traded = int(np.any(base_power != 0))
            if method == "window_template":
                chosen_source = "template"
                tc = template_tc
                td = template_td
                score = template_pred_profit
                traded = int(score > float(threshold if threshold is not None else price_threshold))
            elif method == "window_template_gated_052":
                required_margin = float(margin if margin is not None else 0.0)
                if template_pred_profit - float(base_pred_profit) >= required_margin:
                    chosen_source = "template"
                    tc = template_tc
                    td = template_td
                    score = template_pred_profit
                    traded = int(score > price_threshold)
            elif method != "base_price_only":
                raise ValueError(f"未知 window_template method: {method}")

            actual_profit = np.nan
            if include_actual and self.target_col in day.columns and traded:
                true_price = pd.to_numeric(day[self.target_col], errors="coerce").to_numpy(dtype=float)
                actual_profit = self._profit_for_slots(true_price, tc, td)
            elif include_actual:
                actual_profit = 0.0

            rows.append(
                {
                    "date": date_value,
                    "method": method,
                    "threshold": threshold,
                    "margin": margin,
                    "tc": int(tc),
                    "td": int(td),
                    "base_tc": int(base_tc),
                    "base_td": int(base_td),
                    "template_id": str(template["template_id"]),
                    "template_tc": template_tc,
                    "template_td": template_td,
                    "template_support_days": int(template["support_days"]),
                    "base_predicted_profit": float(base_pred_profit),
                    "template_predicted_profit": template_pred_profit,
                    "template_margin_vs_base": float(template_pred_profit - float(base_pred_profit)),
                    "score": float(score),
                    "traded": traded,
                    "chosen_source": chosen_source,
                    "actual_profit": float(actual_profit) if np.isfinite(actual_profit) else actual_profit,
                    "changed_vs_base": int(chosen_source == "template" and traded and (tc != base_tc or td != base_td)),
                }
            )
        return pd.DataFrame(rows)

    def _best_template_for_day(self, pred: np.ndarray, template_pool: pd.DataFrame) -> dict[str, Any]:
        best: dict[str, Any] | None = None
        best_profit = -np.inf
        for _, row in template_pool.iterrows():
            tc = int(row["charge_start"])
            td = int(row["discharge_start"])
            profit = self._profit_for_slots(pred, tc, td)
            if profit > best_profit:
                best_profit = profit
                best = row.to_dict() | {"template_predicted_profit": float(profit)}
        if best is None:
            raise RuntimeError("window_template 模板池为空，无法选择日模板。")
        return best

    def _daily_metrics(self, daily: pd.DataFrame, threshold: float, margin: float) -> dict[str, Any]:
        profits = daily["actual_profit"].fillna(0.0).to_numpy(dtype=float) if len(daily) else np.array([], dtype=float)
        traded = daily["traded"].to_numpy(dtype=int).astype(bool) if len(daily) else np.array([], dtype=bool)
        return {
            "threshold": float(threshold) if np.isfinite(threshold) else np.nan,
            "margin": float(margin) if np.isfinite(margin) else np.nan,
            "mean_daily_profit": float(np.mean(profits)) if len(profits) else 0.0,
            "total_profit": float(np.sum(profits)) if len(profits) else 0.0,
            "std_daily_profit": float(np.std(profits, ddof=0)) if len(profits) else 0.0,
            "trade_days": int(np.sum(traded)),
            "negative_profit_days": int(np.sum((profits < 0) & traded)),
            "total_days": int(len(daily)),
            "changed_window_days": int(daily["changed_vs_base"].sum()) if len(daily) else 0,
            "template_days": int((daily["chosen_source"] == "template").sum()) if len(daily) else 0,
        }

    def _summary_row(
        self,
        method: str,
        best: dict[str, Any],
        base_mean: float,
        base_trade_days: int,
        base_neg_days: int,
        output_filename: str,
    ) -> dict[str, Any]:
        return {
            "method": method,
            "threshold": best.get("threshold", np.nan),
            "margin": best.get("margin", np.nan),
            "mean_daily_profit": float(best["mean_daily_profit"]),
            "total_profit": float(best["total_profit"]),
            "std_daily_profit": float(best["std_daily_profit"]),
            "trade_days": int(best["trade_days"]),
            "negative_profit_days": int(best["negative_profit_days"]),
            "total_days": int(best["total_days"]),
            "changed_window_days": int(best["changed_window_days"]),
            "template_days": int(best["template_days"]),
            "base_mean_daily_profit": float(base_mean),
            "base_trade_days": int(base_trade_days),
            "base_negative_profit_days": int(base_neg_days),
            "delta_vs_base": float(best["mean_daily_profit"] - base_mean),
            "selected_for_export": 1,
            "output_filename": output_filename,
        }

    def _select_top_templates(self, pool: pd.DataFrame) -> pd.DataFrame:
        max_templates = int(self._cfg("max_templates", 8))
        sort_by = str(self._cfg("sort_by", "support_then_profit"))
        if sort_by == "support_then_profit":
            sorted_pool = pool.sort_values(["support_days", "mean_template_profit"], ascending=[False, False])
        elif sort_by == "profit_then_support":
            sorted_pool = pool.sort_values(["mean_template_profit", "support_days"], ascending=[False, False])
        else:
            raise ValueError(f"未知 window_template.sort_by: {sort_by}")
        return sorted_pool.head(max_templates).copy()

    def _quantize_template(self, tc: int, td: int) -> tuple[int, int]:
        step = max(1, int(self._cfg("slot_round", 2)))
        max_charge_start = self.points_per_day - self.window_size - self.discharge_window_size
        max_discharge_start = self.points_per_day - self.discharge_window_size
        q_tc = int(round(tc / step) * step)
        q_td = int(round(td / step) * step)
        q_tc = int(np.clip(q_tc, 0, max_charge_start))
        q_td = int(np.clip(q_td, q_tc + self.window_size, max_discharge_start))
        return q_tc, q_td

    def _prepare_frame(self, frame: pd.DataFrame) -> pd.DataFrame:
        output = frame.copy()
        output[self.datetime_col] = pd.to_datetime(output[self.datetime_col])
        output = output.sort_values(self.datetime_col).reset_index(drop=True)
        output["date"] = output[self.datetime_col].dt.date
        return output

    def _prepare_frame_with_pred(self, frame: pd.DataFrame, base_price_pred: np.ndarray) -> pd.DataFrame:
        frame_reset = frame.reset_index(drop=True)
        pred = np.asarray(base_price_pred, dtype=float)
        if len(pred) != len(frame_reset):
            raise ValueError(f"base_price_pred 长度 {len(pred)} 与 frame 行数 {len(frame_reset)} 不一致。")
        order = pd.to_datetime(frame_reset[self.datetime_col]).sort_values().index.to_numpy()
        output = frame_reset.iloc[order].reset_index(drop=True).copy()
        output[self.datetime_col] = pd.to_datetime(output[self.datetime_col])
        output["date"] = output[self.datetime_col].dt.date
        output["slot"] = output.groupby("date").cumcount()
        output["base_price_pred"] = pred[order]
        return output

    def _power_from_slots(self, tc: int, td: int) -> np.ndarray:
        power = np.zeros(self.points_per_day, dtype=int)
        if tc < 0 or td < 0:
            return power
        power[tc : tc + self.window_size] = -self.power_abs
        power[td : td + self.discharge_window_size] = self.power_abs
        return power

    def _profit_for_slots(self, prices: np.ndarray, tc: int, td: int) -> float:
        prices = np.asarray(prices, dtype=float)
        if len(prices) != self.points_per_day or tc < 0 or td < 0:
            return 0.0
        return float(self.power_abs * (np.sum(prices[td : td + self.discharge_window_size]) - np.sum(prices[tc : tc + self.window_size])))

    def _slot_to_hour(self, slot: int) -> float:
        return float(slot) * 24.0 / float(self.points_per_day)

    def _cfg(self, key: str, default: Any) -> Any:
        return get_config(self.config, f"window_template.{key}", default)
