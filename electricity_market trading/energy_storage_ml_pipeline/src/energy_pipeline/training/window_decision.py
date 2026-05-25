"""Conservative window/strategy selection layer for WS-A experiments.

The daily no-trade gate in e16 did not improve the 052 anchor because the
anchor already trades almost every validation day with zero negative-profit
days.  This module therefore keeps trading by default and only asks a more
specific question:

    Among a small set of price-backbone window candidates, is another window
    more likely to be close to the oracle window than the price-only best?

The first implementation, WS-A, trains a lightweight candidate classifier
using OOF price candidates.  It does not replace the price backbone.  It only
adds a small conservative score boost to candidate windows and falls back to
price-only unless validation gain is large enough.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from ..models.base import BasePriceModel
from ..models.registry import ModelRegistry
from ..optimization.threshold_search import optimize_one_day_strategy
from ..optimization.window_rerank import (
    build_candidate_dataset,
    make_submission_from_window_candidates,
    prepare_window_matrix,
)
from ..utils.config_utils import get_config, namespace_to_dict
from ..utils.logging import get_logger


@dataclass
class WindowDecisionResult:
    """Result bundle exported by ``WindowDecisionSelector``."""

    selected_alpha: float | None
    best_alpha: float
    applied_to_main: bool
    base_valid_mean_daily_profit: float
    best_valid_mean_daily_profit: float
    candidate_submission: pd.DataFrame
    final_submission: pd.DataFrame
    train_candidates: pd.DataFrame
    valid_candidates: pd.DataFrame
    test_candidates: pd.DataFrame
    selection_report: pd.DataFrame
    summary: dict[str, Any]


class WindowDecisionSelector:
    """WS-A conservative candidate window selector.

    This is deliberately smaller than the old v3 rerank:
    - candidate pool is small and config-controlled;
    - target is a near-oracle-window label, not raw target_profit regression;
    - scoring only applies a small boost to price_pred_profit;
    - final output falls back to price-only unless validation gain is clear.
    """

    def __init__(self, config: Any):
        self.config = config
        self.logger = get_logger(self.__class__.__name__)
        self.strategy_cfg = self._strategy_params()

    def fit_select_apply(
        self,
        dataset,
        train_price_pred: np.ndarray,
        valid_price_pred: np.ndarray,
        full_bundle,
        full_train_price_pred: np.ndarray,
        test_price_pred: np.ndarray,
        price_threshold: float,
        price_only_submission: pd.DataFrame,
        base_valid_mean_daily_profit: float,
        base_valid_trade_days: int,
        base_valid_negative_days: int,
    ) -> WindowDecisionResult:
        """Train WS-A classifier, select alpha on validation, apply to test."""
        self._validate_mode()

        train_candidates = self._build_labeled_candidates(
            frame=dataset.train_frame,
            pred_price=train_price_pred,
            datetime_col=dataset.datetime_col,
            target_col=dataset.target_col,
        )
        valid_candidates = self._build_labeled_candidates(
            frame=dataset.valid_frame,
            pred_price=valid_price_pred,
            datetime_col=dataset.datetime_col,
            target_col=dataset.target_col,
        )
        if len(train_candidates) == 0 or len(valid_candidates) == 0:
            raise RuntimeError("window_decision 候选为空，请检查完整日和候选配置。")

        model, feature_cols, fill_values = self._fit_classifier(train_candidates)
        valid_candidates = self._predict_good_window_probability(
            model=model,
            candidates=valid_candidates,
            feature_cols=feature_cols,
            fill_values=fill_values,
        )
        selection_report = self._evaluate_alpha_grid(
            valid_candidates=valid_candidates,
            price_threshold=price_threshold,
            base_mean_daily_profit=float(base_valid_mean_daily_profit),
        )

        best = selection_report.iloc[0]
        best_alpha = float(best["alpha"])
        best_profit = float(best["mean_daily_profit"])
        min_gain = float(get_config(self.config, "window_decision.selection.min_validation_gain", 100.0))
        max_neg_inc = int(get_config(self.config, "window_decision.selection.max_negative_day_increase", 0))
        max_trade_inc = int(get_config(self.config, "window_decision.selection.max_trade_day_increase", 0))
        applied_to_main = (
            best_profit >= float(base_valid_mean_daily_profit) + min_gain
            and int(best["negative_profit_days"]) <= int(base_valid_negative_days) + max_neg_inc
            and int(best["trade_days"]) <= int(base_valid_trade_days) + max_trade_inc
        )
        selected_alpha = best_alpha if applied_to_main else None

        self.logger.info(
            "window_decision 验证: base=%.6f, best=%.6f, alpha=%.3f, applied=%s",
            base_valid_mean_daily_profit,
            best_profit,
            best_alpha,
            applied_to_main,
        )

        full_train_candidates = self._build_labeled_candidates(
            frame=full_bundle.train_frame,
            pred_price=full_train_price_pred,
            datetime_col=self.config.data.datetime_col,
            target_col=self.config.data.target_col,
        )
        test_candidates = self._build_unlabeled_candidates(
            frame=full_bundle.test_frame,
            pred_price=test_price_pred,
            datetime_col=self.config.data.datetime_col,
        )
        final_model, final_feature_cols, final_fill_values = self._fit_classifier(full_train_candidates)
        test_candidates = self._predict_good_window_probability(
            model=final_model,
            candidates=test_candidates,
            feature_cols=final_feature_cols,
            fill_values=final_fill_values,
        )

        candidate_score = self._score_candidates(test_candidates, alpha=best_alpha)
        candidate_submission = self._make_submission(
            test_frame=full_bundle.test_frame,
            test_candidates=test_candidates,
            window_score=candidate_score,
            threshold=price_threshold,
            pred_price=test_price_pred,
        )
        if applied_to_main and selected_alpha is not None:
            final_score = self._score_candidates(test_candidates, alpha=float(selected_alpha))
            final_submission = self._make_submission(
                test_frame=full_bundle.test_frame,
                test_candidates=test_candidates,
                window_score=final_score,
                threshold=price_threshold,
                pred_price=test_price_pred,
            )
        else:
            final_submission = price_only_submission.copy()

        summary = {
            "mode": str(get_config(self.config, "window_decision.mode", "candidate_classifier")),
            "base_backbone": str(get_config(self.config, "window_decision.base_backbone", "")),
            "base_valid_mean_daily_profit": float(base_valid_mean_daily_profit),
            "best_valid_mean_daily_profit": best_profit,
            "best_alpha": best_alpha,
            "selected_alpha": selected_alpha,
            "applied_to_main": bool(applied_to_main),
            "min_validation_gain": min_gain,
            "train_rows": int(len(train_candidates)),
            "valid_rows": int(len(valid_candidates)),
            "test_rows": int(len(test_candidates)),
            "train_days": int(train_candidates["date"].nunique()),
            "valid_days": int(valid_candidates["date"].nunique()),
            "test_days": int(test_candidates["date"].nunique()),
            "train_good_window_rate": float(train_candidates["label_good_window"].mean()),
            "valid_good_window_rate": float(valid_candidates["label_good_window"].mean()),
        }

        return WindowDecisionResult(
            selected_alpha=selected_alpha,
            best_alpha=best_alpha,
            applied_to_main=bool(applied_to_main),
            base_valid_mean_daily_profit=float(base_valid_mean_daily_profit),
            best_valid_mean_daily_profit=best_profit,
            candidate_submission=candidate_submission,
            final_submission=final_submission,
            train_candidates=self._compact_candidate_report(train_candidates),
            valid_candidates=self._compact_candidate_report(valid_candidates),
            test_candidates=self._compact_candidate_report(test_candidates),
            selection_report=selection_report,
            summary=summary,
        )

    def _validate_mode(self) -> None:
        mode = str(get_config(self.config, "window_decision.mode", "candidate_classifier"))
        if mode != "candidate_classifier":
            raise NotImplementedError(f"window_decision 当前仅实现 mode=candidate_classifier，收到 {mode}。")

    def _build_labeled_candidates(
        self,
        frame: pd.DataFrame,
        pred_price: np.ndarray,
        datetime_col: str,
        target_col: str,
    ) -> pd.DataFrame:
        candidates = self._build_candidates(frame, pred_price, datetime_col, target_col=target_col)
        oracle = self._daily_oracle_profit(frame, datetime_col=datetime_col, target_col=target_col)
        return self._add_near_oracle_labels(candidates, oracle)

    def _build_unlabeled_candidates(
        self,
        frame: pd.DataFrame,
        pred_price: np.ndarray,
        datetime_col: str,
    ) -> pd.DataFrame:
        candidates = self._build_candidates(frame, pred_price, datetime_col, target_col=None)
        candidates["label_good_window"] = np.nan
        return candidates

    def _build_candidates(
        self,
        frame: pd.DataFrame,
        pred_price: np.ndarray,
        datetime_col: str,
        target_col: str | None,
    ) -> pd.DataFrame:
        topk = int(get_config(self.config, "window_decision.candidates.topk_per_day", 20))
        methods = list(get_config(self.config, "window_decision.candidates.recall_methods", ["price_spread"]))
        topk_per_method = int(get_config(self.config, "window_decision.candidates.topk_per_method", topk))
        max_total = int(get_config(self.config, "window_decision.candidates.max_total_candidates", topk))
        return build_candidate_dataset(
            frame=frame,
            pred_price=pred_price,
            datetime_col=datetime_col,
            target_col=target_col,
            topk=topk,
            points_per_day=int(self.strategy_cfg["points_per_day"]),
            charge_window_size=int(self.strategy_cfg["charge_window_size"]),
            discharge_window_size=int(self.strategy_cfg["discharge_window_size"]),
            power_abs=int(self.strategy_cfg["power_abs"]),
            recall_methods=methods,
            topk_per_method=topk_per_method,
            max_total_candidates=max_total,
        )

    def _daily_oracle_profit(self, frame: pd.DataFrame, datetime_col: str, target_col: str) -> pd.DataFrame:
        df = frame[[datetime_col, target_col]].copy()
        df[datetime_col] = pd.to_datetime(df[datetime_col])
        df = df.sort_values(datetime_col).reset_index(drop=True)
        df["date"] = df[datetime_col].dt.date
        rows = []
        for date, group in df.groupby("date", sort=True):
            if len(group) != int(self.strategy_cfg["points_per_day"]):
                continue
            _, profit, tc, td = optimize_one_day_strategy(
                group[target_col].to_numpy(dtype=float),
                points_per_day=int(self.strategy_cfg["points_per_day"]),
                charge_window_size=int(self.strategy_cfg["charge_window_size"]),
                discharge_window_size=int(self.strategy_cfg["discharge_window_size"]),
                power_abs=int(self.strategy_cfg["power_abs"]),
                min_predicted_profit=-np.inf,
            )
            rows.append(
                {
                    "date": date,
                    "best_oracle_profit": float(profit),
                    "oracle_charge_start": int(tc),
                    "oracle_discharge_start": int(td),
                }
            )
        return pd.DataFrame(rows)

    def _add_near_oracle_labels(self, candidates: pd.DataFrame, oracle: pd.DataFrame) -> pd.DataFrame:
        if len(candidates) == 0:
            return candidates
        if "target_profit" not in candidates.columns:
            raise KeyError("window_decision 训练/验证候选必须包含 target_profit。")
        output = pd.merge(candidates, oracle, on="date", how="left")
        if output["best_oracle_profit"].isna().any():
            missing = output.loc[output["best_oracle_profit"].isna(), "date"].unique()[:5]
            raise ValueError(f"window_decision 缺少 oracle profit 日期: {missing}")
        tol_abs = float(get_config(self.config, "window_decision.label.profit_tolerance_abs", 500.0))
        tol_ratio = float(get_config(self.config, "window_decision.label.profit_tolerance_ratio", 0.05))
        tolerance = np.maximum(tol_abs, np.abs(output["best_oracle_profit"].astype(float)) * tol_ratio)
        output["target_profit_gap_to_oracle"] = output["best_oracle_profit"].astype(float) - output["target_profit"].astype(float)
        output["label_good_window"] = (output["target_profit_gap_to_oracle"].astype(float) <= tolerance).astype(int)
        output["oracle_charge_start_gap"] = (output["tc"].astype(int) - output["oracle_charge_start"].astype(int)).abs()
        output["oracle_discharge_start_gap"] = (output["td"].astype(int) - output["oracle_discharge_start"].astype(int)).abs()
        return output

    def _fit_classifier(self, train_candidates: pd.DataFrame) -> tuple[BasePriceModel, list[str], pd.Series]:
        feature_cols = self._window_feature_cols(train_candidates)
        X_train, fill_values = prepare_window_matrix(train_candidates, feature_cols)
        y_train = train_candidates["label_good_window"].astype(float)
        model_cfg = namespace_to_dict(get_config(self.config, "window_decision.model", {})) or {}
        class_key = str(model_cfg.get("class_key", "extra_trees"))
        params = namespace_to_dict(model_cfg.get("params", {})) or {}
        model = ModelRegistry.create(class_key, "window_decision_classifier", params=params)
        model.fit(X_train, y_train)
        return model, feature_cols, fill_values

    def _predict_good_window_probability(
        self,
        model: BasePriceModel,
        candidates: pd.DataFrame,
        feature_cols: list[str],
        fill_values: pd.Series,
    ) -> pd.DataFrame:
        output = candidates.copy()
        X, _ = prepare_window_matrix(output, feature_cols, fill_values=fill_values)
        pred = np.asarray(model.predict(X), dtype=float)
        output["p_good_window_raw"] = pred
        output["p_good_window"] = np.clip(pred, 0.0, 1.0)
        return output

    def _evaluate_alpha_grid(
        self,
        valid_candidates: pd.DataFrame,
        price_threshold: float,
        base_mean_daily_profit: float,
    ) -> pd.DataFrame:
        rows = []
        for alpha in list(get_config(self.config, "window_decision.scoring.alpha_grid", [0.02, 0.05, 0.08, 0.10])):
            scored = valid_candidates.copy()
            scored["window_decision_score"] = self._score_candidates(scored, alpha=float(alpha))
            daily = self._evaluate_scored_candidates(
                scored,
                score_col="window_decision_score",
                threshold=float(price_threshold),
            )
            rows.append(
                {
                    "alpha": float(alpha),
                    "mean_daily_profit": float(daily["actual_profit"].mean()) if len(daily) else 0.0,
                    "total_profit": float(daily["actual_profit"].sum()) if len(daily) else 0.0,
                    "std_daily_profit": float(daily["actual_profit"].std(ddof=0)) if len(daily) else 0.0,
                    "trade_days": int(daily["traded"].sum()) if len(daily) else 0,
                    "negative_profit_days": int(((daily["actual_profit"] < 0) & daily["traded"]).sum()) if len(daily) else 0,
                    "total_days": int(len(daily)),
                    "changed_window_days": int(daily["changed_from_price_best"].sum()) if len(daily) else 0,
                    "gain_vs_base": (float(daily["actual_profit"].mean()) - float(base_mean_daily_profit)) if len(daily) else -float(base_mean_daily_profit),
                }
            )
        report = pd.DataFrame(rows)
        return report.sort_values(
            ["mean_daily_profit", "negative_profit_days", "changed_window_days"],
            ascending=[False, True, True],
        ).reset_index(drop=True)

    def _score_candidates(self, candidates: pd.DataFrame, alpha: float) -> np.ndarray:
        score = candidates["price_pred_profit"].to_numpy(dtype=float) * (
            1.0 + float(alpha) * candidates["p_good_window"].to_numpy(dtype=float)
        )
        return np.asarray(score, dtype=float)

    def _evaluate_scored_candidates(
        self,
        candidates: pd.DataFrame,
        score_col: str,
        threshold: float,
    ) -> pd.DataFrame:
        rows = []
        for date, group in candidates.groupby("date", sort=True):
            price_best = group.sort_values("price_pred_profit", ascending=False).iloc[0]
            selected = group.sort_values(score_col, ascending=False).iloc[0]
            pred_profit = float(selected[score_col])
            traded = pred_profit > float(threshold)
            rows.append(
                {
                    "date": date,
                    "actual_profit": float(selected["target_profit"]) if traded else 0.0,
                    "traded": bool(traded),
                    "tc": int(selected["tc"]) if traded else -1,
                    "td": int(selected["td"]) if traded else -1,
                    "price_best_tc": int(price_best["tc"]),
                    "price_best_td": int(price_best["td"]),
                    "changed_from_price_best": bool(
                        int(selected["tc"]) != int(price_best["tc"]) or int(selected["td"]) != int(price_best["td"])
                    ),
                    "p_good_window": float(selected.get("p_good_window", np.nan)),
                    "price_pred_profit": float(selected["price_pred_profit"]),
                    "window_decision_score": pred_profit,
                    "target_profit": float(selected.get("target_profit", np.nan)),
                    "best_oracle_profit": float(selected.get("best_oracle_profit", np.nan)),
                }
            )
        return pd.DataFrame(rows)

    def _make_submission(
        self,
        test_frame: pd.DataFrame,
        test_candidates: pd.DataFrame,
        window_score: np.ndarray,
        threshold: float,
        pred_price: np.ndarray,
    ) -> pd.DataFrame:
        return make_submission_from_window_candidates(
            test_frame=test_frame,
            test_candidate_df=test_candidates,
            window_pred_profit=window_score,
            threshold=float(threshold),
            pred_price=pred_price,
            datetime_col=self.config.data.datetime_col,
            points_per_day=int(self.strategy_cfg["points_per_day"]),
            charge_window_size=int(self.strategy_cfg["charge_window_size"]),
            discharge_window_size=int(self.strategy_cfg["discharge_window_size"]),
            power_abs=int(self.strategy_cfg["power_abs"]),
        )

    def _window_feature_cols(self, candidate_df: pd.DataFrame) -> list[str]:
        excluded = {
            "date",
            "target_profit",
            "best_oracle_profit",
            "target_profit_gap_to_oracle",
            "label_good_window",
            "oracle_charge_start",
            "oracle_discharge_start",
            "oracle_charge_start_gap",
            "oracle_discharge_start_gap",
            "p_good_window",
            "p_good_window_raw",
            "window_decision_score",
        }
        return [
            col
            for col in candidate_df.columns
            if col not in excluded
            and not str(col).startswith("risk_")
            and pd.api.types.is_numeric_dtype(candidate_df[col])
        ]

    def _compact_candidate_report(self, candidates: pd.DataFrame) -> pd.DataFrame:
        preferred = [
            "date",
            "tc",
            "td",
            "candidate_rank_by_price",
            "price_pred_profit",
            "p_good_window",
            "p_good_window_raw",
            "target_profit",
            "best_oracle_profit",
            "target_profit_gap_to_oracle",
            "label_good_window",
            "oracle_charge_start",
            "oracle_discharge_start",
            "oracle_charge_start_gap",
            "oracle_discharge_start_gap",
            "charge_hour",
            "discharge_hour",
            "gap_slots",
            "price_pred_profit_gap_to_best",
            "price_pred_profit_ratio_to_best",
        ]
        cols = [c for c in preferred if c in candidates.columns]
        return candidates[cols].copy()

    def _strategy_params(self) -> dict[str, Any]:
        strategy_params = namespace_to_dict(get_config(self.config, "backtest.strategy_params", {})) or {}
        return {
            "points_per_day": int(strategy_params.get("points_per_day", 96)),
            "charge_window_size": int(strategy_params.get("charge_window_size", 8)),
            "discharge_window_size": int(strategy_params.get("discharge_window_size", 8)),
            "power_abs": int(strategy_params.get("power_abs", 1000)),
        }
