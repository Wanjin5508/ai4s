"""Conservative window/strategy selection layer for WS experiments.

The daily no-trade gate in e16 did not improve the 052 anchor because the
anchor already trades almost every validation day with zero negative-profit
days.  This module therefore keeps trading by default and only asks a more
specific question:

    Among a small set of price-backbone window candidates, is another window
    worth replacing the price-only best window?

WS-A used a near-oracle label.  That was too indirect: a window can be close
to oracle on a low-value day while still not being a better replacement for
the 052 price-only choice.  WS-B therefore adds a strategy-aware target:
``candidate_target_profit - price_best_target_profit``.  The model only tries
to answer whether a candidate should replace the current price-only rank-1
window, and falls back to price-only unless validation gain is large enough.

LOW-C keeps the same conservative fallback, but stops asking a classifier to
learn replacement directly.  Instead it treats daily-relative low/high price
regime probabilities as a small window-ranking prior: a good charge window
should have high ``daily_low`` probability, and a good discharge window should
have high ``daily_high`` probability.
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
from .price_regime import PriceRegimeFeatureBuilder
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
    """Conservative candidate window selector.

    This is deliberately smaller than the old v3 rerank:
    - candidate pool is small and config-controlled;
    - targets are candidate classification/regression signals, not raw rerank
      over a huge candidate pool;
    - scoring only applies conservative replacement rules;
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
        """Train window decision model, select scoring params on validation, apply to test."""
        self._validate_mode()
        label_col = self._label_col()
        regime_builder = PriceRegimeFeatureBuilder(self.config)
        regime_valid = regime_builder.add_validation_features(dataset)
        valid_train_frame = self._add_similar_day_profile_aux_prices(
            frame=regime_valid.train_frame,
            pred_price=train_price_pred,
            reference_frame=regime_valid.train_frame,
            datetime_col=dataset.datetime_col,
            target_col=dataset.target_col,
            exclude_same_date=True,
        )
        valid_eval_frame = self._add_similar_day_profile_aux_prices(
            frame=regime_valid.eval_frame,
            pred_price=valid_price_pred,
            reference_frame=regime_valid.train_frame,
            datetime_col=dataset.datetime_col,
            target_col=dataset.target_col,
            exclude_same_date=False,
        )

        train_candidates = self._build_labeled_candidates(
            frame=valid_train_frame,
            pred_price=train_price_pred,
            datetime_col=dataset.datetime_col,
            target_col=dataset.target_col,
        )
        valid_candidates = self._build_labeled_candidates(
            frame=valid_eval_frame,
            pred_price=valid_price_pred,
            datetime_col=dataset.datetime_col,
            target_col=dataset.target_col,
        )
        if len(train_candidates) == 0 or len(valid_candidates) == 0:
            raise RuntimeError("window_decision 候选为空，请检查完整日和候选配置。")

        model, feature_cols, fill_values = self._fit_classifier(train_candidates, label_col=label_col)
        delta_model = self._fit_delta_regressor(train_candidates, feature_cols, fill_values)
        valid_candidates = self._predict_window_signals(
            model=model,
            delta_model=delta_model,
            candidates=valid_candidates,
            feature_cols=feature_cols,
            fill_values=fill_values,
        )
        selection_report = self._evaluate_scoring_grid(
            valid_candidates=valid_candidates,
            price_threshold=price_threshold,
            base_mean_daily_profit=float(base_valid_mean_daily_profit),
        )

        best = selection_report.iloc[0]
        best_alpha = float(best["score_weight"])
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
            "window_decision 验证: target=%s, base=%.6f, best=%.6f, score_weight=%.3f, applied=%s",
            self._label_target(),
            base_valid_mean_daily_profit,
            best_profit,
            best_alpha,
            applied_to_main,
        )

        regime_full = regime_builder.add_full_features(full_bundle)
        full_train_frame = self._add_similar_day_profile_aux_prices(
            frame=regime_full.train_frame,
            pred_price=full_train_price_pred,
            reference_frame=regime_full.train_frame,
            datetime_col=self.config.data.datetime_col,
            target_col=self.config.data.target_col,
            exclude_same_date=True,
        )
        full_test_frame = self._add_similar_day_profile_aux_prices(
            frame=regime_full.eval_frame,
            pred_price=test_price_pred,
            reference_frame=regime_full.train_frame,
            datetime_col=self.config.data.datetime_col,
            target_col=self.config.data.target_col,
            exclude_same_date=False,
        )
        full_train_candidates = self._build_labeled_candidates(
            frame=full_train_frame,
            pred_price=full_train_price_pred,
            datetime_col=self.config.data.datetime_col,
            target_col=self.config.data.target_col,
        )
        test_candidates = self._build_unlabeled_candidates(
            frame=full_test_frame,
            pred_price=test_price_pred,
            datetime_col=self.config.data.datetime_col,
        )
        final_model, final_feature_cols, final_fill_values = self._fit_classifier(
            full_train_candidates,
            label_col=label_col,
        )
        final_delta_model = self._fit_delta_regressor(full_train_candidates, final_feature_cols, final_fill_values)
        test_candidates = self._predict_window_signals(
            model=final_model,
            delta_model=final_delta_model,
            candidates=test_candidates,
            feature_cols=final_feature_cols,
            fill_values=final_fill_values,
        )

        candidate_score = self._score_candidates_from_row(test_candidates, best)
        candidate_submission = self._make_submission(
            test_frame=full_bundle.test_frame,
            test_candidates=test_candidates,
            window_score=candidate_score,
            threshold=price_threshold,
            pred_price=test_price_pred,
        )
        if applied_to_main and selected_alpha is not None:
            final_score = self._score_candidates_from_row(test_candidates, best)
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
            "label_target": self._label_target(),
            "label_col": label_col,
            "scoring_method": self._scoring_method(),
            "base_valid_mean_daily_profit": float(base_valid_mean_daily_profit),
            "best_valid_mean_daily_profit": best_profit,
            "best_score_weight": best_alpha,
            "selected_score_weight": selected_alpha,
            "best_probability_threshold": self._json_float(best.get("probability_threshold")),
            "best_min_pred_delta": self._json_float(best.get("min_pred_delta")),
            "best_max_pred_profit_gap_to_best": self._json_float(best.get("max_pred_profit_gap_to_best")),
            "best_regime_lambda": self._json_float(best.get("regime_lambda")),
            "best_min_regime_score_improvement": self._json_float(best.get("min_regime_score_improvement")),
            "applied_to_main": bool(applied_to_main),
            "min_validation_gain": min_gain,
            "train_rows": int(len(train_candidates)),
            "valid_rows": int(len(valid_candidates)),
            "test_rows": int(len(test_candidates)),
            "train_days": int(train_candidates["date"].nunique()),
            "valid_days": int(valid_candidates["date"].nunique()),
            "test_days": int(test_candidates["date"].nunique()),
            "train_label_positive_rate": float(train_candidates[label_col].mean()),
            "valid_label_positive_rate": float(valid_candidates[label_col].mean()),
            "price_regime_validation": regime_valid.report,
            "price_regime_full": regime_full.report,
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
        if self._label_target() not in {"near_oracle_window", "beats_price_best"}:
            raise NotImplementedError(
                "window_decision.label.target 当前仅支持 near_oracle_window / beats_price_best，"
                f"收到 {self._label_target()}。"
            )

    def _build_labeled_candidates(
        self,
        frame: pd.DataFrame,
        pred_price: np.ndarray,
        datetime_col: str,
        target_col: str,
    ) -> pd.DataFrame:
        candidates = self._build_candidates(frame, pred_price, datetime_col, target_col=target_col)
        oracle = self._daily_oracle_profit(frame, datetime_col=datetime_col, target_col=target_col)
        candidates = self._add_near_oracle_labels(candidates, oracle)
        return self._add_price_best_replacement_labels(candidates)

    def _build_unlabeled_candidates(
        self,
        frame: pd.DataFrame,
        pred_price: np.ndarray,
        datetime_col: str,
    ) -> pd.DataFrame:
        candidates = self._build_candidates(frame, pred_price, datetime_col, target_col=None)
        candidates["label_good_window"] = np.nan
        candidates["label_beats_price_best"] = np.nan
        candidates["target_delta_vs_price_best"] = np.nan
        candidates["price_best_target_profit"] = np.nan
        candidates = self._add_unlabeled_price_best_context(candidates)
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
        aux_recall_enabled = bool(get_config(self.config, "window_decision.candidates.aux_price_recall.enabled", False))
        aux_recall_cols = list(
            get_config(self.config, "window_decision.candidates.aux_price_recall.cols", [])
        )
        aux_topk = int(
            get_config(self.config, "window_decision.candidates.aux_price_recall.topk_per_curve", topk_per_method)
        )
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
            aux_price_recall_cols=aux_recall_cols if aux_recall_enabled else None,
            aux_price_topk_per_curve=aux_topk if aux_recall_enabled else None,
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

    def _add_price_best_replacement_labels(self, candidates: pd.DataFrame) -> pd.DataFrame:
        """Add WS-B labels relative to the price-only rank-1 window.

        ``near_oracle_window`` answers "is this candidate close to the theoretical
        best true-price window?".  WS-B needs a more deployable label:
        "does this candidate improve over the window that the 052 price backbone
        would actually choose?".  This avoids training the selector to chase
        oracle windows that are irrelevant when the current price-only choice is
        already good enough.
        """
        if len(candidates) == 0:
            return candidates
        if "target_profit" not in candidates.columns:
            raise KeyError("window_decision 构造 beats_price_best 标签需要 target_profit。")

        output = self._add_unlabeled_price_best_context(candidates)
        best = (
            output.sort_values(["date", "price_pred_profit"], ascending=[True, False])
            .groupby("date", sort=False)
            .head(1)[["date", "target_profit", "tc", "td"]]
            .rename(
                columns={
                    "target_profit": "price_best_target_profit",
                    "tc": "price_best_charge_start",
                    "td": "price_best_discharge_start",
                }
            )
        )
        output = output.drop(
            columns=[
                c
                for c in ["price_best_target_profit", "price_best_charge_start", "price_best_discharge_start"]
                if c in output.columns
            ]
        )
        output = pd.merge(output, best, on="date", how="left")
        output["target_delta_vs_price_best"] = (
            output["target_profit"].astype(float) - output["price_best_target_profit"].astype(float)
        )
        margin = float(get_config(self.config, "window_decision.label.beat_price_best_margin", 100.0))
        output["label_beats_price_best"] = (output["target_delta_vs_price_best"].astype(float) > margin).astype(int)
        output["same_as_price_best_window"] = (
            (output["tc"].astype(int) == output["price_best_charge_start"].astype(int))
            & (output["td"].astype(int) == output["price_best_discharge_start"].astype(int))
        ).astype(int)
        return output

    def _add_unlabeled_price_best_context(self, candidates: pd.DataFrame) -> pd.DataFrame:
        if len(candidates) == 0:
            return candidates
        output = candidates.copy()
        best = (
            output.sort_values(["date", "price_pred_profit"], ascending=[True, False])
            .groupby("date", sort=False)
            .head(1)[["date", "price_pred_profit", "tc", "td"]]
            .rename(
                columns={
                    "price_pred_profit": "price_best_pred_profit",
                    "tc": "price_best_charge_start_by_pred",
                    "td": "price_best_discharge_start_by_pred",
                }
            )
        )
        output = output.drop(
            columns=[
                c
                for c in [
                    "price_best_pred_profit",
                    "price_best_charge_start_by_pred",
                    "price_best_discharge_start_by_pred",
                ]
                if c in output.columns
            ]
        )
        output = pd.merge(output, best, on="date", how="left")
        output["pred_delta_vs_price_best"] = (
            output["price_pred_profit"].astype(float) - output["price_best_pred_profit"].astype(float)
        )
        output["is_price_best_candidate"] = (
            (output["tc"].astype(int) == output["price_best_charge_start_by_pred"].astype(int))
            & (output["td"].astype(int) == output["price_best_discharge_start_by_pred"].astype(int))
        ).astype(int)
        # Training candidates with true-profit labels include same_as_price_best_window.
        # Test candidates have no target_profit, but this feature only indicates
        # whether the candidate is predicted-profit rank1, so it is safe to
        # rebuild from predicted window positions and keep train/test columns aligned.
        output["same_as_price_best_window"] = output["is_price_best_candidate"].astype(int)
        return self._add_regime_prior_context(output)

    def _add_regime_prior_context(self, candidates: pd.DataFrame) -> pd.DataFrame:
        """Add LOW-C daily-relative regime prior columns to window candidates.

        The prior deliberately uses only predicted probability columns generated
        by ``PriceRegimeFeatureBuilder``.  It does not use true price or target
        profit, so the same calculation is valid for train/validation/test.

        Raw score:
            charge daily_low + discharge daily_high
            - charge daily_high - discharge daily_low

        The raw score is normalized within each day because absolute probability
        levels drift across months.  LOW-C then compares each candidate's
        normalized prior with the price-only rank-1 window of the same day.
        """
        if len(candidates) == 0:
            return candidates
        output = candidates.copy()
        charge_low = self._numeric_col(output, "charge_price_regime_daily_low_prob_mean")
        discharge_high = self._numeric_col(output, "discharge_price_regime_daily_high_prob_mean")
        charge_high = self._numeric_col(output, "charge_price_regime_daily_high_prob_mean")
        discharge_low = self._numeric_col(output, "discharge_price_regime_daily_low_prob_mean")
        raw = charge_low + discharge_high - charge_high - discharge_low
        output["regime_prior_score_raw"] = raw.to_numpy(dtype=float)

        daily_min = output.groupby("date", sort=False)["regime_prior_score_raw"].transform("min").astype(float)
        daily_max = output.groupby("date", sort=False)["regime_prior_score_raw"].transform("max").astype(float)
        denom = (daily_max - daily_min).replace(0.0, np.nan)
        norm = ((output["regime_prior_score_raw"].astype(float) - daily_min) / denom).fillna(0.0)
        output["regime_prior_score_norm"] = norm.to_numpy(dtype=float)

        if "is_price_best_candidate" in output.columns:
            best_prior = (
                output.loc[output["is_price_best_candidate"].astype(int) == 1, ["date", "regime_prior_score_norm"]]
                .drop_duplicates("date")
                .rename(columns={"regime_prior_score_norm": "price_best_regime_prior_score_norm"})
            )
            output = output.drop(columns=["price_best_regime_prior_score_norm"], errors="ignore")
            output = pd.merge(output, best_prior, on="date", how="left")
            fallback_prior = output.groupby("date", sort=False)["regime_prior_score_norm"].transform("max").astype(float)
            output["price_best_regime_prior_score_norm"] = output[
                "price_best_regime_prior_score_norm"
            ].fillna(fallback_prior)
            output["regime_prior_improvement_vs_price_best"] = (
                output["regime_prior_score_norm"].astype(float)
                - output["price_best_regime_prior_score_norm"].astype(float)
            )
        return output

    @staticmethod
    def _numeric_col(frame: pd.DataFrame, col: str) -> pd.Series:
        if col not in frame.columns:
            return pd.Series(0.0, index=frame.index, dtype=float)
        return pd.to_numeric(frame[col], errors="coerce").fillna(0.0).astype(float)

    def _add_similar_day_profile_aux_prices(
        self,
        frame: pd.DataFrame,
        pred_price: np.ndarray,
        reference_frame: pd.DataFrame,
        datetime_col: str,
        target_col: str,
        exclude_same_date: bool,
    ) -> pd.DataFrame:
        """Add similar-day profile price curves as ``aux_price_*`` columns.

        WS-DELTA-A uses similar days differently from the failed GSD submission
        experiments.  Here the similar-day shape is only an auxiliary recall
        curve for candidate windows; it does not directly overwrite the final
        strategy.  For training rows, the current day is excluded from the
        reference pool so the auxiliary curve cannot copy its own true price
        shape into the candidate generator.
        """
        if not bool(get_config(self.config, "window_decision.similar_day_profile.enabled", False)):
            return frame
        if target_col not in reference_frame.columns:
            return frame

        output = frame.copy().reset_index(drop=True)
        pred_price = np.asarray(pred_price, dtype=float)
        if len(output) != len(pred_price):
            raise ValueError(
                f"window_decision.similar_day_profile frame 长度 {len(output)} 与 pred_price 长度 {len(pred_price)} 不一致"
            )
        variants = self._similar_day_profile_variants()
        for variant in variants:
            if bool(variant.get("enabled", True)):
                output[str(variant["column"])] = pred_price

        specs = self._similar_day_profile_feature_specs()
        reference_records = self._build_similar_day_reference_records(
            reference_frame=reference_frame,
            datetime_col=datetime_col,
            target_col=target_col,
            specs=specs,
        )
        if not reference_records:
            return output

        ref_matrix = pd.DataFrame({record["date"]: record["vector"] for record in reference_records}).T.astype(float)
        ref_by_date = {record["date"]: record for record in reference_records}
        feature_weights = self._similar_day_feature_weights(specs, ref_matrix.columns)

        work = output.copy()
        work[datetime_col] = pd.to_datetime(work[datetime_col])
        work["date_tmp"] = work[datetime_col].dt.date
        top_k = int(get_config(self.config, "window_decision.similar_day_profile.top_k", 12))
        min_feature_count = int(get_config(self.config, "window_decision.similar_day_profile.min_feature_count", 12))
        profile_z_clip = float(get_config(self.config, "window_decision.similar_day_profile.profile_z_clip", 3.0))
        min_profile_std = float(get_config(self.config, "window_decision.similar_day_profile.min_profile_std", 1e-6))

        for test_date, day in work.groupby("date_tmp", sort=True):
            if len(day) != int(self.strategy_cfg["points_per_day"]):
                continue
            vector = self._similar_day_feature_vector(day, specs)
            feature_cols = [col for col in ref_matrix.columns if col in vector.index]
            feature_cols = [
                col
                for col in feature_cols
                if ref_matrix[col].notna().sum() >= max(5, min(top_k, len(ref_matrix)))
            ]
            if len(feature_cols) < min_feature_count:
                continue
            ref_sub = ref_matrix[feature_cols].dropna(axis=0, how="any")
            if exclude_same_date and test_date in ref_sub.index:
                ref_sub = ref_sub.drop(index=test_date)
            if len(ref_sub) == 0:
                continue
            topk = self._retrieve_similar_days(
                train_matrix=ref_sub,
                test_vector=vector[feature_cols].astype(float),
                weights=feature_weights[feature_cols],
                top_k=top_k,
            )
            if topk.empty:
                continue
            top_records = [ref_by_date[d] for d in topk["train_date"] if d in ref_by_date]
            if not top_records:
                continue
            weights = self._normalize_weights(topk["similarity_weight"].to_numpy(dtype=float), len(top_records))
            profile_z = self._weighted_similar_price_profile_z(top_records, weights, min_profile_std=min_profile_std)
            if len(profile_z) != int(self.strategy_cfg["points_per_day"]):
                continue
            if profile_z_clip > 0:
                profile_z = np.clip(profile_z, -profile_z_clip, profile_z_clip)

            idx = day.index.to_numpy()
            base_prices = pred_price[idx]
            base_mean = float(np.mean(base_prices))
            base_std = float(np.std(base_prices))
            if not np.isfinite(base_std) or base_std < min_profile_std:
                base_std = min_profile_std
            profile_price = base_mean + base_std * profile_z
            for variant in variants:
                if not bool(variant.get("enabled", True)):
                    continue
                alpha = float(np.clip(float(variant.get("alpha", 0.05)), 0.0, 1.0))
                col = str(variant["column"])
                output.loc[idx, col] = (1.0 - alpha) * base_prices + alpha * profile_price

        return output

    def _similar_day_profile_variants(self) -> list[dict[str, Any]]:
        raw_variants = get_config(self.config, "window_decision.similar_day_profile.variants", [])
        variants = namespace_to_dict(raw_variants)
        if not isinstance(variants, list) or not variants:
            raise ValueError("window_decision.similar_day_profile.enabled=true 但 variants 为空。")
        output = []
        for variant in variants:
            if not isinstance(variant, dict):
                raise ValueError(f"window_decision.similar_day_profile variant 必须是 dict: {variant}")
            name = str(variant.get("name", "")).strip()
            if not name:
                raise ValueError("window_decision.similar_day_profile variant.name 不能为空。")
            column = str(variant.get("column", f"aux_price_{name}")).strip()
            if not column.startswith("aux_price_"):
                column = f"aux_price_{column}"
            item = dict(variant)
            item["column"] = column
            output.append(item)
        return output

    def _similar_day_profile_feature_specs(self) -> list[dict[str, Any]]:
        raw_specs = get_config(self.config, "window_decision.similar_day_profile.daily_features", None)
        if raw_specs is None:
            raw_specs = get_config(self.config, "global_similar_day.similarity.daily_features", [])
        specs = namespace_to_dict(raw_specs)
        if not isinstance(specs, list) or not specs:
            raise ValueError("window_decision.similar_day_profile.daily_features 必须是非空 list。")
        return specs

    def _build_similar_day_reference_records(
        self,
        reference_frame: pd.DataFrame,
        datetime_col: str,
        target_col: str,
        specs: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        ref = reference_frame.copy()
        ref[datetime_col] = pd.to_datetime(ref[datetime_col])
        ref = ref.sort_values(datetime_col).reset_index(drop=True)
        ref["date_tmp"] = ref[datetime_col].dt.date
        records = []
        for day_date, day in ref.groupby("date_tmp", sort=True):
            if len(day) != int(self.strategy_cfg["points_per_day"]):
                continue
            prices = pd.to_numeric(day[target_col], errors="coerce").to_numpy(dtype=float)
            if len(prices) != int(self.strategy_cfg["points_per_day"]) or not np.isfinite(prices).all():
                continue
            vector = self._similar_day_feature_vector(day, specs)
            if len(vector) == 0:
                continue
            records.append({"date": day_date, "vector": vector, "prices": prices})
        return records

    def _similar_day_feature_vector(self, day: pd.DataFrame, specs: list[dict[str, Any]]) -> pd.Series:
        values: dict[str, float] = {}
        for spec in specs:
            col = str(spec.get("column", "")).strip()
            if not col or col not in day.columns:
                continue
            series = pd.to_numeric(day[col], errors="coerce")
            if series.isna().all():
                continue
            stat_names = spec.get("stats", ["mean"])
            if isinstance(stat_names, str):
                stat_names = [stat_names]
            for stat in stat_names:
                stat_value = self._similar_day_daily_stat(series, str(stat))
                if stat_value is None or not np.isfinite(stat_value):
                    continue
                values[f"{col}__{stat}"] = float(stat_value)
        return pd.Series(values, dtype=float)

    @staticmethod
    def _similar_day_feature_weights(specs: list[dict[str, Any]], feature_cols) -> pd.Series:
        weight_map = {}
        for spec in specs:
            col = str(spec.get("column", "")).strip()
            stats = spec.get("stats", ["mean"])
            if isinstance(stats, str):
                stats = [stats]
            for stat in stats:
                weight_map[f"{col}__{stat}"] = float(spec.get("weight", 1.0))
        return pd.Series({col: weight_map.get(col, 1.0) for col in feature_cols}, dtype=float)

    def _retrieve_similar_days(
        self,
        train_matrix: pd.DataFrame,
        test_vector: pd.Series,
        weights: pd.Series,
        top_k: int,
    ) -> pd.DataFrame:
        mean = train_matrix.mean(axis=0)
        std = train_matrix.std(axis=0).replace(0.0, 1.0).fillna(1.0)
        train_z = (train_matrix - mean) / std
        test_z = (test_vector - mean) / std
        weights = weights.reindex(train_z.columns).replace([np.inf, -np.inf], np.nan).fillna(1.0).clip(lower=0.0)
        if float(weights.sum()) <= 0:
            weights[:] = 1.0
        distances = []
        for train_date, row in train_z.iterrows():
            diff = (row - test_z).astype(float).to_numpy(dtype=float)
            w = weights.to_numpy(dtype=float)
            distance = float(np.sqrt(float(np.sum(w * np.square(diff))) / max(float(np.sum(w)), 1e-12)))
            distances.append((train_date, distance))
        topk = pd.DataFrame(distances, columns=["train_date", "distance"]).sort_values("distance").head(int(top_k))
        if topk.empty:
            return topk
        temperature = max(float(get_config(self.config, "window_decision.similar_day_profile.temperature", 0.6)), 1e-6)
        min_distance = float(topk["distance"].min())
        topk["similarity_weight"] = np.exp(-(topk["distance"].astype(float) - min_distance) / temperature)
        topk["similarity_weight"] = topk["similarity_weight"] / max(float(topk["similarity_weight"].sum()), 1e-12)
        return topk.reset_index(drop=True)

    def _weighted_similar_price_profile_z(
        self,
        records: list[dict[str, Any]],
        weights: np.ndarray,
        min_profile_std: float,
    ) -> np.ndarray:
        profiles = []
        for record in records:
            prices = np.asarray(record["prices"], dtype=float)
            std = float(np.std(prices))
            if not np.isfinite(std) or std < min_profile_std:
                std = min_profile_std
            profiles.append((prices - float(np.mean(prices))) / std)
        if not profiles:
            return np.array([], dtype=float)
        weights = self._normalize_weights(weights[: len(profiles)], len(profiles))
        return np.average(np.vstack(profiles), axis=0, weights=weights)

    @staticmethod
    def _normalize_weights(weights: np.ndarray, expected_len: int) -> np.ndarray:
        weights = np.asarray(weights, dtype=float)
        if len(weights) != expected_len:
            weights = np.ones(expected_len, dtype=float)
        weights = np.where(np.isfinite(weights), weights, 0.0)
        weight_sum = float(np.sum(weights))
        if weight_sum <= 0:
            return np.ones(expected_len, dtype=float) / max(expected_len, 1)
        return weights / weight_sum

    @staticmethod
    def _similar_day_daily_stat(series: pd.Series, stat: str) -> float | None:
        values = series.astype(float)
        if stat == "mean":
            return float(values.mean())
        if stat == "max":
            return float(values.max())
        if stat == "min":
            return float(values.min())
        if stat == "std":
            return float(values.std(ddof=0))
        if stat == "range":
            return float(values.max() - values.min())
        if stat == "ramp_abs_max":
            return float(values.diff().abs().max())
        if stat == "ramp_mean_abs":
            return float(values.diff().abs().mean())
        if stat == "morning_mean":
            return float(values.iloc[24:44].mean())
        if stat == "midday_mean":
            return float(values.iloc[44:64].mean())
        if stat == "evening_mean":
            return float(values.iloc[64:88].mean())
        if stat == "night_mean":
            return float(pd.concat([values.iloc[:24], values.iloc[88:]]).mean())
        if stat == "argmax_slot":
            return float(values.to_numpy(dtype=float).argmax())
        if stat == "argmin_slot":
            return float(values.to_numpy(dtype=float).argmin())
        raise ValueError(f"未知 window_decision similar_day_profile daily stat: {stat}")

    def _fit_classifier(
        self,
        train_candidates: pd.DataFrame,
        label_col: str,
    ) -> tuple[BasePriceModel, list[str], pd.Series]:
        feature_cols = self._window_feature_cols(train_candidates)
        X_train, fill_values = prepare_window_matrix(train_candidates, feature_cols)
        y_train = train_candidates[label_col].astype(float)
        model_cfg = namespace_to_dict(get_config(self.config, "window_decision.model", {})) or {}
        class_key = str(model_cfg.get("class_key", "extra_trees"))
        params = namespace_to_dict(model_cfg.get("params", {})) or {}
        model = ModelRegistry.create(class_key, "window_decision_classifier", params=params)
        model.fit(X_train, y_train)
        return model, feature_cols, fill_values

    def _fit_delta_regressor(
        self,
        train_candidates: pd.DataFrame,
        feature_cols: list[str],
        fill_values: pd.Series,
    ) -> BasePriceModel | None:
        if self._label_target() != "beats_price_best":
            return None
        if "target_delta_vs_price_best" not in train_candidates.columns:
            raise KeyError("WS-B 需要 target_delta_vs_price_best 训练收益差模型。")
        X_train, _ = prepare_window_matrix(train_candidates, feature_cols, fill_values=fill_values)
        y_train = train_candidates["target_delta_vs_price_best"].astype(float)
        model_cfg = namespace_to_dict(get_config(self.config, "window_decision.delta_model", {})) or {}
        if not model_cfg:
            model_cfg = namespace_to_dict(get_config(self.config, "window_decision.model", {})) or {}
        class_key = str(model_cfg.get("class_key", "extra_trees"))
        params = namespace_to_dict(model_cfg.get("params", {})) or {}
        model = ModelRegistry.create(class_key, "window_decision_delta", params=params)
        model.fit(X_train, y_train)
        return model

    def _predict_window_signals(
        self,
        model: BasePriceModel,
        delta_model: BasePriceModel | None,
        candidates: pd.DataFrame,
        feature_cols: list[str],
        fill_values: pd.Series,
    ) -> pd.DataFrame:
        output = candidates.copy()
        X, _ = prepare_window_matrix(output, feature_cols, fill_values=fill_values)
        pred = np.asarray(model.predict(X), dtype=float)
        prob_col = self._prob_col()
        output[f"{prob_col}_raw"] = pred
        output[prob_col] = np.clip(pred, 0.0, 1.0)
        if self._label_target() == "near_oracle_window":
            output["p_good_window_raw"] = output[f"{prob_col}_raw"]
            output["p_good_window"] = output[prob_col]
        if delta_model is not None:
            output["pred_delta_vs_price_best"] = np.asarray(delta_model.predict(X), dtype=float)
        return output

    def _evaluate_scoring_grid(
        self,
        valid_candidates: pd.DataFrame,
        price_threshold: float,
        base_mean_daily_profit: float,
    ) -> pd.DataFrame:
        if self._scoring_method() == "price_regime_prior_boost":
            return self._evaluate_regime_prior_grid(
                valid_candidates=valid_candidates,
                price_threshold=price_threshold,
                base_mean_daily_profit=base_mean_daily_profit,
            )
        if self._scoring_method() == "replace_if_beats_price_best":
            return self._evaluate_replacement_grid(
                valid_candidates=valid_candidates,
                price_threshold=price_threshold,
                base_mean_daily_profit=base_mean_daily_profit,
            )
        return self._evaluate_alpha_grid(
            valid_candidates=valid_candidates,
            price_threshold=price_threshold,
            base_mean_daily_profit=base_mean_daily_profit,
        )

    def _evaluate_alpha_grid(
        self,
        valid_candidates: pd.DataFrame,
        price_threshold: float,
        base_mean_daily_profit: float,
    ) -> pd.DataFrame:
        rows = []
        for alpha in list(get_config(self.config, "window_decision.scoring.alpha_grid", [0.02, 0.05, 0.08, 0.10])):
            scored = valid_candidates.copy()
            scored["window_decision_score"] = self._score_near_oracle_candidates(scored, alpha=float(alpha))
            daily = self._evaluate_scored_candidates(
                scored,
                score_col="window_decision_score",
                threshold=float(price_threshold),
            )
            rows.append(
                {
                    "alpha": float(alpha),
                    "score_weight": float(alpha),
                    "probability_threshold": np.nan,
                    "min_pred_delta": np.nan,
                    "max_pred_profit_gap_to_best": np.nan,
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

    def _evaluate_replacement_grid(
        self,
        valid_candidates: pd.DataFrame,
        price_threshold: float,
        base_mean_daily_profit: float,
    ) -> pd.DataFrame:
        rows = []
        beta_grid = list(get_config(self.config, "window_decision.scoring.beta_grid", [0.25, 0.5, 0.75]))
        prob_grid = list(get_config(self.config, "window_decision.scoring.probability_threshold_grid", [0.55, 0.60, 0.65]))
        delta_grid = list(get_config(self.config, "window_decision.scoring.min_pred_delta_grid", [0.0, 100.0, 300.0]))
        max_gap = float(get_config(self.config, "window_decision.scoring.max_pred_profit_gap_to_best", 2500.0))
        for beta in beta_grid:
            for prob_th in prob_grid:
                for min_delta in delta_grid:
                    scored = valid_candidates.copy()
                    scored["window_decision_score"] = self._score_replacement_candidates(
                        scored,
                        beta=float(beta),
                        probability_threshold=float(prob_th),
                        min_pred_delta=float(min_delta),
                        max_pred_profit_gap_to_best=max_gap,
                    )
                    daily = self._evaluate_scored_candidates(
                        scored,
                        score_col="window_decision_score",
                        threshold=float(price_threshold),
                    )
                    rows.append(
                        {
                            "alpha": float(beta),
                            "score_weight": float(beta),
                            "probability_threshold": float(prob_th),
                            "min_pred_delta": float(min_delta),
                            "max_pred_profit_gap_to_best": float(max_gap),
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
            ["mean_daily_profit", "negative_profit_days", "changed_window_days", "probability_threshold"],
            ascending=[False, True, True, False],
        ).reset_index(drop=True)

    def _evaluate_regime_prior_grid(
        self,
        valid_candidates: pd.DataFrame,
        price_threshold: float,
        base_mean_daily_profit: float,
    ) -> pd.DataFrame:
        """Evaluate LOW-C window prior boost.

        LOW-C is intentionally simpler than WS-B.  It does not trust the
        replacement classifier's probability calibration.  A non-rank1 window
        can compete only when its regime prior is better than the price-only
        rank1 window by a configured margin and its predicted-profit gap is
        still small.
        """
        rows = []
        lambda_grid = list(get_config(self.config, "window_decision.scoring.lambda_grid", [100.0, 300.0, 500.0]))
        max_gap_grid = self._as_float_grid(
            get_config(
                self.config,
                "window_decision.scoring.max_pred_profit_gap_to_best_grid",
                get_config(self.config, "window_decision.scoring.max_pred_profit_gap_to_best", 300.0),
            )
        )
        min_prior_grid = list(
            get_config(self.config, "window_decision.scoring.min_regime_score_improvement_grid", [0.02, 0.05, 0.08])
        )
        for lam in lambda_grid:
            for max_gap in max_gap_grid:
                for min_prior in min_prior_grid:
                    scored = valid_candidates.copy()
                    scored["window_decision_score"] = self._score_regime_prior_candidates(
                        scored,
                        regime_lambda=float(lam),
                        max_pred_profit_gap_to_best=float(max_gap),
                        min_regime_score_improvement=float(min_prior),
                    )
                    daily = self._evaluate_scored_candidates(
                        scored,
                        score_col="window_decision_score",
                        threshold=float(price_threshold),
                    )
                    rows.append(
                        {
                            "alpha": float(lam),
                            "score_weight": float(lam),
                            "regime_lambda": float(lam),
                            "probability_threshold": np.nan,
                            "min_pred_delta": np.nan,
                            "max_pred_profit_gap_to_best": float(max_gap),
                            "min_regime_score_improvement": float(min_prior),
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
            [
                "mean_daily_profit",
                "negative_profit_days",
                "changed_window_days",
                "max_pred_profit_gap_to_best",
                "min_regime_score_improvement",
            ],
            ascending=[False, True, True, True, False],
        ).reset_index(drop=True)

    def _score_near_oracle_candidates(self, candidates: pd.DataFrame, alpha: float) -> np.ndarray:
        score = candidates["price_pred_profit"].to_numpy(dtype=float) * (
            1.0 + float(alpha) * candidates["p_good_window"].to_numpy(dtype=float)
        )
        return np.asarray(score, dtype=float)

    def _score_replacement_candidates(
        self,
        candidates: pd.DataFrame,
        beta: float,
        probability_threshold: float,
        min_pred_delta: float,
        max_pred_profit_gap_to_best: float,
    ) -> np.ndarray:
        """Score candidates by conservative replacement over price-only rank-1.

        The rank-1 price candidate is always kept as fallback.  Other candidates
        can only compete if:
        - the classifier says they are likely to beat rank-1;
        - the delta regressor predicts enough positive improvement;
        - the original price model does not rank them too far below rank-1.
        """
        base_score = candidates["price_pred_profit"].to_numpy(dtype=float)
        score = np.full(len(candidates), -1.0e18, dtype=float)
        is_best = candidates.get("is_price_best_candidate", pd.Series(0, index=candidates.index)).astype(int).to_numpy() == 1
        prob = candidates[self._prob_col()].to_numpy(dtype=float)
        pred_delta = candidates.get("pred_delta_vs_price_best", pd.Series(0.0, index=candidates.index)).to_numpy(dtype=float)
        pred_gap = candidates.get("price_pred_profit_gap_to_best", pd.Series(0.0, index=candidates.index)).to_numpy(dtype=float)
        eligible = (
            (prob >= float(probability_threshold))
            & (pred_delta >= float(min_pred_delta))
            & (pred_gap <= float(max_pred_profit_gap_to_best))
        )
        score[is_best] = base_score[is_best]
        score[~is_best & eligible] = base_score[~is_best & eligible] + float(beta) * pred_delta[~is_best & eligible]
        return score

    def _score_regime_prior_candidates(
        self,
        candidates: pd.DataFrame,
        regime_lambda: float,
        max_pred_profit_gap_to_best: float,
        min_regime_score_improvement: float,
    ) -> np.ndarray:
        """Score candidates with a small daily-relative LOW-C prior boost.

        The price-only rank1 candidate is always eligible and keeps its original
        predicted profit.  Other candidates only receive a boost when their
        daily-relative regime prior is better than rank1 and the original price
        model ranked them close enough to rank1.
        """
        work = self._add_regime_prior_context(candidates)
        base_score = work["price_pred_profit"].to_numpy(dtype=float)
        score = np.full(len(work), -1.0e18, dtype=float)
        is_best = work.get("is_price_best_candidate", pd.Series(0, index=work.index)).astype(int).to_numpy() == 1
        pred_gap = work.get("price_pred_profit_gap_to_best", pd.Series(0.0, index=work.index)).to_numpy(dtype=float)
        prior_improvement = work.get(
            "regime_prior_improvement_vs_price_best",
            pd.Series(0.0, index=work.index),
        ).to_numpy(dtype=float)
        eligible = (
            (pred_gap <= float(max_pred_profit_gap_to_best))
            & (prior_improvement >= float(min_regime_score_improvement))
        )
        score[is_best] = base_score[is_best]
        score[~is_best & eligible] = (
            base_score[~is_best & eligible] + float(regime_lambda) * prior_improvement[~is_best & eligible]
        )
        return score

    def _score_candidates_from_row(self, candidates: pd.DataFrame, row: pd.Series) -> np.ndarray:
        if self._scoring_method() == "price_regime_prior_boost":
            return self._score_regime_prior_candidates(
                candidates,
                regime_lambda=float(row["score_weight"]),
                max_pred_profit_gap_to_best=float(row["max_pred_profit_gap_to_best"]),
                min_regime_score_improvement=float(row["min_regime_score_improvement"]),
            )
        if self._scoring_method() == "replace_if_beats_price_best":
            return self._score_replacement_candidates(
                candidates,
                beta=float(row["score_weight"]),
                probability_threshold=float(row["probability_threshold"]),
                min_pred_delta=float(row["min_pred_delta"]),
                max_pred_profit_gap_to_best=float(row["max_pred_profit_gap_to_best"]),
            )
        return self._score_near_oracle_candidates(candidates, alpha=float(row["score_weight"]))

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
                    "p_beats_price_best": float(selected.get("p_beats_price_best", np.nan)),
                    "pred_delta_vs_price_best": float(selected.get("pred_delta_vs_price_best", np.nan)),
                    "target_delta_vs_price_best": float(selected.get("target_delta_vs_price_best", np.nan)),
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
            "price_best_target_profit",
            "target_delta_vs_price_best",
            "label_beats_price_best",
            "best_oracle_profit",
            "target_profit_gap_to_oracle",
            "label_good_window",
            "oracle_charge_start",
            "oracle_discharge_start",
            "oracle_charge_start_gap",
            "oracle_discharge_start_gap",
            "price_best_charge_start",
            "price_best_discharge_start",
            "price_best_charge_start_by_pred",
            "price_best_discharge_start_by_pred",
            "price_best_pred_profit",
            "is_price_best_candidate",
            "same_as_price_best_window",
            "p_beats_price_best",
            "p_beats_price_best_raw",
            "pred_delta_vs_price_best",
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
            "p_beats_price_best",
            "p_beats_price_best_raw",
            "pred_delta_vs_price_best",
            "target_profit",
            "price_best_target_profit",
            "target_delta_vs_price_best",
            "label_beats_price_best",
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
            "price_best_pred_profit",
            "same_as_price_best_window",
            "regime_prior_score_raw",
            "regime_prior_score_norm",
            "price_best_regime_prior_score_norm",
            "regime_prior_improvement_vs_price_best",
            "charge_price_regime_low_prob_mean",
            "charge_price_regime_low_prob_max",
            "charge_price_regime_negative_prob_mean",
            "charge_price_regime_negative_prob_max",
            "discharge_price_regime_high_prob_mean",
            "discharge_price_regime_high_prob_max",
            "discharge_price_regime_spike_prob_mean",
            "discharge_price_regime_spike_prob_max",
            "diff_price_regime_low_prob_mean",
            "diff_price_regime_high_prob_mean",
            "charge_price_regime_daily_low_prob_mean",
            "charge_price_regime_daily_low_prob_max",
            "charge_price_regime_daily_high_prob_mean",
            "charge_price_regime_daily_high_prob_max",
            "discharge_price_regime_daily_low_prob_mean",
            "discharge_price_regime_daily_low_prob_max",
            "discharge_price_regime_daily_high_prob_mean",
            "discharge_price_regime_daily_high_prob_max",
            "diff_price_regime_daily_low_prob_mean",
            "diff_price_regime_daily_high_prob_mean",
        ]
        dynamic = [
            c
            for c in candidates.columns
            if str(c).startswith("recall_from_aux_price_")
            or str(c).startswith("aux_price_")
            or str(c).startswith("charge_aux_price_")
            or str(c).startswith("discharge_aux_price_")
            or str(c).startswith("diff_aux_price_")
            or str(c).startswith("ratio_aux_price_")
        ]
        cols = [c for c in preferred + dynamic if c in candidates.columns]
        cols = list(dict.fromkeys(cols))
        return candidates[cols].copy()

    def _label_target(self) -> str:
        return str(get_config(self.config, "window_decision.label.target", "near_oracle_window"))

    def _label_col(self) -> str:
        if self._label_target() == "beats_price_best":
            return "label_beats_price_best"
        return "label_good_window"

    def _prob_col(self) -> str:
        if self._label_target() == "beats_price_best":
            return "p_beats_price_best"
        return "p_good_window"

    def _scoring_method(self) -> str:
        method = str(get_config(self.config, "window_decision.scoring.method", "conservative_boost"))
        if self._label_target() == "beats_price_best" and method == "conservative_boost":
            return "replace_if_beats_price_best"
        return method

    @staticmethod
    def _as_float_grid(value: Any) -> list[float]:
        if isinstance(value, (list, tuple, np.ndarray, pd.Series)):
            return [float(v) for v in value]
        return [float(value)]

    @staticmethod
    def _json_float(value: Any) -> float | None:
        if value is None:
            return None
        try:
            if pd.isna(value):
                return None
        except TypeError:
            pass
        return float(value)

    def _strategy_params(self) -> dict[str, Any]:
        strategy_params = namespace_to_dict(get_config(self.config, "backtest.strategy_params", {})) or {}
        return {
            "points_per_day": int(strategy_params.get("points_per_day", 96)),
            "charge_window_size": int(strategy_params.get("charge_window_size", 8)),
            "discharge_window_size": int(strategy_params.get("discharge_window_size", 8)),
            "power_abs": int(strategy_params.get("power_abs", 1000)),
        }
