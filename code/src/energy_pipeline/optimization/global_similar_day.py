"""Global similar-day strategy signals.

This module implements the e19 direction: similar days are used as strategy
signals, not as direct window copies.  The module retrieves top-k historical
days that look similar to each test day, summarizes their oracle windows, and
generates candidate windows plus confidence/gate diagnostics.

The first experiment, 098 / GSD-A, is intentionally signal-only.  It exports
reports but does not change ``output.csv``.  Later candidate-gate experiments
can reuse the same output and only enable ``apply_to_main`` after validation.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Any

import numpy as np
import pandas as pd

from ..utils.config_utils import get_config, namespace_to_dict
from .threshold_search import optimize_one_day_strategy


@dataclass
class GlobalSimilarDayResult:
    daily_signals: pd.DataFrame
    candidate_report: pd.DataFrame
    gate_report: pd.DataFrame
    confidence_report: pd.DataFrame
    summary: dict[str, Any]
    profile_blend_report: pd.DataFrame | None = None
    risk_gate_report: pd.DataFrame | None = None
    candidate_submission: pd.DataFrame | None = None
    candidate_submissions: dict[str, pd.DataFrame] | None = None


class GlobalSimilarDayStrategy:
    """Build global similar-day signals and gated replacement candidates.

    Similar-day retrieval is deliberately separated from final replacement:
    - retrieval answers "which historical days look similar?";
    - candidate generation answers "which windows should be considered?";
    - gates answer "is this candidate clearly better than the price-only
      anchor and sufficiently stable?".

    This separation avoids repeating the 093 failure mode where a visually
    similar historical day directly overwrote a stronger price-only window.
    """

    def __init__(self, config):
        self.config = config
        self.datetime_col = config.data.datetime_col
        self.target_col = config.data.target_col
        strategy_params = namespace_to_dict(config.backtest.strategy_params) or {}
        self.points_per_day = int(strategy_params.get("points_per_day", 96))
        self.charge_window_size = int(strategy_params.get("charge_window_size", 8))
        self.discharge_window_size = int(strategy_params.get("discharge_window_size", 8))
        self.power_abs = int(strategy_params.get("power_abs", 1000))

        self.experiment = str(get_config(config, "global_similar_day.experiment", "GSD-A"))
        self.mode = str(get_config(config, "global_similar_day.mode", "signal_only")).strip().lower()
        self.apply_to_main = bool(get_config(config, "global_similar_day.apply_to_main", False))
        self.top_k = int(get_config(config, "global_similar_day.similarity.top_k", 20))
        self.min_feature_count = int(get_config(config, "global_similar_day.similarity.min_feature_count", 12))
        self.distance_method = str(
            get_config(config, "global_similar_day.similarity.method", "weighted_euclidean")
        ).strip().lower()
        self.temperature = float(get_config(config, "global_similar_day.similarity.temperature", 1.0))
        self.local_search_radius = int(get_config(config, "global_similar_day.candidates.local_search_radius", 8))
        self.template_candidate_top_n = int(
            get_config(config, "global_similar_day.candidates.template_candidate_top_n", 5)
        )

    def fit_generate(
        self,
        train_frame: pd.DataFrame,
        test_frame: pd.DataFrame,
        base_submission: pd.DataFrame,
    ) -> GlobalSimilarDayResult:
        train = self._prepare_frame(train_frame, require_target=True)
        test = self._prepare_frame(test_frame, require_target=False)
        base = self._prepare_submission(base_submission)

        specs = self._similarity_feature_specs()
        train_daily = self._build_train_daily_records(train, specs)
        test_vectors = self._build_test_vectors(test, specs)

        if train_daily.empty:
            raise RuntimeError("global_similar_day 没有可用完整训练日。")
        if not test_vectors:
            raise RuntimeError("global_similar_day 没有可用完整测试日。")

        train_matrix = pd.DataFrame(
            {record["date"]: record["vector"] for record in train_daily.to_dict("records")}
        ).T.astype(float)
        weights = self._feature_weights(specs, train_matrix.columns)

        daily_records: list[dict[str, Any]] = []
        candidate_records: list[dict[str, Any]] = []
        profile_blend_records: list[dict[str, Any]] = []
        selected_by_date: dict[date, dict[str, Any]] = {}

        train_by_date = {record["date"]: record for record in train_daily.to_dict("records")}
        for test_date, test_vec in test_vectors.items():
            if test_date not in set(base["date_tmp"]):
                continue
            feature_cols = self._common_feature_columns(train_matrix, test_vec)
            if len(feature_cols) < self.min_feature_count:
                base_info = self._base_window_info(base, test_date)
                daily_records.append(
                    self._empty_daily_record(
                        test_date=test_date,
                        base_info=base_info,
                        feature_count=len(feature_cols),
                        note="insufficient_similarity_features",
                    )
                )
                continue

            train_sub = train_matrix[feature_cols].dropna(axis=0, how="any")
            test_sub = test_vec[feature_cols].astype(float)
            topk = self._retrieve_topk(train_sub, test_sub, weights[feature_cols])
            if topk.empty:
                base_info = self._base_window_info(base, test_date)
                daily_records.append(
                    self._empty_daily_record(
                        test_date=test_date,
                        base_info=base_info,
                        feature_count=len(feature_cols),
                        note="no_similar_day_candidate",
                    )
                )
                continue

            signal = self._build_daily_signal(
                test_date=test_date,
                topk=topk,
                train_by_date=train_by_date,
                base=base,
                feature_count=len(feature_cols),
            )
            candidates = self._build_candidates_for_day(
                signal=signal,
                topk=topk,
                train_by_date=train_by_date,
                base=base,
            )
            profile_blend_records.extend(
                self._build_profile_blend_records(
                    signal=signal,
                    topk=topk,
                    train_by_date=train_by_date,
                    base=base,
                )
            )
            candidates = self._annotate_candidate_gates(candidates)
            selected = self._select_candidate(candidates)
            selected_by_date[test_date] = selected
            signal.update(
                {
                    "selected_source": selected["candidate_source"],
                    "selected_charge_start": int(selected["charge_start"]),
                    "selected_discharge_start": int(selected["discharge_start"]),
                    "selected_predicted_profit": float(selected["candidate_predicted_profit"]),
                    "selected_predicted_profit_gain": float(selected["predicted_profit_gain"]),
                    "replace": bool(selected["replace"]),
                    "note": "",
                }
            )
            daily_records.append(signal)
            candidate_records.extend(candidates)

        daily_signals = pd.DataFrame(daily_records)
        candidate_report = pd.DataFrame(candidate_records)
        candidate_submission = self._build_candidate_submission(base, selected_by_date)
        if not bool(get_config(self.config, "global_similar_day.export_candidate_submission", False)):
            candidate_submission = None

        gate_report = self._build_gate_report(candidate_report)
        confidence_report = self._build_confidence_report(daily_signals)
        risk_gate_report, risk_gate_submissions = self._build_risk_gate_outputs(
            base=base,
            daily_signals=daily_signals,
        )
        profile_blend_report = self._apply_profile_blend_gate(pd.DataFrame(profile_blend_records))
        profile_blend_submissions = self._build_profile_blend_submissions(
            base=base,
            profile_blend_report=profile_blend_report,
        )
        profile_blend_report_for_export = profile_blend_report.drop(columns=["blended_price"], errors="ignore")
        all_candidate_submissions = {}
        all_candidate_submissions.update(profile_blend_submissions)
        all_candidate_submissions.update(risk_gate_submissions)
        summary = {
            "enabled": True,
            "experiment": self.experiment,
            "mode": self.mode,
            "apply_to_main": self.apply_to_main,
            "distance_method": self.distance_method,
            "top_k": self.top_k,
            "train_days": int(len(train_daily)),
            "test_days": int(len(daily_signals)),
            "candidate_rows": int(len(candidate_report)),
            "replace_days": int(daily_signals["replace"].sum()) if "replace" in daily_signals else 0,
            "mean_topk_window_agreement": float(daily_signals["topk_window_agreement"].mean())
            if "topk_window_agreement" in daily_signals and len(daily_signals)
            else None,
            "mean_selected_predicted_profit_gain": float(daily_signals["selected_predicted_profit_gain"].mean())
            if "selected_predicted_profit_gain" in daily_signals and len(daily_signals)
            else None,
            "mean_confidence_score": float(daily_signals["similar_day_confidence_score"].mean())
            if "similar_day_confidence_score" in daily_signals and len(daily_signals)
            else None,
            "high_conflict_days": int(daily_signals["base_window_high_conflict"].sum())
            if "base_window_high_conflict" in daily_signals and len(daily_signals)
            else 0,
            "risk_gate_enabled": bool(get_config(self.config, "global_similar_day.risk_gate.enabled", False)),
            "risk_gate_variants": int(len(risk_gate_submissions)),
            "risk_gate_changed_days": {
                str(row["variant"]): int(row["changed_days"])
                for _, row in risk_gate_report.iterrows()
            }
            if risk_gate_report is not None and not risk_gate_report.empty
            else {},
            "profile_blend_enabled": bool(get_config(self.config, "global_similar_day.profile_blend.enabled", False)),
            "profile_blend_variants": int(profile_blend_report_for_export["variant"].nunique())
            if not profile_blend_report_for_export.empty and "variant" in profile_blend_report_for_export
            else 0,
            "profile_blend_changed_days": {
                str(variant): int(group["window_changed"].sum())
                for variant, group in profile_blend_report_for_export.groupby("variant")
            }
            if not profile_blend_report_for_export.empty and "variant" in profile_blend_report_for_export
            else {},
            "profile_blend_applied_days": {
                str(variant): int(group["profile_apply"].sum())
                for variant, group in profile_blend_report_for_export.groupby("variant")
                if "profile_apply" in group
            }
            if not profile_blend_report_for_export.empty and "variant" in profile_blend_report_for_export
            else {},
        }

        return GlobalSimilarDayResult(
            daily_signals=daily_signals,
            candidate_report=candidate_report,
            gate_report=gate_report,
            confidence_report=confidence_report,
            summary=summary,
            profile_blend_report=profile_blend_report_for_export,
            risk_gate_report=risk_gate_report,
            candidate_submission=candidate_submission,
            candidate_submissions=all_candidate_submissions,
        )

    def _prepare_frame(self, frame: pd.DataFrame, require_target: bool) -> pd.DataFrame:
        required = [self.datetime_col]
        if require_target:
            required.append(self.target_col)
        missing = [col for col in required if col not in frame.columns]
        if missing:
            raise KeyError(f"global_similar_day 数据缺少列: {missing}")
        output = frame.copy()
        output[self.datetime_col] = pd.to_datetime(output[self.datetime_col])
        output = output.sort_values(self.datetime_col).reset_index(drop=True)
        output["date_tmp"] = output[self.datetime_col].dt.date
        return output

    def _prepare_submission(self, submission: pd.DataFrame) -> pd.DataFrame:
        required = [self.datetime_col, "实时价格", "power"]
        missing = [col for col in required if col not in submission.columns]
        if missing:
            raise KeyError(f"global_similar_day base_submission 缺少列: {missing}")
        output = submission.copy()
        output[self.datetime_col] = pd.to_datetime(output[self.datetime_col])
        output = output.sort_values(self.datetime_col).reset_index(drop=True)
        output["date_tmp"] = output[self.datetime_col].dt.date
        return output

    def _build_train_daily_records(self, train: pd.DataFrame, specs: list[dict[str, Any]]) -> pd.DataFrame:
        records = []
        for train_date, day in train.groupby("date_tmp", sort=True):
            if len(day) != self.points_per_day:
                continue
            prices = pd.to_numeric(day[self.target_col], errors="coerce").to_numpy(dtype=float)
            if np.isnan(prices).any():
                continue
            vector, _ = self._daily_feature_vector(day, specs)
            if len(vector) < self.min_feature_count:
                continue
            power, oracle_profit, charge_start, discharge_start = optimize_one_day_strategy(
                prices,
                points_per_day=self.points_per_day,
                charge_window_size=self.charge_window_size,
                discharge_window_size=self.discharge_window_size,
                power_abs=self.power_abs,
                min_predicted_profit=0.0,
            )
            records.append(
                {
                    "date": train_date,
                    "vector": vector,
                    "prices": prices,
                    "oracle_profit": float(np.sum(prices * power)),
                    "charge_start": int(charge_start),
                    "discharge_start": int(discharge_start),
                    "is_tradable": bool(np.any(power != 0)),
                    "month": int(pd.Timestamp(train_date).month),
                    "dayofweek": int(pd.Timestamp(train_date).dayofweek),
                    "is_weekend": bool(pd.Timestamp(train_date).dayofweek >= 5),
                }
            )
        return pd.DataFrame(records)

    def _build_test_vectors(self, test: pd.DataFrame, specs: list[dict[str, Any]]) -> dict[date, pd.Series]:
        output: dict[date, pd.Series] = {}
        for test_date, day in test.groupby("date_tmp", sort=True):
            if len(day) != self.points_per_day:
                continue
            vector, _ = self._daily_feature_vector(day, specs)
            if len(vector):
                output[test_date] = vector
        return output

    def _similarity_feature_specs(self) -> list[dict[str, Any]]:
        raw_specs = get_config(self.config, "global_similar_day.similarity.daily_features", [])
        specs = namespace_to_dict(raw_specs)
        if not isinstance(specs, list) or not specs:
            raise ValueError("global_similar_day.similarity.daily_features 必须是非空 list。")
        return specs

    def _daily_feature_vector(self, day: pd.DataFrame, specs: list[dict[str, Any]]) -> tuple[pd.Series, dict[str, float]]:
        values: dict[str, float] = {}
        weights: dict[str, float] = {}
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
            weight = float(spec.get("weight", 1.0))
            for stat in stat_names:
                stat_value = self._daily_stat(series, str(stat))
                if stat_value is None or not np.isfinite(stat_value):
                    continue
                feature_name = f"{col}__{stat}"
                values[feature_name] = float(stat_value)
                weights[feature_name] = weight
        return pd.Series(values, dtype=float), weights

    def _feature_weights(self, specs: list[dict[str, Any]], feature_cols) -> pd.Series:
        weight_map = {}
        for spec in specs:
            col = str(spec.get("column", "")).strip()
            stats = spec.get("stats", ["mean"])
            if isinstance(stats, str):
                stats = [stats]
            for stat in stats:
                weight_map[f"{col}__{stat}"] = float(spec.get("weight", 1.0))
        return pd.Series({col: weight_map.get(col, 1.0) for col in feature_cols}, dtype=float)

    def _common_feature_columns(self, train_matrix: pd.DataFrame, test_vec: pd.Series) -> list[str]:
        cols = [col for col in train_matrix.columns if col in test_vec.index]
        usable = []
        for col in cols:
            if train_matrix[col].notna().sum() >= max(5, self.top_k):
                usable.append(col)
        return usable

    def _retrieve_topk(self, train_matrix: pd.DataFrame, test_vector: pd.Series, weights: pd.Series) -> pd.DataFrame:
        mean = train_matrix.mean(axis=0)
        std = train_matrix.std(axis=0).replace(0.0, 1.0).fillna(1.0)
        train_z = (train_matrix - mean) / std
        test_z = (test_vector - mean) / std
        weights = weights.reindex(train_z.columns).replace([np.inf, -np.inf], np.nan).fillna(1.0).clip(lower=0.0)
        if float(weights.sum()) <= 0:
            weights[:] = 1.0

        distances = []
        for train_date, row in train_z.iterrows():
            distances.append((train_date, self._distance(row, test_z, weights)))
        topk = pd.DataFrame(distances, columns=["train_date", "distance"]).sort_values("distance").head(self.top_k)
        if len(topk) == 0:
            return topk
        temp = max(float(self.temperature), 1e-6)
        min_distance = float(topk["distance"].min())
        topk["similarity_weight"] = np.exp(-(topk["distance"].astype(float) - min_distance) / temp)
        weight_sum = float(topk["similarity_weight"].sum())
        if weight_sum <= 0:
            topk["similarity_weight"] = 1.0 / len(topk)
        else:
            topk["similarity_weight"] = topk["similarity_weight"] / weight_sum
        topk["rank"] = np.arange(1, len(topk) + 1)
        return topk.reset_index(drop=True)

    def _distance(self, train_z: pd.Series, test_z: pd.Series, weights: pd.Series) -> float:
        diff = (train_z - test_z).astype(float)
        if self.distance_method in {"weighted_euclidean", "euclidean"}:
            if self.distance_method == "euclidean":
                return float(np.sqrt(np.mean(np.square(diff.to_numpy(dtype=float)))))
            numerator = float(np.sum(weights.to_numpy(dtype=float) * np.square(diff.to_numpy(dtype=float))))
            denominator = float(np.sum(weights.to_numpy(dtype=float)))
            return float(np.sqrt(numerator / max(denominator, 1e-12)))
        if self.distance_method in {"weighted_manhattan", "manhattan"}:
            if self.distance_method == "manhattan":
                return float(np.mean(np.abs(diff.to_numpy(dtype=float))))
            numerator = float(np.sum(weights.to_numpy(dtype=float) * np.abs(diff.to_numpy(dtype=float))))
            denominator = float(np.sum(weights.to_numpy(dtype=float)))
            return float(numerator / max(denominator, 1e-12))
        if self.distance_method == "cosine":
            a = train_z.to_numpy(dtype=float)
            b = test_z.to_numpy(dtype=float)
            denom = float(np.linalg.norm(a) * np.linalg.norm(b))
            if denom <= 1e-12:
                return 1.0
            return float(1.0 - np.dot(a, b) / denom)
        raise ValueError(f"未知 global_similar_day.similarity.method: {self.distance_method}")

    def _build_daily_signal(
        self,
        test_date: date,
        topk: pd.DataFrame,
        train_by_date: dict[date, dict[str, Any]],
        base: pd.DataFrame,
        feature_count: int,
    ) -> dict[str, Any]:
        top_records = [train_by_date[d] for d in topk["train_date"] if d in train_by_date]
        weights = topk["similarity_weight"].to_numpy(dtype=float)
        charge_starts = np.asarray([int(r["charge_start"]) for r in top_records], dtype=int)
        discharge_starts = np.asarray([int(r["discharge_start"]) for r in top_records], dtype=int)
        oracle_profits = np.asarray([float(r["oracle_profit"]) for r in top_records], dtype=float)
        base_info = self._base_window_info(base, test_date)
        confidence = self._base_window_confidence_metrics(
            top_records=top_records,
            weights=weights,
            base_info=base_info,
        )

        charge_mode, charge_agreement = self._weighted_mode(charge_starts, weights)
        discharge_mode, discharge_agreement = self._weighted_mode(discharge_starts, weights)
        pair_values = [f"{c}_{d}" for c, d in zip(charge_starts, discharge_starts)]
        _, pair_agreement = self._weighted_mode(np.asarray(pair_values, dtype=object), weights)

        return {
            "date": str(test_date),
            "topk_train_dates": "|".join(str(v) for v in topk["train_date"].tolist()),
            "distance_min": float(topk["distance"].min()),
            "distance_mean": float(topk["distance"].mean()),
            "distance_std": float(topk["distance"].std(ddof=0)),
            "feature_count": int(feature_count),
            "charge_mode": int(charge_mode),
            "discharge_mode": int(discharge_mode),
            "charge_slot_entropy": self._weighted_entropy(charge_starts, weights),
            "discharge_slot_entropy": self._weighted_entropy(discharge_starts, weights),
            "charge_slot_agreement": float(charge_agreement),
            "discharge_slot_agreement": float(discharge_agreement),
            "topk_window_agreement": float(pair_agreement),
            "similar_oracle_profit_mean": float(np.average(oracle_profits, weights=weights)),
            "similar_oracle_profit_std": float(np.sqrt(np.average((oracle_profits - np.average(oracle_profits, weights=weights)) ** 2, weights=weights))),
            "similar_negative_profit_rate": float(np.average((oracle_profits <= 0).astype(float), weights=weights)),
            "base_charge_start": int(base_info["charge_start"]),
            "base_discharge_start": int(base_info["discharge_start"]),
            "base_predicted_profit": float(base_info["predicted_profit"]),
            **confidence,
        }

    def _build_candidates_for_day(
        self,
        signal: dict[str, Any],
        topk: pd.DataFrame,
        train_by_date: dict[date, dict[str, Any]],
        base: pd.DataFrame,
    ) -> list[dict[str, Any]]:
        test_date = pd.Timestamp(signal["date"]).date()
        day = base[base["date_tmp"] == test_date]
        prices = pd.to_numeric(day["实时价格"], errors="coerce").to_numpy(dtype=float)
        base_info = self._base_window_info(base, test_date)

        candidates = [
            self._candidate_record(
                signal=signal,
                candidate_source="base_price_only",
                charge_start=base_info["charge_start"],
                discharge_start=base_info["discharge_start"],
                prices=prices,
                base_predicted_profit=base_info["predicted_profit"],
                rank=0,
                source_train_date="",
                source_distance=0.0,
                source_similarity_weight=1.0,
            )
        ]

        candidates.append(
            self._candidate_record(
                signal=signal,
                candidate_source="similar_weighted_mode",
                charge_start=int(signal["charge_mode"]),
                discharge_start=int(signal["discharge_mode"]),
                prices=prices,
                base_predicted_profit=base_info["predicted_profit"],
                rank=1,
                source_train_date="topk_weighted_mode",
                source_distance=float(signal["distance_mean"]),
                source_similarity_weight=1.0,
            )
        )

        best_local = self._local_search_around_mode(
            prices=prices,
            charge_center=int(signal["charge_mode"]),
            discharge_center=int(signal["discharge_mode"]),
            radius=self.local_search_radius,
        )
        candidates.append(
            self._candidate_record(
                signal=signal,
                candidate_source="local_search_around_similar_mode",
                charge_start=best_local["charge_start"],
                discharge_start=best_local["discharge_start"],
                prices=prices,
                base_predicted_profit=base_info["predicted_profit"],
                rank=1,
                source_train_date="topk_local_search",
                source_distance=float(signal["distance_mean"]),
                source_similarity_weight=1.0,
            )
        )

        for _, row in topk.head(self.template_candidate_top_n).iterrows():
            train_date = row["train_date"]
            record = train_by_date.get(train_date)
            if record is None:
                continue
            candidates.append(
                self._candidate_record(
                    signal=signal,
                    candidate_source="similar_template_topk",
                    charge_start=int(record["charge_start"]),
                    discharge_start=int(record["discharge_start"]),
                    prices=prices,
                    base_predicted_profit=base_info["predicted_profit"],
                    rank=int(row["rank"]),
                    source_train_date=str(train_date),
                    source_distance=float(row["distance"]),
                    source_similarity_weight=float(row["similarity_weight"]),
                    source_oracle_profit=float(record["oracle_profit"]),
                )
            )
        return candidates

    def _candidate_record(
        self,
        signal: dict[str, Any],
        candidate_source: str,
        charge_start: int,
        discharge_start: int,
        prices: np.ndarray,
        base_predicted_profit: float,
        rank: int,
        source_train_date: str,
        source_distance: float,
        source_similarity_weight: float,
        source_oracle_profit: float | None = None,
    ) -> dict[str, Any]:
        power = self._power_from_slots(charge_start, discharge_start)
        predicted_profit = float(np.sum(prices * power))
        return {
            "date": signal["date"],
            "candidate_source": candidate_source,
            "source_rank": int(rank),
            "source_train_date": source_train_date,
            "source_distance": float(source_distance),
            "source_similarity_weight": float(source_similarity_weight),
            "source_oracle_profit": float(source_oracle_profit) if source_oracle_profit is not None else np.nan,
            "charge_start": int(charge_start),
            "discharge_start": int(discharge_start),
            "charge_hour": self._slot_to_hour(int(charge_start)),
            "discharge_hour": self._slot_to_hour(int(discharge_start)),
            "candidate_predicted_profit": float(predicted_profit),
            "base_predicted_profit": float(base_predicted_profit),
            "predicted_profit_gain": float(predicted_profit - base_predicted_profit),
            "distance_min": float(signal["distance_min"]),
            "distance_mean": float(signal["distance_mean"]),
            "topk_window_agreement": float(signal["topk_window_agreement"]),
            "charge_slot_entropy": float(signal["charge_slot_entropy"]),
            "discharge_slot_entropy": float(signal["discharge_slot_entropy"]),
            "similar_negative_profit_rate": float(signal["similar_negative_profit_rate"]),
            "base_window_support_score": float(signal["base_window_support_score"]),
            "similar_day_confidence_score": float(signal["similar_day_confidence_score"]),
            "adjusted_expected_profit": float(signal["adjusted_expected_profit"]),
            "base_window_high_conflict": bool(signal["base_window_high_conflict"]),
        }

    def _annotate_candidate_gates(self, candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not candidates:
            return candidates
        candidate_scores = [float(c["candidate_predicted_profit"]) for c in candidates if c["candidate_source"] != "base_price_only"]
        sorted_scores = sorted(candidate_scores, reverse=True)
        best_score = sorted_scores[0] if sorted_scores else -np.inf
        second_score = sorted_scores[1] if len(sorted_scores) > 1 else -np.inf
        candidate_margin = float(best_score - second_score) if np.isfinite(second_score) else float("inf")

        for candidate in candidates:
            required_gain = self._required_profit_gain(float(candidate["base_predicted_profit"]))
            pass_profit_gate = bool(float(candidate["predicted_profit_gain"]) >= required_gain)
            pass_similarity_gate = self._pass_similarity_gate(candidate)
            min_candidate_margin = float(get_config(self.config, "global_similar_day.gate.min_candidate_margin", 200.0))
            pass_margin_gate = bool(candidate_margin >= min_candidate_margin)
            is_best_non_base = (
                candidate["candidate_source"] != "base_price_only"
                and float(candidate["candidate_predicted_profit"]) == best_score
            )
            replace = bool(
                is_best_non_base
                and pass_profit_gate
                and pass_similarity_gate
                and pass_margin_gate
                and float(candidate["candidate_predicted_profit"]) > 0.0
            )
            candidate.update(
                {
                    "profit_gate_required_gain": float(required_gain),
                    "candidate_margin": float(candidate_margin),
                    "pass_profit_gate": pass_profit_gate,
                    "pass_similarity_gate": pass_similarity_gate,
                    "pass_margin_gate": pass_margin_gate,
                    "replace": replace,
                }
            )
        return candidates

    def _select_candidate(self, candidates: list[dict[str, Any]]) -> dict[str, Any]:
        replacing = [c for c in candidates if c.get("replace", False)]
        if replacing:
            return max(replacing, key=lambda x: float(x["candidate_predicted_profit"]))
        base_candidates = [c for c in candidates if c["candidate_source"] == "base_price_only"]
        if base_candidates:
            return base_candidates[0] | {"replace": False}
        return max(candidates, key=lambda x: float(x["candidate_predicted_profit"])) | {"replace": False}

    def _pass_similarity_gate(self, candidate: dict[str, Any]) -> bool:
        min_agreement = float(get_config(self.config, "global_similar_day.gate.min_agreement", 0.35))
        max_charge_entropy = float(get_config(self.config, "global_similar_day.gate.max_charge_entropy", 2.0))
        max_discharge_entropy = float(get_config(self.config, "global_similar_day.gate.max_discharge_entropy", 2.0))
        max_negative_rate = float(get_config(self.config, "global_similar_day.gate.max_negative_profit_rate", 0.20))
        return bool(
            float(candidate["topk_window_agreement"]) >= min_agreement
            and float(candidate["charge_slot_entropy"]) <= max_charge_entropy
            and float(candidate["discharge_slot_entropy"]) <= max_discharge_entropy
            and float(candidate["similar_negative_profit_rate"]) <= max_negative_rate
        )

    def _required_profit_gain(self, base_predicted_profit: float) -> float:
        min_profit_gain = float(get_config(self.config, "global_similar_day.gate.min_profit_gain", 500.0))
        min_profit_gain_ratio = float(get_config(self.config, "global_similar_day.gate.min_profit_gain_ratio", 0.03))
        return float(max(min_profit_gain, abs(float(base_predicted_profit)) * min_profit_gain_ratio))

    def _build_candidate_submission(
        self,
        base: pd.DataFrame,
        selected_by_date: dict[date, dict[str, Any]],
    ) -> pd.DataFrame:
        output = base.copy()
        if self.mode == "signal_only" or not self.apply_to_main:
            return output.drop(columns=["date_tmp"])
        for test_date, selected in selected_by_date.items():
            if not selected.get("replace", False):
                continue
            mask = output["date_tmp"] == test_date
            output.loc[mask, "power"] = self._power_from_slots(
                int(selected["charge_start"]),
                int(selected["discharge_start"]),
            )
        return output.drop(columns=["date_tmp"])

    def _build_profile_blend_records(
        self,
        signal: dict[str, Any],
        topk: pd.DataFrame,
        train_by_date: dict[date, dict[str, Any]],
        base: pd.DataFrame,
    ) -> list[dict[str, Any]]:
        """Blend the 052 prediction curve with similar-day intraday shape.

        098 / GSD-PROFILE-A changes how similar days are used.  097 showed that
        high-conflict similar-day signals should not be interpreted as "skip the
        whole day".  This method instead extracts the normalized intraday price
        shape from top-k historical similar days, maps that shape onto the mean
        and volatility of the current ML prediction, then blends it back with a
        small alpha.  The downstream window search still runs on a price curve,
        so the experiment remains compatible with the existing price-only
        interface while testing whether similar-day shape can improve window
        placement.
        """
        if not bool(get_config(self.config, "global_similar_day.profile_blend.enabled", False)):
            return []

        test_date = pd.Timestamp(signal["date"]).date()
        day = base[base["date_tmp"] == test_date]
        if len(day) != self.points_per_day:
            return []
        base_prices = pd.to_numeric(day["实时价格"], errors="coerce").to_numpy(dtype=float)
        if len(base_prices) != self.points_per_day or not np.isfinite(base_prices).all():
            return []

        top_records = [train_by_date[d] for d in topk["train_date"] if d in train_by_date]
        if not top_records:
            return []
        weights = topk.loc[topk["train_date"].isin([r["date"] for r in top_records]), "similarity_weight"].to_numpy(
            dtype=float
        )
        weights = self._normalize_weights(weights, len(top_records))

        similar_profile_z, profile_std_mean = self._similar_price_profile_z(top_records, weights)
        if len(similar_profile_z) != self.points_per_day:
            return []

        profile_z_clip = float(get_config(self.config, "global_similar_day.profile_blend.profile_z_clip", 3.0))
        if profile_z_clip > 0:
            similar_profile_z = np.clip(similar_profile_z, -profile_z_clip, profile_z_clip)

        min_profile_std = float(get_config(self.config, "global_similar_day.profile_blend.min_profile_std", 1e-6))
        base_mean = float(np.mean(base_prices))
        base_std = float(np.std(base_prices))
        if not np.isfinite(base_std) or base_std < min_profile_std:
            base_std = min_profile_std
        profile_price = base_mean + base_std * similar_profile_z
        base_info = self._base_window_info(base, test_date)
        base_power = self._power_from_slots(int(base_info["charge_start"]), int(base_info["discharge_start"]))
        base_profit_on_base_curve = float(np.sum(base_prices * base_power))

        variants = self._profile_blend_variants()
        records: list[dict[str, Any]] = []
        min_predicted_profit = float(
            get_config(self.config, "global_similar_day.profile_blend.min_predicted_profit", 0.0)
        )
        for variant in variants:
            if not bool(variant.get("enabled", True)):
                continue
            name = str(variant.get("name", "")).strip()
            if not name:
                raise ValueError("global_similar_day.profile_blend variant.name 不能为空。")
            output_filename = str(variant.get("output_filename", f"output_{name}.csv")).strip()
            alpha = float(variant.get("alpha", 0.05))
            alpha = float(np.clip(alpha, 0.0, 1.0))
            blended_price = (1.0 - alpha) * base_prices + alpha * profile_price
            power, predicted_profit, charge_start, discharge_start = optimize_one_day_strategy(
                blended_price,
                points_per_day=self.points_per_day,
                charge_window_size=self.charge_window_size,
                discharge_window_size=self.discharge_window_size,
                power_abs=self.power_abs,
                min_predicted_profit=min_predicted_profit,
            )
            profile_profit_on_base_curve = float(np.sum(base_prices * power))
            window_changed = bool(
                int(charge_start) != int(base_info["charge_start"])
                or int(discharge_start) != int(base_info["discharge_start"])
            )
            records.append(
                {
                    "variant": name,
                    "output_filename": output_filename,
                    "date": str(test_date),
                    "alpha": alpha,
                    "base_charge_start": int(base_info["charge_start"]),
                    "base_discharge_start": int(base_info["discharge_start"]),
                    "profile_charge_start": int(charge_start),
                    "profile_discharge_start": int(discharge_start),
                    "window_changed": window_changed,
                    "base_predicted_profit": float(base_info["predicted_profit"]),
                    "base_profit_on_base_curve": base_profit_on_base_curve,
                    "profile_predicted_profit": float(predicted_profit),
                    "profile_profit_on_base_curve": profile_profit_on_base_curve,
                    "profile_profit_gain_on_base_curve": float(profile_profit_on_base_curve - base_profit_on_base_curve),
                    "price_mae_vs_base": float(np.mean(np.abs(blended_price - base_prices))),
                    "price_corr_vs_base": self._safe_corr(base_prices, blended_price),
                    "profile_shape_std_mean": float(profile_std_mean),
                    "similar_day_confidence_score": float(signal["similar_day_confidence_score"]),
                    "base_window_support_score": float(signal["base_window_support_score"]),
                    "similar_base_window_regret_ratio": float(signal["similar_base_window_regret_ratio"]),
                    "similar_base_window_negative_rate": float(signal["similar_base_window_negative_rate"]),
                    "base_window_high_conflict": bool(signal["base_window_high_conflict"]),
                    "base_window_conflict_reasons": str(signal["base_window_conflict_reasons"]),
                    "blended_price": blended_price.tolist(),
                }
            )
        return records

    def _profile_blend_variants(self) -> list[dict[str, Any]]:
        raw_variants = get_config(self.config, "global_similar_day.profile_blend.variants", [])
        variants = namespace_to_dict(raw_variants)
        if not isinstance(variants, list) or not variants:
            raise ValueError("global_similar_day.profile_blend.enabled=true 但 variants 为空。")
        return variants

    def _similar_price_profile_z(
        self,
        top_records: list[dict[str, Any]],
        weights: np.ndarray,
    ) -> tuple[np.ndarray, float]:
        profiles = []
        stds = []
        min_profile_std = float(get_config(self.config, "global_similar_day.profile_blend.min_profile_std", 1e-6))
        for record in top_records:
            prices = np.asarray(record["prices"], dtype=float)
            if len(prices) != self.points_per_day or not np.isfinite(prices).all():
                continue
            mean = float(np.mean(prices))
            std = float(np.std(prices))
            if not np.isfinite(std) or std < min_profile_std:
                std = min_profile_std
            profiles.append((prices - mean) / std)
            stds.append(std)
        if not profiles:
            return np.array([], dtype=float), float("nan")
        profiles_arr = np.vstack(profiles)
        weights = self._normalize_weights(weights[: len(profiles)], len(profiles))
        return np.average(profiles_arr, axis=0, weights=weights), float(np.average(stds, weights=weights))

    def _apply_profile_blend_gate(self, profile_blend_report: pd.DataFrame) -> pd.DataFrame:
        """Select profile-blend window changes that are least risky.

        098 showed that raw profile blending can move windows on too many normal
        days.  099 / GSD-PROFILE-B therefore keeps the same alpha idea but adds
        a loss gate measured on the original 052 prediction curve.  Because the
        052 window is optimal on that curve, any changed window usually has
        non-positive gain there; the gate accepts only tiny losses and caps the
        number of changed days per variant.
        """
        if profile_blend_report.empty:
            return profile_blend_report

        output = profile_blend_report.copy()
        gate_enabled = bool(get_config(self.config, "global_similar_day.profile_blend.gate.enabled", False))
        output["profile_gate_enabled"] = gate_enabled
        if not gate_enabled:
            output["profile_gate_pass"] = True
            output["profile_apply"] = True
            output["profile_gate_reason"] = "gate_disabled"
            output["profile_gate_rank"] = np.nan
            return output

        max_base_curve_loss = float(
            get_config(self.config, "global_similar_day.profile_blend.gate.max_base_curve_loss", 10.0)
        )
        max_changed_days = int(
            get_config(self.config, "global_similar_day.profile_blend.gate.max_changed_days", 8)
        )
        min_confidence = get_config(self.config, "global_similar_day.profile_blend.gate.min_confidence_score", None)
        max_negative_rate = get_config(
            self.config,
            "global_similar_day.profile_blend.gate.max_negative_profit_rate",
            None,
        )
        max_regret_ratio = get_config(
            self.config,
            "global_similar_day.profile_blend.gate.max_regret_ratio",
            None,
        )

        output["profile_gate_pass"] = False
        output["profile_apply"] = False
        output["profile_gate_reason"] = ""
        output["profile_gate_rank"] = np.nan

        for variant, group in output.groupby("variant", sort=True):
            candidates = group.copy()
            reasons = pd.Series("", index=candidates.index, dtype=object)

            changed = candidates["window_changed"].astype(bool)
            gain = pd.to_numeric(candidates["profile_profit_gain_on_base_curve"], errors="coerce")
            pass_mask = changed & gain.ge(-max_base_curve_loss)
            reasons.loc[~changed] = "unchanged_base"
            reasons.loc[changed & ~gain.ge(-max_base_curve_loss)] = "base_curve_loss_too_large"

            if min_confidence is not None:
                confidence = pd.to_numeric(candidates["similar_day_confidence_score"], errors="coerce")
                confidence_pass = confidence.ge(float(min_confidence))
                pass_mask &= confidence_pass
                reasons.loc[changed & ~confidence_pass] = self._append_reason(
                    reasons.loc[changed & ~confidence_pass],
                    "low_confidence",
                )

            if max_negative_rate is not None:
                negative_rate = pd.to_numeric(candidates["similar_base_window_negative_rate"], errors="coerce")
                negative_pass = negative_rate.le(float(max_negative_rate))
                pass_mask &= negative_pass
                reasons.loc[changed & ~negative_pass] = self._append_reason(
                    reasons.loc[changed & ~negative_pass],
                    "high_negative_rate",
                )

            if max_regret_ratio is not None:
                regret_ratio = pd.to_numeric(candidates["similar_base_window_regret_ratio"], errors="coerce")
                regret_pass = regret_ratio.le(float(max_regret_ratio))
                pass_mask &= regret_pass
                reasons.loc[changed & ~regret_pass] = self._append_reason(
                    reasons.loc[changed & ~regret_pass],
                    "high_regret_ratio",
                )

            candidate_idx = candidates.index[pass_mask]
            ranked = candidates.loc[candidate_idx].sort_values(
                ["profile_profit_gain_on_base_curve", "similar_day_confidence_score", "date"],
                ascending=[False, False, True],
            )
            if max_changed_days > 0:
                accepted_idx = list(ranked.head(max_changed_days).index)
                rejected_by_cap = list(ranked.iloc[max_changed_days:].index)
            else:
                accepted_idx = list(ranked.index)
                rejected_by_cap = []

            output.loc[accepted_idx, "profile_gate_pass"] = True
            output.loc[accepted_idx, "profile_apply"] = True
            output.loc[accepted_idx, "profile_gate_reason"] = "pass"
            if accepted_idx:
                output.loc[accepted_idx, "profile_gate_rank"] = range(1, len(accepted_idx) + 1)

            if rejected_by_cap:
                output.loc[rejected_by_cap, "profile_gate_reason"] = self._append_reason(
                    output.loc[rejected_by_cap, "profile_gate_reason"],
                    "beyond_max_changed_days",
                )

            remaining_idx = group.index.difference(accepted_idx)
            output.loc[remaining_idx, "profile_gate_reason"] = output.loc[
                remaining_idx,
                "profile_gate_reason",
            ].where(
                output.loc[remaining_idx, "profile_gate_reason"].astype(str).str.len() > 0,
                reasons.loc[remaining_idx],
            )
            output.loc[remaining_idx, "profile_gate_reason"] = output.loc[
                remaining_idx,
                "profile_gate_reason",
            ].replace("", "gate_rejected")

        return output

    @staticmethod
    def _append_reason(existing: pd.Series, reason: str) -> pd.Series:
        return existing.astype(str).map(lambda value: reason if value == "" else f"{value}|{reason}")

    def _build_profile_blend_submissions(
        self,
        base: pd.DataFrame,
        profile_blend_report: pd.DataFrame,
    ) -> dict[str, pd.DataFrame]:
        if profile_blend_report.empty:
            return {}
        export_submissions = bool(
            get_config(self.config, "global_similar_day.profile_blend.export_submissions", True)
        )
        if not export_submissions:
            return {}

        submissions: dict[str, pd.DataFrame] = {}
        for output_filename, group in profile_blend_report.groupby("output_filename", sort=True):
            output = base.copy()
            for _, row in group.iterrows():
                if not bool(row.get("profile_apply", True)):
                    continue
                test_date = pd.Timestamp(row["date"]).date()
                mask = output["date_tmp"] == test_date
                output.loc[mask, "power"] = self._power_from_slots(
                    int(row["profile_charge_start"]),
                    int(row["profile_discharge_start"]),
                )
                prices = np.asarray(row["blended_price"], dtype=float)
                if len(prices) == int(mask.sum()):
                    output.loc[mask, "实时价格"] = prices
            submissions[str(output_filename)] = output.drop(columns=["date_tmp"])
        return submissions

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
    def _safe_corr(a: np.ndarray, b: np.ndarray) -> float:
        if len(a) != len(b) or len(a) == 0:
            return float("nan")
        if float(np.std(a)) <= 1e-12 or float(np.std(b)) <= 1e-12:
            return float("nan")
        return float(np.corrcoef(a, b)[0, 1])

    def _build_risk_gate_outputs(
        self,
        base: pd.DataFrame,
        daily_signals: pd.DataFrame,
    ) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
        """Export conservative skip-trade candidates from similar-day risk.

        097 / GSD-GATE-A deliberately does not replace windows.  It uses the
        confidence diagnostics from 096 to answer a narrower question: on days
        where historically similar days strongly disagree with the 052 window,
        is it better to avoid trading than to trust the price-only curve?

        Each configured variant selects risky days by interpretable rules, then
        sets ``power=0`` for those days in an extra submission file.  The main
        ``output.csv`` remains unchanged unless a later experiment explicitly
        enables a main-output override.
        """
        if not bool(get_config(self.config, "global_similar_day.risk_gate.enabled", False)):
            return pd.DataFrame(), {}
        if daily_signals.empty:
            return pd.DataFrame(), {}

        raw_variants = get_config(self.config, "global_similar_day.risk_gate.variants", [])
        variants = namespace_to_dict(raw_variants)
        if not isinstance(variants, list) or not variants:
            raise ValueError("global_similar_day.risk_gate.enabled=true 但 variants 为空。")

        export_submissions = bool(
            get_config(self.config, "global_similar_day.risk_gate.export_submissions", True)
        )
        report_records: list[dict[str, Any]] = []
        submissions: dict[str, pd.DataFrame] = {}

        for idx, variant in enumerate(variants, start=1):
            if not isinstance(variant, dict):
                raise ValueError(f"global_similar_day.risk_gate variant 必须是 dict: {variant}")
            if not bool(variant.get("enabled", True)):
                continue

            name = str(variant.get("name", f"risk_gate_{idx}")).strip()
            if not name:
                raise ValueError("global_similar_day.risk_gate variant.name 不能为空。")
            output_filename = str(variant.get("output_filename", f"output_{name}.csv")).strip()
            if not output_filename:
                raise ValueError(f"global_similar_day.risk_gate {name} 缺少 output_filename。")

            selected_days = self._select_risk_gate_days(daily_signals, variant)
            submission, changed_rows = self._apply_risk_gate_action(base, selected_days, variant)
            report_records.append(
                {
                    "variant": name,
                    "output_filename": output_filename,
                    "action": str(variant.get("action", "skip_day")),
                    "selected_days": "|".join(str(d) for d in selected_days),
                    "changed_days": int(len(selected_days)),
                    "changed_power_rows": int(changed_rows),
                    "max_days": int(variant.get("max_days", 0) or 0),
                    "require_reasons": "|".join(str(v) for v in variant.get("require_reasons", []) or []),
                    "require_any_reasons": "|".join(str(v) for v in variant.get("require_any_reasons", []) or []),
                    "max_confidence_score": variant.get("max_confidence_score", ""),
                    "min_regret_ratio": variant.get("min_regret_ratio", ""),
                    "min_negative_profit_rate": variant.get("min_negative_profit_rate", ""),
                    "max_support_score": variant.get("max_support_score", ""),
                }
            )
            if export_submissions:
                submissions[output_filename] = submission

        return pd.DataFrame(report_records), submissions

    def _select_risk_gate_days(self, daily_signals: pd.DataFrame, variant: dict[str, Any]) -> list[date]:
        work = daily_signals.copy()
        if "date" not in work.columns:
            return []
        work["date_tmp"] = pd.to_datetime(work["date"]).dt.date

        if bool(variant.get("high_conflict_only", True)) and "base_window_high_conflict" in work.columns:
            work = work[work["base_window_high_conflict"].astype(bool)].copy()

        explicit_dates = variant.get("dates", []) or []
        if explicit_dates:
            explicit_set = {pd.Timestamp(v).date() for v in explicit_dates}
            work = work[work["date_tmp"].isin(explicit_set)].copy()

        require_reasons = [str(v) for v in variant.get("require_reasons", []) or []]
        if require_reasons:
            work = work[
                work["base_window_conflict_reasons"].fillna("").map(
                    lambda value: all(reason in set(str(value).split("|")) for reason in require_reasons)
                )
            ].copy()

        require_any = [str(v) for v in variant.get("require_any_reasons", []) or []]
        if require_any:
            work = work[
                work["base_window_conflict_reasons"].fillna("").map(
                    lambda value: any(reason in set(str(value).split("|")) for reason in require_any)
                )
            ].copy()

        thresholds = [
            ("similar_day_confidence_score", "max_confidence_score", "<="),
            ("similar_base_window_regret_ratio", "min_regret_ratio", ">="),
            ("similar_base_window_negative_rate", "min_negative_profit_rate", ">="),
            ("base_window_support_score", "max_support_score", "<="),
        ]
        for col, key, op in thresholds:
            if key not in variant or variant.get(key) is None or col not in work.columns:
                continue
            threshold = float(variant[key])
            values = pd.to_numeric(work[col], errors="coerce")
            if op == "<=":
                work = work[values <= threshold].copy()
            else:
                work = work[values >= threshold].copy()

        sort_by = str(variant.get("sort_by", "similar_day_confidence_score"))
        if sort_by in work.columns:
            ascending = bool(variant.get("ascending", True))
            work = work.sort_values([sort_by, "date_tmp"], ascending=[ascending, True])
        else:
            work = work.sort_values("date_tmp")

        max_days = int(variant.get("max_days", 0) or 0)
        if max_days > 0:
            work = work.head(max_days)
        return list(work["date_tmp"])

    def _apply_risk_gate_action(
        self,
        base: pd.DataFrame,
        selected_days: list[date],
        variant: dict[str, Any],
    ) -> tuple[pd.DataFrame, int]:
        output = base.copy()
        if not selected_days:
            return output.drop(columns=["date_tmp"]), 0

        action = str(variant.get("action", "skip_day")).strip().lower()
        mask = output["date_tmp"].isin(set(selected_days))
        before_power = pd.to_numeric(output.loc[mask, "power"], errors="coerce").fillna(0.0)
        if action == "skip_day":
            output.loc[mask, "power"] = 0
        elif action == "scale_power":
            scale = float(variant.get("power_scale", 0.0))
            output.loc[mask, "power"] = pd.to_numeric(output.loc[mask, "power"], errors="coerce").fillna(0.0) * scale
        else:
            raise ValueError(f"未知 global_similar_day.risk_gate action: {action}")

        after_power = pd.to_numeric(output.loc[mask, "power"], errors="coerce").fillna(0.0)
        changed_rows = int((before_power.to_numpy(dtype=float) != after_power.to_numpy(dtype=float)).sum())
        return output.drop(columns=["date_tmp"]), changed_rows

    def _build_gate_report(self, candidate_report: pd.DataFrame) -> pd.DataFrame:
        if candidate_report.empty:
            return pd.DataFrame()
        non_base = candidate_report[candidate_report["candidate_source"] != "base_price_only"].copy()
        if non_base.empty:
            return pd.DataFrame()
        grouped = non_base.groupby("date", sort=True)
        return grouped.agg(
            candidates=("candidate_source", "size"),
            max_predicted_profit_gain=("predicted_profit_gain", "max"),
            mean_predicted_profit_gain=("predicted_profit_gain", "mean"),
            pass_profit_gate=("pass_profit_gate", "sum"),
            pass_similarity_gate=("pass_similarity_gate", "sum"),
            pass_margin_gate=("pass_margin_gate", "sum"),
            replace=("replace", "sum"),
            topk_window_agreement=("topk_window_agreement", "first"),
            charge_slot_entropy=("charge_slot_entropy", "first"),
            discharge_slot_entropy=("discharge_slot_entropy", "first"),
        ).reset_index()

    def _build_confidence_report(self, daily_signals: pd.DataFrame) -> pd.DataFrame:
        if daily_signals.empty:
            return pd.DataFrame()
        cols = [
            "date",
            "topk_train_dates",
            "base_charge_start",
            "base_discharge_start",
            "base_predicted_profit",
            "similar_base_window_profit_mean",
            "similar_base_window_profit_std",
            "similar_base_window_profit_min",
            "similar_base_window_profit_p25",
            "similar_base_window_profit_ratio",
            "similar_base_window_regret_mean",
            "similar_base_window_regret_ratio",
            "similar_base_window_negative_rate",
            "similar_oracle_profit_mean",
            "similar_oracle_profit_std",
            "base_charge_window_support",
            "base_discharge_window_support",
            "base_window_support_score",
            "base_charge_start_distance_mean",
            "base_discharge_start_distance_mean",
            "topk_window_agreement",
            "charge_slot_entropy",
            "discharge_slot_entropy",
            "similar_day_confidence_score",
            "adjusted_expected_profit",
            "adjusted_profit_delta",
            "base_window_high_conflict",
            "base_window_conflict_reasons",
            "distance_min",
            "distance_mean",
            "feature_count",
        ]
        available = [col for col in cols if col in daily_signals.columns]
        return daily_signals[available].copy()

    def _base_window_info(self, base: pd.DataFrame, test_date: date) -> dict[str, Any]:
        day = base[base["date_tmp"] == test_date]
        if len(day) != self.points_per_day:
            return {"charge_start": -1, "discharge_start": -1, "predicted_profit": 0.0}
        prices = pd.to_numeric(day["实时价格"], errors="coerce").to_numpy(dtype=float)
        power = pd.to_numeric(day["power"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        charge = np.flatnonzero(power < 0)
        discharge = np.flatnonzero(power > 0)
        return {
            "charge_start": int(charge[0]) if len(charge) else -1,
            "discharge_start": int(discharge[0]) if len(discharge) else -1,
            "predicted_profit": float(np.sum(prices * power)),
        }

    def _base_window_confidence_metrics(
        self,
        top_records: list[dict[str, Any]],
        weights: np.ndarray,
        base_info: dict[str, Any],
    ) -> dict[str, Any]:
        """Evaluate current price-only window under historical similar days.

        The price-only window is already optimal on the current prediction
        curve, so evaluating alternative windows on that same curve cannot
        reveal much.  This diagnostic asks a different question: if we apply
        the current base window to historically similar days, did it make money
        and did it overlap with their true low/high price windows?
        """
        if not top_records:
            return self._empty_confidence_metrics(base_info, note="no_top_records")

        charge_start = int(base_info["charge_start"])
        discharge_start = int(base_info["discharge_start"])
        base_power = self._power_from_slots(charge_start, discharge_start)
        oracle_profits = np.asarray([float(r["oracle_profit"]) for r in top_records], dtype=float)
        base_window_profits = np.asarray(
            [float(np.sum(np.asarray(r["prices"], dtype=float) * base_power)) for r in top_records],
            dtype=float,
        )
        train_charge_starts = np.asarray([int(r["charge_start"]) for r in top_records], dtype=int)
        train_discharge_starts = np.asarray([int(r["discharge_start"]) for r in top_records], dtype=int)

        charge_distribution = self._slot_distribution(train_charge_starts, weights, self.charge_window_size)
        discharge_distribution = self._slot_distribution(train_discharge_starts, weights, self.discharge_window_size)
        charge_support = self._window_support(charge_distribution, charge_start, self.charge_window_size)
        discharge_support = self._window_support(discharge_distribution, discharge_start, self.discharge_window_size)
        support_score = float(0.5 * (charge_support + discharge_support))

        oracle_mean = float(np.average(oracle_profits, weights=weights))
        base_mean = float(np.average(base_window_profits, weights=weights))
        base_std = float(np.sqrt(np.average((base_window_profits - base_mean) ** 2, weights=weights)))
        regret_mean = float(np.average(oracle_profits - base_window_profits, weights=weights))
        profit_ratio = base_mean / max(abs(oracle_mean), 1e-6)
        regret_ratio = max(0.0, regret_mean) / max(abs(oracle_mean), 1e-6)
        negative_rate = float(np.average((base_window_profits <= 0).astype(float), weights=weights))

        charge_distance = float(np.average(np.abs(train_charge_starts - charge_start), weights=weights))
        discharge_distance = float(np.average(np.abs(train_discharge_starts - discharge_start), weights=weights))
        confidence_score = self._similar_day_confidence_score(
            support_score=support_score,
            profit_ratio=profit_ratio,
            regret_ratio=regret_ratio,
            negative_rate=negative_rate,
        )

        penalty_strength = float(get_config(self.config, "global_similar_day.confidence.penalty_strength", 0.5))
        penalty = min(1.0, max(0.0, 1.0 - confidence_score))
        adjusted_expected_profit = float(base_info["predicted_profit"]) * max(0.0, 1.0 - penalty_strength * penalty)

        min_support = float(get_config(self.config, "global_similar_day.confidence.min_support_score", 0.25))
        max_regret_ratio = float(get_config(self.config, "global_similar_day.confidence.max_regret_ratio", 0.50))
        max_negative_rate = float(get_config(self.config, "global_similar_day.confidence.max_negative_profit_rate", 0.10))
        reasons = []
        if support_score < min_support:
            reasons.append("low_window_support")
        if regret_ratio > max_regret_ratio:
            reasons.append("high_similar_regret")
        if negative_rate > max_negative_rate:
            reasons.append("high_negative_rate")

        return {
            "similar_base_window_profit_mean": base_mean,
            "similar_base_window_profit_std": base_std,
            "similar_base_window_profit_min": float(np.min(base_window_profits)),
            "similar_base_window_profit_p25": float(np.quantile(base_window_profits, 0.25)),
            "similar_base_window_profit_ratio": float(profit_ratio),
            "similar_base_window_regret_mean": regret_mean,
            "similar_base_window_regret_ratio": float(regret_ratio),
            "similar_base_window_negative_rate": negative_rate,
            "base_charge_window_support": float(charge_support),
            "base_discharge_window_support": float(discharge_support),
            "base_window_support_score": support_score,
            "base_charge_start_distance_mean": charge_distance,
            "base_discharge_start_distance_mean": discharge_distance,
            "similar_day_confidence_score": float(confidence_score),
            "adjusted_expected_profit": adjusted_expected_profit,
            "adjusted_profit_delta": float(adjusted_expected_profit - float(base_info["predicted_profit"])),
            "base_window_high_conflict": bool(reasons),
            "base_window_conflict_reasons": "|".join(reasons),
        }

    def _similar_day_confidence_score(
        self,
        support_score: float,
        profit_ratio: float,
        regret_ratio: float,
        negative_rate: float,
    ) -> float:
        weights = namespace_to_dict(get_config(self.config, "global_similar_day.confidence.score_weights", {})) or {}
        support_weight = float(weights.get("support", 0.40))
        profit_weight = float(weights.get("profit_ratio", 0.35))
        regret_weight = float(weights.get("regret", 0.15))
        negative_weight = float(weights.get("negative_rate", 0.10))
        total = max(support_weight + profit_weight + regret_weight + negative_weight, 1e-12)
        profit_score = float(np.clip(profit_ratio, 0.0, 1.0))
        regret_score = float(np.clip(1.0 - regret_ratio, 0.0, 1.0))
        negative_score = float(np.clip(1.0 - negative_rate, 0.0, 1.0))
        score = (
            support_weight * float(np.clip(support_score, 0.0, 1.0))
            + profit_weight * profit_score
            + regret_weight * regret_score
            + negative_weight * negative_score
        ) / total
        return float(np.clip(score, 0.0, 1.0))

    def _empty_confidence_metrics(self, base_info: dict[str, Any], note: str) -> dict[str, Any]:
        return {
            "similar_base_window_profit_mean": np.nan,
            "similar_base_window_profit_std": np.nan,
            "similar_base_window_profit_min": np.nan,
            "similar_base_window_profit_p25": np.nan,
            "similar_base_window_profit_ratio": np.nan,
            "similar_base_window_regret_mean": np.nan,
            "similar_base_window_regret_ratio": np.nan,
            "similar_base_window_negative_rate": np.nan,
            "base_charge_window_support": np.nan,
            "base_discharge_window_support": np.nan,
            "base_window_support_score": np.nan,
            "base_charge_start_distance_mean": np.nan,
            "base_discharge_start_distance_mean": np.nan,
            "similar_day_confidence_score": 0.0,
            "adjusted_expected_profit": float(base_info["predicted_profit"]),
            "adjusted_profit_delta": 0.0,
            "base_window_high_conflict": True,
            "base_window_conflict_reasons": note,
        }

    def _slot_distribution(self, starts: np.ndarray, weights: np.ndarray, window_size: int) -> np.ndarray:
        distribution = np.zeros(self.points_per_day, dtype=float)
        for start, weight in zip(starts, weights):
            start = int(start)
            if start < 0 or start + window_size > self.points_per_day:
                continue
            distribution[start : start + window_size] += float(weight) / max(window_size, 1)
        total = float(distribution.sum())
        if total > 0:
            distribution /= total
        return distribution

    def _window_support(self, distribution: np.ndarray, start: int, window_size: int) -> float:
        start = int(start)
        if start < 0 or start + window_size > self.points_per_day:
            return 0.0
        return float(np.sum(distribution[start : start + window_size]))

    def _local_search_around_mode(
        self,
        prices: np.ndarray,
        charge_center: int,
        discharge_center: int,
        radius: int,
    ) -> dict[str, int]:
        if charge_center < 0 or discharge_center < 0:
            return {"charge_start": -1, "discharge_start": -1}
        best_profit = -np.inf
        best_charge = -1
        best_discharge = -1
        charge_min = max(0, charge_center - radius)
        charge_max = min(self.points_per_day - self.charge_window_size - self.discharge_window_size, charge_center + radius)
        discharge_min = max(0, discharge_center - radius)
        discharge_max = min(self.points_per_day - self.discharge_window_size, discharge_center + radius)
        for charge_start in range(charge_min, charge_max + 1):
            for discharge_start in range(max(discharge_min, charge_start + self.charge_window_size), discharge_max + 1):
                power = self._power_from_slots(charge_start, discharge_start)
                profit = float(np.sum(prices * power))
                if profit > best_profit:
                    best_profit = profit
                    best_charge = charge_start
                    best_discharge = discharge_start
        return {"charge_start": int(best_charge), "discharge_start": int(best_discharge)}

    def _power_from_slots(self, charge_start: int, discharge_start: int) -> np.ndarray:
        power = np.zeros(self.points_per_day, dtype=int)
        if charge_start < 0 or discharge_start < 0:
            return power
        if discharge_start < charge_start + self.charge_window_size:
            return power
        if charge_start + self.charge_window_size > self.points_per_day:
            return power
        if discharge_start + self.discharge_window_size > self.points_per_day:
            return power
        power[charge_start : charge_start + self.charge_window_size] = -self.power_abs
        power[discharge_start : discharge_start + self.discharge_window_size] = self.power_abs
        return power

    def _empty_daily_record(
        self,
        test_date: date,
        base_info: dict[str, Any],
        feature_count: int,
        note: str,
    ) -> dict[str, Any]:
        return {
            "date": str(test_date),
            "topk_train_dates": "",
            "distance_min": np.nan,
            "distance_mean": np.nan,
            "distance_std": np.nan,
            "feature_count": int(feature_count),
            "charge_mode": -1,
            "discharge_mode": -1,
            "charge_slot_entropy": np.nan,
            "discharge_slot_entropy": np.nan,
            "charge_slot_agreement": np.nan,
            "discharge_slot_agreement": np.nan,
            "topk_window_agreement": np.nan,
            "similar_oracle_profit_mean": np.nan,
            "similar_oracle_profit_std": np.nan,
            "similar_negative_profit_rate": np.nan,
            "base_charge_start": int(base_info["charge_start"]),
            "base_discharge_start": int(base_info["discharge_start"]),
            "base_predicted_profit": float(base_info["predicted_profit"]),
            "similar_base_window_profit_mean": np.nan,
            "similar_base_window_profit_std": np.nan,
            "similar_base_window_profit_min": np.nan,
            "similar_base_window_profit_p25": np.nan,
            "similar_base_window_profit_ratio": np.nan,
            "similar_base_window_regret_mean": np.nan,
            "similar_base_window_regret_ratio": np.nan,
            "similar_base_window_negative_rate": np.nan,
            "base_charge_window_support": np.nan,
            "base_discharge_window_support": np.nan,
            "base_window_support_score": np.nan,
            "base_charge_start_distance_mean": np.nan,
            "base_discharge_start_distance_mean": np.nan,
            "similar_day_confidence_score": 0.0,
            "adjusted_expected_profit": float(base_info["predicted_profit"]),
            "adjusted_profit_delta": 0.0,
            "base_window_high_conflict": True,
            "base_window_conflict_reasons": note,
            "selected_source": "base_price_only",
            "selected_charge_start": int(base_info["charge_start"]),
            "selected_discharge_start": int(base_info["discharge_start"]),
            "selected_predicted_profit": float(base_info["predicted_profit"]),
            "selected_predicted_profit_gain": 0.0,
            "replace": False,
            "note": note,
        }

    @staticmethod
    def _daily_stat(series: pd.Series, stat: str) -> float | None:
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
        raise ValueError(f"未知 global_similar_day daily stat: {stat}")

    @staticmethod
    def _weighted_mode(values: np.ndarray, weights: np.ndarray) -> tuple[Any, float]:
        if len(values) == 0:
            return -1, 0.0
        scores: dict[Any, float] = {}
        for value, weight in zip(values, weights):
            scores[value.item() if hasattr(value, "item") else value] = scores.get(
                value.item() if hasattr(value, "item") else value,
                0.0,
            ) + float(weight)
        best_value, best_weight = max(scores.items(), key=lambda item: item[1])
        total = max(float(np.sum(weights)), 1e-12)
        return best_value, float(best_weight / total)

    @staticmethod
    def _weighted_entropy(values: np.ndarray, weights: np.ndarray) -> float:
        if len(values) == 0:
            return float("nan")
        scores: dict[Any, float] = {}
        for value, weight in zip(values, weights):
            key = value.item() if hasattr(value, "item") else value
            scores[key] = scores.get(key, 0.0) + float(weight)
        probs = np.asarray(list(scores.values()), dtype=float)
        probs = probs / max(float(probs.sum()), 1e-12)
        probs = probs[probs > 0]
        return float(-np.sum(probs * np.log(probs)))

    @staticmethod
    def _slot_to_hour(slot: int) -> float:
        if slot < 0:
            return -1.0
        return float(slot) / 4.0
