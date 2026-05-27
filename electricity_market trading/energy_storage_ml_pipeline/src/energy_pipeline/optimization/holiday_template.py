"""Holiday-specific strategy template override.

This module is intentionally a strategy-layer component, not a price model
feature.  For irregular public-holiday periods such as New Year and Spring
Festival, the working assumption is that ML/DL price forecasts are unreliable
because the load regime differs from normal weekdays/weekends.  The safer
experiment is to search a simple charge/discharge template on the matching
2025 real-price holiday segment and copy that template to the corresponding
2026 test dates.

HOL-T-A / HOL-T-B 等变体不应改策略逻辑，而应通过 YAML 中的
``holiday_template_strategy.segments`` 控制覆盖范围，保证节假日模板实验可复现。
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
class HolidayTemplateResult:
    submission: pd.DataFrame
    day_report: pd.DataFrame
    segment_report: pd.DataFrame
    candidate_report: pd.DataFrame | None
    summary: dict[str, Any]


class HolidayTemplateStrategy:
    """Apply manually configured holiday templates to a base submission.

    The template is learned only from historical real prices in configured
    train ranges.  It never uses test labels and never changes the predicted
    price column.  Only ``power`` is overridden on configured test dates.

    Supported template modes:
    - ``offset_day``: optimize each complete train holiday day separately and
      copy the same holiday-offset window to the test day.
    - ``segment_profile``: optimize one common window on the average profile of
      all complete train days in the segment.
    - ``similar_day``: build a low-dimensional daily feature vector from
      market/weather features, retrieve the most similar historical holiday
      template, and optionally rescore templates by predicted test-day profit.

    For ``profit_rescore`` experiments, the candidate template is still a
    strategy-layer override.  A configurable profit gate can compare the
    template's predicted test-day profit with the original price-only window.
    If the template does not improve the current backbone by a sufficient
    margin, the original window is kept.  This protects the 052 anchor from
    being overwritten by a holiday template that is similar in weather/load
    space but worse for the actual arbitrage objective.

    ``offset_day`` is the default because it matches the idea of translating
    holiday-day patterns, while ``segment_profile`` is used as fallback for
    incomplete train days such as 2025-01-01.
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
        self.template_mode = str(
            get_config(config, "holiday_template_strategy.template_mode", "offset_day")
        ).strip().lower()
        self.fallback_mode = str(
            get_config(config, "holiday_template_strategy.fallback_mode", "segment_profile")
        ).strip().lower()
        self.selection_mode = str(
            get_config(config, "holiday_template_strategy.selection_mode", self.template_mode)
        ).strip().lower()
        self.similarity_method = str(
            get_config(config, "holiday_template_strategy.similarity.method", "weighted_euclidean")
        ).strip().lower()

    def fit_apply(
        self,
        train_frame: pd.DataFrame,
        base_submission: pd.DataFrame,
        test_frame: pd.DataFrame | None = None,
    ) -> HolidayTemplateResult:
        segments = self._load_segments()
        if not segments:
            raise ValueError("holiday_template_strategy.enabled=true 但 segments 为空。")

        train = self._prepare_train_frame(train_frame)
        test = self._prepare_test_frame(test_frame) if self.selection_mode == "similar_day" else None
        output = base_submission.copy()
        output[self.datetime_col] = pd.to_datetime(output[self.datetime_col])
        output = output.sort_values(self.datetime_col).reset_index(drop=True)
        output["date_tmp"] = output[self.datetime_col].dt.date

        day_records: list[dict[str, Any]] = []
        segment_records: list[dict[str, Any]] = []
        candidate_records: list[dict[str, Any]] = []
        overwritten_dates: set[date] = set()
        total_changed_rows = 0

        for segment in segments:
            segment_result = self._fit_segment_templates(train, segment)
            segment_records.append(segment_result["segment_record"])
            templates = segment_result["templates"]
            train_dates = segment_result["train_dates"]
            segment_template = segment_result["segment_template"]
            template_pool = segment_result["template_pool"]
            test_dates = self._date_range(segment["test_range"])

            for offset, test_date in enumerate(test_dates):
                if test_date in overwritten_dates:
                    overlap_policy = str(
                        get_config(self.config, "holiday_template_strategy.overlap_policy", "error")
                    ).strip().lower()
                    if overlap_policy == "error":
                        raise ValueError(f"holiday_template_strategy 测试日期重复覆盖: {test_date}")
                    if overlap_policy != "later_overrides":
                        raise ValueError(f"未知 holiday_template_strategy.overlap_policy: {overlap_policy}")

                if self.selection_mode == "similar_day":
                    if test is None:
                        raise ValueError("holiday_template_strategy.selection_mode=similar_day 需要传入 test_frame。")
                    template, selection_candidates = self._select_similar_template(
                        train=train,
                        test=test,
                        base_submission=output,
                        segment=segment,
                        template_pool=template_pool,
                        segment_template=segment_template,
                        test_date=test_date,
                        offset=offset,
                    )
                    candidate_records.extend(selection_candidates)
                else:
                    template = templates.get(offset)
                    if template is None:
                        template = segment_template | {
                            "source": "segment_profile_offset_overflow",
                            "train_date": None,
                            "offset": offset,
                        }

                day_mask = output["date_tmp"] == test_date
                if int(day_mask.sum()) != self.points_per_day:
                    day_records.append(
                        self._day_record(
                            segment=segment,
                            offset=offset,
                            test_date=test_date,
                            train_date=template.get("train_date"),
                            template=template,
                            changed_rows=0,
                            base_nonzero_rows=0,
                            applied=False,
                            note=f"test_day_points={int(day_mask.sum())}",
                        )
                    )
                    continue

                base_predicted_profit = self._base_predicted_profit(output, test_date)
                candidate_predicted_profit = self._to_finite_float(
                    template.get("candidate_predicted_profit", np.nan),
                    default=np.nan,
                )
                if not np.isfinite(candidate_predicted_profit):
                    candidate_predicted_profit = self._candidate_predicted_profit(output, test_date, template)
                profit_gate = self._profit_gate_decision(
                    base_predicted_profit=float(base_predicted_profit),
                    candidate_predicted_profit=float(candidate_predicted_profit),
                )
                template = template | {
                    "base_predicted_profit": float(base_predicted_profit),
                    "candidate_predicted_profit": float(candidate_predicted_profit),
                    "profit_gate_enabled": bool(profit_gate["enabled"]),
                    "profit_gate_pass": bool(profit_gate["pass"]),
                    "profit_gate_required_gain": float(profit_gate["required_gain"]),
                    "profit_gate_margin": float(profit_gate["margin"]),
                }
                if not profit_gate["pass"]:
                    before_power = output.loc[day_mask, "power"].to_numpy(copy=True)
                    day_records.append(
                        self._day_record(
                            segment=segment,
                            offset=offset,
                            test_date=test_date,
                            train_date=template.get("train_date"),
                            template=template,
                            changed_rows=0,
                            base_nonzero_rows=int(np.sum(before_power != 0)),
                            applied=False,
                            note=(
                                "profit_gate_skip: "
                                f"candidate={float(candidate_predicted_profit):.6f}, "
                                f"base={float(base_predicted_profit):.6f}, "
                                f"required_gain={float(profit_gate['required_gain']):.6f}"
                            ),
                        )
                    )
                    continue

                before_power = output.loc[day_mask, "power"].to_numpy(copy=True)
                power = self._power_from_template(template)
                changed_rows = int(np.sum(before_power != power))
                output.loc[day_mask, "power"] = power
                overwritten_dates.add(test_date)
                total_changed_rows += changed_rows

                train_date = train_dates[offset] if offset < len(train_dates) else template.get("train_date")
                day_records.append(
                    self._day_record(
                        segment=segment,
                        offset=offset,
                        test_date=test_date,
                        train_date=train_date,
                        template=template,
                        changed_rows=changed_rows,
                        base_nonzero_rows=int(np.sum(before_power != 0)),
                        applied=True,
                        note="",
                    )
                )

        output = output.drop(columns=["date_tmp"])
        day_report = pd.DataFrame(day_records)
        segment_report = pd.DataFrame(segment_records)
        candidate_report = pd.DataFrame(candidate_records) if candidate_records else None
        summary = {
            "enabled": True,
            "experiment": str(get_config(self.config, "holiday_template_strategy.experiment", "HOL-T-A")),
            "selection_mode": self.selection_mode,
            "template_mode": self.template_mode,
            "fallback_mode": self.fallback_mode,
            "similarity_method": self.similarity_method if self.selection_mode == "similar_day" else "",
            "segments": int(len(segments)),
            "overridden_days": int(day_report["applied"].sum()) if len(day_report) else 0,
            "changed_power_rows": int(total_changed_rows),
            "apply_to_main": bool(get_config(self.config, "holiday_template_strategy.apply_to_main", True)),
            "profit_gate_enabled": bool(
                get_config(self.config, "holiday_template_strategy.profit_gate.enabled", False)
            ),
            "profit_gate_skipped_days": int(
                ((day_report.get("profit_gate_enabled", False) == True) & (day_report.get("applied", False) == False)).sum()
            )
            if len(day_report)
            else 0,
        }
        return HolidayTemplateResult(
            submission=output,
            day_report=day_report,
            segment_report=segment_report,
            candidate_report=candidate_report,
            summary=summary,
        )

    def _fit_segment_templates(self, train: pd.DataFrame, segment: dict[str, Any]) -> dict[str, Any]:
        train_dates = self._date_range(segment["train_range"])
        complete_prices: dict[date, np.ndarray] = {}
        incomplete_days: list[str] = []
        oracle_total = 0.0

        for train_date in train_dates:
            prices = self._prices_for_date(train, train_date)
            if prices is None:
                incomplete_days.append(str(train_date))
                continue
            complete_prices[train_date] = prices
            _, oracle_profit, _, _ = optimize_one_day_strategy(
                prices,
                points_per_day=self.points_per_day,
                charge_window_size=self.charge_window_size,
                discharge_window_size=self.discharge_window_size,
                power_abs=self.power_abs,
                min_predicted_profit=0.0,
            )
            oracle_total += float(oracle_profit)

        if complete_prices:
            profile = np.mean(np.vstack(list(complete_prices.values())), axis=0)
            _, segment_profit, segment_tc, segment_td = optimize_one_day_strategy(
                profile,
                points_per_day=self.points_per_day,
                charge_window_size=self.charge_window_size,
                discharge_window_size=self.discharge_window_size,
                power_abs=self.power_abs,
                min_predicted_profit=0.0,
            )
            segment_template = {
                "source": "segment_profile",
                "train_date": None,
                "charge_start": int(segment_tc),
                "discharge_start": int(segment_td),
                "train_actual_profit": float(self._template_total_profit(complete_prices.values(), segment_tc, segment_td)),
                "train_oracle_profit": float(oracle_total),
                "predicted_template_profit": float(segment_profit),
            }
        else:
            segment_template = {
                "source": "zero_no_complete_train_day",
                "train_date": None,
                "charge_start": -1,
                "discharge_start": -1,
                "train_actual_profit": 0.0,
                "train_oracle_profit": 0.0,
                "predicted_template_profit": 0.0,
            }

        templates: dict[int, dict[str, Any]] = {}
        template_pool: list[dict[str, Any]] = []
        for offset, train_date in enumerate(train_dates):
            prices = complete_prices.get(train_date)
            if prices is None:
                templates[offset] = segment_template | {
                    "source": f"fallback_{self.fallback_mode}",
                    "train_date": train_date,
                    "offset": offset,
                }
                continue

            if self.template_mode == "segment_profile":
                templates[offset] = segment_template | {
                    "source": "segment_profile",
                    "train_date": train_date,
                    "offset": offset,
                }
                continue
            if self.template_mode != "offset_day":
                raise ValueError(f"未知 holiday_template_strategy.template_mode: {self.template_mode}")

            _, oracle_profit, tc, td = optimize_one_day_strategy(
                prices,
                points_per_day=self.points_per_day,
                charge_window_size=self.charge_window_size,
                discharge_window_size=self.discharge_window_size,
                power_abs=self.power_abs,
                min_predicted_profit=0.0,
            )
            templates[offset] = {
                "source": "offset_day_oracle",
                "train_date": train_date,
                "offset": offset,
                "charge_start": int(tc),
                "discharge_start": int(td),
                "train_actual_profit": float(oracle_profit),
                "train_oracle_profit": float(oracle_profit),
                "predicted_template_profit": float(oracle_profit),
            }
            template_pool.append(templates[offset])

        segment_record = {
            "segment": segment["name"],
            "description": segment.get("description", ""),
            "train_start": str(train_dates[0]) if train_dates else "",
            "train_end": str(train_dates[-1]) if train_dates else "",
            "test_start": str(self._date_range(segment["test_range"])[0]),
            "test_end": str(self._date_range(segment["test_range"])[-1]),
            "train_days_configured": int(len(train_dates)),
            "complete_train_days": int(len(complete_prices)),
            "incomplete_train_days": "|".join(incomplete_days),
            "test_days_configured": int(len(self._date_range(segment["test_range"]))),
            "segment_charge_start": int(segment_template["charge_start"]),
            "segment_discharge_start": int(segment_template["discharge_start"]),
            "segment_charge_hour": self._slot_to_hour(segment_template["charge_start"]),
            "segment_discharge_hour": self._slot_to_hour(segment_template["discharge_start"]),
            "segment_template_train_profit": float(segment_template["train_actual_profit"]),
            "segment_oracle_train_profit": float(segment_template["train_oracle_profit"]),
            "segment_template_regret": float(
                segment_template["train_oracle_profit"] - segment_template["train_actual_profit"]
            ),
            "template_pool_days": int(len(template_pool)),
        }
        return {
            "train_dates": train_dates,
            "templates": templates,
            "template_pool": template_pool,
            "segment_template": segment_template,
            "segment_record": segment_record,
        }

    def _prepare_train_frame(self, train_frame: pd.DataFrame) -> pd.DataFrame:
        required = [self.datetime_col, self.target_col]
        missing = [col for col in required if col not in train_frame.columns]
        if missing:
            raise KeyError(f"holiday_template_strategy 训练数据缺少列: {missing}")
        train = train_frame.copy()
        train[self.datetime_col] = pd.to_datetime(train[self.datetime_col])
        train = train.sort_values(self.datetime_col).reset_index(drop=True)
        train["date_tmp"] = train[self.datetime_col].dt.date
        return train

    def _prepare_test_frame(self, test_frame: pd.DataFrame | None) -> pd.DataFrame:
        if test_frame is None:
            raise ValueError("holiday_template_strategy.similar_day 需要 full_bundle.test_frame。")
        if self.datetime_col not in test_frame.columns:
            raise KeyError(f"holiday_template_strategy 测试数据缺少时间列: {self.datetime_col}")
        test = test_frame.copy()
        test[self.datetime_col] = pd.to_datetime(test[self.datetime_col])
        test = test.sort_values(self.datetime_col).reset_index(drop=True)
        test["date_tmp"] = test[self.datetime_col].dt.date
        return test

    def _prices_for_date(self, train: pd.DataFrame, target_date: date) -> np.ndarray | None:
        day = train[train["date_tmp"] == target_date]
        if len(day) != self.points_per_day:
            return None
        prices = pd.to_numeric(day[self.target_col], errors="coerce").to_numpy(dtype=float)
        if np.isnan(prices).any():
            return None
        return prices

    def _template_total_profit(self, price_arrays, charge_start: int, discharge_start: int) -> float:
        power = self._power_from_slots(charge_start, discharge_start)
        total = 0.0
        for prices in price_arrays:
            total += float(np.sum(np.asarray(prices, dtype=float) * power))
        return total

    def _power_from_template(self, template: dict[str, Any]) -> np.ndarray:
        return self._power_from_slots(int(template["charge_start"]), int(template["discharge_start"]))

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

    def _day_record(
        self,
        segment: dict[str, Any],
        offset: int,
        test_date: date,
        train_date: date | None,
        template: dict[str, Any],
        changed_rows: int,
        base_nonzero_rows: int,
        applied: bool,
        note: str,
    ) -> dict[str, Any]:
        charge_start = int(template["charge_start"])
        discharge_start = int(template["discharge_start"])
        return {
            "segment": segment["name"],
            "description": segment.get("description", ""),
            "offset": int(offset),
            "train_date": str(train_date) if train_date is not None else "",
            "test_date": str(test_date),
            "source": template.get("source", ""),
            "similarity_method": template.get("similarity_method", ""),
            "similarity_distance": float(template.get("similarity_distance", np.nan)),
            "similarity_score": float(template.get("similarity_score", np.nan)),
            "base_predicted_profit": float(template.get("base_predicted_profit", np.nan)),
            "candidate_predicted_profit": float(template.get("candidate_predicted_profit", np.nan)),
            "profit_gate_enabled": bool(template.get("profit_gate_enabled", False)),
            "profit_gate_pass": bool(template.get("profit_gate_pass", True)),
            "profit_gate_required_gain": float(template.get("profit_gate_required_gain", 0.0)),
            "profit_gate_margin": float(template.get("profit_gate_margin", np.nan)),
            "feature_count": int(template.get("feature_count", 0)),
            "charge_start": charge_start,
            "discharge_start": discharge_start,
            "charge_hour": self._slot_to_hour(charge_start),
            "discharge_hour": self._slot_to_hour(discharge_start),
            "train_actual_profit": float(template.get("train_actual_profit", 0.0)),
            "train_oracle_profit": float(template.get("train_oracle_profit", 0.0)),
            "base_nonzero_rows": int(base_nonzero_rows),
            "changed_rows": int(changed_rows),
            "applied": bool(applied),
            "note": note,
        }

    def _load_segments(self) -> list[dict[str, Any]]:
        raw_segments = get_config(self.config, "holiday_template_strategy.segments", [])
        segments = namespace_to_dict(raw_segments)
        if not isinstance(segments, list):
            raise ValueError("holiday_template_strategy.segments 必须是 list。")
        for segment in segments:
            if "name" not in segment or "train_range" not in segment or "test_range" not in segment:
                raise ValueError(f"holiday_template_strategy segment 缺少 name/train_range/test_range: {segment}")
        return segments

    def _select_similar_template(
        self,
        train: pd.DataFrame,
        test: pd.DataFrame,
        base_submission: pd.DataFrame,
        segment: dict[str, Any],
        template_pool: list[dict[str, Any]],
        segment_template: dict[str, Any],
        test_date: date,
        offset: int,
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        if not template_pool:
            template = segment_template | {
                "source": "similar_day_fallback_segment_profile",
                "train_date": None,
                "offset": offset,
                "similarity_method": self.similarity_method,
            }
            return template, []

        feature_specs = self._similarity_feature_specs()
        train_vectors: dict[date, pd.Series] = {}
        weights: dict[str, float] = {}
        for template in template_pool:
            train_date = template.get("train_date")
            if train_date is None:
                continue
            vec, vec_weights = self._daily_feature_vector(train, train_date, feature_specs)
            if len(vec):
                train_vectors[train_date] = vec
                weights.update(vec_weights)
        test_vec, test_weights = self._daily_feature_vector(test, test_date, feature_specs)
        weights.update(test_weights)

        common_features = set(test_vec.index)
        for vec in train_vectors.values():
            common_features &= set(vec.index)
        min_feature_count = int(get_config(self.config, "holiday_template_strategy.similarity.min_feature_count", 4))
        if len(common_features) < min_feature_count:
            template = segment_template | {
                "source": "similar_day_fallback_insufficient_features",
                "train_date": None,
                "offset": offset,
                "similarity_method": self.similarity_method,
                "feature_count": int(len(common_features)),
            }
            return template, []

        feature_cols = sorted(common_features)
        train_matrix = pd.DataFrame({k: v[feature_cols] for k, v in train_vectors.items()}).T.astype(float)
        test_vector = test_vec[feature_cols].astype(float)
        mean = train_matrix.mean(axis=0)
        std = train_matrix.std(axis=0).replace(0.0, 1.0).fillna(1.0)
        train_z = (train_matrix - mean) / std
        test_z = (test_vector - mean) / std
        weight_series = pd.Series({col: float(weights.get(col, 1.0)) for col in feature_cols}, dtype=float)
        weight_series = weight_series.replace([np.inf, -np.inf], np.nan).fillna(1.0).clip(lower=0.0)
        if float(weight_series.sum()) <= 0:
            weight_series[:] = 1.0

        candidate_records: list[dict[str, Any]] = []
        best_template: dict[str, Any] | None = None
        best_score = -np.inf
        base_predicted_profit = self._base_predicted_profit(base_submission, test_date)
        for template in template_pool:
            train_date = template.get("train_date")
            if train_date not in train_z.index:
                continue
            if self.similarity_method == "dtw_curve":
                distance = self._dtw_curve_distance(train, test, train_date, test_date)
            else:
                distance = self._feature_distance(train_z.loc[train_date], test_z, weight_series)
            predicted_profit = self._candidate_predicted_profit(base_submission, test_date, template)
            if self.similarity_method == "profit_rescore":
                lambda_distance = float(
                    get_config(self.config, "holiday_template_strategy.similarity.profit_rescore.lambda_distance", 500.0)
                )
                score = float(predicted_profit) - lambda_distance * float(distance)
            else:
                score = -float(distance)
            gate = self._profit_gate_decision(
                base_predicted_profit=float(base_predicted_profit),
                candidate_predicted_profit=float(predicted_profit),
            )

            record = {
                "segment": segment["name"],
                "test_date": str(test_date),
                "offset": int(offset),
                "candidate_train_date": str(train_date),
                "method": self.similarity_method,
                "distance": float(distance),
                "base_predicted_profit": float(base_predicted_profit),
                "candidate_predicted_profit": float(predicted_profit),
                "predicted_profit_gain": float(predicted_profit - base_predicted_profit),
                "profit_gate_required_gain": float(gate["required_gain"]),
                "profit_gate_pass": bool(gate["pass"]),
                "score": float(score),
                "charge_start": int(template["charge_start"]),
                "discharge_start": int(template["discharge_start"]),
                "charge_hour": self._slot_to_hour(int(template["charge_start"])),
                "discharge_hour": self._slot_to_hour(int(template["discharge_start"])),
                "train_actual_profit": float(template.get("train_actual_profit", 0.0)),
                "feature_count": int(len(feature_cols)),
            }
            candidate_records.append(record)
            if score > best_score:
                best_score = score
                best_template = template | {
                    "source": f"similar_day_{self.similarity_method}",
                    "offset": offset,
                    "similarity_method": self.similarity_method,
                    "similarity_distance": float(distance),
                    "similarity_score": float(score),
                    "base_predicted_profit": float(base_predicted_profit),
                    "candidate_predicted_profit": float(predicted_profit),
                    "feature_count": int(len(feature_cols)),
                }

        if best_template is None:
            best_template = segment_template | {
                "source": "similar_day_fallback_no_candidate",
                "train_date": None,
                "offset": offset,
                "similarity_method": self.similarity_method,
            }
        return best_template, candidate_records

    def _similarity_feature_specs(self) -> list[dict[str, Any]]:
        raw_specs = get_config(self.config, "holiday_template_strategy.similarity.daily_features", [])
        specs = namespace_to_dict(raw_specs)
        if not isinstance(specs, list) or not specs:
            raise ValueError("holiday_template_strategy.similarity.daily_features 必须是非空 list。")
        return specs

    def _daily_feature_vector(
        self,
        frame: pd.DataFrame,
        target_date: date,
        specs: list[dict[str, Any]],
    ) -> tuple[pd.Series, dict[str, float]]:
        day = frame[frame["date_tmp"] == target_date]
        if len(day) != self.points_per_day:
            return pd.Series(dtype=float), {}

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
                stat = str(stat)
                feature_name = f"{col}__{stat}"
                stat_value = self._daily_stat(series, stat)
                if stat_value is None or not np.isfinite(stat_value):
                    continue
                values[feature_name] = float(stat_value)
                weights[feature_name] = weight
        return pd.Series(values, dtype=float), weights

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
        if stat == "first":
            return float(values.iloc[0])
        if stat == "last":
            return float(values.iloc[-1])
        raise ValueError(f"未知 holiday similarity daily stat: {stat}")

    def _feature_distance(self, train_z: pd.Series, test_z: pd.Series, weights: pd.Series) -> float:
        diff = (train_z - test_z).astype(float)
        if self.similarity_method in {"zscore_euclidean", "euclidean"}:
            return float(np.sqrt(np.mean(np.square(diff.to_numpy(dtype=float)))))
        if self.similarity_method == "weighted_euclidean":
            numerator = float(np.sum(weights.to_numpy(dtype=float) * np.square(diff.to_numpy(dtype=float))))
            denominator = float(np.sum(weights.to_numpy(dtype=float)))
            return float(np.sqrt(numerator / max(denominator, 1e-12)))
        if self.similarity_method in {"manhattan", "weighted_manhattan"}:
            numerator = float(np.sum(weights.to_numpy(dtype=float) * np.abs(diff.to_numpy(dtype=float))))
            denominator = float(np.sum(weights.to_numpy(dtype=float)))
            return numerator / max(denominator, 1e-12)
        if self.similarity_method == "profit_rescore":
            numerator = float(np.sum(weights.to_numpy(dtype=float) * np.square(diff.to_numpy(dtype=float))))
            denominator = float(np.sum(weights.to_numpy(dtype=float)))
            return float(np.sqrt(numerator / max(denominator, 1e-12)))
        if self.similarity_method == "cosine":
            a = train_z.to_numpy(dtype=float)
            b = test_z.to_numpy(dtype=float)
            denom = float(np.linalg.norm(a) * np.linalg.norm(b))
            if denom <= 1e-12:
                return 1.0
            return float(1.0 - np.dot(a, b) / denom)
        raise ValueError(f"未知 holiday_template_strategy.similarity.method: {self.similarity_method}")

    def _dtw_curve_distance(self, train: pd.DataFrame, test: pd.DataFrame, train_date: date, test_date: date) -> float:
        raw_specs = get_config(self.config, "holiday_template_strategy.similarity.curve_features", [])
        specs = namespace_to_dict(raw_specs)
        if not isinstance(specs, list) or not specs:
            raise ValueError("method=dtw_curve 需要配置 similarity.curve_features。")
        downsample_step = int(get_config(self.config, "holiday_template_strategy.similarity.dtw.downsample_step", 4))
        distances = []
        weights = []
        for spec in specs:
            col = str(spec.get("column", "")).strip()
            if not col or col not in train.columns or col not in test.columns:
                continue
            train_day = train[train["date_tmp"] == train_date]
            test_day = test[test["date_tmp"] == test_date]
            if len(train_day) != self.points_per_day or len(test_day) != self.points_per_day:
                continue
            train_values = pd.to_numeric(train_day[col], errors="coerce").to_numpy(dtype=float)
            test_values = pd.to_numeric(test_day[col], errors="coerce").to_numpy(dtype=float)
            if np.isnan(train_values).any() or np.isnan(test_values).any():
                continue
            if downsample_step > 1:
                train_values = train_values[::downsample_step]
                test_values = test_values[::downsample_step]
            scale = float(np.nanstd(train_values))
            if scale <= 1e-12:
                scale = 1.0
            distance = self._dtw_distance(train_values / scale, test_values / scale)
            distances.append(distance)
            weights.append(float(spec.get("weight", 1.0)))
        if not distances:
            return float("inf")
        weights_arr = np.asarray(weights, dtype=float)
        distances_arr = np.asarray(distances, dtype=float)
        return float(np.sum(weights_arr * distances_arr) / max(float(np.sum(weights_arr)), 1e-12))

    @staticmethod
    def _dtw_distance(a: np.ndarray, b: np.ndarray) -> float:
        n = len(a)
        m = len(b)
        dp = np.full((n + 1, m + 1), np.inf)
        dp[0, 0] = 0.0
        for i in range(1, n + 1):
            for j in range(1, m + 1):
                cost = abs(float(a[i - 1]) - float(b[j - 1]))
                dp[i, j] = cost + min(dp[i - 1, j], dp[i, j - 1], dp[i - 1, j - 1])
        return float(dp[n, m] / max(n + m, 1))

    def _candidate_predicted_profit(
        self,
        base_submission: pd.DataFrame,
        test_date: date,
        template: dict[str, Any],
    ) -> float:
        day = base_submission[base_submission["date_tmp"] == test_date]
        if len(day) != self.points_per_day:
            return 0.0
        price = pd.to_numeric(day["实时价格"], errors="coerce").to_numpy(dtype=float)
        power = self._power_from_template(template)
        return float(np.sum(price * power))

    def _base_predicted_profit(self, base_submission: pd.DataFrame, test_date: date) -> float:
        day = base_submission[base_submission["date_tmp"] == test_date]
        if len(day) != self.points_per_day:
            return 0.0
        price = pd.to_numeric(day["实时价格"], errors="coerce").to_numpy(dtype=float)
        power = pd.to_numeric(day["power"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        return float(np.sum(price * power))

    def _profit_gate_decision(self, base_predicted_profit: float, candidate_predicted_profit: float) -> dict[str, Any]:
        enabled = bool(get_config(self.config, "holiday_template_strategy.profit_gate.enabled", False))
        margin = float(candidate_predicted_profit) - float(base_predicted_profit)
        if not enabled:
            return {
                "enabled": False,
                "pass": True,
                "required_gain": 0.0,
                "margin": margin,
            }

        min_profit_gain = float(get_config(self.config, "holiday_template_strategy.profit_gate.min_profit_gain", 0.0))
        min_profit_gain_ratio = float(
            get_config(self.config, "holiday_template_strategy.profit_gate.min_profit_gain_ratio", 0.0)
        )
        required_gain = max(min_profit_gain, abs(float(base_predicted_profit)) * min_profit_gain_ratio)
        return {
            "enabled": True,
            "pass": bool(margin >= required_gain),
            "required_gain": float(required_gain),
            "margin": margin,
        }

    @staticmethod
    def _to_finite_float(value: Any, default: float = 0.0) -> float:
        try:
            output = float(value)
        except (TypeError, ValueError):
            return float(default)
        return output if np.isfinite(output) else float(default)

    @staticmethod
    def _date_range(value) -> list[date]:
        value = namespace_to_dict(value)
        if not isinstance(value, list) or len(value) != 2:
            raise ValueError(f"日期范围必须是 [start, end]: {value}")
        dates = pd.date_range(str(value[0]), str(value[1]), freq="D")
        return [ts.date() for ts in dates]

    @staticmethod
    def _slot_to_hour(slot: int) -> float:
        if slot < 0:
            return -1.0
        return float(slot) / 4.0
