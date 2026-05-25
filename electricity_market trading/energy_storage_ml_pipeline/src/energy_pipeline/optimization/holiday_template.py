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

    def fit_apply(self, train_frame: pd.DataFrame, base_submission: pd.DataFrame) -> HolidayTemplateResult:
        segments = self._load_segments()
        if not segments:
            raise ValueError("holiday_template_strategy.enabled=true 但 segments 为空。")

        train = self._prepare_train_frame(train_frame)
        output = base_submission.copy()
        output[self.datetime_col] = pd.to_datetime(output[self.datetime_col])
        output = output.sort_values(self.datetime_col).reset_index(drop=True)
        output["date_tmp"] = output[self.datetime_col].dt.date

        day_records: list[dict[str, Any]] = []
        segment_records: list[dict[str, Any]] = []
        overwritten_dates: set[date] = set()
        total_changed_rows = 0

        for segment in segments:
            segment_result = self._fit_segment_templates(train, segment)
            segment_records.append(segment_result["segment_record"])
            templates = segment_result["templates"]
            train_dates = segment_result["train_dates"]
            segment_template = segment_result["segment_template"]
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
        summary = {
            "enabled": True,
            "experiment": str(get_config(self.config, "holiday_template_strategy.experiment", "HOL-T-A")),
            "template_mode": self.template_mode,
            "fallback_mode": self.fallback_mode,
            "segments": int(len(segments)),
            "overridden_days": int(day_report["applied"].sum()) if len(day_report) else 0,
            "changed_power_rows": int(total_changed_rows),
            "apply_to_main": bool(get_config(self.config, "holiday_template_strategy.apply_to_main", True)),
        }
        return HolidayTemplateResult(
            submission=output,
            day_report=day_report,
            segment_report=segment_report,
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
        }
        return {
            "train_dates": train_dates,
            "templates": templates,
            "segment_template": segment_template,
            "segment_record": segment_record,
        }

    def _prepare_train_frame(self, train_frame: pd.DataFrame) -> pd.DataFrame:
        required = [self.datetime_col, self.target_col]
        missing = [col for col in required if col not in train_frame.columns]
        if missing:
            raise KeyError(f"holiday_template_strategy 训练数据缺少列: {missing}")
        train = train_frame[required].copy()
        train[self.datetime_col] = pd.to_datetime(train[self.datetime_col])
        train = train.sort_values(self.datetime_col).reset_index(drop=True)
        train["date_tmp"] = train[self.datetime_col].dt.date
        return train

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
