"""Date-regime diagnostics for strategy-layer experiments.

CAL-A is intentionally diagnostic only: it does not train a model, does not
use external holiday tables, and does not change the submission.  The report
answers whether the strong 052 price-only strategy has visibly different
profit/regret behavior across purely date-derived regimes such as weekday,
weekend, month start/end, and early/late month buckets.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from ..optimization.threshold_search import optimize_one_day_strategy
from ..utils.config_utils import get_config, namespace_to_dict


@dataclass
class CalendarRegimeReports:
    """Reports exported by CAL-A."""

    valid_daily: pd.DataFrame
    valid_group_report: pd.DataFrame
    test_daily: pd.DataFrame
    test_group_profile: pd.DataFrame
    summary: dict[str, Any]


def build_calendar_regime_reports(
    config: Any,
    valid_frame: pd.DataFrame,
    valid_price_pred: np.ndarray,
    test_frame: pd.DataFrame,
    test_price_pred: np.ndarray,
    price_threshold: float,
    candidate_name: str,
) -> CalendarRegimeReports:
    """Build CAL-A validation/test date-regime reports.

    Validation rows include true profit and oracle regret because true prices
    are available.  Test rows only include predicted strategy diagnostics and
    pure calendar fields.
    """

    strategy_cfg = namespace_to_dict(get_config(config, "backtest.strategy_params", {})) or {}
    points_per_day = int(strategy_cfg.get("points_per_day", 96))
    charge_window_size = int(strategy_cfg.get("charge_window_size", 8))
    discharge_window_size = int(strategy_cfg.get("discharge_window_size", 8))
    power_abs = int(strategy_cfg.get("power_abs", 1000))

    valid_daily = _build_daily_frame(
        frame=valid_frame,
        pred_price=np.asarray(valid_price_pred, dtype=float),
        datetime_col=config.data.datetime_col,
        target_col=config.data.target_col,
        threshold=float(price_threshold),
        points_per_day=points_per_day,
        charge_window_size=charge_window_size,
        discharge_window_size=discharge_window_size,
        power_abs=power_abs,
    )
    test_daily = _build_daily_frame(
        frame=test_frame,
        pred_price=np.asarray(test_price_pred, dtype=float),
        datetime_col=config.data.datetime_col,
        target_col=None,
        threshold=float(price_threshold),
        points_per_day=points_per_day,
        charge_window_size=charge_window_size,
        discharge_window_size=discharge_window_size,
        power_abs=power_abs,
    )

    group_cols = _configured_group_cols(config)
    composite_groups = _configured_composite_groups(config)
    valid_group_report = _build_valid_group_report(valid_daily, group_cols, composite_groups)
    test_group_profile = _build_test_group_profile(test_daily, group_cols, composite_groups)

    top_n = int(get_config(config, "calendar_regime.top_n", 20))
    weak = (
        valid_group_report[valid_group_report["valid_days"] >= int(get_config(config, "calendar_regime.min_group_days", 2))]
        .sort_values(["mean_actual_profit", "mean_regret"], ascending=[True, False])
        .head(top_n)
    )
    high_regret = (
        valid_group_report[valid_group_report["valid_days"] >= int(get_config(config, "calendar_regime.min_group_days", 2))]
        .sort_values(["mean_regret", "mean_actual_profit"], ascending=[False, True])
        .head(top_n)
    )

    summary = {
        "enabled": True,
        "experiment": str(get_config(config, "calendar_regime.experiment", "CAL-A")),
        "candidate_name": str(candidate_name),
        "pure_date_only": bool(get_config(config, "calendar_regime.pure_date_only", True)),
        "price_threshold": float(price_threshold),
        "valid_days": int(len(valid_daily)),
        "test_days": int(len(test_daily)),
        "valid_mean_daily_profit": float(valid_daily["actual_profit"].mean()) if len(valid_daily) else 0.0,
        "valid_total_profit": float(valid_daily["actual_profit"].sum()) if len(valid_daily) else 0.0,
        "valid_negative_profit_days": int(((valid_daily["actual_profit"] < 0) & valid_daily["traded"]).sum()) if len(valid_daily) else 0,
        "valid_mean_regret": float(valid_daily["regret"].mean()) if "regret" in valid_daily and len(valid_daily) else None,
        "group_cols": group_cols,
        "composite_groups": composite_groups,
        "weak_regimes": _records_for_json(weak),
        "high_regret_regimes": _records_for_json(high_regret),
    }

    return CalendarRegimeReports(
        valid_daily=valid_daily,
        valid_group_report=valid_group_report,
        test_daily=test_daily,
        test_group_profile=test_group_profile,
        summary=summary,
    )


def _build_daily_frame(
    frame: pd.DataFrame,
    pred_price: np.ndarray,
    datetime_col: str,
    target_col: str | None,
    threshold: float,
    points_per_day: int,
    charge_window_size: int,
    discharge_window_size: int,
    power_abs: int,
) -> pd.DataFrame:
    if len(frame) != len(pred_price):
        raise ValueError(f"calendar_regime frame/pred 长度不一致: frame={len(frame)}, pred={len(pred_price)}")

    df = frame.copy()
    df[datetime_col] = pd.to_datetime(df[datetime_col])
    df = df.sort_values(datetime_col).reset_index(drop=True)
    df["pred_price"] = np.asarray(pred_price, dtype=float)
    df["date"] = df[datetime_col].dt.date

    records: list[dict[str, Any]] = []
    for date, group in df.groupby("date", sort=True):
        if len(group) != points_per_day:
            continue
        prices = group["pred_price"].to_numpy(dtype=float)
        power, predicted_profit, tc, td = optimize_one_day_strategy(
            prices,
            points_per_day=points_per_day,
            charge_window_size=charge_window_size,
            discharge_window_size=discharge_window_size,
            power_abs=power_abs,
            min_predicted_profit=float(threshold),
        )
        all_windows = _enumerate_daily_window_profits(
            prices=prices,
            points_per_day=points_per_day,
            charge_window_size=charge_window_size,
            discharge_window_size=discharge_window_size,
            power_abs=power_abs,
        )
        second_profit = float(all_windows.iloc[1]["predicted_profit"]) if len(all_windows) > 1 else 0.0
        margin = float(predicted_profit) - second_profit if int(tc) >= 0 else 0.0
        margin_ratio = margin / (abs(float(predicted_profit)) + 1e-6) if float(predicted_profit) != 0 else 0.0

        row: dict[str, Any] = {
            "date": date,
            "predicted_day_profit": float(predicted_profit),
            "second_best_predicted_profit": second_profit,
            "top2_margin": float(margin),
            "margin_ratio": float(margin_ratio),
            "threshold": float(threshold),
            "traded": bool(np.any(power != 0)),
            "charge_start": int(tc),
            "discharge_start": int(td),
            "charge_hour": float(tc / 4.0) if int(tc) >= 0 else np.nan,
            "discharge_hour": float(td / 4.0) if int(td) >= 0 else np.nan,
            "mean_pred_price": float(np.mean(prices)),
            "std_pred_price": float(np.std(prices)),
            "min_pred_price": float(np.min(prices)),
            "max_pred_price": float(np.max(prices)),
        }
        row.update(_date_features(pd.Timestamp(group[datetime_col].iloc[0])))

        if target_col is not None:
            true_prices = group[target_col].to_numpy(dtype=float)
            actual_profit = float(np.sum(true_prices * power))
            _, oracle_profit, oracle_tc, oracle_td = optimize_one_day_strategy(
                true_prices,
                points_per_day=points_per_day,
                charge_window_size=charge_window_size,
                discharge_window_size=discharge_window_size,
                power_abs=power_abs,
                min_predicted_profit=-np.inf,
            )
            row.update(
                {
                    "actual_profit": actual_profit,
                    "oracle_profit": float(oracle_profit),
                    "regret": float(oracle_profit) - actual_profit,
                    "negative_profit": bool(actual_profit < 0 and np.any(power != 0)),
                    "oracle_charge_start": int(oracle_tc),
                    "oracle_discharge_start": int(oracle_td),
                    "charge_start_gap_to_oracle": abs(int(tc) - int(oracle_tc)) if int(tc) >= 0 else np.nan,
                    "discharge_start_gap_to_oracle": abs(int(td) - int(oracle_td)) if int(td) >= 0 else np.nan,
                }
            )

        records.append(row)

    return pd.DataFrame(records)


def _date_features(ts: pd.Timestamp) -> dict[str, Any]:
    date = ts.date()
    month_start = pd.Timestamp(year=ts.year, month=ts.month, day=1)
    month_end = month_start + pd.offsets.MonthEnd(0)
    year_start = pd.Timestamp(year=ts.year, month=1, day=1)
    day = int(ts.day)
    days_to_month_end = int((month_end.normalize() - ts.normalize()).days)
    days_from_year_start = int((ts.normalize() - year_start).days)
    return {
        "year": int(ts.year),
        "month": int(ts.month),
        "day": day,
        "month_day": f"{int(ts.month):02d}-{day:02d}",
        "dayofweek": int(ts.dayofweek),
        "is_weekend": int(ts.dayofweek >= 5),
        "is_month_start": int(day <= 3),
        "is_month_end": int(days_to_month_end <= 3),
        "week_of_month": int((day - 1) // 7 + 1),
        "day_bucket_7d": f"d{((day - 1) // 7) * 7 + 1:02d}_{min(((day - 1) // 7 + 1) * 7, 31):02d}",
        "day_of_year": int(ts.dayofyear),
        "days_from_year_start": days_from_year_start,
        "days_from_year_start_bucket": _bucket_days_from_year_start(days_from_year_start),
        "days_to_month_end": days_to_month_end,
        "date": date,
    }


def _bucket_days_from_year_start(day: int) -> str:
    bins = [0, 3, 7, 14, 21, 31, 45, 60, 90, 366]
    labels = ["d000_002", "d003_006", "d007_013", "d014_020", "d021_030", "d031_044", "d045_059", "d060_089", "d090_plus"]
    for left, right, label in zip(bins[:-1], bins[1:], labels):
        if left <= int(day) < right:
            return label
    return "d090_plus"


def _build_valid_group_report(
    daily: pd.DataFrame,
    group_cols: list[str],
    composite_groups: list[list[str]],
) -> pd.DataFrame:
    if len(daily) == 0:
        return pd.DataFrame()
    records = []
    for group_name, cols in _iter_groups(group_cols, composite_groups):
        missing = [c for c in cols if c not in daily.columns]
        if missing:
            continue
        grouped = daily.groupby(cols, dropna=False, sort=True)
        for key, part in grouped:
            records.append(
                {
                    "group_name": group_name,
                    "group_value": _format_group_key(key),
                    "valid_days": int(len(part)),
                    "trade_days": int(part["traded"].sum()),
                    "negative_profit_days": int(((part["actual_profit"] < 0) & part["traded"]).sum()),
                    "mean_actual_profit": float(part["actual_profit"].mean()),
                    "median_actual_profit": float(part["actual_profit"].median()),
                    "total_actual_profit": float(part["actual_profit"].sum()),
                    "std_actual_profit": float(part["actual_profit"].std(ddof=0)),
                    "mean_oracle_profit": float(part["oracle_profit"].mean()),
                    "mean_regret": float(part["regret"].mean()),
                    "median_regret": float(part["regret"].median()),
                    "mean_predicted_day_profit": float(part["predicted_day_profit"].mean()),
                    "mean_top2_margin": float(part["top2_margin"].mean()),
                    "mean_margin_ratio": float(part["margin_ratio"].mean()),
                }
            )
    if not records:
        return pd.DataFrame()
    return pd.DataFrame(records).sort_values(
        ["group_name", "valid_days", "mean_actual_profit"],
        ascending=[True, False, True],
    ).reset_index(drop=True)


def _build_test_group_profile(
    daily: pd.DataFrame,
    group_cols: list[str],
    composite_groups: list[list[str]],
) -> pd.DataFrame:
    if len(daily) == 0:
        return pd.DataFrame()
    records = []
    for group_name, cols in _iter_groups(group_cols, composite_groups):
        missing = [c for c in cols if c not in daily.columns]
        if missing:
            continue
        grouped = daily.groupby(cols, dropna=False, sort=True)
        for key, part in grouped:
            records.append(
                {
                    "group_name": group_name,
                    "group_value": _format_group_key(key),
                    "test_days": int(len(part)),
                    "predicted_trade_days": int(part["traded"].sum()),
                    "mean_predicted_day_profit": float(part["predicted_day_profit"].mean()),
                    "median_predicted_day_profit": float(part["predicted_day_profit"].median()),
                    "mean_top2_margin": float(part["top2_margin"].mean()),
                    "mean_margin_ratio": float(part["margin_ratio"].mean()),
                    "mean_pred_price": float(part["mean_pred_price"].mean()),
                    "mean_std_pred_price": float(part["std_pred_price"].mean()),
                }
            )
    if not records:
        return pd.DataFrame()
    return pd.DataFrame(records).sort_values(
        ["group_name", "test_days", "mean_predicted_day_profit"],
        ascending=[True, False, True],
    ).reset_index(drop=True)


def _configured_group_cols(config: Any) -> list[str]:
    return [
        str(v)
        for v in list(
            get_config(
                config,
                "calendar_regime.group_cols",
                [
                    "month",
                    "dayofweek",
                    "is_weekend",
                    "is_month_start",
                    "is_month_end",
                    "week_of_month",
                    "day_bucket_7d",
                    "days_from_year_start_bucket",
                ],
            )
        )
    ]


def _configured_composite_groups(config: Any) -> list[list[str]]:
    raw = list(get_config(config, "calendar_regime.composite_groups", []))
    out: list[list[str]] = []
    for item in raw:
        if isinstance(item, (list, tuple)):
            out.append([str(v) for v in item])
        else:
            out.append([str(item)])
    return out


def _iter_groups(group_cols: list[str], composite_groups: list[list[str]]):
    for col in group_cols:
        yield col, [col]
    for cols in composite_groups:
        yield "+".join(cols), cols


def _format_group_key(key: Any) -> str:
    if isinstance(key, tuple):
        return "|".join(str(v) for v in key)
    return str(key)


def _records_for_json(frame: pd.DataFrame) -> list[dict[str, Any]]:
    return frame.replace({np.nan: None}).to_dict(orient="records")


def _enumerate_daily_window_profits(
    prices: np.ndarray,
    points_per_day: int,
    charge_window_size: int,
    discharge_window_size: int,
    power_abs: int,
) -> pd.DataFrame:
    prices = np.asarray(prices, dtype=float)
    if len(prices) != int(points_per_day):
        return pd.DataFrame(columns=["tc", "td", "predicted_profit"])
    cumsum = np.concatenate([[0.0], np.cumsum(prices)])
    charge_window_sum = cumsum[charge_window_size:] - cumsum[:-charge_window_size]
    discharge_window_sum = cumsum[discharge_window_size:] - cumsum[:-discharge_window_size]
    rows = []
    max_charge_start = points_per_day - charge_window_size - discharge_window_size
    max_discharge_start = points_per_day - discharge_window_size
    for tc in range(0, max_charge_start + 1):
        for td in range(tc + charge_window_size, max_discharge_start + 1):
            profit = float(power_abs) * (float(discharge_window_sum[td]) - float(charge_window_sum[tc]))
            rows.append({"tc": int(tc), "td": int(td), "predicted_profit": profit})
    return pd.DataFrame(rows).sort_values("predicted_profit", ascending=False).reset_index(drop=True)
