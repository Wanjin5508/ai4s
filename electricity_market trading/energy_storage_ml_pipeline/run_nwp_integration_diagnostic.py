"""
NWP feature integration diagnostic report for the energy storage profit pipeline.

Purpose
-------
This script does not generate a competition submission. It builds the current
validation dataset through the existing DataPipeline, then checks whether the
integrated NWP/weather features are aligned, useful, and safe for the profit
objective.

Run from project root:
    python run_nwp_integration_diagnostic.py

Main outputs:
    outputs/reports/nwp_integration_diagnostic_report.md
    outputs/reports/nwp_diagnostic_summary.json
    outputs/reports/nwp_basic_correlations.csv
    outputs/reports/nwp_daily_lag_correlations.csv
    outputs/reports/nwp_nan_stats.csv
    outputs/reports/nwp_smoothness_stats.csv
    outputs/reports/nwp_feature_ablation_model_report.csv
    outputs/reports/oracle_profit_daily.csv

Assumptions
-----------
- Project root contains configs/config.yaml and src/energy_pipeline/.
- If NWP has not been integrated yet, the script still runs and reports that
  no NWP columns were detected.
- Profit calculation follows the existing threshold_search convention:
  daily_profit = sum(true_price * power), without multiplying by 0.25.
"""

from __future__ import annotations

import json
import math
import sys
import warnings
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.energy_pipeline.config import load_config
from src.energy_pipeline.data.pipeline import DataPipeline
from src.energy_pipeline.models.registry import ModelRegistry, register_builtin_models
from src.energy_pipeline.optimization.threshold_search import (
    optimize_one_day_strategy,
    search_best_threshold,
)

CONFIG_PATH = Path("configs/config.yaml")
REPORT_DIR = Path("outputs/reports")
REPORT_DIR.mkdir(parents=True, exist_ok=True)

# Keep this True for a complete diagnostic. Set to False if you only want the
# cheap NWP data-quality checks and oracle analysis.
RUN_MODEL_ABLATION = True

# Expected NWP columns. The script also auto-detects English weather-like names.
EXPECTED_NWP_COLS = [
    "wind_speed_100m",
    "effective_ghi",
    "t2m_celsius",
    "cooling_load_proxy",
    "wind_power_proxy",
]

# Extra patterns used only for detecting columns introduced by NWP integration.
# Chinese competition boundary-condition columns are intentionally not included.
NWP_NAME_PATTERNS = [
    "nwp",
    "weather",
    "wind_speed",
    "ghi",
    "irradiance",
    "radiation",
    "t2m",
    "temperature",
    "temp_",
    "cooling_load_proxy",
    "heating_load_proxy",
    "wind_power_proxy",
    "u10",
    "v10",
    "u100",
    "v100",
    "ssrd",
    "dswrf",
    "tcc",
    "sp_",
    "msl",
    "rh",
    "humidity",
]

# Domain columns from the competition data.
WIND_FORECAST_COL = "风电预测值"
PV_FORECAST_COL = "光伏预测值"
LOAD_FORECAST_COL = "系统负荷预测值"
RENEWABLE_FORECAST_COL = "风光总加预测值"


@dataclass
class StrategyParams:
    points_per_day: int = 96
    charge_window_size: int = 8
    discharge_window_size: int = 8
    power_abs: int = 1000


@dataclass
class ReportSummary:
    generated_at: str
    train_rows: int
    valid_rows: int
    train_days: int
    valid_days: int
    feature_count: int
    detected_nwp_feature_count: int
    detected_nwp_frame_count: int
    best_current_model: str | None
    best_current_val_profit: float | None
    best_without_nwp_model: str | None
    best_without_nwp_val_profit: float | None
    oracle_mean_daily_profit: float
    best_strategy_to_oracle_ratio: float | None
    recommendation: str


def namespace_to_dict(obj: Any) -> Any:
    """Recursively convert SimpleNamespace/list/dict into plain Python objects."""
    if obj is None:
        return None
    if isinstance(obj, dict):
        return {k: namespace_to_dict(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [namespace_to_dict(v) for v in obj]
    if hasattr(obj, "__dict__"):
        return {k: namespace_to_dict(v) for k, v in vars(obj).items()}
    return obj


def get_strategy_params(config: Any) -> StrategyParams:
    params = namespace_to_dict(getattr(config.backtest, "strategy_params", {})) or {}
    return StrategyParams(
        points_per_day=int(params.get("points_per_day", 96)),
        charge_window_size=int(params.get("charge_window_size", 8)),
        discharge_window_size=int(params.get("discharge_window_size", 8)),
        power_abs=int(params.get("power_abs", 1000)),
    )


def rmse(y_true: Iterable[float], y_pred: Iterable[float]) -> float:
    return float(np.sqrt(mean_squared_error(np.asarray(y_true), np.asarray(y_pred))))


def mae(y_true: Iterable[float], y_pred: Iterable[float]) -> float:
    return float(mean_absolute_error(np.asarray(y_true), np.asarray(y_pred)))


def safe_corr(df: pd.DataFrame, x_col: str, y_col: str) -> float:
    if x_col not in df.columns or y_col not in df.columns:
        return float("nan")
    tmp = df[[x_col, y_col]].replace([np.inf, -np.inf], np.nan).dropna()
    if len(tmp) < 3:
        return float("nan")
    if tmp[x_col].nunique(dropna=True) <= 1 or tmp[y_col].nunique(dropna=True) <= 1:
        return float("nan")
    return float(tmp[x_col].corr(tmp[y_col]))


def is_nwp_like_col(col: str) -> bool:
    lower = str(col).lower()
    if col in EXPECTED_NWP_COLS:
        return True
    return any(pattern in lower for pattern in NWP_NAME_PATTERNS)


def detect_nwp_cols(columns: Iterable[str]) -> list[str]:
    return sorted({c for c in columns if is_nwp_like_col(str(c))})


def ensure_date_slot(df: pd.DataFrame, datetime_col: str) -> pd.DataFrame:
    out = df.copy()
    out[datetime_col] = pd.to_datetime(out[datetime_col])
    if "date" not in out.columns:
        out["date"] = out[datetime_col].dt.date
    if "slot" not in out.columns:
        out["slot"] = out[datetime_col].dt.hour * 4 + out[datetime_col].dt.minute // 15
    return out


def combine_dataset_frames(dataset: Any) -> pd.DataFrame:
    train = dataset.train_frame.copy()
    valid = dataset.valid_frame.copy()
    train["__split__"] = "train"
    valid["__split__"] = "valid"
    return pd.concat([train, valid], axis=0, ignore_index=True)


def write_csv(df: pd.DataFrame, filename: str) -> Path:
    path = REPORT_DIR / filename
    df.to_csv(path, index=False, encoding="utf-8-sig")
    return path


def markdown_table(df: pd.DataFrame, max_rows: int = 20, float_digits: int = 4) -> str:
    if df is None or len(df) == 0:
        return "_无记录_\n"

    show = df.head(max_rows).copy()

    def fmt(v: Any) -> str:
        if isinstance(v, (float, np.floating)):
            if not np.isfinite(v):
                return "nan"
            return f"{float(v):.{float_digits}f}"
        if isinstance(v, (int, np.integer)):
            return str(int(v))
        if v is None:
            return ""
        return str(v)

    headers = list(show.columns)
    rows = [[fmt(v) for v in row] for row in show.to_numpy()]
    table = []
    table.append("| " + " | ".join(headers) + " |")
    table.append("| " + " | ".join(["---"] * len(headers)) + " |")
    for row in rows:
        table.append("| " + " | ".join(row) + " |")
    if len(df) > max_rows:
        table.append(f"\n_仅展示前 {max_rows} 行，共 {len(df)} 行。_")
    return "\n".join(table) + "\n"


def classify_corr_status(corr: float, threshold: float) -> str:
    if not np.isfinite(corr):
        return "missing_or_constant"
    if corr >= threshold:
        return "ok"
    if corr >= 0:
        return "weak"
    return "suspicious_negative"


def build_basic_nwp_correlations(
    frame: pd.DataFrame,
    datetime_col: str,
    target_col: str,
    nwp_cols: list[str],
) -> pd.DataFrame:
    df = ensure_date_slot(frame, datetime_col)
    rows: list[dict[str, Any]] = []

    pair_specs = [
        ("wind_alignment", "wind_speed_100m", WIND_FORECAST_COL, 0.30),
        ("pv_alignment", "effective_ghi", PV_FORECAST_COL, 0.40),
    ]

    for check_name, nwp_col, ref_col, threshold in pair_specs:
        if nwp_col in df.columns and ref_col in df.columns:
            daily = df.groupby("date", as_index=False)[[nwp_col, ref_col]].mean()
            rows.append(
                {
                    "check": check_name,
                    "nwp_col": nwp_col,
                    "reference_col": ref_col,
                    "point_corr": safe_corr(df, nwp_col, ref_col),
                    "daily_mean_corr": safe_corr(daily, nwp_col, ref_col),
                    "expected_min_corr": threshold,
                    "status": classify_corr_status(safe_corr(daily, nwp_col, ref_col), threshold),
                }
            )
        else:
            rows.append(
                {
                    "check": check_name,
                    "nwp_col": nwp_col,
                    "reference_col": ref_col,
                    "point_corr": np.nan,
                    "daily_mean_corr": np.nan,
                    "expected_min_corr": threshold,
                    "status": "missing_column",
                }
            )

    for col in nwp_cols:
        if col in df.columns and target_col in df.columns:
            rows.append(
                {
                    "check": "nwp_vs_price",
                    "nwp_col": col,
                    "reference_col": target_col,
                    "point_corr": safe_corr(df, col, target_col),
                    "daily_mean_corr": safe_corr(
                        df.groupby("date", as_index=False)[[col, target_col]].mean(),
                        col,
                        target_col,
                    ),
                    "expected_min_corr": np.nan,
                    "status": "info",
                }
            )

    return pd.DataFrame(rows)


def build_daily_lag_correlations(
    frame: pd.DataFrame,
    datetime_col: str,
    lag_days: Iterable[int] = range(-3, 4),
) -> pd.DataFrame:
    """
    Shift NWP daily mean by lag_days and correlate it with power forecast daily mean.

    Interpretation:
    - best_lag_days == 0 is expected for correct alignment.
    - best_lag_days != 0 means another day offset explains the reference forecast better.
    """
    df = ensure_date_slot(frame, datetime_col)
    specs = [
        ("wind_speed_100m", WIND_FORECAST_COL, 0.30),
        ("effective_ghi", PV_FORECAST_COL, 0.40),
    ]

    rows: list[dict[str, Any]] = []
    for nwp_col, ref_col, expected_min in specs:
        if nwp_col not in df.columns or ref_col not in df.columns:
            rows.append(
                {
                    "nwp_col": nwp_col,
                    "reference_col": ref_col,
                    "lag_days": np.nan,
                    "daily_corr": np.nan,
                    "abs_daily_corr": np.nan,
                    "expected_min_corr": expected_min,
                    "is_best_lag": False,
                    "status": "missing_column",
                }
            )
            continue

        daily = df.groupby("date", as_index=False)[[nwp_col, ref_col]].mean().sort_values("date")
        tmp_records = []
        for lag in lag_days:
            shifted_col = f"{nwp_col}_shifted"
            shifted = daily.copy()
            shifted[shifted_col] = shifted[nwp_col].shift(int(lag))
            corr = safe_corr(shifted, shifted_col, ref_col)
            tmp_records.append(
                {
                    "nwp_col": nwp_col,
                    "reference_col": ref_col,
                    "lag_days": int(lag),
                    "daily_corr": corr,
                    "abs_daily_corr": abs(corr) if np.isfinite(corr) else np.nan,
                    "expected_min_corr": expected_min,
                }
            )

        tmp = pd.DataFrame(tmp_records)
        if tmp["abs_daily_corr"].notna().any():
            best_idx = int(tmp["abs_daily_corr"].idxmax())
            best_lag = int(tmp.loc[best_idx, "lag_days"])
        else:
            best_idx = -1
            best_lag = 0

        for i, record in enumerate(tmp_records):
            is_best = i == best_idx
            corr = record["daily_corr"]
            status = "best_lag_not_zero" if is_best and best_lag != 0 else "ok" if is_best else "candidate"
            if np.isfinite(corr) and record["lag_days"] == 0 and corr < expected_min:
                status = "lag0_weak"
            rows.append({**record, "is_best_lag": bool(is_best), "status": status})

    return pd.DataFrame(rows)


def build_spatial_signal_report(frame: pd.DataFrame, datetime_col: str) -> pd.DataFrame:
    df = ensure_date_slot(frame, datetime_col)
    rows: list[dict[str, Any]] = []

    families = [
        ("wind", "wind_speed_100m", WIND_FORECAST_COL),
        ("solar", "effective_ghi", PV_FORECAST_COL),
    ]

    for family, pattern, ref_col in families:
        if ref_col not in df.columns:
            continue
        candidate_cols = [c for c in df.columns if pattern.lower() in str(c).lower()]
        for col in sorted(candidate_cols):
            daily = df.groupby("date", as_index=False)[[col, ref_col]].mean()
            rows.append(
                {
                    "family": family,
                    "nwp_col": col,
                    "reference_col": ref_col,
                    "point_corr": safe_corr(df, col, ref_col),
                    "daily_mean_corr": safe_corr(daily, col, ref_col),
                    "mean": float(pd.to_numeric(df[col], errors="coerce").mean()),
                    "std": float(pd.to_numeric(df[col], errors="coerce").std(ddof=0)),
                    "status": "info",
                }
            )

    if not rows:
        return pd.DataFrame(
            columns=["family", "nwp_col", "reference_col", "point_corr", "daily_mean_corr", "mean", "std", "status"]
        )

    out = pd.DataFrame(rows)
    return out.sort_values(["family", "daily_mean_corr"], ascending=[True, False]).reset_index(drop=True)


def build_nan_stats(frame: pd.DataFrame, nwp_cols: list[str]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for col in nwp_cols:
        if col not in frame.columns:
            rows.append(
                {
                    "col": col,
                    "exists": False,
                    "nan_count": np.nan,
                    "nan_ratio": np.nan,
                    "inf_count": np.nan,
                    "unique_count": np.nan,
                    "std": np.nan,
                    "status": "missing_column",
                }
            )
            continue

        values = pd.to_numeric(frame[col], errors="coerce")
        nan_count = int(values.isna().sum())
        inf_count = int(np.isinf(values.dropna()).sum())
        std = float(values.replace([np.inf, -np.inf], np.nan).std(ddof=0))
        status = "ok"
        if nan_count > 0 or inf_count > 0:
            status = "has_nan_or_inf"
        if not np.isfinite(std) or std == 0:
            status = "constant_or_invalid"

        rows.append(
            {
                "col": col,
                "exists": True,
                "nan_count": nan_count,
                "nan_ratio": float(nan_count / max(len(frame), 1)),
                "inf_count": inf_count,
                "unique_count": int(values.nunique(dropna=True)),
                "std": std,
                "status": status,
            }
        )

    return pd.DataFrame(rows)


def consecutive_same_ratio(series: pd.Series) -> float:
    values = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
    if len(values) <= 1:
        return float("nan")
    valid = np.isfinite(values[1:]) & np.isfinite(values[:-1])
    if not valid.any():
        return float("nan")
    return float(np.mean(np.abs(values[1:][valid] - values[:-1][valid]) < 1e-12))


def build_smoothness_stats(
    frame: pd.DataFrame,
    datetime_col: str,
    nwp_cols: list[str],
) -> pd.DataFrame:
    df = ensure_date_slot(frame, datetime_col)
    rows: list[dict[str, Any]] = []
    reference_map = {
        "wind_speed_100m": WIND_FORECAST_COL,
        "effective_ghi": PV_FORECAST_COL,
    }

    for col in nwp_cols:
        if col not in df.columns:
            continue

        daily_groups = df.sort_values(datetime_col).groupby("date", sort=True)
        diff_std_by_day = daily_groups[col].apply(lambda s: pd.to_numeric(s, errors="coerce").diff().std(ddof=0))
        abs_diff_mean_by_day = daily_groups[col].apply(lambda s: pd.to_numeric(s, errors="coerce").diff().abs().mean())
        unique_by_day = daily_groups[col].nunique(dropna=True)
        same_ratio_by_day = daily_groups[col].apply(consecutive_same_ratio)

        ref_col = None
        for key, ref in reference_map.items():
            if key in col and ref in df.columns:
                ref_col = ref
                break

        ref_diff_std_mean = np.nan
        diff_std_ratio_to_ref = np.nan
        if ref_col is not None:
            ref_diff_std_by_day = daily_groups[ref_col].apply(
                lambda s: pd.to_numeric(s, errors="coerce").diff().std(ddof=0)
            )
            ref_diff_std_mean = float(ref_diff_std_by_day.mean())
            nwp_diff_std_mean = float(diff_std_by_day.mean())
            diff_std_ratio_to_ref = float(nwp_diff_std_mean / (abs(ref_diff_std_mean) + 1e-12))

        status = "info"
        if float(unique_by_day.mean()) <= 25:
            status = "hourly_or_repeated_like"
        if np.isfinite(diff_std_ratio_to_ref) and diff_std_ratio_to_ref < 0.15:
            status = "too_smooth_vs_reference"

        rows.append(
            {
                "col": col,
                "mean_unique_values_per_day": float(unique_by_day.mean()),
                "mean_diff1_std_per_day": float(diff_std_by_day.mean()),
                "mean_abs_diff1_per_day": float(abs_diff_mean_by_day.mean()),
                "mean_consecutive_same_ratio": float(same_ratio_by_day.mean()),
                "reference_col": ref_col or "",
                "reference_mean_diff1_std_per_day": ref_diff_std_mean,
                "diff_std_ratio_to_reference": diff_std_ratio_to_ref,
                "status": status,
            }
        )

    return pd.DataFrame(rows)


def build_day_night_ghi_report(frame: pd.DataFrame, datetime_col: str) -> pd.DataFrame:
    df = ensure_date_slot(frame, datetime_col)
    if "effective_ghi" not in df.columns:
        return pd.DataFrame(
            [
                {
                    "col": "effective_ghi",
                    "day_mean": np.nan,
                    "night_mean": np.nan,
                    "day_to_night_ratio": np.nan,
                    "status": "missing_column",
                }
            ]
        )

    day_slots = df[df["slot"].between(24, 72)]
    night_slots = df[(df["slot"] < 8) | (df["slot"] > 88)]
    day_mean = float(day_slots["effective_ghi"].mean())
    night_mean = float(night_slots["effective_ghi"].mean())
    ratio = float(day_mean / (abs(night_mean) + 1e-12))
    status = "ok" if day_mean > night_mean * 5 else "suspicious_night_ghi"
    return pd.DataFrame(
        [
            {
                "col": "effective_ghi",
                "day_mean": day_mean,
                "night_mean": night_mean,
                "day_to_night_ratio": ratio,
                "status": status,
            }
        ]
    )


def compute_oracle_profit_daily(
    frame: pd.DataFrame,
    datetime_col: str,
    target_col: str,
    strategy_params: StrategyParams,
) -> pd.DataFrame:
    df = ensure_date_slot(frame, datetime_col).sort_values(datetime_col)
    rows: list[dict[str, Any]] = []

    for date, group in df.groupby("date", sort=True):
        group = group.sort_values(datetime_col)
        if len(group) != strategy_params.points_per_day:
            rows.append(
                {
                    "date": str(date),
                    "n_points": int(len(group)),
                    "oracle_profit": np.nan,
                    "oracle_predicted_profit": np.nan,
                    "best_charge_start": -1,
                    "best_discharge_start": -1,
                    "status": "incomplete_day",
                }
            )
            continue

        power, predicted_profit, tc, td = optimize_one_day_strategy(
            prices=group[target_col].to_numpy(dtype=float),
            points_per_day=strategy_params.points_per_day,
            charge_window_size=strategy_params.charge_window_size,
            discharge_window_size=strategy_params.discharge_window_size,
            power_abs=strategy_params.power_abs,
            min_predicted_profit=0.0,
        )
        profit = float(np.sum(group[target_col].to_numpy(dtype=float) * power))
        rows.append(
            {
                "date": str(date),
                "n_points": int(len(group)),
                "oracle_profit": profit,
                "oracle_predicted_profit": float(predicted_profit),
                "best_charge_start": int(tc),
                "best_discharge_start": int(td),
                "status": "ok",
            }
        )

    return pd.DataFrame(rows)


def compute_daily_profit_from_pred(
    prediction_frame: pd.DataFrame,
    datetime_col: str,
    target_col: str,
    prediction_col: str,
    threshold: float,
    strategy_params: StrategyParams,
) -> pd.DataFrame:
    df = ensure_date_slot(prediction_frame, datetime_col).sort_values(datetime_col)
    rows: list[dict[str, Any]] = []

    for date, group in df.groupby("date", sort=True):
        group = group.sort_values(datetime_col)
        if len(group) != strategy_params.points_per_day:
            continue

        power, predicted_profit, tc, td = optimize_one_day_strategy(
            prices=group[prediction_col].to_numpy(dtype=float),
            points_per_day=strategy_params.points_per_day,
            charge_window_size=strategy_params.charge_window_size,
            discharge_window_size=strategy_params.discharge_window_size,
            power_abs=strategy_params.power_abs,
            min_predicted_profit=float(threshold),
        )
        actual_profit = float(np.sum(group[target_col].to_numpy(dtype=float) * power))
        rows.append(
            {
                "date": str(date),
                "actual_profit": actual_profit,
                "predicted_profit": float(predicted_profit),
                "best_charge_start": int(tc),
                "best_discharge_start": int(td),
                "traded": bool(np.any(power != 0)),
            }
        )

    return pd.DataFrame(rows)


def evaluate_feature_sets(
    config: Any,
    dataset: Any,
    nwp_feature_cols: list[str],
    strategy_params: StrategyParams,
) -> pd.DataFrame:
    register_builtin_models()

    datetime_col = dataset.datetime_col
    target_col = dataset.target_col
    prediction_col = getattr(config.backtest, "prediction_col", "y_pred")

    all_feature_cols = list(dataset.feature_cols)
    without_nwp_cols = [c for c in all_feature_cols if c not in set(nwp_feature_cols)]

    feature_sets: dict[str, list[str]] = {"current_all_features": all_feature_cols}
    if nwp_feature_cols and len(without_nwp_cols) < len(all_feature_cols):
        feature_sets["without_nwp_features"] = without_nwp_cols

    records: list[dict[str, Any]] = []

    for model_cfg in config.models:
        if not getattr(model_cfg, "enabled", False):
            continue

        params = namespace_to_dict(getattr(model_cfg, "params", {})) or {}
        class_key = model_cfg.class_key
        base_name = model_cfg.name

        for feature_set_name, cols in feature_sets.items():
            model_name = f"{base_name}__{feature_set_name}"
            try:
                model = ModelRegistry.create(key=class_key, name=model_name, params=params)
                X_train = dataset.X_train[cols]
                X_valid = dataset.X_valid[cols]

                model.fit(X_train, dataset.y_train)
                train_pred = model.predict(X_train)
                valid_pred = model.predict(X_valid)

                train_pred_arr = np.asarray(train_pred, dtype=float)
                valid_pred_arr = np.asarray(valid_pred, dtype=float)

                pred_frame = dataset.valid_meta.copy()
                pred_frame[prediction_col] = valid_pred_arr
                if target_col not in pred_frame.columns:
                    pred_frame[target_col] = np.asarray(dataset.y_valid, dtype=float)

                best_threshold, threshold_result = search_best_threshold(
                    prediction_frame=pred_frame,
                    datetime_col=datetime_col,
                    target_col=target_col,
                    prediction_col=prediction_col,
                    points_per_day=strategy_params.points_per_day,
                    charge_window_size=strategy_params.charge_window_size,
                    discharge_window_size=strategy_params.discharge_window_size,
                    power_abs=strategy_params.power_abs,
                )
                best_row = threshold_result.iloc[0].to_dict()

                records.append(
                    {
                        "model_name": base_name,
                        "class_key": class_key,
                        "feature_set": feature_set_name,
                        "n_features": int(len(cols)),
                        "n_nwp_features_removed": int(len(all_feature_cols) - len(cols)),
                        "train_rmse": rmse(dataset.y_train, train_pred_arr),
                        "valid_rmse": rmse(dataset.y_valid, valid_pred_arr),
                        "rmse_gap_valid_minus_train": rmse(dataset.y_valid, valid_pred_arr)
                        - rmse(dataset.y_train, train_pred_arr),
                        "valid_mae": mae(dataset.y_valid, valid_pred_arr),
                        "best_threshold": float(best_threshold),
                        "mean_daily_profit": float(best_row.get("mean_daily_profit", np.nan)),
                        "total_profit": float(best_row.get("total_profit", np.nan)),
                        "trade_days": int(best_row.get("trade_days", 0)),
                        "total_days": int(best_row.get("total_days", 0)),
                        "status": "ok",
                        "error": "",
                    }
                )
            except Exception as exc:  # keep the report alive even if one model fails
                records.append(
                    {
                        "model_name": base_name,
                        "class_key": class_key,
                        "feature_set": feature_set_name,
                        "n_features": int(len(cols)),
                        "n_nwp_features_removed": int(len(all_feature_cols) - len(cols)),
                        "train_rmse": np.nan,
                        "valid_rmse": np.nan,
                        "rmse_gap_valid_minus_train": np.nan,
                        "valid_mae": np.nan,
                        "best_threshold": np.nan,
                        "mean_daily_profit": np.nan,
                        "total_profit": np.nan,
                        "trade_days": 0,
                        "total_days": 0,
                        "status": "error",
                        "error": repr(exc),
                    }
                )

    if not records:
        return pd.DataFrame()

    out = pd.DataFrame(records)
    return out.sort_values(["feature_set", "mean_daily_profit"], ascending=[True, False]).reset_index(drop=True)


def add_interpretation_flags(
    basic_corr: pd.DataFrame,
    lag_corr: pd.DataFrame,
    nan_stats: pd.DataFrame,
    smoothness: pd.DataFrame,
    day_night_ghi: pd.DataFrame,
    ablation_report: pd.DataFrame,
    oracle_daily: pd.DataFrame,
) -> list[str]:
    flags: list[str] = []

    if basic_corr.empty or (basic_corr["status"] == "missing_column").all():
        flags.append("未在当前 DataPipeline 输出中检测到核心 NWP 列；若你已经写了 NWP 解析模块，优先检查 FeatureEngineer 是否真正把这些列加入 train_frame / valid_frame / feature_cols。")

    lag_best = lag_corr[lag_corr.get("is_best_lag", False) == True] if not lag_corr.empty else pd.DataFrame()
    for _, row in lag_best.iterrows():
        lag = row.get("lag_days")
        col = row.get("nwp_col")
        corr = row.get("daily_corr")
        if pd.notna(lag) and int(lag) != 0:
            flags.append(f"{col} 的日均相关性在 lag_days={int(lag)} 时最强（corr={corr:.3f}），存在发布日/目标日错位风险。")

    for _, row in basic_corr.iterrows():
        if row.get("check") in {"wind_alignment", "pv_alignment"} and row.get("status") in {"weak", "suspicious_negative"}:
            flags.append(
                f"{row.get('nwp_col')} 与 {row.get('reference_col')} 的日均相关性偏弱（corr={row.get('daily_mean_corr'):.3f}），气象对齐或聚合方式需要复核。"
            )

    if not nan_stats.empty:
        bad_nan = nan_stats[nan_stats["status"].isin(["has_nan_or_inf", "constant_or_invalid"])]
        if len(bad_nan) > 0:
            flags.append(f"检测到 {len(bad_nan)} 个 NWP 列存在 NaN/Inf 或常量问题；这些列可能被 median 填充掩盖，但会伤害模型泛化。")

    if not smoothness.empty:
        too_smooth = smoothness[smoothness["status"].isin(["too_smooth_vs_reference", "hourly_or_repeated_like"])]
        if len(too_smooth) > 0:
            cols = ", ".join(too_smooth["col"].head(5).astype(str).tolist())
            flags.append(f"部分 NWP 列呈现过强平滑或小时级重复特征：{cols}；风速类变量尤其需要谨慎处理插值。")

    if not day_night_ghi.empty:
        row = day_night_ghi.iloc[0]
        if row.get("status") == "suspicious_night_ghi":
            flags.append(f"effective_ghi 白天/夜间均值比例异常（day={row.get('day_mean'):.3f}, night={row.get('night_mean'):.3f}），需要检查辐照插值或单位转换。")

    if not ablation_report.empty and "without_nwp_features" in set(ablation_report["feature_set"]):
        best_current = ablation_report[ablation_report["feature_set"] == "current_all_features"].sort_values(
            "mean_daily_profit", ascending=False
        ).head(1)
        best_without = ablation_report[ablation_report["feature_set"] == "without_nwp_features"].sort_values(
            "mean_daily_profit", ascending=False
        ).head(1)
        if len(best_current) and len(best_without):
            cur_profit = float(best_current.iloc[0]["mean_daily_profit"])
            wo_profit = float(best_without.iloc[0]["mean_daily_profit"])
            delta = cur_profit - wo_profit
            if delta < -100:
                flags.append(f"移除 NWP 后验证收益反而提高 {abs(delta):.1f}，当前气象特征很可能引入噪声、错位或过拟合。")
            elif delta > 100:
                flags.append(f"保留 NWP 后验证收益提高 {delta:.1f}，气象特征可能有效，但仍需结合 lag 和 NaN 检查确认不是泄漏/错位。")
            else:
                flags.append(f"保留/移除 NWP 的收益差异较小（delta={delta:.1f}），短期内优先级可能低于策略层优化。")

    oracle_mean = float(oracle_daily.loc[oracle_daily["status"] == "ok", "oracle_profit"].mean()) if len(oracle_daily) else np.nan
    if np.isfinite(oracle_mean) and oracle_mean > 0 and not ablation_report.empty:
        best_profit = float(ablation_report["mean_daily_profit"].max())
        ratio = best_profit / oracle_mean
        if ratio < 0.50:
            flags.append(f"当前最佳验证收益 / oracle 上界 = {ratio:.1%}，策略选窗口能力仍是主要瓶颈，优先做不交易分类、窗口 rerank 或 pairwise ranking。")
        elif ratio > 0.70:
            flags.append(f"当前最佳验证收益 / oracle 上界 = {ratio:.1%}，策略层相对接近上界，继续提高价格/窗口预测精度更有价值。")
        else:
            flags.append(f"当前最佳验证收益 / oracle 上界 = {ratio:.1%}，策略层和预测层都有优化空间，建议先修复 NWP 对齐后再做窗口策略。")

    if not flags:
        flags.append("未发现明显异常；建议结合线上提交分数继续做消融验证。")

    return flags


def write_markdown_report(
    path: Path,
    summary: ReportSummary,
    basic_corr: pd.DataFrame,
    lag_corr: pd.DataFrame,
    spatial_report: pd.DataFrame,
    nan_stats: pd.DataFrame,
    smoothness: pd.DataFrame,
    day_night_ghi: pd.DataFrame,
    ablation_report: pd.DataFrame,
    oracle_daily: pd.DataFrame,
    flags: list[str],
    output_files: dict[str, str],
) -> None:
    oracle_ok = oracle_daily[oracle_daily["status"] == "ok"] if len(oracle_daily) else pd.DataFrame()
    oracle_mean = float(oracle_ok["oracle_profit"].mean()) if len(oracle_ok) else np.nan
    oracle_p50 = float(oracle_ok["oracle_profit"].median()) if len(oracle_ok) else np.nan

    md: list[str] = []
    md.append("# NWP 特征接入诊断报告\n")
    md.append(f"生成时间：`{summary.generated_at}`\n")

    md.append("## 1. 数据与特征概览\n")
    md.append(
        f"- 训练集：{summary.train_rows} 行 / {summary.train_days} 天\n"
        f"- 验证集：{summary.valid_rows} 行 / {summary.valid_days} 天\n"
        f"- 当前模型特征数：{summary.feature_count}\n"
        f"- feature_cols 中检测到的 NWP-like 特征数：{summary.detected_nwp_feature_count}\n"
        f"- train_frame/valid_frame 中检测到的 NWP-like 列数：{summary.detected_nwp_frame_count}\n"
    )

    md.append("## 2. 核心结论\n")
    for flag in flags:
        md.append(f"- {flag}\n")
    md.append(f"\n**建议动作**：{summary.recommendation}\n")

    md.append("## 3. 日期对齐与核心相关性检查\n")
    md.append(markdown_table(basic_corr, max_rows=30))

    md.append("## 4. 日级 lag 检查\n")
    md.append("`lag_days=0` 最理想；如果非 0 的 lag 相关性最强，优先检查 NWP 文件名日期、发布日、预报目标日之间的映射。\n\n")
    md.append(markdown_table(lag_corr, max_rows=50))

    md.append("## 5. 空间聚合信号检查\n")
    md.append("如果 `wind_speed_100m_mean` 一类列与风电预测相关性明显低于 max/p90/std 等列，说明简单全区域 mean 可能稀释了有效信号。\n\n")
    md.append(markdown_table(spatial_report, max_rows=40))

    md.append("## 6. NaN / Inf / 常量列检查\n")
    md.append(markdown_table(nan_stats, max_rows=60))

    md.append("## 7. 时间分辨率和平滑度检查\n")
    md.append("`mean_unique_values_per_day <= 25` 或 `diff_std_ratio_to_reference` 很低，通常意味着小时级插值/重复值较明显。\n\n")
    md.append(markdown_table(smoothness, max_rows=60))

    md.append("## 8. 辐照白天/夜间合理性\n")
    md.append(markdown_table(day_night_ghi, max_rows=10))

    md.append("## 9. 当前特征 vs 移除 NWP 特征的模型消融\n")
    if len(ablation_report) == 0:
        md.append("未运行模型消融，或没有可用模型结果。\n")
    else:
        md.append(markdown_table(ablation_report.sort_values("mean_daily_profit", ascending=False), max_rows=50))

    md.append("## 10. Oracle 上界与策略瓶颈判断\n")
    md.append(f"- Oracle mean daily profit：{oracle_mean:.4f}\n")
    md.append(f"- Oracle median daily profit：{oracle_p50:.4f}\n")
    if summary.best_strategy_to_oracle_ratio is not None:
        md.append(f"- 当前最佳策略 / Oracle：{summary.best_strategy_to_oracle_ratio:.2%}\n")
    md.append("\n")

    md.append("## 11. 输出文件\n")
    for name, file_path in output_files.items():
        md.append(f"- `{name}`: `{file_path}`\n")

    path.write_text("".join(md), encoding="utf-8")


def choose_recommendation(flags: list[str], ratio: float | None, ablation_report: pd.DataFrame) -> str:
    text = " ".join(flags)
    if "错位" in text or "lag_days" in text:
        return "优先修复 NWP 发布日/目标日对齐；修复前不要把气象特征纳入主提交模型。"
    if "移除 NWP 后验证收益反而提高" in text:
        return "短期主提交建议关闭 NWP 特征；另开分支逐项修复日期对齐、空间聚合和插值。"
    if ratio is not None and ratio < 0.50:
        return "优先转向策略层：不交易分类、窗口 rerank、pairwise ranking，比继续堆气象特征更可预期。"
    if ratio is not None and ratio > 0.70:
        return "策略层已较接近上界，继续优化预测模型和 NWP 特征质量。"
    if not ablation_report.empty and "without_nwp_features" not in set(ablation_report["feature_set"]):
        return "当前报告没有形成 NWP 消融对照；先确认 FeatureEngineer.get_model_features() 是否包含 NWP 列。"
    return "先修复诊断中标红的问题，再做一次 with/without NWP 线上或离线消融。"


def main() -> None:
    print("=" * 90)
    print("NWP Integration Diagnostic Report")
    print("=" * 90)

    config = load_config(CONFIG_PATH)
    datetime_col = config.data.datetime_col
    target_col = config.data.target_col
    strategy_params = get_strategy_params(config)

    register_builtin_models()
    data_pipeline = DataPipeline(config)

    print("[1/7] 构建当前训练/验证数据集...")
    dataset = data_pipeline.build_validation_dataset()

    full_frame = combine_dataset_frames(dataset)
    full_frame = ensure_date_slot(full_frame, datetime_col)
    valid_frame = ensure_date_slot(dataset.valid_frame, datetime_col)

    nwp_frame_cols = detect_nwp_cols(full_frame.columns)
    nwp_feature_cols = detect_nwp_cols(dataset.feature_cols)
    nwp_cols_for_data_checks = sorted(set(EXPECTED_NWP_COLS) | set(nwp_frame_cols))

    print(f"      feature_cols: {len(dataset.feature_cols)}")
    print(f"      detected NWP-like feature cols: {len(nwp_feature_cols)}")
    print(f"      detected NWP-like frame cols: {len(nwp_frame_cols)}")

    print("[2/7] 执行 NWP 基础相关性和日期对齐检查...")
    basic_corr = build_basic_nwp_correlations(
        frame=full_frame,
        datetime_col=datetime_col,
        target_col=target_col,
        nwp_cols=nwp_cols_for_data_checks,
    )
    lag_corr = build_daily_lag_correlations(full_frame, datetime_col=datetime_col)
    spatial_report = build_spatial_signal_report(full_frame, datetime_col=datetime_col)

    print("[3/7] 执行 NaN、平滑度、白天/夜间辐照检查...")
    nan_stats = build_nan_stats(full_frame, nwp_cols_for_data_checks)
    smoothness = build_smoothness_stats(full_frame, datetime_col=datetime_col, nwp_cols=nwp_cols_for_data_checks)
    day_night_ghi = build_day_night_ghi_report(full_frame, datetime_col=datetime_col)

    print("[4/7] 计算验证集 oracle 收益上界...")
    oracle_daily = compute_oracle_profit_daily(
        frame=valid_frame,
        datetime_col=datetime_col,
        target_col=target_col,
        strategy_params=strategy_params,
    )

    print("[5/7] 执行模型消融：当前全部特征 vs 移除 NWP-like 特征...")
    if RUN_MODEL_ABLATION:
        ablation_report = evaluate_feature_sets(
            config=config,
            dataset=dataset,
            nwp_feature_cols=nwp_feature_cols,
            strategy_params=strategy_params,
        )
    else:
        ablation_report = pd.DataFrame()

    print("[6/7] 导出 CSV / JSON / Markdown 报告...")
    output_files = {
        "basic_correlations": str(write_csv(basic_corr, "nwp_basic_correlations.csv")),
        "daily_lag_correlations": str(write_csv(lag_corr, "nwp_daily_lag_correlations.csv")),
        "spatial_signal_report": str(write_csv(spatial_report, "nwp_spatial_signal_report.csv")),
        "nan_stats": str(write_csv(nan_stats, "nwp_nan_stats.csv")),
        "smoothness_stats": str(write_csv(smoothness, "nwp_smoothness_stats.csv")),
        "day_night_ghi": str(write_csv(day_night_ghi, "nwp_day_night_ghi_report.csv")),
        "oracle_daily": str(write_csv(oracle_daily, "oracle_profit_daily.csv")),
    }

    if len(ablation_report) > 0:
        output_files["model_ablation"] = str(
            write_csv(ablation_report, "nwp_feature_ablation_model_report.csv")
        )

    flags = add_interpretation_flags(
        basic_corr=basic_corr,
        lag_corr=lag_corr,
        nan_stats=nan_stats,
        smoothness=smoothness,
        day_night_ghi=day_night_ghi,
        ablation_report=ablation_report,
        oracle_daily=oracle_daily,
    )

    best_current_model = None
    best_current_profit = None
    best_without_model = None
    best_without_profit = None
    best_ratio = None

    if len(ablation_report) > 0:
        ok = ablation_report[ablation_report["status"] == "ok"].copy()
        if len(ok) > 0:
            current = ok[ok["feature_set"] == "current_all_features"].sort_values(
                "mean_daily_profit", ascending=False
            )
            without = ok[ok["feature_set"] == "without_nwp_features"].sort_values(
                "mean_daily_profit", ascending=False
            )
            if len(current) > 0:
                best_current_model = str(current.iloc[0]["model_name"])
                best_current_profit = float(current.iloc[0]["mean_daily_profit"])
            if len(without) > 0:
                best_without_model = str(without.iloc[0]["model_name"])
                best_without_profit = float(without.iloc[0]["mean_daily_profit"])

            oracle_ok = oracle_daily[oracle_daily["status"] == "ok"]
            oracle_mean = float(oracle_ok["oracle_profit"].mean()) if len(oracle_ok) else np.nan
            if np.isfinite(oracle_mean) and oracle_mean > 0:
                best_profit = float(ok["mean_daily_profit"].max())
                best_ratio = best_profit / oracle_mean
    else:
        oracle_ok = oracle_daily[oracle_daily["status"] == "ok"]
        oracle_mean = float(oracle_ok["oracle_profit"].mean()) if len(oracle_ok) else np.nan

    recommendation = choose_recommendation(flags, best_ratio, ablation_report)

    summary = ReportSummary(
        generated_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        train_rows=int(len(dataset.train_frame)),
        valid_rows=int(len(dataset.valid_frame)),
        train_days=int(ensure_date_slot(dataset.train_frame, datetime_col)["date"].nunique()),
        valid_days=int(ensure_date_slot(dataset.valid_frame, datetime_col)["date"].nunique()),
        feature_count=int(len(dataset.feature_cols)),
        detected_nwp_feature_count=int(len(nwp_feature_cols)),
        detected_nwp_frame_count=int(len(nwp_frame_cols)),
        best_current_model=best_current_model,
        best_current_val_profit=best_current_profit,
        best_without_nwp_model=best_without_model,
        best_without_nwp_val_profit=best_without_profit,
        oracle_mean_daily_profit=float(oracle_mean) if np.isfinite(oracle_mean) else np.nan,
        best_strategy_to_oracle_ratio=float(best_ratio) if best_ratio is not None else None,
        recommendation=recommendation,
    )

    summary_path = REPORT_DIR / "nwp_diagnostic_summary.json"
    summary_path.write_text(
        json.dumps(asdict(summary), ensure_ascii=False, indent=2, allow_nan=True),
        encoding="utf-8",
    )
    output_files["summary_json"] = str(summary_path)

    report_path = REPORT_DIR / "nwp_integration_diagnostic_report.md"
    write_markdown_report(
        path=report_path,
        summary=summary,
        basic_corr=basic_corr,
        lag_corr=lag_corr,
        spatial_report=spatial_report,
        nan_stats=nan_stats,
        smoothness=smoothness,
        day_night_ghi=day_night_ghi,
        ablation_report=ablation_report,
        oracle_daily=oracle_daily,
        flags=flags,
        output_files=output_files,
    )
    output_files["markdown_report"] = str(report_path)

    print("[7/7] 诊断完成。")
    print("- Markdown report:", report_path)
    print("- Summary JSON    :", summary_path)
    print("\n核心建议：", recommendation)
    print("\n关键发现：")
    for flag in flags[:8]:
        print("-", flag)


if __name__ == "__main__":
    main()
