from __future__ import annotations

"""
Interval-based ML regression + arbitrage strategy.

Core idea:
- GBR strong still predicts a price curve, but the predicted price is treated only as a weak ranking signal.
- The actual dispatch is based on interval-level low/high confidence:
  predicted price rank + historical price profile + bidding-space market logic + optional NWP physical proxies.
- The strategy scans multiple 8-slot low-price and high-price intervals, scores interval pairs, and trades only
  when interval confidence and score pass thresholds learned on validation.

Run:
    python run_interval_arbitrage.py

Outputs:
    outputs/submissions/output.csv
    outputs/predictions/predicted_price.csv
    outputs/reports/model_metrics.csv
    outputs/reports/interval_threshold_search.csv
    outputs/reports/valid_daily_interval_signal.csv
    outputs/reports/test_daily_interval_signal.csv
    outputs/reports/final_selection.json
"""

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error


CONFIG_CANDIDATES = [Path("config_interval_arbitrage.yaml"), Path("config.yaml")]


# =============================
# Basic utilities
# =============================


def find_config_path() -> Path:
    here = Path(__file__).resolve().parent
    candidates = []
    for p in CONFIG_CANDIDATES:
        candidates.append(Path.cwd() / p)
        candidates.append(here / p)
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError("Cannot find config_interval_arbitrage.yaml or config.yaml")


def load_config() -> dict[str, Any]:
    path = find_config_path()
    with path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["__config_path__"] = str(path)
    return cfg


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def get_nested(d: dict[str, Any], keys: list[str], default: Any = None) -> Any:
    cur: Any = d
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur


def safe_div(a, b, eps: float = 1e-6):
    return a / (np.abs(b) + eps)


def minmax_01(x: np.ndarray, invert: bool = False) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    out = np.full(len(x), 0.5, dtype=float)
    finite = np.isfinite(x)
    if finite.sum() == 0:
        return out
    lo = float(np.nanmin(x[finite]))
    hi = float(np.nanmax(x[finite]))
    if hi - lo < 1e-9:
        out[finite] = 0.5
    else:
        out[finite] = (x[finite] - lo) / (hi - lo)
    if invert:
        out = 1.0 - out
    return np.clip(out, 0.0, 1.0)


def rolling_window_sum(values: np.ndarray, window_size: int) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    cs = np.concatenate([[0.0], np.cumsum(values)])
    return cs[window_size:] - cs[:-window_size]


# =============================
# Data loading and feature engineering
# =============================


def load_data(cfg: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    paths = cfg["paths"]
    datetime_col = cfg["data"].get("datetime_col", "times")
    target_col = cfg["data"].get("target_col", "A")

    train_x = pd.read_csv(paths["train_features_path"])
    train_y = pd.read_csv(paths["train_labels_path"])
    test_x = pd.read_csv(paths["test_features_path"])

    train = pd.merge(train_x, train_y, on=datetime_col, how="inner")
    train[datetime_col] = pd.to_datetime(train[datetime_col])
    test_x[datetime_col] = pd.to_datetime(test_x[datetime_col])
    train = train.sort_values(datetime_col).drop_duplicates(datetime_col, keep="last").reset_index(drop=True)
    test_x = test_x.sort_values(datetime_col).drop_duplicates(datetime_col, keep="last").reset_index(drop=True)

    if target_col not in train.columns:
        raise KeyError(f"Training target column not found: {target_col}")
    return train, test_x


def add_time_features(df: pd.DataFrame, datetime_col: str) -> pd.DataFrame:
    out = df.copy()
    ts = pd.to_datetime(out[datetime_col])
    out["hour"] = ts.dt.hour
    out["minute"] = ts.dt.minute
    out["dayofweek"] = ts.dt.dayofweek
    out["month"] = ts.dt.month
    out["day"] = ts.dt.day
    out["is_weekend"] = (out["dayofweek"] >= 5).astype(int)
    out["slot"] = out["hour"] * 4 + out["minute"] // 15
    out["slot_sin"] = np.sin(2 * np.pi * out["slot"] / 96.0)
    out["slot_cos"] = np.cos(2 * np.pi * out["slot"] / 96.0)
    out["dow_sin"] = np.sin(2 * np.pi * out["dayofweek"] / 7.0)
    out["dow_cos"] = np.cos(2 * np.pi * out["dayofweek"] / 7.0)
    out["month_sin"] = np.sin(2 * np.pi * out["month"] / 12.0)
    out["month_cos"] = np.cos(2 * np.pi * out["month"] / 12.0)
    out["is_morning_peak"] = out["hour"].between(7, 10).astype(int)
    out["is_evening_peak"] = out["hour"].between(17, 21).astype(int)
    out["is_peak_hour"] = ((out["is_morning_peak"] == 1) | (out["is_evening_peak"] == 1)).astype(int)
    return out


def add_market_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    load = pd.to_numeric(out["系统负荷预测值"], errors="coerce")
    wind_solar = pd.to_numeric(out["风光总加预测值"], errors="coerce")
    tie = pd.to_numeric(out["联络线预测值"], errors="coerce")
    wind = pd.to_numeric(out["风电预测值"], errors="coerce")
    pv = pd.to_numeric(out["光伏预测值"], errors="coerce")
    hydro = pd.to_numeric(out["水电预测值"], errors="coerce")
    non_market = pd.to_numeric(out["非市场化机组预测值"], errors="coerce")

    out["net_load_pred"] = load - wind_solar
    out["wind_pv_consistency_gap"] = wind_solar - wind - pv

    # Core market logic from the user document.
    out["bidding_space"] = load - wind_solar - hydro + tie - non_market
    out["bidding_space_ratio"] = safe_div(out["bidding_space"], load)
    out["zero_marginal_supply"] = wind_solar + hydro + non_market
    out["zero_marginal_ratio"] = safe_div(out["zero_marginal_supply"], load)
    out["thermal_need_ratio"] = safe_div(out["bidding_space"], load)
    out["renewable_surplus_score"] = out["zero_marginal_supply"] - load
    out["renewable_ratio"] = safe_div(wind_solar, load)
    out["wind_ratio_in_renewable"] = safe_div(wind, wind_solar)
    out["pv_ratio_in_renewable"] = safe_div(pv, wind_solar)
    out["tie_load_ratio"] = safe_div(tie, load)
    out["hydro_load_ratio"] = safe_div(hydro, load)
    out["non_market_load_ratio"] = safe_div(non_market, load)
    out["tie_pressure"] = safe_div(tie, np.abs(out["bidding_space"]) + 1.0)
    return out


def add_intraday_features(df: pd.DataFrame, datetime_col: str, cols: list[str]) -> pd.DataFrame:
    out = df.copy()
    out["date_tmp"] = pd.to_datetime(out[datetime_col]).dt.date
    for col in cols:
        if col not in out.columns:
            continue
        grp = out.groupby("date_tmp")[col]
        mean = grp.transform("mean")
        std = grp.transform("std").replace(0, np.nan)
        mn = grp.transform("min")
        mx = grp.transform("max")
        out[f"{col}_daily_z"] = (out[col] - mean) / (std + 1e-6)
        out[f"{col}_daily_rank_pct"] = grp.rank(pct=True)
        out[f"{col}_daily_range_pos"] = (out[col] - mn) / (mx - mn + 1e-6)
        desc = grp.rank(method="first", ascending=False)
        asc = grp.rank(method="first", ascending=True)
        out[f"{col}_is_daily_top8"] = (desc <= 8).astype(int)
        out[f"{col}_is_daily_bottom8"] = (asc <= 8).astype(int)
        out[f"{col}_diff4"] = grp.diff(4).fillna(0.0)
        out[f"{col}_diff8"] = grp.diff(8).fillna(0.0)
    return out.drop(columns=["date_tmp"])


def add_lag_features(df: pd.DataFrame, cols: list[str], lag: int = 96) -> pd.DataFrame:
    out = df.copy()
    for col in cols:
        if col not in out.columns:
            continue
        s = pd.to_numeric(out[col], errors="coerce")
        out[f"{col}_lag{lag}"] = s.shift(lag)
        out[f"{col}_rollmean{lag}"] = s.shift(1).rolling(lag, min_periods=1).mean()
        out[f"{col}_rollstd{lag}"] = s.shift(1).rolling(lag, min_periods=1).std(ddof=0)
    return out


def load_nwp_bundle(cfg: dict[str, Any]) -> dict[str, pd.DataFrame | None]:
    bundle: dict[str, pd.DataFrame | None] = {"slot": None, "day": None}
    if not bool(get_nested(cfg, ["features", "use_weather"], False)):
        return bundle

    slot_path = str(get_nested(cfg, ["paths", "nwp_slot_cache_parquet"], "") or "").strip()
    day_path = str(get_nested(cfg, ["paths", "nwp_day_cache_parquet"], "") or "").strip()

    if bool(get_nested(cfg, ["features", "use_nwp_slot_cache"], True)) and slot_path and Path(slot_path).exists():
        slot = pd.read_parquet(slot_path)
        if "date" in slot.columns:
            slot["date"] = pd.to_datetime(slot["date"]).dt.date
        bundle["slot"] = slot

    if bool(get_nested(cfg, ["features", "use_nwp_day_cache"], True)) and day_path and Path(day_path).exists():
        day = pd.read_parquet(day_path).reset_index()
        if "date" not in day.columns:
            day = day.rename(columns={day.columns[0]: "date"})
        day["date"] = pd.to_datetime(day["date"]).dt.date
        bundle["day"] = day
    return bundle


def merge_nwp_features(df: pd.DataFrame, cfg: dict[str, Any], nwp_bundle: dict[str, pd.DataFrame | None]) -> pd.DataFrame:
    if not bool(get_nested(cfg, ["features", "use_weather"], False)):
        return df
    datetime_col = cfg["data"].get("datetime_col", "times")
    out = df.copy()
    out["date"] = pd.to_datetime(out[datetime_col]).dt.date

    if nwp_bundle.get("slot") is not None:
        slot = nwp_bundle["slot"]
        if "date" in slot.columns and "slot" in slot.columns:
            out = out.merge(slot, on=["date", "slot"], how="left")
    if nwp_bundle.get("day") is not None:
        day = nwp_bundle["day"]
        if "date" in day.columns:
            out = out.merge(day, on="date", how="left")

    new_cols = [c for c in out.columns if c not in df.columns and c != "date"]
    out["nwp_missing_flag"] = 0
    if new_cols:
        out["nwp_missing_flag"] = out[new_cols].isna().all(axis=1).astype(int)
    return out.drop(columns=["date"])


def add_weather_physical_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    eps = 1e-6

    # Slot/day NWP cache may already contain physical proxy names. This function is defensive and only creates
    # features when required source columns are present.
    if "u100" in out.columns and "v100" in out.columns:
        u = pd.to_numeric(out["u100"], errors="coerce")
        v = pd.to_numeric(out["v100"], errors="coerce")
        speed = np.sqrt(u * u + v * v)
        out["wind_speed_100m"] = speed
        out["wind_dir_sin"] = safe_div(v, speed)
        out["wind_dir_cos"] = safe_div(u, speed)
        out["wind_power_proxy"] = np.minimum(speed, 15.0) ** 3
        out["high_wind_cutoff_flag"] = (speed >= 20.0).astype(int)

    if "t2m" in out.columns and "t2m_celsius" not in out.columns:
        out["t2m_celsius"] = pd.to_numeric(out["t2m"], errors="coerce") - 273.15

    if "t2m_celsius" in out.columns:
        temp = pd.to_numeric(out["t2m_celsius"], errors="coerce")
        out["cooling_degree"] = np.maximum(temp - 22.0, 0.0)
        out["heating_degree"] = np.maximum(10.0 - temp, 0.0)
        out["temperature_stress"] = out["cooling_degree"] + out["heating_degree"]
        if "系统负荷预测值" in out.columns:
            out["load_x_temperature_stress"] = out["系统负荷预测值"] * out["temperature_stress"]
        if "bidding_space" in out.columns:
            out["bidding_space_x_temperature_stress"] = out["bidding_space"] * out["temperature_stress"]

    if "ghi" in out.columns and "tcc" in out.columns:
        ghi = pd.to_numeric(out["ghi"], errors="coerce")
        tcc = pd.to_numeric(out["tcc"], errors="coerce").clip(0.0, 1.0)
        out["effective_ghi"] = ghi * (1.0 - tcc)
        out["is_night_like"] = (ghi <= 5.0).astype(int)
        out["cloudy_high_ghi_conflict"] = ((ghi > ghi.quantile(0.70)) & (tcc > 0.70)).astype(int)

    # Common names from earlier NWP caches.
    if "effective_ghi" in out.columns and "光伏预测值" in out.columns:
        out["effective_ghi_x_pv_pred"] = out["effective_ghi"] * out["光伏预测值"]
        out["pv_weather_boundary"] = safe_div(out["effective_ghi"], out["光伏预测值"])
    if "tcc_mean" in out.columns and "光伏预测值" in out.columns:
        out["cloud_x_pv_pred"] = out["tcc_mean"].clip(0.0, 1.0) * out["光伏预测值"]
    if "wind_speed_100m" in out.columns and "风电预测值" in out.columns:
        out["wind_speed_x_wind_pred"] = out["wind_speed_100m"] * out["风电预测值"]
    if "wind_power_proxy" in out.columns and "风电预测值" in out.columns:
        out["wind_proxy_x_wind_pred"] = out["wind_power_proxy"] * out["风电预测值"]
    if "wind_power_proxy" in out.columns and "effective_ghi" in out.columns:
        out["renewable_weather_shape"] = out["wind_power_proxy"] + out["effective_ghi"]
    if "renewable_weather_shape" in out.columns and "系统负荷预测值" in out.columns:
        out["weather_netload_pressure"] = safe_div(out["系统负荷预测值"], out["renewable_weather_shape"] + 1.0)
        out["renewable_penetration_weather"] = safe_div(out["renewable_weather_shape"], out["系统负荷预测值"])

    return out


def fit_price_profile(train_df: pd.DataFrame, datetime_col: str, target_col: str) -> dict[str, Any]:
    df = train_df.copy()
    price = pd.to_numeric(df[target_col], errors="coerce")
    df[datetime_col] = pd.to_datetime(df[datetime_col])
    return {
        "global_median": float(price.median()),
        "slot_median": df.groupby("slot")[target_col].median().to_dict(),
        "dow_slot_median": df.groupby(["dayofweek", "slot"])[target_col].median().to_dict(),
        "month_slot_median": df.groupby(["month", "slot"])[target_col].median().to_dict(),
    }


def apply_price_profile(df: pd.DataFrame, profile: dict[str, Any]) -> pd.DataFrame:
    out = df.copy()
    gm = profile["global_median"]
    out["price_profile_slot"] = out["slot"].map(profile["slot_median"]).fillna(gm)
    out["price_profile_dow_slot"] = [
        profile["dow_slot_median"].get((dow, slot), gm)
        for dow, slot in zip(out["dayofweek"], out["slot"])
    ]
    out["price_profile_month_slot"] = [
        profile["month_slot_median"].get((month, slot), gm)
        for month, slot in zip(out["month"], out["slot"])
    ]
    out["price_profile_blend"] = (
        0.45 * out["price_profile_slot"]
        + 0.30 * out["price_profile_dow_slot"]
        + 0.25 * out["price_profile_month_slot"]
    )
    slot_rank = pd.Series(profile["slot_median"]).rank(pct=True).to_dict()
    out["price_profile_rank_by_slot"] = out["slot"].map(slot_rank).fillna(0.5)
    return out


def build_features(df: pd.DataFrame, cfg: dict[str, Any], nwp_bundle: dict[str, pd.DataFrame | None] | None = None) -> pd.DataFrame:
    datetime_col = cfg["data"].get("datetime_col", "times")
    out = df.copy()
    out = add_time_features(out, datetime_col)
    out = add_market_features(out)
    if bool(get_nested(cfg, ["features", "use_weather"], False)):
        out = merge_nwp_features(out, cfg, nwp_bundle or {"slot": None, "day": None})
        out = add_weather_physical_features(out)

    context_cols = [
        "系统负荷预测值",
        "风光总加预测值",
        "风电预测值",
        "光伏预测值",
        "net_load_pred",
        "bidding_space",
        "bidding_space_ratio",
        "zero_marginal_ratio",
        "thermal_need_ratio",
        "renewable_surplus_score",
    ]
    out = add_intraday_features(out, datetime_col, context_cols)

    if bool(get_nested(cfg, ["features", "use_boundary_lag96"], False)):
        out = add_lag_features(out, [
            "系统负荷预测值", "风光总加预测值", "风电预测值", "光伏预测值", "bidding_space", "zero_marginal_ratio", "thermal_need_ratio"
        ], lag=96)
    return out


def get_feature_cols(train_df: pd.DataFrame, test_df: pd.DataFrame, cfg: dict[str, Any]) -> list[str]:
    datetime_col = cfg["data"].get("datetime_col", "times")
    target_col = cfg["data"].get("target_col", "A")
    test_cols = set(test_df.columns)
    forbidden_keywords = get_nested(cfg, ["features", "forbidden_keywords"], ["实际值"])
    cols = []
    for c in train_df.columns:
        if c in {datetime_col, target_col}:
            continue
        if c not in test_cols:
            continue
        if any(k in c for k in forbidden_keywords):
            continue
        if not pd.api.types.is_numeric_dtype(train_df[c]):
            continue
        cols.append(c)
    return cols


def prepare_matrix(train_df: pd.DataFrame, eval_df: pd.DataFrame, feature_cols: list[str]) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    x_train = train_df[feature_cols].replace([np.inf, -np.inf], np.nan)
    fill_values = x_train.median(numeric_only=True).fillna(0.0)
    x_train = x_train.fillna(fill_values)
    x_eval = eval_df[feature_cols].replace([np.inf, -np.inf], np.nan).fillna(fill_values)
    return x_train, x_eval, fill_values


def split_train_valid(df: pd.DataFrame, cfg: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    datetime_col = cfg["data"].get("datetime_col", "times")
    valid_months = get_nested(cfg, ["data", "validation_months"], None)
    out = df.copy().sort_values(datetime_col).reset_index(drop=True)
    out["date_tmp"] = pd.to_datetime(out[datetime_col]).dt.date
    out["month_tmp"] = pd.to_datetime(out[datetime_col]).dt.month

    if valid_months:
        valid_mask = out["month_tmp"].isin([int(m) for m in valid_months])
        train_df = out[~valid_mask].drop(columns=["date_tmp", "month_tmp"]).reset_index(drop=True)
        valid_df = out[valid_mask].drop(columns=["date_tmp", "month_tmp"]).reset_index(drop=True)
        if len(train_df) > 0 and len(valid_df) > 0:
            return train_df, valid_df

    dates = np.array(sorted(out["date_tmp"].unique()))
    n_val = max(1, int(round(len(dates) * float(cfg["data"].get("validation_ratio", 0.2)))))
    train_dates = set(dates[:-n_val])
    valid_dates = set(dates[-n_val:])
    train_df = out[out["date_tmp"].isin(train_dates)].drop(columns=["date_tmp", "month_tmp"]).reset_index(drop=True)
    valid_df = out[out["date_tmp"].isin(valid_dates)].drop(columns=["date_tmp", "month_tmp"]).reset_index(drop=True)
    return train_df, valid_df


# =============================
# Model
# =============================


def make_gbr_strong(cfg: dict[str, Any]) -> GradientBoostingRegressor:
    p = get_nested(cfg, ["model", "gbr_strong"], {})
    return GradientBoostingRegressor(
        loss="squared_error",
        n_estimators=int(p.get("n_estimators", 350)),
        learning_rate=float(p.get("learning_rate", 0.035)),
        max_depth=int(p.get("max_depth", 4)),
        min_samples_leaf=int(p.get("min_samples_leaf", 20)),
        subsample=float(p.get("subsample", 0.85)),
        random_state=int(cfg["model"].get("random_state", 42)),
    )


# =============================
# Interval scoring and backtesting
# =============================


@dataclass
class DailyIntervalSignal:
    date: Any
    trade_score: float
    confidence: float
    robust_spread_score: float
    pred_spread: float
    profile_spread: float
    market_spread: float
    charge_start: int
    discharge_start: int
    low_score: float
    high_score: float
    low_pred_rank_score: float
    high_pred_rank_score: float
    low_market_score: float
    high_market_score: float
    low_profile_score: float
    high_profile_score: float
    predicted_day_profit: float


@dataclass
class ThresholdResult:
    score_threshold: float
    confidence_threshold: float
    mean_daily_profit: float
    total_profit: float
    std_daily_profit: float
    trade_days: int
    negative_profit_days: int
    total_days: int
    objective_score: float


def get_window_metric(day_df: pd.DataFrame, col: str, window_size: int, default: float = 0.0) -> np.ndarray:
    if col not in day_df.columns:
        return np.full(len(day_df) - window_size + 1, default, dtype=float)
    arr = pd.to_numeric(day_df[col], errors="coerce").fillna(default).to_numpy(dtype=float)
    return rolling_window_sum(arr, window_size) / float(window_size)


def select_best_interval_pair(day_df: pd.DataFrame, pred_price: np.ndarray, cfg: dict[str, Any]) -> DailyIntervalSignal | None:
    datetime_col = cfg["data"].get("datetime_col", "times")
    points_per_day = int(cfg["data"].get("points_per_day", 96))
    w = int(cfg["strategy"].get("window_size", 8))
    if len(day_df) != points_per_day or len(pred_price) != points_per_day:
        return None

    weights = get_nested(cfg, ["strategy", "interval_weights"], {})
    wp = float(weights.get("pred_rank", 0.15))
    wh = float(weights.get("profile_rank", 0.30))
    wm = float(weights.get("market_rank", 0.45))
    ww = float(weights.get("weather_rank", 0.10 if bool(get_nested(cfg, ["features", "use_weather"], False)) else 0.0))
    total_w = max(wp + wh + wm + ww, 1e-6)
    wp, wh, wm, ww = wp / total_w, wh / total_w, wm / total_w, ww / total_w

    pred_sum = rolling_window_sum(np.asarray(pred_price, dtype=float), w)
    profile_sum = get_window_metric(day_df, "price_profile_blend", w) * w
    bidding = get_window_metric(day_df, "bidding_space", w)
    zero = get_window_metric(day_df, "zero_marginal_ratio", w)
    thermal = get_window_metric(day_df, "thermal_need_ratio", w)
    surplus = get_window_metric(day_df, "renewable_surplus_score", w)

    # Weather only changes interval confidence. If unavailable, it is neutral.
    weather_low_raw = np.zeros_like(bidding)
    weather_high_raw = np.zeros_like(bidding)
    if bool(get_nested(cfg, ["features", "use_weather"], False)):
        if "effective_ghi" in day_df.columns:
            weather_low_raw += get_window_metric(day_df, "effective_ghi", w)
        if "wind_power_proxy" in day_df.columns:
            weather_low_raw += get_window_metric(day_df, "wind_power_proxy", w)
        if "weather_netload_pressure" in day_df.columns:
            weather_high_raw += get_window_metric(day_df, "weather_netload_pressure", w)
        if "temperature_stress" in day_df.columns:
            weather_high_raw += get_window_metric(day_df, "temperature_stress", w)

    pred_low = minmax_01(pred_sum, invert=True)
    pred_high = minmax_01(pred_sum, invert=False)
    profile_low = minmax_01(profile_sum, invert=True)
    profile_high = minmax_01(profile_sum, invert=False)
    market_low = (
        minmax_01(bidding, invert=True)
        + minmax_01(zero, invert=False)
        + minmax_01(surplus, invert=False)
    ) / 3.0
    market_high = (
        minmax_01(bidding, invert=False)
        + minmax_01(thermal, invert=False)
        + minmax_01(zero, invert=True)
    ) / 3.0
    weather_low = minmax_01(weather_low_raw, invert=False) if ww > 0 else np.full_like(pred_low, 0.5)
    weather_high = minmax_01(weather_high_raw, invert=False) if ww > 0 else np.full_like(pred_high, 0.5)

    low_score = wp * pred_low + wh * profile_low + wm * market_low + ww * weather_low
    high_score = wp * pred_high + wh * profile_high + wm * market_high + ww * weather_high

    nwin = len(pred_sum)
    best: DailyIntervalSignal | None = None
    best_pair_score = -np.inf

    # Pair-level spread components are normalized from raw differences with robust per-day denominators.
    pred_range = max(1e-6, float(np.nanmax(pred_sum) - np.nanmin(pred_sum)))
    profile_range = max(1e-6, float(np.nanmax(profile_sum) - np.nanmin(profile_sum)))
    bidding_range = max(1e-6, float(np.nanmax(bidding) - np.nanmin(bidding)))

    pair_weights = get_nested(cfg, ["strategy", "pair_score_weights"], {})
    w_conf = float(pair_weights.get("confidence", 0.55))
    w_profile_spread = float(pair_weights.get("profile_spread", 0.20))
    w_market_spread = float(pair_weights.get("market_spread", 0.20))
    w_pred_spread = float(pair_weights.get("pred_spread", 0.05))

    for tc in range(0, points_per_day - 2 * w + 1):
        first_td = tc + w
        for td in range(first_td, points_per_day - w + 1):
            pred_spread_norm = np.clip((pred_sum[td] - pred_sum[tc]) / pred_range, 0.0, 1.0)
            profile_spread_norm = np.clip((profile_sum[td] - profile_sum[tc]) / profile_range, 0.0, 1.0)
            market_spread_norm = np.clip((bidding[td] - bidding[tc]) / bidding_range, 0.0, 1.0)
            confidence = float(np.sqrt(max(low_score[tc], 0.0) * max(high_score[td], 0.0)))
            robust_spread_score = (
                w_profile_spread * profile_spread_norm
                + w_market_spread * market_spread_norm
                + w_pred_spread * pred_spread_norm
            ) / max(w_profile_spread + w_market_spread + w_pred_spread, 1e-6)
            pair_score = w_conf * confidence + (1.0 - w_conf) * robust_spread_score

            # Small consistency bonus: low interval should have lower bidding space and lower profile than high interval.
            if bidding[tc] < bidding[td] and profile_sum[tc] < profile_sum[td]:
                pair_score += float(get_nested(cfg, ["strategy", "consistency_bonus"], 0.03))

            if pair_score > best_pair_score:
                best_pair_score = pair_score
                date = pd.to_datetime(day_df[datetime_col].iloc[0]).date()
                best = DailyIntervalSignal(
                    date=date,
                    trade_score=float(pair_score),
                    confidence=float(confidence),
                    robust_spread_score=float(robust_spread_score),
                    pred_spread=float(pred_sum[td] - pred_sum[tc]),
                    profile_spread=float(profile_sum[td] - profile_sum[tc]),
                    market_spread=float(bidding[td] - bidding[tc]),
                    charge_start=int(tc),
                    discharge_start=int(td),
                    low_score=float(low_score[tc]),
                    high_score=float(high_score[td]),
                    low_pred_rank_score=float(pred_low[tc]),
                    high_pred_rank_score=float(pred_high[td]),
                    low_market_score=float(market_low[tc]),
                    high_market_score=float(market_high[td]),
                    low_profile_score=float(profile_low[tc]),
                    high_profile_score=float(profile_high[td]),
                    predicted_day_profit=float(get_nested(cfg, ["strategy", "power_abs"], 1000) * (pred_sum[td] - pred_sum[tc])),
                )
    return best


def build_daily_signals(frame: pd.DataFrame, pred_price: np.ndarray, cfg: dict[str, Any]) -> pd.DataFrame:
    datetime_col = cfg["data"].get("datetime_col", "times")
    points_per_day = int(cfg["data"].get("points_per_day", 96))
    df = frame.copy().sort_values(datetime_col).reset_index(drop=True)
    df["__pred_price__"] = np.asarray(pred_price, dtype=float)
    df["date_tmp"] = pd.to_datetime(df[datetime_col]).dt.date
    rows = []
    for _, g in df.groupby("date_tmp", sort=True):
        if len(g) != points_per_day:
            continue
        signal = select_best_interval_pair(
            g.drop(columns=["date_tmp"]),
            g["__pred_price__"].to_numpy(dtype=float),
            cfg,
        )
        if signal is not None:
            rows.append(asdict(signal))
    return pd.DataFrame(rows)


def backtest_interval_thresholds(
    signal_df: pd.DataFrame,
    truth_frame: pd.DataFrame,
    cfg: dict[str, Any],
    score_grid: np.ndarray,
    confidence_grid: np.ndarray,
) -> pd.DataFrame:
    if len(signal_df) == 0:
        return pd.DataFrame()
    datetime_col = cfg["data"].get("datetime_col", "times")
    target_col = cfg["data"].get("target_col", "A")
    points_per_day = int(cfg["data"].get("points_per_day", 96))
    w = int(cfg["strategy"].get("window_size", 8))
    power_abs = int(cfg["strategy"].get("power_abs", 1000))

    truth = truth_frame[[datetime_col, target_col]].copy()
    truth[datetime_col] = pd.to_datetime(truth[datetime_col])
    truth["date"] = truth[datetime_col].dt.date
    truth_by_day = {d: g.sort_values(datetime_col) for d, g in truth.groupby("date", sort=True)}

    min_ratio = float(get_nested(cfg, ["strategy", "threshold_search", "min_trade_ratio"], 0.25))
    max_ratio = float(get_nested(cfg, ["strategy", "threshold_search", "max_trade_ratio"], 0.90))
    std_penalty = float(get_nested(cfg, ["strategy", "threshold_search", "std_penalty"], 0.15))
    neg_penalty = float(get_nested(cfg, ["strategy", "threshold_search", "negative_day_penalty"], 300.0))

    records: list[dict[str, Any]] = []
    for score_th in score_grid:
        for conf_th in confidence_grid:
            daily = []
            trade_days = 0
            negative_days = 0
            for row in signal_df.itertuples(index=False):
                g = truth_by_day.get(row.date)
                if g is None or len(g) != points_per_day:
                    continue
                trade = float(row.trade_score) >= float(score_th) and float(row.confidence) >= float(conf_th)
                power = np.zeros(points_per_day, dtype=int)
                if trade:
                    power[int(row.charge_start): int(row.charge_start) + w] = -power_abs
                    power[int(row.discharge_start): int(row.discharge_start) + w] = power_abs
                    trade_days += 1
                actual = float(np.sum(g[target_col].to_numpy(dtype=float) * power))
                daily.append(actual)
                if trade and actual < 0:
                    negative_days += 1
            if not daily:
                continue
            total_days = len(daily)
            trade_ratio = trade_days / max(total_days, 1)
            if trade_ratio < min_ratio or trade_ratio > max_ratio:
                continue
            mean_profit = float(np.mean(daily))
            std_profit = float(np.std(daily, ddof=0))
            objective = mean_profit - std_penalty * std_profit - neg_penalty * negative_days
            records.append({
                "score_threshold": float(score_th),
                "confidence_threshold": float(conf_th),
                "mean_daily_profit": mean_profit,
                "total_profit": float(np.sum(daily)),
                "std_daily_profit": std_profit,
                "trade_days": int(trade_days),
                "negative_profit_days": int(negative_days),
                "total_days": int(total_days),
                "objective_score": float(objective),
            })
    if not records:
        return pd.DataFrame()
    return pd.DataFrame(records).sort_values(
        ["objective_score", "mean_daily_profit", "negative_profit_days"],
        ascending=[False, False, True],
    ).reset_index(drop=True)


def make_threshold_grid(signal_df: pd.DataFrame, cfg: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    p_score = get_nested(cfg, ["strategy", "threshold_search", "score_percentiles"], [0, 10, 20, 30, 40, 50, 60, 70, 80])
    p_conf = get_nested(cfg, ["strategy", "threshold_search", "confidence_percentiles"], [0, 10, 20, 30, 40, 50, 60])
    score_values = signal_df["trade_score"].to_numpy(dtype=float)
    conf_values = signal_df["confidence"].to_numpy(dtype=float)
    score_grid = np.unique(np.concatenate([[0.0], np.nanpercentile(score_values, p_score)]))
    conf_grid = np.unique(np.concatenate([[0.0], np.nanpercentile(conf_values, p_conf)]))
    return np.sort(score_grid[np.isfinite(score_grid)]), np.sort(conf_grid[np.isfinite(conf_grid)])


def make_submission(frame: pd.DataFrame, pred_price: np.ndarray, signal_df: pd.DataFrame, rule: dict[str, float], cfg: dict[str, Any]) -> pd.DataFrame:
    datetime_col = cfg["data"].get("datetime_col", "times")
    points_per_day = int(cfg["data"].get("points_per_day", 96))
    w = int(cfg["strategy"].get("window_size", 8))
    power_abs = int(cfg["strategy"].get("power_abs", 1000))
    df = frame[[datetime_col]].copy().sort_values(datetime_col).reset_index(drop=True)
    df["pred"] = np.asarray(pred_price, dtype=float)
    df["date"] = pd.to_datetime(df[datetime_col]).dt.date
    signal_by_day = {row["date"]: row for _, row in signal_df.iterrows()}
    rows = []
    for _, g in df.groupby("date", sort=True):
        if len(g) != points_per_day:
            continue
        date = g["date"].iloc[0]
        power = np.zeros(points_per_day, dtype=int)
        signal = signal_by_day.get(date)
        if signal is not None:
            trade = (
                float(signal["trade_score"]) >= float(rule["score_threshold"])
                and float(signal["confidence"]) >= float(rule["confidence_threshold"])
            )
            if trade:
                tc = int(signal["charge_start"])
                td = int(signal["discharge_start"])
                power[tc:tc + w] = -power_abs
                power[td:td + w] = power_abs
        rows.append(pd.DataFrame({datetime_col: g[datetime_col].to_numpy(), "实时价格": g["pred"].to_numpy(), "power": power}))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=[datetime_col, "实时价格", "power"])


# =============================
# Main
# =============================


def main() -> None:
    cfg = load_config()
    output_dir = Path(cfg["paths"].get("output_dir", "outputs"))
    pred_dir = output_dir / "predictions"
    sub_dir = output_dir / "submissions"
    report_dir = output_dir / "reports"
    for p in [output_dir, pred_dir, sub_dir, report_dir]:
        ensure_dir(p)

    datetime_col = cfg["data"].get("datetime_col", "times")
    target_col = cfg["data"].get("target_col", "A")

    print(f"[config] {cfg['__config_path__']}")
    print(f"[features] use_weather={bool(get_nested(cfg, ['features', 'use_weather'], False))}")
    train_raw, test_raw = load_data(cfg)
    nwp_bundle = load_nwp_bundle(cfg)

    print("[step] building features...")
    train_base = build_features(train_raw, cfg, nwp_bundle)
    test_base = build_features(test_raw, cfg, nwp_bundle)

    train_part_base, valid_part_base = split_train_valid(train_base, cfg)
    profile_val = fit_price_profile(train_part_base, datetime_col, target_col)
    train_part = apply_price_profile(train_part_base, profile_val)
    valid_part = apply_price_profile(valid_part_base, profile_val)
    test_for_cols = apply_price_profile(test_base, profile_val)

    feature_cols = get_feature_cols(train_part, test_for_cols, cfg)
    weather_feature_count = sum(1 for c in feature_cols if any(k in c.lower() for k in ["wind", "ghi", "tcc", "cloud", "temp", "weather", "nwp"]))
    print(f"[step] feature_count={len(feature_cols)}, weather_feature_count={weather_feature_count}")

    x_train, x_valid, fill_values = prepare_matrix(train_part, valid_part, feature_cols)
    y_train = train_part[target_col]
    y_valid = valid_part[target_col].to_numpy(dtype=float)

    print("[step] training GBR strong...")
    model = make_gbr_strong(cfg)
    model.fit(x_train, y_train)
    valid_pred = np.asarray(model.predict(x_valid), dtype=float)
    valid_rmse = float(np.sqrt(mean_squared_error(y_valid, valid_pred)))
    valid_mae = float(mean_absolute_error(y_valid, valid_pred))
    print(f"[model] valid_rmse={valid_rmse:.6f}, valid_mae={valid_mae:.6f}")

    print("[step] building validation interval signals...")
    valid_signal = build_daily_signals(valid_part, valid_pred, cfg)
    if len(valid_signal) == 0:
        raise RuntimeError("No validation interval signals. Check day completeness and points_per_day.")
    score_grid, conf_grid = make_threshold_grid(valid_signal, cfg)
    threshold_result = backtest_interval_thresholds(valid_signal, valid_part, cfg, score_grid, conf_grid)
    if len(threshold_result) == 0:
        raise RuntimeError("No valid threshold result. Relax min/max trade ratio.")
    best_rule_row = threshold_result.iloc[0]
    rule = {
        "score_threshold": float(best_rule_row["score_threshold"]),
        "confidence_threshold": float(best_rule_row["confidence_threshold"]),
    }
    print(
        f"[interval-rule] score_th={rule['score_threshold']:.4f}, conf_th={rule['confidence_threshold']:.4f}, "
        f"valid_profit={best_rule_row['mean_daily_profit']:.4f}, "
        f"trade_days={int(best_rule_row['trade_days'])}/{int(best_rule_row['total_days'])}, "
        f"neg_days={int(best_rule_row['negative_profit_days'])}"
    )

    # Final fit uses all training labels for price profile and GBR.
    print("[step] final fit and test prediction...")
    full_profile = fit_price_profile(train_base, datetime_col, target_col)
    train_full = apply_price_profile(train_base, full_profile)
    test_full = apply_price_profile(test_base, full_profile)
    feature_cols_full = get_feature_cols(train_full, test_full, cfg)
    # Keep the validation-selected feature list intersection for stable dimensions.
    feature_cols_full = [c for c in feature_cols if c in feature_cols_full]
    x_full, x_test, full_fill = prepare_matrix(train_full, test_full, feature_cols_full)
    y_full = train_full[target_col]
    final_model = make_gbr_strong(cfg)
    final_model.fit(x_full, y_full)
    test_pred = np.asarray(final_model.predict(x_test), dtype=float)
    test_signal = build_daily_signals(test_full, test_pred, cfg)
    submission = make_submission(test_full, test_pred, test_signal, rule, cfg)

    # Reports.
    pd.DataFrame({datetime_col: test_full[datetime_col].to_numpy(), target_col: test_pred}).to_csv(pred_dir / "predicted_price.csv", index=False)
    submission[[datetime_col, "实时价格", "power"]].to_csv(sub_dir / "output.csv", index=False)
    valid_signal.to_csv(report_dir / "valid_daily_interval_signal.csv", index=False, encoding="utf-8-sig")
    test_signal.to_csv(report_dir / "test_daily_interval_signal.csv", index=False, encoding="utf-8-sig")
    threshold_result.to_csv(report_dir / "interval_threshold_search.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame([{"model": "gbr_strong", "valid_rmse": valid_rmse, "valid_mae": valid_mae}]).to_csv(report_dir / "model_metrics.csv", index=False)

    out_days = submission.copy()
    out_days["date"] = pd.to_datetime(out_days[datetime_col]).dt.date
    trade_days = int(out_days.groupby("date")["power"].apply(lambda s: np.any(s != 0)).sum()) if len(out_days) else 0
    total_days = int(out_days["date"].nunique()) if len(out_days) else 0

    with (report_dir / "final_selection.json").open("w", encoding="utf-8") as f:
        json.dump(
            {
                "model": "gbr_strong",
                "feature_count": len(feature_cols_full),
                "weather_feature_count": weather_feature_count,
                "use_weather": bool(get_nested(cfg, ["features", "use_weather"], False)),
                "validation_metrics": {"rmse": valid_rmse, "mae": valid_mae},
                "interval_rule": rule,
                "best_threshold_result": best_rule_row.to_dict(),
                "test_trade_days": trade_days,
                "test_total_days": total_days,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )
    print("[done] interval arbitrage finished")
    print(f"[output] {sub_dir / 'output.csv'}")
    print(f"[test] trade_days={trade_days}/{total_days}")


if __name__ == "__main__":
    main()
