from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml


SCRIPT_DIR = Path(__file__).resolve().parent
CONFIG_CANDIDATES = [
    Path("config.yaml"),
    SCRIPT_DIR / "config.yaml",
    SCRIPT_DIR / "configs" / "config.yaml",
]
CONFIG_PATH = CONFIG_CANDIDATES[0]


def load_config(path: Path) -> dict[str, Any]:
    candidates = [path] + [p for p in CONFIG_CANDIDATES if p != path]
    for candidate in candidates:
        if candidate.exists():
            with candidate.open("r", encoding="utf-8") as f:
                return yaml.safe_load(f)
    searched = ", ".join(str(p) for p in candidates)
    raise FileNotFoundError(f"未找到配置文件，已搜索: {searched}")


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


class BaseModel:
    def fit(self, X: pd.DataFrame, y: pd.Series) -> "BaseModel":
        raise NotImplementedError

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        raise NotImplementedError


class RidgeClosedFormModel(BaseModel):
    def __init__(self, l2: float = 1.0):
        self.l2 = float(l2)
        self.columns_: list[str] = []
        self.coef_: np.ndarray | None = None
        self.mean_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None

    def _transform(self, X: pd.DataFrame, fit: bool = False) -> np.ndarray:
        x = X[self.columns_].to_numpy(dtype=float)
        x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        if fit:
            self.mean_ = np.mean(x, axis=0)
            self.scale_ = np.std(x, axis=0)
            self.scale_[~np.isfinite(self.scale_)] = 1.0
            self.scale_[self.scale_ < 1e-6] = 1.0
        x = (x - self.mean_) / self.scale_
        x = np.clip(x, -20.0, 20.0)
        return x

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "RidgeClosedFormModel":
        self.columns_ = list(X.columns)
        x = self._transform(X, fit=True)
        yv = y.to_numpy(dtype=float)
        ones = np.ones((len(x), 1), dtype=float)
        design = np.concatenate([ones, x], axis=1)
        reg = self.l2 * np.eye(design.shape[1], dtype=float)
        reg[0, 0] = 0.0
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            gram = design.T @ design + reg
            rhs = design.T @ yv
            coef = np.linalg.pinv(gram) @ rhs
        if not np.isfinite(coef).all():
            coef = np.zeros(design.shape[1], dtype=float)
            coef[0] = float(np.mean(yv))
        self.coef_ = coef
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        x = self._transform(X, fit=False)
        ones = np.ones((len(x), 1), dtype=float)
        design = np.concatenate([ones, x], axis=1)
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            pred = design @ self.coef_
        pred = np.nan_to_num(pred, nan=float(self.coef_[0]), posinf=float(self.coef_[0]), neginf=float(self.coef_[0]))
        return pred


class SlotProfileResidualModel(BaseModel):
    """轻量基线：先用 slot 画像，再拟合线性残差。"""

    def __init__(self, l2: float = 1.0):
        self.base = RidgeClosedFormModel(l2=l2)
        self.profile_col = "price_profile_blend"

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "SlotProfileResidualModel":
        residual = y.to_numpy(dtype=float) - X[self.profile_col].to_numpy(dtype=float)
        self.base.fit(X, pd.Series(residual, index=y.index))
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return X[self.profile_col].to_numpy(dtype=float) + self.base.predict(X)


def make_optional_model(name: str, random_state: int) -> BaseModel | None:
    if name == "ridge_closed_form":
        return RidgeClosedFormModel(l2=1.0)
    if name == "slot_profile_residual":
        return SlotProfileResidualModel(l2=1.0)

    if name == "hist_gradient_boosting":
        try:
            from sklearn.ensemble import HistGradientBoostingRegressor
        except Exception:
            return None
        return HistGradientBoostingRegressor(
            learning_rate=0.035,
            max_iter=700,
            max_leaf_nodes=31,
            l2_regularization=0.03,
            early_stopping=True,
            validation_fraction=0.12,
            n_iter_no_change=50,
            random_state=random_state,
        )

    if name == "gradient_boosting":
        try:
            from sklearn.ensemble import GradientBoostingRegressor
        except Exception:
            return None
        return GradientBoostingRegressor(
            n_estimators=350,
            learning_rate=0.035,
            max_depth=4,
            min_samples_leaf=20,
            subsample=0.85,
            random_state=random_state,
        )

    if name == "extra_trees":
        try:
            from sklearn.ensemble import ExtraTreesRegressor
        except Exception:
            return None
        return ExtraTreesRegressor(
            n_estimators=280,
            max_depth=None,
            min_samples_leaf=3,
            max_features=0.85,
            bootstrap=False,
            random_state=random_state,
            n_jobs=-1,
        )

    if name == "lightgbm_price":
        try:
            from lightgbm import LGBMRegressor
        except Exception:
            return None
        return LGBMRegressor(
            objective="regression",
            n_estimators=800,
            learning_rate=0.03,
            num_leaves=39,
            max_depth=-1,
            min_child_samples=35,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_alpha=0.05,
            reg_lambda=1.0,
            random_state=random_state,
            n_jobs=-1,
            force_col_wise=True,
            verbosity=-1,
        )

    return None


@dataclass
class CandidateResult:
    name: str
    kind: str
    model_names: list[str]
    weights: list[float]
    rmse: float
    mae: float
    best_threshold: float
    mean_daily_profit: float
    total_profit: float
    trade_days: int
    negative_profit_days: int
    rolling_mean_profit: float | None = None
    rolling_std_profit: float | None = None
    rolling_mean_neg_days: float | None = None
    robust_score: float | None = None
    amplitude_scale: float = 1.0


def load_data(config: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    train_x = pd.read_csv(config["paths"]["train_features_path"])
    train_y = pd.read_csv(config["paths"]["train_labels_path"])
    test_x = pd.read_csv(config["paths"]["test_features_path"])

    datetime_col = config["data"]["datetime_col"]
    train = pd.merge(train_x, train_y, on=datetime_col, how="inner")
    train[datetime_col] = pd.to_datetime(train[datetime_col])
    test_x[datetime_col] = pd.to_datetime(test_x[datetime_col])

    train = train.sort_values(datetime_col).reset_index(drop=True)
    test_x = test_x.sort_values(datetime_col).reset_index(drop=True)
    return train, test_x


def add_time_features(df: pd.DataFrame, datetime_col: str) -> pd.DataFrame:
    out = df.copy()
    ts = pd.to_datetime(out[datetime_col])
    out["hour"] = ts.dt.hour
    out["minute"] = ts.dt.minute
    out["dayofweek"] = ts.dt.dayofweek
    out["month"] = ts.dt.month
    out["day"] = ts.dt.day
    out["slot"] = out["hour"] * 4 + out["minute"] // 15
    out["is_weekend"] = (out["dayofweek"] >= 5).astype(int)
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


def add_system_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    eps = 1e-6
    load = out["系统负荷预测值"]
    wind_solar = out["风光总加预测值"]
    tie = out["联络线预测值"]
    wind = out["风电预测值"]
    pv = out["光伏预测值"]
    hydro = out["水电预测值"]
    non_market = out["非市场化机组预测值"]

    out["net_load_pred"] = load - wind_solar
    out["renewable_ratio"] = wind_solar / (np.abs(load) + eps)
    out["wind_ratio_in_renewable"] = wind / (np.abs(wind_solar) + eps)
    out["pv_ratio_in_renewable"] = pv / (np.abs(wind_solar) + eps)
    out["tie_load_ratio"] = tie / (np.abs(load) + eps)
    out["hydro_load_ratio"] = hydro / (np.abs(load) + eps)
    out["non_market_load_ratio"] = non_market / (np.abs(load) + eps)
    out["wind_pv_consistency_gap"] = wind_solar - wind - pv
    out["bidding_space"] = load - wind_solar - hydro + tie - non_market
    out["zero_marginal_supply"] = wind_solar + hydro + non_market
    out["zero_marginal_ratio"] = out["zero_marginal_supply"] / (np.abs(load) + eps)
    out["thermal_need_ratio"] = out["bidding_space"] / (np.abs(load) + eps)
    return out


def add_day_shape_features(df: pd.DataFrame, datetime_col: str) -> pd.DataFrame:
    out = df.copy()
    out["date_tmp"] = pd.to_datetime(out[datetime_col]).dt.date
    cols = [
        "系统负荷预测值",
        "风光总加预测值",
        "风电预测值",
        "光伏预测值",
        "net_load_pred",
        "bidding_space",
        "zero_marginal_ratio",
        "thermal_need_ratio",
    ]
    for col in cols:
        if col not in out.columns:
            continue
        grp = out.groupby("date_tmp")[col]
        mean = grp.transform("mean")
        std = grp.transform("std").replace(0, np.nan)
        out[f"{col}_daily_z"] = (out[col] - mean) / (std + 1e-6)
        out[f"{col}_daily_rank_pct"] = grp.rank(pct=True)
    return out.drop(columns=["date_tmp"])


def add_lag_roll_features(df: pd.DataFrame, cols: list[str], lag: int, prefix: str) -> pd.DataFrame:
    out = df.copy()
    for col in cols:
        if col not in out.columns:
            continue
        s = pd.to_numeric(out[col], errors="coerce")
        out[f"{col}_{prefix}_lag{lag}"] = s.shift(lag)
        out[f"{col}_{prefix}_rollmean{lag}"] = s.shift(1).rolling(lag, min_periods=1).mean()
        out[f"{col}_{prefix}_rollstd{lag}"] = s.shift(1).rolling(lag, min_periods=1).std(ddof=0)
    return out


def fit_price_profile(train_df: pd.DataFrame, target_col: str, datetime_col: str = "times") -> dict[str, Any]:
    price = pd.to_numeric(train_df[target_col], errors="coerce")
    global_p10 = float(price.quantile(0.10))
    global_p90 = float(price.quantile(0.90))
    tmp = train_df.copy()
    tmp["is_low_price"] = (price <= global_p10).astype(float)
    tmp["is_high_price"] = (price >= global_p90).astype(float)
    profile = {
        "global_median": float(price.median()),
        "slot_median": train_df.groupby("slot")[target_col].median().to_dict(),
        "dow_slot_median": train_df.groupby(["dayofweek", "slot"])[target_col].median().to_dict(),
        "slot_low_rate": tmp.groupby("slot")["is_low_price"].mean().to_dict(),
        "slot_high_rate": tmp.groupby("slot")["is_high_price"].mean().to_dict(),
        "dow_slot_low_rate": tmp.groupby(["dayofweek", "slot"])["is_low_price"].mean().to_dict(),
        "dow_slot_high_rate": tmp.groupby(["dayofweek", "slot"])["is_high_price"].mean().to_dict(),
        "dow_profile_mean": train_df.groupby("dayofweek")[target_col].mean().to_dict(),
        "dow_profile_std": train_df.groupby("dayofweek")[target_col].std().fillna(0.0).to_dict(),
    }
    daily = train_df.copy()
    daily["date_tmp"] = pd.to_datetime(daily[datetime_col]).dt.date
    daily_profit = daily.groupby("date_tmp")[target_col].agg(["mean", "std"]).reset_index(drop=True)
    profile["global_daily_mean"] = float(daily_profit["mean"].median())
    profile["global_daily_std"] = float(daily_profit["std"].median())
    return profile


def apply_price_profile(df: pd.DataFrame, profile: dict[str, Any]) -> pd.DataFrame:
    out = df.copy()
    gm = profile["global_median"]
    out["price_profile_slot"] = out["slot"].map(profile["slot_median"]).fillna(gm)
    out["price_profile_dow_slot"] = [
        profile["dow_slot_median"].get((dow, slot), gm)
        for dow, slot in zip(out["dayofweek"], out["slot"])
    ]
    out["price_profile_blend"] = 0.6 * out["price_profile_slot"] + 0.4 * out["price_profile_dow_slot"]
    slot_rank = pd.Series(profile["slot_median"]).rank(pct=True).to_dict()
    out["price_profile_rank_by_slot"] = out["slot"].map(slot_rank).fillna(0.5)
    out["price_profile_low_rate_slot"] = out["slot"].map(profile["slot_low_rate"]).fillna(0.0)
    out["price_profile_high_rate_slot"] = out["slot"].map(profile["slot_high_rate"]).fillna(0.0)
    out["price_profile_low_rate_dow_slot"] = [
        profile["dow_slot_low_rate"].get((dow, slot), 0.0)
        for dow, slot in zip(out["dayofweek"], out["slot"])
    ]
    out["price_profile_high_rate_dow_slot"] = [
        profile["dow_slot_high_rate"].get((dow, slot), 0.0)
        for dow, slot in zip(out["dayofweek"], out["slot"])
    ]
    out["price_profile_dow_mean"] = out["dayofweek"].map(profile["dow_profile_mean"]).fillna(gm)
    out["price_profile_dow_std"] = out["dayofweek"].map(profile["dow_profile_std"]).fillna(0.0)
    out["price_profile_centered"] = out["price_profile_blend"] - out["price_profile_dow_mean"]
    out["price_profile_spread_hint"] = (
        out["price_profile_high_rate_slot"] - out["price_profile_low_rate_slot"]
    )
    out["price_profile_spike_hint"] = (
        out["price_profile_high_rate_dow_slot"] - out["price_profile_low_rate_dow_slot"]
    )
    return out


def load_nwp_bundle(config: dict[str, Any]) -> dict[str, pd.DataFrame | None]:
    bundle: dict[str, pd.DataFrame | None] = {"slot": None, "day": None}
    slot_path = str(config["paths"].get("nwp_slot_cache_parquet", "")).strip()
    day_path = str(config["paths"].get("nwp_day_cache_parquet", "")).strip()
    if config["features"].get("use_nwp_slot_cache", False) and slot_path and Path(slot_path).exists():
        slot = pd.read_parquet(slot_path)
        slot["date"] = pd.to_datetime(slot["date"]).dt.date
        bundle["slot"] = slot
    if config["features"].get("use_nwp_day_cache", False) and day_path and Path(day_path).exists():
        day = pd.read_parquet(day_path).reset_index()
        if "date" not in day.columns:
            first_col = day.columns[0]
            day = day.rename(columns={first_col: "date"})
        day["date"] = pd.to_datetime(day["date"]).dt.date
        bundle["day"] = day
    return bundle


def merge_nwp_features(
    df: pd.DataFrame,
    nwp_bundle: dict[str, pd.DataFrame | None] | None,
    datetime_col: str = "times",
) -> pd.DataFrame:
    if not nwp_bundle:
        return df
    out = df.copy()
    out["date"] = pd.to_datetime(out[datetime_col]).dt.date
    if nwp_bundle.get("slot") is not None:
        out = out.merge(nwp_bundle["slot"], on=["date", "slot"], how="left")
    if nwp_bundle.get("day") is not None:
        out = out.merge(nwp_bundle["day"], on=["date"], how="left")
    out["nwp_missing_flag"] = 0
    nwp_cols = [
        c for c in out.columns
        if c not in df.columns and c not in {"date"}
    ]
    if nwp_cols:
        out["nwp_missing_flag"] = out[nwp_cols].isna().all(axis=1).astype(int)
    return out.drop(columns=["date"])


def add_weather_market_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    eps = 1e-6
    if "wind_speed_100m" in out.columns and "风电预测值" in out.columns:
        out["wind_power_x_wind_pred"] = out["wind_speed_100m"] * out["风电预测值"]
    if "wind_power_proxy" in out.columns and "风电预测值" in out.columns:
        out["wind_proxy_x_wind_pred"] = out["wind_power_proxy"] * out["风电预测值"]
    if "effective_ghi" in out.columns and "光伏预测值" in out.columns:
        out["effective_ghi_x_pv_pred"] = out["effective_ghi"] * out["光伏预测值"]
        out["pv_weather_boundary"] = out["effective_ghi"] / (np.abs(out["光伏预测值"]) + eps)
    if "tcc_std" in out.columns and "光伏预测值" in out.columns:
        out["cloud_std_x_pv_pred"] = out["tcc_std"] * out["光伏预测值"]
    if "tcc_mean" in out.columns and "effective_ghi" in out.columns:
        out["solar_cloud_balance"] = out["effective_ghi"] * (1.0 - out["tcc_mean"].clip(0.0, 1.0))
    if "wind_power_proxy" in out.columns and "effective_ghi" in out.columns:
        out["renewable_weather_shape"] = out["wind_power_proxy"] + out["effective_ghi"]
    if "renewable_weather_shape" in out.columns and "系统负荷预测值" in out.columns:
        out["weather_netload_pressure"] = out["系统负荷预测值"] / (np.abs(out["renewable_weather_shape"]) + eps)
        out["renewable_penetration_weather"] = out["renewable_weather_shape"] / (np.abs(out["系统负荷预测值"]) + eps)
    if "wind_speed_diff4" in out.columns:
        out["wind_ramp_risk"] = np.abs(out["wind_speed_diff4"])
    if "wind_speed_diff8" in out.columns:
        out["wind_ramp_risk"] = out.get("wind_ramp_risk", 0.0) + 0.5 * np.abs(out["wind_speed_diff8"])
    if "effective_ghi_diff4" in out.columns:
        out["solar_ramp_risk"] = np.abs(out["effective_ghi_diff4"])
    if "effective_ghi" in out.columns:
        out["is_night_like"] = (out["effective_ghi"] <= 5.0).astype(int)
        out["is_strong_solar"] = (out["effective_ghi"] >= out["effective_ghi"].quantile(0.75)).astype(int)
    if "wind_speed_100m" in out.columns:
        out["is_high_wind"] = (out["wind_speed_100m"] >= out["wind_speed_100m"].quantile(0.75)).astype(int)
    if "day_wind_cv" in out.columns and "day_cloud_std" in out.columns:
        out["day_weather_risk"] = out["day_wind_cv"] + out["day_cloud_std"]
    if "day_price_volatility_proxy" in out.columns and "day_weather_risk" in out.columns:
        out["day_regime_risk"] = out["day_weather_risk"] + 0.2 * out["day_price_volatility_proxy"]
    if "day_ghi_sum" in out.columns and "day_cloud_mean" in out.columns:
        out["day_solar_confidence"] = out["day_ghi_sum"] * (1.0 - out["day_cloud_mean"].clip(0.0, 1.0))
    if "day_wind_mean" in out.columns and "day_wind_cv" in out.columns:
        out["day_wind_confidence"] = out["day_wind_mean"] / (1.0 + out["day_wind_cv"])
    if "day_solar_confidence" in out.columns and "day_wind_confidence" in out.columns:
        out["day_renewable_confidence"] = out["day_solar_confidence"] + out["day_wind_confidence"]
    return out


def add_weather_history_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    weather_cols = [
        "wind_speed_100m",
        "wind_power_proxy",
        "effective_ghi",
        "tcc_mean",
        "tcc_std",
        "t2m_celsius",
        "renewable_weather_shape",
        "weather_netload_pressure",
        "wind_ramp_risk",
        "solar_ramp_risk",
        "day_weather_risk",
        "day_regime_risk",
    ]
    weather_cols = [c for c in weather_cols if c in out.columns]
    if not weather_cols:
        return out
    out = add_lag_roll_features(out, weather_cols, 96, "wx")
    return out


def build_features(
    df: pd.DataFrame,
    config: dict[str, Any],
    nwp_bundle: dict[str, pd.DataFrame | None] | None = None,
) -> pd.DataFrame:
    datetime_col = config["data"]["datetime_col"]
    out = df.copy()
    out = add_time_features(out, datetime_col)
    out = add_system_features(out)
    out = merge_nwp_features(out, nwp_bundle, datetime_col=datetime_col)
    out = add_weather_market_features(out)
    out = add_day_shape_features(out, datetime_col)
    out = add_weather_history_features(out)

    lag_cols = [
        "系统负荷预测值",
        "风光总加预测值",
        "风电预测值",
        "光伏预测值",
        "net_load_pred",
        "bidding_space",
        "zero_marginal_ratio",
        "thermal_need_ratio",
    ]
    if config["features"].get("use_lag96_features", True):
        out = add_lag_roll_features(out, lag_cols, 96, "d1")
    if config["features"].get("use_roll96_features", True):
        out = add_lag_roll_features(out, lag_cols, 96, "hist")
    if config["features"].get("use_roll192_features", True):
        out = add_lag_roll_features(out, lag_cols, 192, "hist")
    return out


def apply_amplitude_enhancement(
    frame: pd.DataFrame,
    pred: np.ndarray,
    amplitude_scale: float,
    config: dict[str, Any],
) -> np.ndarray:
    if abs(float(amplitude_scale) - 1.0) < 1e-9:
        return np.asarray(pred, dtype=float)
    datetime_col = config["data"]["datetime_col"]
    tmp = frame[[datetime_col, "price_profile_blend"]].copy()
    tmp[datetime_col] = pd.to_datetime(tmp[datetime_col])
    tmp["date"] = tmp[datetime_col].dt.date
    tmp["pred"] = np.asarray(pred, dtype=float)
    outputs = []
    for _, g in tmp.groupby("date", sort=True):
        base = g["pred"].to_numpy(dtype=float)
        anchor = 0.5 * float(np.mean(base)) + 0.5 * float(np.mean(g["price_profile_blend"].to_numpy(dtype=float)))
        enhanced = anchor + float(amplitude_scale) * (base - anchor)
        outputs.append(enhanced)
    return np.concatenate(outputs, axis=0) if outputs else np.asarray(pred, dtype=float)


def split_by_complete_days(df: pd.DataFrame, datetime_col: str, val_ratio: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    out = df.copy().sort_values(datetime_col).reset_index(drop=True)
    out["date_tmp"] = pd.to_datetime(out[datetime_col]).dt.date
    dates = np.array(sorted(out["date_tmp"].unique()))
    n_val_days = max(1, int(round(len(dates) * float(val_ratio))))
    train_dates = set(dates[:-n_val_days])
    val_dates = set(dates[-n_val_days:])
    train_df = out[out["date_tmp"].isin(train_dates)].drop(columns=["date_tmp"]).reset_index(drop=True)
    val_df = out[out["date_tmp"].isin(val_dates)].drop(columns=["date_tmp"]).reset_index(drop=True)
    return train_df, val_df


def split_by_validation_months(
    df: pd.DataFrame,
    datetime_col: str,
    validation_months: list[int],
    min_train_days: int = 30,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """按自然月份构造验证集。

    用于测试集集中在 1-2 月时，让主验证集分布更接近线上。
    训练集使用非验证月份；如果月份匹配为空或训练天数过少，调用方回退到时间尾部切分。
    """
    out = df.copy().sort_values(datetime_col).reset_index(drop=True)
    ts = pd.to_datetime(out[datetime_col])
    months = {int(m) for m in validation_months}
    out["__date_tmp__"] = ts.dt.date
    out["__month_tmp__"] = ts.dt.month

    valid_df = out[out["__month_tmp__"].isin(months)].copy()
    train_df = out[~out["__month_tmp__"].isin(months)].copy()

    n_train_days = train_df["__date_tmp__"].nunique()
    n_valid_days = valid_df["__date_tmp__"].nunique()
    if n_valid_days <= 0 or n_train_days < int(min_train_days):
        raise ValueError(
            f"月份验证集不可用: validation_months={sorted(months)}, "
            f"train_days={n_train_days}, valid_days={n_valid_days}"
        )

    drop_cols = ["__date_tmp__", "__month_tmp__"]
    return (
        train_df.drop(columns=drop_cols).reset_index(drop=True),
        valid_df.drop(columns=drop_cols).reset_index(drop=True),
    )


def print_split_summary(name: str, train_df: pd.DataFrame, valid_df: pd.DataFrame, datetime_col: str) -> None:
    def _summary(df: pd.DataFrame) -> str:
        ts = pd.to_datetime(df[datetime_col])
        months = sorted(ts.dt.month.unique().tolist())
        return (
            f"rows={len(df)}, days={ts.dt.date.nunique()}, "
            f"range={ts.min().date()}~{ts.max().date()}, months={months}"
        )
    print(f"[split] {name}")
    print(f"[split] train: {_summary(train_df)}")
    print(f"[split] valid: {_summary(valid_df)}")


def build_rolling_splits(
    df: pd.DataFrame,
    datetime_col: str,
    n_folds: int,
    valid_days: int,
    step_days: int,
    min_train_days: int,
) -> list[tuple[str, pd.DataFrame, pd.DataFrame]]:
    out = df.copy().sort_values(datetime_col).reset_index(drop=True)
    out["date_tmp"] = pd.to_datetime(out[datetime_col]).dt.date
    dates = np.array(sorted(out["date_tmp"].unique()))
    total = len(dates)
    splits = []
    for i in range(n_folds):
        valid_end = total - i * step_days
        valid_start = valid_end - valid_days
        if valid_start <= min_train_days or valid_end > total:
            continue
        train_dates = set(dates[:valid_start])
        valid_dates = set(dates[valid_start:valid_end])
        train_df = out[out["date_tmp"].isin(train_dates)].drop(columns=["date_tmp"]).reset_index(drop=True)
        valid_df = out[out["date_tmp"].isin(valid_dates)].drop(columns=["date_tmp"]).reset_index(drop=True)
        if len(train_df) and len(valid_df):
            splits.append((f"rolling_{i+1}", train_df, valid_df))
    splits.reverse()
    return splits


def _feature_exists(cols: set[str], name: str) -> bool:
    return name in cols


def filter_feature_columns_by_mode(cols: list[str], config: dict[str, Any]) -> list[str]:
    """根据配置筛选最终进入模型的特征列。

    支持三种模式：
    - full/all：保留所有安全数值特征；
    - baseline_weather_lite：强 baseline + 适量气象特征；
    - baseline_weather_minimal：更保守的最后提交模式，只保留最稳定的 baseline 特征、竞价空间特征和少量物理含义明确的气象特征。
    """
    mode = str(config.get("features", {}).get("feature_mode", "full")).strip().lower()
    if mode in {"", "full", "all"}:
        return cols
    if mode not in {"baseline_weather_lite", "baseline_weather_minimal"}:
        raise ValueError(f"未知 feature_mode: {mode}")

    available = set(cols)

    raw_features = [
        "系统负荷预测值", "风光总加预测值", "联络线预测值",
        "风电预测值", "光伏预测值", "水电预测值", "非市场化机组预测值",
    ]

    time_features = [
        "hour", "dayofweek", "month", "is_weekend", "slot",
        "slot_sin", "slot_cos", "dow_sin", "dow_cos", "month_sin", "month_cos",
        "is_morning_peak", "is_evening_peak", "is_peak_hour",
    ]
    if mode == "baseline_weather_lite":
        time_features = ["minute", "day"] + time_features

    system_features = [
        "net_load_pred", "renewable_ratio", "wind_ratio_in_renewable", "pv_ratio_in_renewable",
        "tie_load_ratio", "hydro_load_ratio", "non_market_load_ratio", "wind_pv_consistency_gap",
        "bidding_space", "zero_marginal_supply", "zero_marginal_ratio", "thermal_need_ratio",
    ]

    if mode == "baseline_weather_minimal":
        day_shape_base = [
            "系统负荷预测值", "风光总加预测值", "风电预测值", "光伏预测值",
            "net_load_pred", "bidding_space", "thermal_need_ratio",
        ]
    else:
        day_shape_base = [
            "系统负荷预测值", "风光总加预测值", "风电预测值", "光伏预测值",
            "net_load_pred", "bidding_space", "zero_marginal_ratio", "thermal_need_ratio",
        ]
    day_shape_features: list[str] = []
    for base in day_shape_base:
        day_shape_features.extend([f"{base}_daily_z", f"{base}_daily_rank_pct"])

    profile_features = [
        "price_profile_slot", "price_profile_dow_slot", "price_profile_blend",
        "price_profile_rank_by_slot", "price_profile_low_rate_slot", "price_profile_high_rate_slot",
        "price_profile_low_rate_dow_slot", "price_profile_high_rate_dow_slot",
        "price_profile_dow_mean", "price_profile_dow_std", "price_profile_centered",
        "price_profile_spread_hint", "price_profile_spike_hint",
    ]

    # 外生变量前一天同刻/短滚动只保留强信号；minimal 不使用 weather lag 和 roll192。
    lag_bases = [
        "系统负荷预测值", "风光总加预测值", "风电预测值", "光伏预测值",
        "net_load_pred", "bidding_space",
    ]
    lag_features: list[str] = []
    for base in lag_bases:
        lag_features.append(f"{base}_d1_lag96")
        if mode == "baseline_weather_lite":
            lag_features.append(f"{base}_d1_rollmean96")
    if mode == "baseline_weather_lite":
        lag_features.extend(["net_load_pred_d1_rollstd96", "bidding_space_d1_rollstd96"])

    # 只保留能解释新能源效率、负荷压力和竞价空间的气象特征。
    weather_features = [
        "wind_speed_100m", "wind_power_proxy", "effective_ghi", "tcc_mean", "tcc_std",
        "t2m_celsius", "nwp_missing_flag",
        "wind_power_x_wind_pred", "wind_proxy_x_wind_pred",
        "effective_ghi_x_pv_pred", "pv_weather_boundary", "cloud_std_x_pv_pred",
        "solar_cloud_balance", "renewable_weather_shape", "weather_netload_pressure",
        "renewable_penetration_weather",
        "wind_ramp_risk", "solar_ramp_risk",
        "day_wind_cv", "day_cloud_std", "day_temp_range", "day_weather_risk", "day_regime_risk",
        "day_renewable_confidence",
    ]
    if mode == "baseline_weather_lite":
        weather_features.extend([
            "sp_mean", "tp_sum", "is_night_like", "is_strong_solar", "is_high_wind",
            "day_wind_mean", "day_cloud_mean", "day_ghi_sum", "day_price_volatility_proxy",
            "day_solar_confidence", "day_wind_confidence",
        ])

    weather_lag_features: list[str] = []
    if mode == "baseline_weather_lite":
        for base in [
            "wind_speed_100m", "effective_ghi", "tcc_mean",
            "renewable_weather_shape", "weather_netload_pressure",
            "wind_ramp_risk", "solar_ramp_risk",
        ]:
            weather_lag_features.extend([f"{base}_wx_lag96", f"{base}_wx_rollmean96"])

    wanted = (
        raw_features + time_features + system_features + day_shape_features
        + profile_features + lag_features + weather_features + weather_lag_features
    )

    selected: list[str] = []
    seen: set[str] = set()
    for c in wanted:
        if c in available and c not in seen:
            selected.append(c)
            seen.add(c)

    # 兜底：NWP 字段名不一致时，只补极少量关键词列；minimal 模式更严格。
    fallback_weather_keywords = (
        "wind_speed", "wind_power", "effective_ghi", "ghi", "tcc", "cloud",
        "t2m", "temp", "weather",
    )
    default_max = 6 if mode == "baseline_weather_minimal" else 16
    max_fallback_weather = int(config.get("features", {}).get("max_fallback_weather_features", default_max))
    fallback: list[str] = []
    for c in cols:
        lc = c.lower()
        if c in seen:
            continue
        if any(k in lc for k in fallback_weather_keywords):
            if "roll192" in lc or "hist_roll" in lc or "rollstd" in lc:
                continue
            fallback.append(c)
        if len(fallback) >= max_fallback_weather:
            break

    selected.extend(fallback)
    min_required = 35 if mode == "baseline_weather_minimal" else 40
    if len(selected) < min_required:
        raise RuntimeError(
            f"{mode} 特征过少: {len(selected)}。请检查原始特征和 NWP cache 是否正确合并。"
        )
    return selected


def get_feature_columns(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    target_col: str,
    datetime_col: str,
    config: dict[str, Any] | None = None,
) -> list[str]:
    excluded = {target_col, datetime_col}
    test_cols = set(test_df.columns)
    cols = []
    for c in train_df.columns:
        if c in excluded:
            continue
        if "实际值" in c:
            continue
        if c not in test_cols:
            continue
        if not pd.api.types.is_numeric_dtype(train_df[c]):
            continue
        cols.append(c)
    if config is not None:
        cols = filter_feature_columns_by_mode(cols, config)
    return cols


def prepare_matrix(
    train_df: pd.DataFrame,
    valid_df: pd.DataFrame,
    feature_cols: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    x_train = train_df[feature_cols].replace([np.inf, -np.inf], np.nan)
    fill_values = x_train.median(numeric_only=True).fillna(0.0)
    x_train = x_train.fillna(fill_values)
    x_valid = valid_df[feature_cols].replace([np.inf, -np.inf], np.nan).fillna(fill_values)
    return x_train, x_valid


def optimize_one_day_strategy(
    prices: np.ndarray,
    min_predicted_profit: float,
    points_per_day: int,
    window_size: int,
    power_abs: int,
) -> tuple[np.ndarray, float, int, int]:
    prices = np.asarray(prices, dtype=float)
    power = np.zeros(points_per_day, dtype=int)
    if len(prices) != points_per_day:
        return power, 0.0, -1, -1

    cumsum = np.concatenate([[0.0], np.cumsum(prices)])
    window_sum = cumsum[window_size:] - cumsum[:-window_size]
    best_profit = -np.inf
    best_tc = -1
    best_td = -1
    max_charge_start = points_per_day - 2 * window_size
    max_discharge_start = points_per_day - window_size

    for tc in range(0, max_charge_start + 1):
        charge_sum = window_sum[tc]
        for td in range(tc + window_size, max_discharge_start + 1):
            discharge_sum = window_sum[td]
            profit = float(power_abs) * (discharge_sum - charge_sum)
            if profit > best_profit:
                best_profit = profit
                best_tc = tc
                best_td = td

    if best_profit > float(min_predicted_profit):
        power[best_tc:best_tc + window_size] = -power_abs
        power[best_td:best_td + window_size] = power_abs
        return power, float(best_profit), int(best_tc), int(best_td)
    return power, 0.0, -1, -1


def build_threshold_grid(
    times: np.ndarray,
    pred_price: np.ndarray,
    points_per_day: int,
    window_size: int,
    power_abs: int,
    num_linear: int,
    percentiles: list[int],
) -> np.ndarray:
    tmp = pd.DataFrame({"times": pd.to_datetime(times), "pred": pred_price})
    tmp["date"] = tmp["times"].dt.date
    profits = []
    for _, g in tmp.groupby("date", sort=True):
        if len(g) != points_per_day:
            continue
        _, p, _, _ = optimize_one_day_strategy(
            g["pred"].to_numpy(dtype=float),
            min_predicted_profit=-np.inf,
            points_per_day=points_per_day,
            window_size=window_size,
            power_abs=power_abs,
        )
        profits.append(p)
    if not profits:
        return np.array([0.0], dtype=float)
    profits = np.asarray(profits, dtype=float)
    max_profit = max(1.0, float(np.nanmax(profits)))
    grid = np.unique(
        np.concatenate(
            [
                np.array([0.0], dtype=float),
                np.linspace(0.0, 0.95 * max_profit, int(num_linear), dtype=float),
                np.nanpercentile(profits, percentiles),
            ]
        )
    )
    grid = grid[np.isfinite(grid)]
    return np.sort(np.maximum(grid, 0.0))


def backtest_thresholds(
    times: np.ndarray,
    true_price: np.ndarray,
    pred_price: np.ndarray,
    threshold_grid: np.ndarray,
    points_per_day: int,
    window_size: int,
    power_abs: int,
) -> pd.DataFrame:
    df = pd.DataFrame({
        "times": pd.to_datetime(times),
        "true": np.asarray(true_price, dtype=float),
        "pred": np.asarray(pred_price, dtype=float),
    }).sort_values("times").reset_index(drop=True)
    df["date"] = df["times"].dt.date
    records = []
    for th in threshold_grid:
        daily_profits = []
        trade_days = 0
        negative_days = 0
        for _, g in df.groupby("date", sort=True):
            if len(g) != points_per_day:
                continue
            power, _, _, _ = optimize_one_day_strategy(
                g["pred"].to_numpy(dtype=float),
                min_predicted_profit=float(th),
                points_per_day=points_per_day,
                window_size=window_size,
                power_abs=power_abs,
            )
            actual = float(np.sum(g["true"].to_numpy(dtype=float) * power))
            daily_profits.append(actual)
            if np.any(power != 0):
                trade_days += 1
                if actual < 0:
                    negative_days += 1
        if daily_profits:
            records.append(
                {
                    "threshold": float(th),
                    "mean_daily_profit": float(np.mean(daily_profits)),
                    "total_profit": float(np.sum(daily_profits)),
                    "trade_days": int(trade_days),
                    "negative_profit_days": int(negative_days),
                    "total_days": int(len(daily_profits)),
                }
            )
    return pd.DataFrame(records).sort_values(
        ["mean_daily_profit", "negative_profit_days"],
        ascending=[False, True],
    ).reset_index(drop=True)


def evaluate_candidate(
    name: str,
    kind: str,
    model_names: list[str],
    weights: list[float],
    amplitude_scale: float,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    times: np.ndarray,
    config: dict[str, Any],
) -> CandidateResult:
    points_per_day = int(config["data"]["points_per_day"])
    window_size = int(config["strategy"]["window_size"])
    power_abs = int(config["strategy"]["power_abs"])
    threshold_grid = build_threshold_grid(
        times=times,
        pred_price=y_pred,
        points_per_day=points_per_day,
        window_size=window_size,
        power_abs=power_abs,
        num_linear=int(config["strategy"]["threshold_grid"]["num_linear"]),
        percentiles=list(config["strategy"]["threshold_grid"]["percentiles"]),
    )
    result = backtest_thresholds(
        times=times,
        true_price=y_true,
        pred_price=y_pred,
        threshold_grid=threshold_grid,
        points_per_day=points_per_day,
        window_size=window_size,
        power_abs=power_abs,
    )
    best = result.iloc[0]
    return CandidateResult(
        name=name,
        kind=kind,
        model_names=model_names,
        weights=weights,
        amplitude_scale=float(amplitude_scale),
        rmse=rmse(y_true, y_pred),
        mae=mae(y_true, y_pred),
        best_threshold=float(best["threshold"]),
        mean_daily_profit=float(best["mean_daily_profit"]),
        total_profit=float(best["total_profit"]),
        trade_days=int(best["trade_days"]),
        negative_profit_days=int(best["negative_profit_days"]),
    )


def fit_predict_model(model: Any, x_train: pd.DataFrame, y_train: pd.Series, x_valid: pd.DataFrame) -> np.ndarray:
    model.fit(x_train, y_train)
    pred = model.predict(x_valid)
    return np.asarray(pred, dtype=float)


def attach_rolling_scores(
    candidates: list[CandidateResult],
    full_feature_df: pd.DataFrame,
    feature_cols: list[str],
    config: dict[str, Any],
) -> None:
    datetime_col = config["data"]["datetime_col"]
    target_col = config["data"]["target_col"]
    random_state = int(config["training"]["random_state"])
    folds = build_rolling_splits(
        full_feature_df,
        datetime_col=datetime_col,
        n_folds=int(config["selection"]["rolling_folds"]),
        valid_days=int(config["selection"]["rolling_valid_days"]),
        step_days=int(config["selection"]["rolling_step_days"]),
        min_train_days=int(config["selection"]["rolling_min_train_days"]),
    )
    if not folds:
        return

    score_rows = []
    for cand in candidates:
        if cand.kind not in {"single", "blend"}:
            continue
    fold_cache: dict[str, dict[str, Any]] = {}
    required_models = sorted({model_name for cand in candidates for model_name in cand.model_names})
    for fold_name, train_df, valid_df in folds:
        fold_profile = fit_price_profile(train_df, target_col=target_col, datetime_col=datetime_col)
        train_df = apply_price_profile(train_df, fold_profile)
        valid_df = apply_price_profile(valid_df, fold_profile)
        x_train, x_valid = prepare_matrix(train_df, valid_df, feature_cols)
        y_train = train_df[target_col]
        y_valid = valid_df[target_col].to_numpy(dtype=float)
        preds: dict[str, np.ndarray] = {}
        for model_name in required_models:
            model = make_optional_model(model_name, random_state)
            if model is None:
                continue
            preds[model_name] = fit_predict_model(model, x_train, y_train, x_valid)
        fold_cache[fold_name] = {
            "valid_df": valid_df,
            "y_valid": y_valid,
            "preds": preds,
        }

    for cand in candidates:
        if cand.kind not in {"single", "blend"}:
            continue
        for fold_name, _, _ in folds:
            cache = fold_cache.get(fold_name, {})
            valid_df = cache.get("valid_df")
            y_valid = cache.get("y_valid")
            preds = cache.get("preds", {})
            if valid_df is None or y_valid is None:
                continue
            if not all(model_name in preds for model_name in cand.model_names):
                continue
            pred = np.zeros(len(y_valid), dtype=float)
            for model_name, weight in zip(cand.model_names, cand.weights):
                pred += float(weight) * preds[model_name]
            pred = apply_amplitude_enhancement(valid_df, pred, cand.amplitude_scale, config)
            fold_result = evaluate_candidate(
                name=cand.name,
                kind=cand.kind,
                model_names=cand.model_names,
                weights=cand.weights,
                amplitude_scale=cand.amplitude_scale,
                y_true=y_valid,
                y_pred=pred,
                times=valid_df[datetime_col].to_numpy(),
                config=config,
            )
            score_rows.append(
                {
                    "candidate": cand.name,
                    "fold_name": fold_name,
                    "mean_daily_profit": fold_result.mean_daily_profit,
                    "negative_profit_days": fold_result.negative_profit_days,
                }
            )

    if not score_rows:
        return

    score_df = pd.DataFrame(score_rows)
    std_penalty = float(config["selection"]["objective"]["std_penalty"])
    neg_penalty = float(config["selection"]["objective"]["negative_day_penalty"])
    grouped = score_df.groupby("candidate").agg(
        rolling_mean_profit=("mean_daily_profit", "mean"),
        rolling_std_profit=("mean_daily_profit", "std"),
        rolling_mean_neg_days=("negative_profit_days", "mean"),
    ).reset_index()
    grouped["rolling_std_profit"] = grouped["rolling_std_profit"].fillna(0.0)
    grouped["robust_score"] = (
        grouped["rolling_mean_profit"]
        - std_penalty * grouped["rolling_std_profit"]
        - neg_penalty * grouped["rolling_mean_neg_days"]
    )
    by_name = {row["candidate"]: row for _, row in grouped.iterrows()}
    for cand in candidates:
        row = by_name.get(cand.name)
        if row is None:
            continue
        cand.rolling_mean_profit = float(row["rolling_mean_profit"])
        cand.rolling_std_profit = float(row["rolling_std_profit"])
        cand.rolling_mean_neg_days = float(row["rolling_mean_neg_days"])
        cand.robust_score = float(row["robust_score"])


def choose_best_candidate(
    candidates: list[CandidateResult],
    config: dict[str, Any] | None = None,
) -> CandidateResult:
    """选择最终候选。

    最后一投更看重线上稳健性：如果 rolling robust_score 可用，默认优先选 robust_score
    最高的候选，而不是单一验证集收益最高的候选。可以通过
    selection.prefer_robust / selection.profit_gap_override_threshold 调整。
    """
    valid_robust = [c for c in candidates if c.robust_score is not None]
    if valid_robust:
        best_robust = sorted(
            valid_robust,
            key=lambda r: (r.robust_score, r.rolling_mean_profit or -np.inf, r.mean_daily_profit, -r.negative_profit_days),
            reverse=True,
        )[0]
        best_profit = sorted(
            candidates,
            key=lambda r: (r.mean_daily_profit, -r.negative_profit_days),
            reverse=True,
        )[0]

        selection_cfg = (config or {}).get("selection", {}) if isinstance(config, dict) else {}
        prefer_robust = bool(selection_cfg.get("prefer_robust", True))
        if prefer_robust:
            return best_robust

        gap = float(best_profit.mean_daily_profit - best_robust.mean_daily_profit)
        override_threshold = float(
            selection_cfg.get(
                "profit_gap_override_threshold",
                max(250.0, 0.03 * abs(best_profit.mean_daily_profit)),
            )
        )
        if gap > override_threshold:
            return best_profit
        return best_robust

    return sorted(
        candidates,
        key=lambda r: (r.mean_daily_profit, -r.negative_profit_days),
        reverse=True,
    )[0]


def predict_candidate_from_models(
    candidate: CandidateResult,
    pred_map: dict[str, np.ndarray],
    frame: pd.DataFrame | None = None,
    config: dict[str, Any] | None = None,
) -> np.ndarray:
    pred = np.zeros(len(next(iter(pred_map.values()))), dtype=float)
    for model_name, weight in zip(candidate.model_names, candidate.weights):
        pred += float(weight) * pred_map[model_name]
    if frame is not None and config is not None:
        pred = apply_amplitude_enhancement(frame, pred, candidate.amplitude_scale, config)
    return pred


def _normalized_rank(s: pd.Series) -> pd.Series:
    return s.rank(pct=True).fillna(0.5)


def build_daily_signal_frame(
    frame: pd.DataFrame,
    pred_map: dict[str, np.ndarray],
    candidate: CandidateResult,
    config: dict[str, Any],
) -> pd.DataFrame:
    datetime_col = config["data"]["datetime_col"]
    points_per_day = int(config["data"]["points_per_day"])
    window_size = int(config["strategy"]["window_size"])
    power_abs = int(config["strategy"]["power_abs"])
    final_pred = predict_candidate_from_models(candidate, pred_map, frame=frame, config=config)

    tmp = frame[[datetime_col]].copy()
    tmp[datetime_col] = pd.to_datetime(tmp[datetime_col])
    tmp["date"] = tmp[datetime_col].dt.date
    tmp["final_pred"] = final_pred
    for model_name, pred in pred_map.items():
        tmp[f"pred_{model_name}"] = pred

    day_level_cols = [
        "day_wind_cv",
        "day_cloud_std",
        "day_temp_range",
        "day_price_volatility_proxy",
        "day_regime_risk",
    ]
    extra = frame.copy()
    extra["date"] = pd.to_datetime(extra[datetime_col]).dt.date
    for col in day_level_cols:
        if col not in extra.columns:
            extra[col] = 0.0
    day_info = extra.groupby("date")[day_level_cols].first().reset_index()

    rows = []
    single_model_names = [name for name in pred_map.keys()]
    for date, g in tmp.groupby("date", sort=True):
        if len(g) != points_per_day:
            continue
        power, pred_profit, tc, td = optimize_one_day_strategy(
            g["final_pred"].to_numpy(dtype=float),
            min_predicted_profit=-np.inf,
            points_per_day=points_per_day,
            window_size=window_size,
            power_abs=power_abs,
        )

        model_profits = []
        tcs = []
        tds = []
        for model_name in single_model_names:
            _, p, mtc, mtd = optimize_one_day_strategy(
                g[f"pred_{model_name}"].to_numpy(dtype=float),
                min_predicted_profit=-np.inf,
                points_per_day=points_per_day,
                window_size=window_size,
                power_abs=power_abs,
            )
            model_profits.append(float(p))
            tcs.append(float(mtc))
            tds.append(float(mtd))

        row = {
            "date": date,
            "predicted_day_profit": float(pred_profit),
            "best_charge_start": int(tc),
            "best_discharge_start": int(td),
            "ensemble_profit_mean": float(np.mean(model_profits)),
            "ensemble_profit_std": float(np.std(model_profits, ddof=0)),
            "ensemble_profit_p25": float(np.quantile(model_profits, 0.25)),
            "ensemble_profit_p10": float(np.quantile(model_profits, 0.10)),
            "window_tc_std": float(np.std(tcs, ddof=0)),
            "window_td_std": float(np.std(tds, ddof=0)),
        }
        row["window_dispersion"] = row["window_tc_std"] + row["window_td_std"]
        row["uncertainty_ratio"] = row["ensemble_profit_std"] / (abs(row["ensemble_profit_mean"]) + 1e-6)
        row["lower_bound_profit"] = min(row["predicted_day_profit"], row["ensemble_profit_p10"])
        rows.append(row)

    signal = pd.DataFrame(rows)
    if len(signal) == 0:
        return signal
    signal = signal.merge(day_info, on="date", how="left")
    for col in day_level_cols:
        if col not in signal.columns:
            signal[col] = 0.0
    signal["weather_risk_score"] = (
        _normalized_rank(signal["day_wind_cv"])
        + _normalized_rank(signal["day_cloud_std"])
        + _normalized_rank(signal["day_temp_range"])
        + _normalized_rank(signal["day_price_volatility_proxy"])
    ) / 4.0
    signal["window_dispersion_score"] = _normalized_rank(signal["window_dispersion"])
    signal["combined_uncertainty"] = (
        signal["uncertainty_ratio"]
        + float(config["strategy"]["gate_search"]["weather_risk_weight"]) * signal["weather_risk_score"]
        + float(config["strategy"]["gate_search"]["window_dispersion_weight"]) * signal["window_dispersion_score"]
    )
    return signal


def backtest_gate_rules(
    signal_df: pd.DataFrame,
    truth_frame: pd.DataFrame,
    score_thresholds: np.ndarray,
    uncertainty_thresholds: np.ndarray,
    config: dict[str, Any],
) -> pd.DataFrame:
    if len(signal_df) == 0:
        return pd.DataFrame()
    datetime_col = config["data"]["datetime_col"]
    points_per_day = int(config["data"]["points_per_day"])
    window_size = int(config["strategy"]["window_size"])
    power_abs = int(config["strategy"]["power_abs"])

    truth = truth_frame[[datetime_col, config["data"]["target_col"]]].copy()
    truth[datetime_col] = pd.to_datetime(truth[datetime_col])
    truth["date"] = truth[datetime_col].dt.date
    truth_by_day = {d: g for d, g in truth.groupby("date", sort=True)}

    records = []
    for score_th in score_thresholds:
        for unc_th in uncertainty_thresholds:
            daily_profits = []
            trade_days = 0
            negative_days = 0
            for row in signal_df.itertuples(index=False):
                g = truth_by_day.get(row.date)
                if g is None or len(g) != points_per_day:
                    continue
                trade = (
                    float(row.lower_bound_profit) >= float(score_th)
                    and float(row.combined_uncertainty) <= float(unc_th)
                )
                power = np.zeros(points_per_day, dtype=int)
                if trade:
                    power[
                        int(row.best_charge_start):int(row.best_charge_start) + window_size
                    ] = -power_abs
                    power[
                        int(row.best_discharge_start):int(row.best_discharge_start) + window_size
                    ] = power_abs
                actual = float(np.sum(g[config["data"]["target_col"]].to_numpy(dtype=float) * power))
                daily_profits.append(actual)
                if trade:
                    trade_days += 1
                    if actual < 0:
                        negative_days += 1

            if daily_profits:
                records.append(
                    {
                        "score_threshold": float(score_th),
                        "uncertainty_threshold": float(unc_th),
                        "mean_daily_profit": float(np.mean(daily_profits)),
                        "total_profit": float(np.sum(daily_profits)),
                        "std_daily_profit": float(np.std(daily_profits, ddof=0)),
                        "trade_days": int(trade_days),
                        "negative_profit_days": int(negative_days),
                        "total_days": int(len(daily_profits)),
                    }
                )
    if not records:
        return pd.DataFrame()

    out = pd.DataFrame(records)
    gate_cfg = config["strategy"].get("gate_search", {})
    min_trade_ratio = float(gate_cfg.get("min_trade_ratio", 0.0))
    max_trade_ratio = float(gate_cfg.get("max_trade_ratio", 1.0))
    if min_trade_ratio > 0 or max_trade_ratio < 1.0:
        min_trade_days = np.ceil(out["total_days"].astype(float) * min_trade_ratio).astype(int)
        max_trade_days = np.floor(out["total_days"].astype(float) * max_trade_ratio).astype(int)
        filtered = out[
            (out["trade_days"].astype(int) >= min_trade_days)
            & (out["trade_days"].astype(int) <= max_trade_days)
        ].copy()
        if len(filtered) > 0:
            out = filtered

    std_penalty = float(gate_cfg.get("std_penalty", 0.0))
    neg_penalty = float(gate_cfg.get("negative_day_penalty", 0.0))
    out["gate_robust_score"] = (
        out["mean_daily_profit"]
        - std_penalty * out["std_daily_profit"]
        - neg_penalty * out["negative_profit_days"]
    )

    select_by = str(gate_cfg.get("select_by", "robust_score"))
    if select_by == "mean_profit":
        sort_cols = ["mean_daily_profit", "negative_profit_days", "std_daily_profit"]
        ascending = [False, True, True]
    else:
        sort_cols = ["gate_robust_score", "mean_daily_profit", "negative_profit_days", "std_daily_profit"]
        ascending = [False, False, True, True]

    return out.sort_values(sort_cols, ascending=ascending).reset_index(drop=True)


def build_gate_grid(signal_df: pd.DataFrame, config: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    score_values = signal_df["lower_bound_profit"].to_numpy(dtype=float)
    score_thresholds = np.unique(
        np.concatenate(
            [
                np.array([0.0], dtype=float),
                np.nanpercentile(score_values, config["strategy"]["threshold_grid"]["percentiles"]),
            ]
        )
    )
    unc_values = signal_df["combined_uncertainty"].to_numpy(dtype=float)
    unc_thresholds = np.unique(
        np.concatenate(
            [
                np.array([np.inf], dtype=float),
                np.nanpercentile(unc_values, config["strategy"]["gate_search"]["uncertainty_percentiles"]),
            ]
        )
    )
    return np.sort(score_thresholds), np.sort(unc_thresholds)


def build_robust_gate_rule(
    candidate: CandidateResult,
    feature_df: pd.DataFrame,
    feature_cols: list[str],
    config: dict[str, Any],
) -> tuple[dict[str, float], pd.DataFrame]:
    datetime_col = config["data"]["datetime_col"]
    target_col = config["data"]["target_col"]
    random_state = int(config["training"]["random_state"])
    folds = build_rolling_splits(
        feature_df,
        datetime_col=datetime_col,
        n_folds=int(config["selection"]["rolling_folds"]),
        valid_days=int(config["selection"]["rolling_valid_days"]),
        step_days=int(config["selection"]["rolling_step_days"]),
        min_train_days=int(config["selection"]["rolling_min_train_days"]),
    )
    rows = []
    score_thresholds = []
    uncertainty_thresholds = []
    for fold_name, train_df, valid_df in folds:
        fold_profile = fit_price_profile(train_df, target_col=target_col, datetime_col=datetime_col)
        train_df = apply_price_profile(train_df, fold_profile)
        valid_df = apply_price_profile(valid_df, fold_profile)
        x_train, x_valid = prepare_matrix(train_df, valid_df, feature_cols)
        y_train = train_df[target_col]
        preds = {}
        for model_name in config["training"]["model_candidates"]:
            model = make_optional_model(model_name, random_state)
            if model is None:
                continue
            preds[model_name] = fit_predict_model(model, x_train, y_train, x_valid)
        if not all(model_name in preds for model_name in candidate.model_names):
            continue
        signal = build_daily_signal_frame(
            frame=valid_df,
            pred_map=preds,
            candidate=candidate,
            config=config,
        )
        if len(signal) == 0:
            continue
        score_grid, unc_grid = build_gate_grid(signal, config)
        backtest = backtest_gate_rules(
            signal_df=signal,
            truth_frame=valid_df,
            score_thresholds=score_grid,
            uncertainty_thresholds=unc_grid,
            config=config,
        )
        if len(backtest) == 0:
            continue
        best = backtest.iloc[0]
        rows.append({"fold_name": fold_name, **best.to_dict()})
        score_thresholds.append(float(best["score_threshold"]))
        uncertainty_thresholds.append(float(best["uncertainty_threshold"]))

    if not score_thresholds:
        return {
            "score_threshold": float(candidate.best_threshold),
            "uncertainty_threshold": float("inf"),
        }, pd.DataFrame()

    robust_score_th = float(
        np.quantile(
            np.asarray(score_thresholds, dtype=float),
            float(config["strategy"]["robust_gate"]["score_quantile"]),
        )
    )
    if bool(config["strategy"]["robust_threshold"].get("floor_at_main_best", True)):
        robust_score_th = max(robust_score_th, float(candidate.best_threshold))
    finite_unc = np.asarray([x for x in uncertainty_thresholds if np.isfinite(x)], dtype=float)
    robust_unc_th = float("inf")
    if len(finite_unc) > 0:
        robust_unc_th = float(
            np.quantile(
                finite_unc,
                float(config["strategy"]["robust_gate"]["uncertainty_quantile"]),
            )
        )
    return {
        "score_threshold": robust_score_th,
        "uncertainty_threshold": robust_unc_th,
    }, pd.DataFrame(rows)


def safeguard_gate_rule(
    gate_rule: dict[str, float],
    signal_df: pd.DataFrame,
    truth_frame: pd.DataFrame,
    candidate: CandidateResult,
    config: dict[str, Any],
) -> dict[str, float]:
    if len(signal_df) == 0:
        return {
            "score_threshold": float(candidate.best_threshold),
            "uncertainty_threshold": float("inf"),
        }
    result = backtest_gate_rules(
        signal_df=signal_df,
        truth_frame=truth_frame,
        score_thresholds=np.array([float(gate_rule["score_threshold"])]),
        uncertainty_thresholds=np.array([float(gate_rule["uncertainty_threshold"])]),
        config=config,
    )
    if len(result) == 0:
        return {
            "score_threshold": float(candidate.best_threshold),
            "uncertainty_threshold": float("inf"),
        }
    best = result.iloc[0]
    if int(best["trade_days"]) <= 0:
        return {
            "score_threshold": float(candidate.best_threshold),
            "uncertainty_threshold": float("inf"),
        }
    return gate_rule



def adjust_gate_rule_by_test_signal(
    gate_rule: dict[str, float],
    test_signal: pd.DataFrame,
    config: dict[str, Any],
) -> dict[str, float]:
    """仅利用测试集预测信号约束交易频率，不使用任何测试标签。

    上一次 53/59 交易过度积极。本函数在测试信号上估计按当前 gate 会交易多少天，
    如果超过 max_test_trade_ratio，则提高 score_threshold 到刚好压低交易频率的水平。
    """
    gate_cfg = config.get("strategy", {}).get("gate_search", {})
    max_ratio = gate_cfg.get("max_test_trade_ratio")
    if max_ratio is None or len(test_signal) == 0:
        return gate_rule
    max_ratio = float(max_ratio)
    if not (0.0 < max_ratio < 1.0):
        return gate_rule

    out = test_signal.copy()
    base_unc = float(gate_rule.get("uncertainty_threshold", float("inf")))
    score_th = float(gate_rule.get("score_threshold", 0.0))
    out["__eligible_unc__"] = out["combined_uncertainty"].astype(float) <= base_unc
    out["__trade__"] = out["__eligible_unc__"] & (out["lower_bound_profit"].astype(float) >= score_th)
    current_trades = int(out["__trade__"].sum())
    max_trades = max(1, int(np.floor(len(out) * max_ratio)))
    if current_trades <= max_trades:
        return gate_rule

    eligible_scores = out.loc[out["__eligible_unc__"], "lower_bound_profit"].astype(float).sort_values(ascending=False).to_numpy()
    if len(eligible_scores) == 0:
        return gate_rule
    # 第 max_trades 个候选的分数作为阈值；再略微上浮，避免并列值导致交易数仍过多。
    idx = min(max_trades - 1, len(eligible_scores) - 1)
    adjusted_score = max(score_th, float(eligible_scores[idx]) + 1e-6)
    print(
        f"[gate] cap test trades: {current_trades}/{len(out)} -> <= {max_trades}/{len(out)}, "
        f"score_th {score_th:.2f} -> {adjusted_score:.2f}"
    )
    return {
        "score_threshold": adjusted_score,
        "uncertainty_threshold": base_unc,
    }


def make_submission(
    frame: pd.DataFrame,
    pred_map: dict[str, np.ndarray],
    candidate: CandidateResult,
    gate_rule: dict[str, float],
    config: dict[str, Any],
) -> pd.DataFrame:
    datetime_col = config["data"]["datetime_col"]
    points_per_day = int(config["data"]["points_per_day"])
    window_size = int(config["strategy"]["window_size"])
    power_abs = int(config["strategy"]["power_abs"])
    signal = build_daily_signal_frame(frame=frame, pred_map=pred_map, candidate=candidate, config=config)
    pred_price = predict_candidate_from_models(candidate, pred_map, frame=frame, config=config)
    df = pd.DataFrame({datetime_col: pd.to_datetime(frame[datetime_col].to_numpy()), "pred": pred_price})
    df["date"] = df[datetime_col].dt.date
    signal_by_day = {row["date"]: row for _, row in signal.iterrows()}
    outputs = []
    for _, g in df.groupby("date", sort=True):
        if len(g) != points_per_day:
            continue
        power, predicted_day_profit, charge_start, discharge_start = optimize_one_day_strategy(
            g["pred"].to_numpy(dtype=float),
            min_predicted_profit=-np.inf,
            points_per_day=points_per_day,
            window_size=window_size,
            power_abs=power_abs,
        )
        day_signal = signal_by_day.get(g["date"].iloc[0])
        trade = False
        lower_bound_profit = 0.0
        combined_uncertainty = float("inf")
        if day_signal is not None:
            lower_bound_profit = float(day_signal["lower_bound_profit"])
            combined_uncertainty = float(day_signal["combined_uncertainty"])
            trade = (
                lower_bound_profit >= float(gate_rule["score_threshold"])
                and combined_uncertainty <= float(gate_rule["uncertainty_threshold"])
            )
        if not trade:
            power = np.zeros(points_per_day, dtype=int)
        outputs.append(
            pd.DataFrame(
                {
                    datetime_col: g[datetime_col].to_numpy(),
                    "实时价格": g["pred"].to_numpy(dtype=float),
                    "power": power,
                    "predicted_day_profit": predicted_day_profit,
                    "lower_bound_profit": lower_bound_profit,
                    "combined_uncertainty": combined_uncertainty,
                    "best_charge_start": int(charge_start),
                    "best_discharge_start": int(discharge_start),
                }
            )
        )
    if not outputs:
        return pd.DataFrame(columns=[datetime_col, "实时价格", "power", "predicted_day_profit"])
    return pd.concat(outputs, axis=0).reset_index(drop=True)


def main() -> None:
    cfg = load_config(CONFIG_PATH)
    output_dir = Path(cfg["paths"]["output_dir"])
    pred_dir = output_dir / "predictions"
    sub_dir = output_dir / "submissions"
    report_dir = output_dir / "reports"
    for p in [output_dir, pred_dir, sub_dir, report_dir]:
        ensure_dir(p)

    train_df, test_df = load_data(cfg)
    nwp_bundle = load_nwp_bundle(cfg)
    print("[step] building features...")
    train_feat_base = build_features(train_df, cfg, nwp_bundle=nwp_bundle)
    test_feat_base = build_features(test_df, cfg, nwp_bundle=nwp_bundle)
    train_feat = train_feat_base.copy()
    test_feat = test_feat_base.copy()

    datetime_col = cfg["data"]["datetime_col"]
    validation_months = cfg["data"].get("validation_months")
    if validation_months:
        try:
            train_part, valid_part = split_by_validation_months(
                train_feat,
                datetime_col=datetime_col,
                validation_months=[int(m) for m in validation_months],
                min_train_days=int(cfg["data"].get("month_validation_min_train_days", 30)),
            )
            print_split_summary("month_validation", train_part, valid_part, datetime_col)
        except Exception as exc:
            print(f"[warn] month validation failed: {exc}. fallback to tail validation_ratio.")
            train_part, valid_part = split_by_complete_days(
                train_feat,
                datetime_col=datetime_col,
                val_ratio=float(cfg["data"]["validation_ratio"]),
            )
            print_split_summary("tail_validation", train_part, valid_part, datetime_col)
    else:
        train_part, valid_part = split_by_complete_days(
            train_feat,
            datetime_col=datetime_col,
            val_ratio=float(cfg["data"]["validation_ratio"]),
        )
        print_split_summary("tail_validation", train_part, valid_part, datetime_col)
    profile = fit_price_profile(
        train_part,
        target_col=cfg["data"]["target_col"],
        datetime_col=cfg["data"]["datetime_col"],
    )
    train_part = apply_price_profile(train_part, profile)
    valid_part = apply_price_profile(valid_part, profile)
    test_feat = apply_price_profile(test_feat, profile)
    train_feat = apply_price_profile(train_feat, profile)

    feature_cols = get_feature_columns(
        train_df=train_part,
        test_df=test_feat,
        target_col=cfg["data"]["target_col"],
        datetime_col=cfg["data"]["datetime_col"],
        config=cfg,
    )
    nwp_feature_count = sum(
        1 for c in feature_cols
        if ("wind_" in c) or ("ghi" in c) or ("tcc" in c) or ("day_wind" in c) or ("day_cloud" in c)
    )
    print(f"[step] feature_count={len(feature_cols)}, nwp_feature_count={nwp_feature_count}")
    x_train, x_valid = prepare_matrix(train_part, valid_part, feature_cols)
    y_train = train_part[cfg["data"]["target_col"]]
    y_valid = valid_part[cfg["data"]["target_col"]].to_numpy(dtype=float)

    candidates: list[CandidateResult] = []
    train_preds: dict[str, np.ndarray] = {}
    valid_preds: dict[str, np.ndarray] = {}
    random_state = int(cfg["training"]["random_state"])
    amplitude_scales = [float(x) for x in cfg["training"].get("amplitude_scales", [1.0])]

    for name in cfg["training"]["model_candidates"]:
        print(f"[step] training base model: {name}")
        model = make_optional_model(name, random_state)
        if model is None:
            continue
        train_pred = fit_predict_model(model, x_train, y_train, x_train)
        # refit clean instance for valid to avoid state mismatch in fallback custom models
        model = make_optional_model(name, random_state)
        valid_pred = fit_predict_model(model, x_train, y_train, x_valid)
        train_preds[name] = train_pred
        valid_preds[name] = valid_pred
        for amplitude_scale in amplitude_scales:
            cand_name = name if abs(amplitude_scale - 1.0) < 1e-9 else f"{name}_amp_{amplitude_scale:g}"
            amp_valid_pred = apply_amplitude_enhancement(valid_part, valid_pred, amplitude_scale, cfg)
            candidates.append(
                evaluate_candidate(
                    name=cand_name,
                    kind="single",
                    model_names=[name],
                    weights=[1.0],
                    amplitude_scale=amplitude_scale,
                    y_true=y_valid,
                    y_pred=amp_valid_pred,
                    times=valid_part[cfg["data"]["datetime_col"]].to_numpy(),
                    config=cfg,
                )
            )

    single_sorted = sorted(candidates, key=lambda r: r.mean_daily_profit, reverse=True)
    if cfg["training"].get("enable_blend_top2_70_30", True) and len(single_sorted) >= 2:
        top2 = []
        used_base_names: set[str] = set()
        for cand in single_sorted:
            base_name = cand.model_names[0]
            if base_name in used_base_names:
                continue
            top2.append(base_name)
            used_base_names.add(base_name)
            if len(top2) == 2:
                break
        if len(top2) == 2:
            weights = [0.7, 0.3]
            blend_valid_base = 0.7 * valid_preds[top2[0]] + 0.3 * valid_preds[top2[1]]
            for amplitude_scale in amplitude_scales:
                cand_name = "blend_top2_70_30" if abs(amplitude_scale - 1.0) < 1e-9 else f"blend_top2_70_30_amp_{amplitude_scale:g}"
                blend_valid = apply_amplitude_enhancement(valid_part, blend_valid_base, amplitude_scale, cfg)
                candidates.append(
                    evaluate_candidate(
                        name=cand_name,
                        kind="blend",
                        model_names=top2,
                        weights=weights,
                        amplitude_scale=amplitude_scale,
                        y_true=y_valid,
                        y_pred=blend_valid,
                        times=valid_part[cfg["data"]["datetime_col"]].to_numpy(),
                        config=cfg,
                    )
                )

    if cfg["training"].get("enable_blend_top3_equal", True) and len(single_sorted) >= 3:
        top3 = []
        used_base_names = set()
        for cand in sorted(candidates, key=lambda r: r.mean_daily_profit, reverse=True):
            if cand.kind != "single":
                continue
            base_name = cand.model_names[0]
            if base_name in used_base_names:
                continue
            if base_name not in valid_preds:
                continue
            top3.append(base_name)
            used_base_names.add(base_name)
            if len(top3) == 3:
                break
        if len(top3) == 3:
            weights = [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]
            blend_valid_base = sum(w * valid_preds[m] for m, w in zip(top3, weights))
            for amplitude_scale in amplitude_scales:
                cand_name = "blend_top3_equal" if abs(amplitude_scale - 1.0) < 1e-9 else f"blend_top3_equal_amp_{amplitude_scale:g}"
                blend_valid = apply_amplitude_enhancement(valid_part, blend_valid_base, amplitude_scale, cfg)
                candidates.append(
                    evaluate_candidate(
                        name=cand_name,
                        kind="blend",
                        model_names=top3,
                        weights=weights,
                        amplitude_scale=amplitude_scale,
                        y_true=y_valid,
                        y_pred=blend_valid,
                        times=valid_part[cfg["data"]["datetime_col"]].to_numpy(),
                        config=cfg,
                    )
                )

    attach_rolling_scores(candidates, train_feat_base, feature_cols, cfg)
    best = choose_best_candidate(candidates, cfg)
    print(f"[step] best candidate on selection: {best.name}")

    full_profile = fit_price_profile(
        train_feat_base,
        target_col=cfg["data"]["target_col"],
        datetime_col=cfg["data"]["datetime_col"],
    )
    train_feat_full = apply_price_profile(train_feat_base.copy(), full_profile)
    test_feat_full = apply_price_profile(test_feat_base.copy(), full_profile)

    full_x_train, full_x_test = prepare_matrix(train_feat_full, test_feat_full, feature_cols)
    full_y_train = train_feat_full[cfg["data"]["target_col"]]
    full_pred_map: dict[str, np.ndarray] = {}
    for model_name in cfg["training"]["model_candidates"]:
        model = make_optional_model(model_name, random_state)
        if model is None:
            continue
        full_pred_map[model_name] = fit_predict_model(model, full_x_train, full_y_train, full_x_test)
    if not all(model_name in full_pred_map for model_name in best.model_names):
        raise RuntimeError(f"最终模型不可用: {best.model_names}")
    full_test_pred = predict_candidate_from_models(best, full_pred_map, frame=test_feat_full, config=cfg)

    gate_rule, rolling_thresholds = build_robust_gate_rule(best, train_feat_base, feature_cols, cfg)
    main_valid_signal = build_daily_signal_frame(valid_part, valid_preds, best, cfg)

    # 当主验证集按 1-2 月构造时，优先用主验证集搜索门控阈值，避免 rolling tail folds
    # 把 gate 拉回秋冬/年末分布。
    if bool(cfg["strategy"].get("gate_search", {}).get("prefer_main_validation", False)):
        score_grid, unc_grid = build_gate_grid(main_valid_signal, cfg)
        main_gate_bt = backtest_gate_rules(
            signal_df=main_valid_signal,
            truth_frame=valid_part,
            score_thresholds=score_grid,
            uncertainty_thresholds=unc_grid,
            config=cfg,
        )
        if len(main_gate_bt) > 0:
            main_best_gate = main_gate_bt.iloc[0]
            gate_rule = {
                "score_threshold": float(main_best_gate["score_threshold"]),
                "uncertainty_threshold": float(main_best_gate["uncertainty_threshold"]),
            }
            main_gate_bt.to_csv(report_dir / "main_validation_gate_search.csv", index=False, encoding="utf-8-sig")
            print(
                f"[gate] prefer main validation gate: "
                f"score_th={gate_rule['score_threshold']:.2f}, "
                f"unc_th={gate_rule['uncertainty_threshold']:.4f}"
            )

    gate_rule = safeguard_gate_rule(gate_rule, main_valid_signal, valid_part, best, cfg)
    valid_signal = build_daily_signal_frame(valid_part, valid_preds, best, cfg)
    test_signal = build_daily_signal_frame(test_feat_full, full_pred_map, best, cfg)
    gate_rule = adjust_gate_rule_by_test_signal(gate_rule, test_signal, cfg)
    print(
        f"[step] gate rule score_th={gate_rule['score_threshold']:.2f}, "
        f"unc_th={gate_rule['uncertainty_threshold']:.4f}"
    )
    submission = make_submission(
        frame=test_feat_full,
        pred_map=full_pred_map,
        candidate=best,
        gate_rule=gate_rule,
        config=cfg,
    )

    valid_gate_backtest = backtest_gate_rules(
        signal_df=valid_signal,
        truth_frame=valid_part,
        score_thresholds=np.array([float(gate_rule["score_threshold"])]),
        uncertainty_thresholds=np.array([float(gate_rule["uncertainty_threshold"])]),
        config=cfg,
    )
    valid_signal.to_csv(report_dir / "valid_daily_signal.csv", index=False, encoding="utf-8-sig")
    test_signal.to_csv(report_dir / "test_daily_signal.csv", index=False, encoding="utf-8-sig")
    valid_gate_backtest.to_csv(report_dir / "valid_gate_backtest.csv", index=False, encoding="utf-8-sig")
    submission.to_csv(report_dir / "submission_debug.csv", index=False, encoding="utf-8-sig")

    pd.DataFrame([c.__dict__ for c in sorted(candidates, key=lambda r: r.mean_daily_profit, reverse=True)]).to_csv(
        report_dir / "model_selection.csv",
        index=False,
        encoding="utf-8-sig",
    )
    rolling_thresholds.to_csv(report_dir / "rolling_thresholds.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(
        {
            cfg["data"]["datetime_col"]: test_feat_full[cfg["data"]["datetime_col"]].to_numpy(),
            cfg["data"]["target_col"]: full_test_pred,
        }
    ).to_csv(pred_dir / "predicted_price.csv", index=False)
    submission[[cfg["data"]["datetime_col"], "实时价格", "power"]].to_csv(
        sub_dir / "output.csv",
        index=False,
    )
    with (report_dir / "final_selection.json").open("w", encoding="utf-8") as f:
        json.dump(
            {
                "best_candidate": best.__dict__,
                "feature_count": len(feature_cols),
                "feature_mode": cfg.get("features", {}).get("feature_mode", "full"),
                "gate_rule": gate_rule,
                "used_nwp_slot_cache": bool(cfg["features"].get("use_nwp_slot_cache", False)),
                "used_nwp_day_cache": bool(cfg["features"].get("use_nwp_day_cache", False)),
            },
            f,
            ensure_ascii=False,
            indent=2,
        )
    print("[done] prob project finished.")
    print(
        f"[best] {best.name}, val_profit={best.mean_daily_profit:.4f}, "
        f"main_threshold={best.best_threshold:.2f}, gate_score_th={gate_rule['score_threshold']:.2f}, "
        f"gate_unc_th={gate_rule['uncertainty_threshold']:.4f}"
    )
    print(f"[output] {sub_dir / 'output.csv'}")


if __name__ == "__main__":
    main()
