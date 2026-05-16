"""
diagnose_nwp_spatial_aggregation_FIXED.py
=========================================

Purpose
-------
Diagnose whether NWP spatial aggregation washes out useful local weather signals
for wind/PV forecasts, using the actual NetCDF structure of the competition data.

This script does NOT train any model and does NOT write output files. It only prints:
1. Correlation between global spatial aggregations and competition forecast columns.
2. Grid-cell level correlation summary.
3. Train-selected top grid cells and their validation correlations.

Critical fixes vs older diagnostic script
----------------------------------------
The competition NWP files have the following actual structure:

    data(time, lead_time, channel, lat, lon)

with:

    time       = UTC forecast initialization time, e.g. 2025-01-01T16:00:00
    lead_time  = 0..23 forecast horizon hours
    channel    = ['ghi', 'sp', 't2m', 'tcc', 'tp', 'u100', 'v100']

Therefore valid forecast time must be constructed as:

    valid_time_utc   = ds['time'][0] + lead_time hours
    valid_time_local = valid_time_utc + 8 hours

The old diagnostic wrongly treated the second data dimension as channel and the
third as hour, which resulted in only ~7 aligned hours per file and invalid
correlations.

Usage
-----
Run from project root:

    python diagnose_nwp_spatial_aggregation_FIXED.py --sample-step 2

Optional:

    python diagnose_nwp_spatial_aggregation_FIXED.py --config configs/config.yaml --sample-step 2
    python diagnose_nwp_spatial_aggregation_FIXED.py --start-date 2025-01-01 --end-date 2025-12-31

If full-grid scanning is slow, increase --sample-step to 2 or 3. sample-step=1 scans all grid cells.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Optional, Tuple

import numpy as np
import pandas as pd
import yaml

try:
    import xarray as xr
except ImportError as exc:
    raise ImportError("Please install xarray and netCDF4: pip install xarray netCDF4") from exc


CHANNEL_NAMES = ["ghi", "sp", "t2m", "tcc", "tp", "u100", "v100"]
UTC_OFFSET_HOURS = 8


# -----------------------------
# Config and data loading
# -----------------------------

def get_nested(d: dict, keys: list[str], default=None):
    cur = d
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur


def load_config(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_train_frame(config: dict) -> pd.DataFrame:
    train_feature_path = Path(get_nested(config, ["paths", "train_features_path"]))
    train_label_path = Path(get_nested(config, ["paths", "train_labels_path"]))
    datetime_col = get_nested(config, ["data", "datetime_col"], "times")
    merge_on = get_nested(config, ["data", "merge_on"], datetime_col)

    feat = pd.read_csv(train_feature_path)
    label = pd.read_csv(train_label_path)
    df = pd.merge(feat, label, on=merge_on, how="inner")
    df[datetime_col] = pd.to_datetime(df[datetime_col])
    df = df.sort_values(datetime_col).reset_index(drop=True)
    return df


def build_hourly_target(df: pd.DataFrame, datetime_col: str) -> pd.DataFrame:
    required = ["风电预测值", "光伏预测值", "风光总加预测值"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise KeyError(f"Training frame missing required columns: {missing}")

    out = df.copy()
    out["local_hour"] = pd.to_datetime(out[datetime_col]).dt.floor("h")

    agg_dict = {
        "风电预测值": "mean",
        "光伏预测值": "mean",
        "风光总加预测值": "mean",
    }
    if "A" in out.columns:
        agg_dict["A"] = "mean"

    hourly = out.groupby("local_hour", as_index=False).agg(agg_dict)
    hourly = hourly.sort_values("local_hour").reset_index(drop=True)
    return hourly


# -----------------------------
# Online correlation accumulator
# -----------------------------

@dataclass
class CorrStats:
    n: int
    sum_x: np.ndarray
    sum_x2: np.ndarray
    sum_y: float
    sum_y2: float
    sum_xy: np.ndarray

    @classmethod
    def create(cls, n_features: int) -> "CorrStats":
        return cls(
            n=0,
            sum_x=np.zeros(n_features, dtype=np.float64),
            sum_x2=np.zeros(n_features, dtype=np.float64),
            sum_y=0.0,
            sum_y2=0.0,
            sum_xy=np.zeros(n_features, dtype=np.float64),
        )

    def update(self, x: np.ndarray, y: float) -> None:
        x = np.asarray(x, dtype=np.float64)
        y = float(y)
        if not np.isfinite(y):
            return
        mask = np.isfinite(x)
        # NWP grids are normally complete. For robustness, ignore non-finite x element-wise.
        x2 = np.where(mask, x, 0.0)
        self.n += 1
        self.sum_x += x2
        self.sum_x2 += x2 * x2
        self.sum_y += y
        self.sum_y2 += y * y
        self.sum_xy += x2 * y

    def corr(self) -> np.ndarray:
        if self.n < 3:
            return np.full_like(self.sum_x, np.nan, dtype=np.float64)
        n = float(self.n)
        cov = self.sum_xy - self.sum_x * self.sum_y / n
        var_x = self.sum_x2 - self.sum_x * self.sum_x / n
        var_y = self.sum_y2 - self.sum_y * self.sum_y / n
        denom = np.sqrt(np.maximum(var_x, 0.0) * max(var_y, 0.0))
        corr = np.divide(cov, denom, out=np.full_like(cov, np.nan), where=denom > 1e-12)
        return corr


# -----------------------------
# NWP reading and alignment
# -----------------------------

def scan_nc_files(nwp_dir: Path, nc_date_format: str) -> Dict[pd.Timestamp, Path]:
    """
    Return {filename_date: nc_path}. filename_date is used only for sorting / rough filtering.
    The real UTC initialization time must be read from ds['time'][0].
    """
    mapping: Dict[pd.Timestamp, Path] = {}
    for nc_file in sorted(nwp_dir.glob("*.nc")):
        try:
            file_date = pd.to_datetime(nc_file.stem, format=nc_date_format).normalize()
            mapping[file_date] = nc_file
        except ValueError:
            continue
    return mapping


def load_nc_array(nc_path: Path) -> Tuple[np.ndarray, list[str], np.ndarray]:
    """
    Load NWP data and normalize to:

        arr.shape == (lead_time, channel, lat, lon)

    Returns
    -------
    arr : np.ndarray
        NWP data with dimensions (lead_time, channel, lat, lon).
    channels : list[str]
        Channel names from ds['channel'] if available.
    valid_times_utc : np.ndarray[pd.Timestamp]
        UTC valid time for each lead_time row.
    """
    with xr.open_dataset(nc_path, engine="netcdf4") as ds:
        if "data" not in ds:
            raise KeyError(f"{nc_path} does not contain variable 'data'")

        data_var = ds["data"]
        dims = list(data_var.dims)

        if "time" not in dims:
            raise ValueError(f"{nc_path}: data dims must contain 'time'. dims={dims}, shape={data_var.shape}")
        if "lead_time" not in dims:
            raise ValueError(f"{nc_path}: data dims must contain 'lead_time'. dims={dims}, shape={data_var.shape}")
        if "channel" not in dims:
            raise ValueError(f"{nc_path}: data dims must contain 'channel'. dims={dims}, shape={data_var.shape}")

        spatial_dims = [d for d in dims if d not in {"time", "lead_time", "channel"}]
        if len(spatial_dims) != 2:
            raise ValueError(
                f"{nc_path}: cannot infer two spatial dims. dims={dims}, spatial_dims={spatial_dims}, shape={data_var.shape}"
            )

        base_time_utc = pd.to_datetime(ds["time"].values[0])
        lead_values = ds["lead_time"].values.astype(int)

        data_var = data_var.isel(time=0).transpose(
            "lead_time", "channel", spatial_dims[0], spatial_dims[1]
        )
        arr = data_var.values

        if "channel" in ds.coords:
            channels = [str(c) for c in ds["channel"].values]
        else:
            channels = CHANNEL_NAMES

        valid_times_utc = np.array([
            base_time_utc + pd.Timedelta(hours=int(h)) for h in lead_values
        ], dtype="datetime64[ns]")

        return arr, channels, valid_times_utc


def inspect_first_nc(nwp_dir: Path, nc_date_format: str) -> None:
    nc_map = scan_nc_files(nwp_dir, nc_date_format)
    if not nc_map:
        print("[INSPECT] No nc files found.")
        return
    first = next(iter(sorted(nc_map.values())))
    with xr.open_dataset(first, engine="netcdf4") as ds:
        print("[INSPECT] first nc file:", first)
        print("[INSPECT] data.dims :", ds["data"].dims)
        print("[INSPECT] data.shape:", ds["data"].shape)
        if "time" in ds.coords:
            print("[INSPECT] time[0]  :", pd.to_datetime(ds["time"].values[0]))
        if "lead_time" in ds.coords:
            vals = ds["lead_time"].values
            print("[INSPECT] lead_time:", vals[:5], "...", vals[-5:])
        if "channel" in ds.coords:
            print("[INSPECT] channel  :", [str(c) for c in ds["channel"].values])
        print()


def channel_index(channels: list[str], name: str) -> int:
    if name in channels:
        return channels.index(name)
    raise KeyError(f"Channel {name} not found. channels={channels}")


def spatial_stats(x2d: np.ndarray) -> dict[str, float]:
    x = np.asarray(x2d, dtype=np.float64)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return {"mean": np.nan, "std": np.nan, "p10": np.nan, "p50": np.nan, "p90": np.nan, "max": np.nan}
    return {
        "mean": float(np.mean(x)),
        "std": float(np.std(x)),
        "p10": float(np.percentile(x, 10)),
        "p50": float(np.percentile(x, 50)),
        "p90": float(np.percentile(x, 90)),
        "max": float(np.max(x)),
    }


def get_required_filename_dates(hourly_target: pd.DataFrame) -> set[pd.Timestamp]:
    """
    Coarse filter for filenames only. For files like 20250101.nc with
    ds['time'][0]=2025-01-01 16:00 UTC, local coverage is 2025-01-02 00:00~23:00.
    Therefore local date D is usually covered by filename date D-1.

    We include D, D-1, and D-2 as a buffer because the actual source of truth is
    ds['time'] + lead_time and filtering happens again through target_map.
    """
    local_dates = {pd.Timestamp(t).normalize() for t in hourly_target["local_hour"].dt.date.astype(str)}
    return (
        set(local_dates)
        | {d - pd.Timedelta(days=1) for d in local_dates}
        | {d - pd.Timedelta(days=2) for d in local_dates}
    )


# -----------------------------
# Diagnostics
# -----------------------------

def safe_corr(a: Iterable[float], b: Iterable[float]) -> float:
    s = pd.DataFrame({"a": list(a), "b": list(b)}).replace([np.inf, -np.inf], np.nan).dropna()
    if len(s) < 3:
        return float("nan")
    return float(s["a"].corr(s["b"]))


def print_global_corr_table(global_rows: list[dict]) -> None:
    df = pd.DataFrame(global_rows)
    if df.empty:
        print("[GLOBAL] No aligned rows, cannot compute global correlations.")
        return

    rows = []
    feature_cols = [
        c for c in df.columns
        if c not in {"local_hour", "风电预测值", "光伏预测值", "风光总加预测值", "A", "split"}
    ]
    target_cols = [c for c in ["风电预测值", "光伏预测值", "风光总加预测值", "A"] if c in df.columns]

    for feat in feature_cols:
        record = {"feature": feat}
        for target in target_cols:
            record[f"corr_with_{target}"] = safe_corr(df[feat], df[target])
        rows.append(record)

    out = pd.DataFrame(rows)
    sort_col = "corr_with_风电预测值" if "corr_with_风电预测值" in out.columns else out.columns[1]
    out["abs_sort"] = out[sort_col].abs()
    out = out.sort_values("abs_sort", ascending=False).drop(columns=["abs_sort"])

    print("\n================ GLOBAL SPATIAL AGGREGATION CORRELATIONS ================")
    print(out.to_string(index=False, float_format=lambda x: f"{x: .4f}"))
    print("========================================================================\n")


def summarize_grid_corr(
    name: str,
    corr_train: np.ndarray,
    corr_valid: np.ndarray,
    grid_shape: tuple[int, int],
    sample_step: int,
    top_k: int = 10,
) -> None:
    finite = np.isfinite(corr_train)
    if finite.sum() == 0:
        print(f"[GRID] {name}: no finite train correlations.")
        return

    abs_train = np.abs(corr_train)
    order = np.argsort(-np.where(np.isfinite(abs_train), abs_train, -np.inf))
    top = order[:top_k]

    print(f"\n================ GRID-CELL CORRELATION SUMMARY: {name} ================")
    print(f"valid cells: {finite.sum()} / {len(corr_train)}")
    print(f"train corr mean={np.nanmean(corr_train):.4f}, median={np.nanmedian(corr_train):.4f}, "
          f"p90={np.nanpercentile(corr_train, 90):.4f}, max={np.nanmax(corr_train):.4f}, "
          f"min={np.nanmin(corr_train):.4f}")
    print(f"train abs corr p90={np.nanpercentile(np.abs(corr_train), 90):.4f}, "
          f"p95={np.nanpercentile(np.abs(corr_train), 95):.4f}, "
          f"max={np.nanmax(np.abs(corr_train)):.4f}")
    if np.isfinite(corr_valid).any():
        print(f"valid corr mean={np.nanmean(corr_valid):.4f}, median={np.nanmedian(corr_valid):.4f}, "
              f"p90={np.nanpercentile(corr_valid, 90):.4f}, max={np.nanmax(corr_valid):.4f}, "
              f"min={np.nanmin(corr_valid):.4f}")
    print("\nTop grid cells selected by |train corr|:")
    print(" rank  sampled_flat_idx  approx_lat_idx  approx_lon_idx  train_corr  valid_corr")
    n_lat, n_lon = grid_shape
    sampled_n_lon = (n_lon + sample_step - 1) // sample_step
    for rank, idx in enumerate(top, start=1):
        sampled_lat = idx // sampled_n_lon
        sampled_lon = idx % sampled_n_lon
        lat_idx = sampled_lat * sample_step
        lon_idx = sampled_lon * sample_step
        print(f" {rank:>4d} {idx:>17d} {lat_idx:>15d} {lon_idx:>15d} "
              f"{corr_train[idx]:>11.4f} {corr_valid[idx]:>11.4f}")
    print("=======================================================================\n")


def diagnose(args: argparse.Namespace) -> None:
    config = load_config(Path(args.config))
    datetime_col = get_nested(config, ["data", "datetime_col"], "times")
    nwp_dir = Path(args.nwp_dir or get_nested(config, ["nwp", "dir"], "data/external/all_nc"))
    nc_date_format = args.nc_date_format or get_nested(config, ["nwp", "nc_date_format"], "%Y%m%d")

    train = load_train_frame(config)
    if args.start_date:
        train = train[train[datetime_col] >= pd.Timestamp(args.start_date)]
    if args.end_date:
        train = train[train[datetime_col] < pd.Timestamp(args.end_date) + pd.Timedelta(days=1)]
    train = train.reset_index(drop=True)

    hourly_target = build_hourly_target(train, datetime_col)
    if hourly_target.empty:
        raise RuntimeError("No hourly target rows available.")

    split_idx = int(len(hourly_target) * float(args.train_ratio))
    split_hour = hourly_target.loc[split_idx, "local_hour"] if split_idx < len(hourly_target) else hourly_target["local_hour"].iloc[-1]
    target_map = hourly_target.set_index("local_hour").to_dict(orient="index")

    print("================ NWP SPATIAL AGGREGATION DIAGNOSTIC ================")
    print(f"config          : {args.config}")
    print(f"nwp_dir         : {nwp_dir}")
    print(f"train rows      : {len(train)}")
    print(f"hourly rows     : {len(hourly_target)}")
    print(f"date range      : {hourly_target['local_hour'].min()} ~ {hourly_target['local_hour'].max()}")
    print(f"train/valid cut : {split_hour}  (train_ratio={args.train_ratio})")
    print(f"sample_step     : {args.sample_step}")
    print("===================================================================\n")

    if args.inspect_first:
        inspect_first_nc(nwp_dir, nc_date_format)

    nc_map = scan_nc_files(nwp_dir, nc_date_format)
    required_dates = get_required_filename_dates(hourly_target)
    nc_map = {d: p for d, p in nc_map.items() if pd.Timestamp(d).normalize() in required_dates}
    print(f"NWP files to scan: {len(nc_map)}")
    if not nc_map:
        raise RuntimeError("No NWP files matched target date range.")

    global_rows: list[dict] = []
    grid_shape: Optional[tuple[int, int]] = None
    n_sampled_cells: Optional[int] = None

    stats: dict[str, dict[str, CorrStats]] = {}

    def ensure_stats(n_features: int):
        nonlocal stats
        if stats:
            return
        for feat_name in ["wind_speed_grid", "wind_power_grid", "ghi_grid", "effective_ghi_grid"]:
            stats[feat_name] = {
                "train_wind": CorrStats.create(n_features),
                "valid_wind": CorrStats.create(n_features),
                "train_pv": CorrStats.create(n_features),
                "valid_pv": CorrStats.create(n_features),
            }

    processed_hours = 0
    for file_idx, (file_date, nc_path) in enumerate(sorted(nc_map.items()), start=1):
        try:
            arr, channels, valid_times_utc = load_nc_array(nc_path)
            u_idx = channel_index(channels, "u100")
            v_idx = channel_index(channels, "v100")
            ghi_idx = channel_index(channels, "ghi")
            tcc_idx = channel_index(channels, "tcc") if "tcc" in channels else None
        except Exception as e:
            print(f"[WARN] skip {nc_path.name}: {e}")
            continue

        n_leads = arr.shape[0]
        n_lat, n_lon = arr.shape[2], arr.shape[3]
        if grid_shape is None:
            grid_shape = (n_lat, n_lon)
            sampled_n_lat = (n_lat + args.sample_step - 1) // args.sample_step
            sampled_n_lon = (n_lon + args.sample_step - 1) // args.sample_step
            n_sampled_cells = sampled_n_lat * sampled_n_lon
            ensure_stats(n_sampled_cells)
            print(f"Grid shape: lat={n_lat}, lon={n_lon}, sampled_cells={n_sampled_cells}")

        for li in range(n_leads):
            valid_time_utc = pd.Timestamp(valid_times_utc[li])
            local_hour = valid_time_utc + pd.Timedelta(hours=UTC_OFFSET_HOURS)
            local_hour = local_hour.floor("h")
            if local_hour not in target_map:
                continue

            target = target_map[local_hour]
            wind_y = float(target["风电预测值"])
            pv_y = float(target["光伏预测值"])
            solar_y = float(target["风光总加预测值"])
            price_y = float(target["A"]) if "A" in target else np.nan

            u = arr[li, u_idx].astype(np.float64)
            v = arr[li, v_idx].astype(np.float64)
            wind_speed = np.sqrt(u * u + v * v)
            wind_power = wind_speed ** 3
            ghi = arr[li, ghi_idx].astype(np.float64)
            if tcc_idx is not None:
                tcc = arr[li, tcc_idx].astype(np.float64)
                effective_ghi = ghi * (1.0 - 0.7 * np.clip(tcc, 0, 1))
            else:
                effective_ghi = ghi

            row = {"local_hour": local_hour, "风电预测值": wind_y, "光伏预测值": pv_y, "风光总加预测值": solar_y}
            if np.isfinite(price_y):
                row["A"] = price_y
            for prefix, field in [
                ("wind_speed", wind_speed),
                ("wind_power", wind_power),
                ("ghi", ghi),
                ("effective_ghi", effective_ghi),
            ]:
                ss = spatial_stats(field)
                for k, val in ss.items():
                    row[f"{prefix}_{k}"] = val
            row["split"] = "train" if local_hour < split_hour else "valid"
            global_rows.append(row)

            ws_flat = wind_speed[::args.sample_step, ::args.sample_step].ravel()
            wp_flat = wind_power[::args.sample_step, ::args.sample_step].ravel()
            ghi_flat = ghi[::args.sample_step, ::args.sample_step].ravel()
            eghi_flat = effective_ghi[::args.sample_step, ::args.sample_step].ravel()

            split = "train" if local_hour < split_hour else "valid"
            stats["wind_speed_grid"][f"{split}_wind"].update(ws_flat, wind_y)
            stats["wind_power_grid"][f"{split}_wind"].update(wp_flat, wind_y)
            stats["ghi_grid"][f"{split}_pv"].update(ghi_flat, pv_y)
            stats["effective_ghi_grid"][f"{split}_pv"].update(eghi_flat, pv_y)
            processed_hours += 1

        if args.progress and file_idx % args.progress == 0:
            print(f"processed files: {file_idx}/{len(nc_map)}, aligned_hours={processed_hours}")

    print(f"\nAligned NWP hours processed: {processed_hours}")
    print_global_corr_table(global_rows)

    if grid_shape is None:
        print("No grid statistics were computed.")
        return

    summarize_grid_corr(
        "wind_speed_grid vs 风电预测值",
        stats["wind_speed_grid"]["train_wind"].corr(),
        stats["wind_speed_grid"]["valid_wind"].corr(),
        grid_shape,
        args.sample_step,
        args.top_k,
    )
    summarize_grid_corr(
        "wind_power_grid(v^3) vs 风电预测值",
        stats["wind_power_grid"]["train_wind"].corr(),
        stats["wind_power_grid"]["valid_wind"].corr(),
        grid_shape,
        args.sample_step,
        args.top_k,
    )
    summarize_grid_corr(
        "ghi_grid vs 光伏预测值",
        stats["ghi_grid"]["train_pv"].corr(),
        stats["ghi_grid"]["valid_pv"].corr(),
        grid_shape,
        args.sample_step,
        args.top_k,
    )
    summarize_grid_corr(
        "effective_ghi_grid vs 光伏预测值",
        stats["effective_ghi_grid"]["train_pv"].corr(),
        stats["effective_ghi_grid"]["valid_pv"].corr(),
        grid_shape,
        args.sample_step,
        args.top_k,
    )

    global_df = pd.DataFrame(global_rows)
    global_wind_corr = safe_corr(global_df.get("wind_speed_mean", []), global_df.get("风电预测值", []))
    global_eghi_corr = safe_corr(global_df.get("effective_ghi_mean", []), global_df.get("光伏预测值", []))

    print("\n================ INTERPRETATION ================")
    print(f"global mean wind_speed vs 风电预测值 corr: {global_wind_corr:.4f}")
    print(f"global mean effective_ghi vs 光伏预测值 corr: {global_eghi_corr:.4f}")
    if np.isfinite(global_wind_corr) and abs(global_wind_corr) < 0.30:
        print("[WIND] Global mean wind correlation is below 0.30: spatial mean may be weak for wind.")
        print("       Check whether top grid cells have materially higher validation corr. If yes, use regional/grid-selected aggregation.")
    else:
        print("[WIND] Global mean wind correlation is not obviously low by the 0.30 rule.")
    if np.isfinite(global_eghi_corr) and global_eghi_corr > 0.60:
        print("[PV] Effective irradiance looks physically aligned with PV forecast.")
    elif np.isfinite(global_eghi_corr):
        print("[PV] Effective irradiance correlation is not strong; now check spatial coverage or whether CSV PV forecast already embeds weather.")
    print("================================================\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config.yaml", help="Path to config.yaml")
    parser.add_argument("--nwp-dir", default=None, help="Override NWP nc directory")
    parser.add_argument("--nc-date-format", default=None, help="Date format in nc filename, default from config")
    parser.add_argument("--start-date", default=None, help="Inclusive local start date, e.g. 2025-01-01")
    parser.add_argument("--end-date", default=None, help="Inclusive local end date, e.g. 2025-12-31")
    parser.add_argument("--train-ratio", type=float, default=0.80, help="Chronological split ratio for grid-cell selection stability")
    parser.add_argument("--sample-step", type=int, default=1, help="Grid sampling step. 1 means all cells; 2 means every other cell")
    parser.add_argument("--top-k", type=int, default=10, help="Number of top grid cells to print")
    parser.add_argument("--progress", type=int, default=25, help="Print progress every N files; 0 disables")
    parser.add_argument("--inspect-first", action="store_true", help="Print first nc file dims/time/channel before diagnostics")
    args = parser.parse_args()
    if args.sample_step < 1:
        raise ValueError("--sample-step must be >= 1")
    diagnose(args)


if __name__ == "__main__":
    main()
