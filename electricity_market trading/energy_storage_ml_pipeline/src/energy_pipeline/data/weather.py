"""
气象特征模块。

职责：
- 按配置读取赛题提供的 NWP nc 文件；
- 将发布日 D 的文件映射到 D+1 的北京时间小时特征；
- 对蒙西相关经纬度范围做空间聚合，避免把过大区域的天气噪声直接喂给模型；
- 以可选开关方式合并到训练/测试表，关闭时不影响原管线。

说明：
- xarray/netCDF4 是可选依赖，仅在 weather.enabled=true 时导入；
- 默认使用 nc 文件中的 time(UTC)+hour，再加 timezone_offset_hours 得到北京时间；
- 若 time 坐标不可解析，则回退为“文件名日期 + forecast_date_offset_days”的本地小时。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..utils.config_utils import get_config
from ..utils.logging import get_logger


class WeatherFeatureBuilder:
    def __init__(self, config: Any):
        self.config = config
        self.logger = get_logger(self.__class__.__name__)
        self.enabled = bool(get_config(config, "weather.enabled", False))
        self.datetime_col = config.data.datetime_col

    def add_weather_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """按 times 左连接气象特征。

        输入 df 为 15 分钟分辨率，气象为逐小时预报；这里按北京时间小时 merge，
        同一小时内 4 个 15 分钟点共享同一组气象特征。
        """
        if not self.enabled:
            return df

        output = df.copy()
        output[self.datetime_col] = pd.to_datetime(output[self.datetime_col])
        weather_df = self._build_weather_frame_for_times(output[self.datetime_col])
        if len(weather_df) == 0:
            self.logger.warning("未生成任何气象特征，将返回原始数据。")
            return output

        output["weather_hour_tmp"] = output[self.datetime_col].dt.floor("h")
        merged = pd.merge(output, weather_df, on="weather_hour_tmp", how="left")
        merged = merged.drop(columns=["weather_hour_tmp"])

        weather_cols = [c for c in merged.columns if c.startswith("weather_")]
        missing_ratio = float(merged[weather_cols].isna().mean().mean()) if weather_cols else 1.0
        self.logger.info(
            "已合并气象特征: cols=%s, mean_missing_ratio=%.4f",
            len(weather_cols),
            missing_ratio,
        )
        return merged

    def _build_weather_frame_for_times(self, times: pd.Series) -> pd.DataFrame:
        dates = pd.to_datetime(times).dt.date
        if len(dates) == 0:
            return pd.DataFrame()

        forecast_offset = int(get_config(self.config, "weather.forecast_date_offset_days", 1))
        file_dates = pd.date_range(
            pd.Timestamp(min(dates)) - pd.Timedelta(days=forecast_offset),
            pd.Timestamp(max(dates)) - pd.Timedelta(days=forecast_offset),
            freq="D",
        )

        rows = []
        for file_date in file_dates:
            path = self._path_for_file_date(file_date)
            if not path.exists():
                continue
            rows.append(self._load_one_nc(path))

        if not rows:
            return pd.DataFrame()

        weather = pd.concat(rows, axis=0, ignore_index=True)
        weather = weather.drop_duplicates(subset=["weather_hour_tmp"], keep="last")
        weather = weather.sort_values("weather_hour_tmp").reset_index(drop=True)

        include_daily = bool(get_config(self.config, "weather.include_daily_summary", True))
        if include_daily:
            weather = self._add_daily_weather_context(weather)

        start = pd.to_datetime(times).min().floor("h")
        end = pd.to_datetime(times).max().floor("h")
        return weather[(weather["weather_hour_tmp"] >= start) & (weather["weather_hour_tmp"] <= end)]

    def _path_for_file_date(self, file_date: pd.Timestamp) -> Path:
        nc_dir = Path(str(get_config(self.config, "weather.nc_dir", "data/external/all_nc")))
        return nc_dir / f"{file_date:%Y%m%d}.nc"

    def _load_one_nc(self, path: Path) -> pd.DataFrame:
        try:
            import xarray as xr
        except Exception as exc:  # pragma: no cover - optional dependency
            raise ImportError(
                "weather.enabled=true 需要安装可选依赖: xarray 和 netCDF4。"
            ) from exc

        with xr.open_dataset(path) as ds:
            arr = self._select_weather_array(ds)
            arr = self._select_region(arr)
            channel_names = self._channel_names(arr)
            variables = list(get_config(self.config, "weather.variables", channel_names))
            stats = list(get_config(self.config, "weather.spatial_stats", ["mean", "std"]))
            hours = self._forecast_hours(arr)
            valid_hours = self._valid_beijing_hours(path, arr, hours)

            records: list[dict[str, float | pd.Timestamp]] = []
            for hour_idx, valid_hour in zip(hours, valid_hours):
                record: dict[str, float | pd.Timestamp] = {"weather_hour_tmp": valid_hour}
                for channel_idx, channel_name in enumerate(channel_names):
                    if channel_name not in variables:
                        continue
                    values = self._values_for_channel_hour(arr, channel_idx, int(hour_idx))
                    self._add_spatial_stats(record, channel_name, values, stats)
                self._add_derived_weather_features(record)
                records.append(record)

        return pd.DataFrame(records)

    def _select_weather_array(self, ds):
        data_var = get_config(self.config, "weather.data_var", None)
        if data_var:
            if data_var not in ds.data_vars:
                raise KeyError(f"nc 文件缺少 weather.data_var={data_var}")
            return ds[data_var]

        for name, arr in ds.data_vars.items():
            dims = set(arr.dims)
            if {"channel", "hour"}.issubset(dims):
                return arr
        raise KeyError("无法在 nc 文件中找到包含 channel/hour 维度的气象变量。")

    def _select_region(self, arr):
        lat_bounds = get_config(self.config, "weather.lat_bounds", None)
        lon_bounds = get_config(self.config, "weather.lon_bounds", None)

        if lat_bounds is not None and "lat" in arr.coords:
            lo, hi = sorted([float(lat_bounds[0]), float(lat_bounds[1])])
            lat = arr["lat"]
            mask = (lat >= lo) & (lat <= hi)
            arr = arr.sel(lat=lat[mask])

        if lon_bounds is not None and "lon" in arr.coords:
            lo, hi = sorted([float(lon_bounds[0]), float(lon_bounds[1])])
            lon = arr["lon"]
            mask = (lon >= lo) & (lon <= hi)
            arr = arr.sel(lon=lon[mask])

        return arr

    def _channel_names(self, arr) -> list[str]:
        configured = list(get_config(
            self.config,
            "weather.channel_names",
            ["u100", "v100", "t2m", "tp", "tcc", "sp", "ghi"],
        ))
        if "channel" not in arr.coords:
            return configured

        raw = arr["channel"].values.tolist()
        names = [str(x) for x in raw]
        if all(name.isdigit() for name in names) or len(set(names) & set(configured)) == 0:
            return configured[: len(names)]
        return names

    def _forecast_hours(self, arr) -> list[int]:
        if "hour" in arr.coords:
            return [int(x) for x in arr["hour"].values.tolist()]
        return list(range(int(arr.sizes["hour"])))

    def _valid_beijing_hours(self, path: Path, arr, hours: list[int]) -> list[pd.Timestamp]:
        timezone_offset = int(get_config(self.config, "weather.timezone_offset_hours", 8))
        base_time = None
        if "time" in arr.coords:
            try:
                values = pd.to_datetime(arr["time"].values)
                if len(values) > 0 and not pd.isna(values[0]):
                    base_time = pd.Timestamp(values[0])
            except Exception:
                base_time = None

        if base_time is not None:
            return [
                (base_time + pd.Timedelta(hours=int(h)) + pd.Timedelta(hours=timezone_offset)).floor("h")
                for h in hours
            ]

        file_date = pd.to_datetime(path.stem, format="%Y%m%d")
        target_date = file_date + pd.Timedelta(days=int(get_config(self.config, "weather.forecast_date_offset_days", 1)))
        return [(target_date + pd.Timedelta(hours=int(h))).floor("h") for h in hours]

    def _values_for_channel_hour(self, arr, channel_idx: int, hour: int) -> np.ndarray:
        selected = arr.isel(channel=channel_idx).sel(hour=hour)
        values = np.asarray(selected.values, dtype=float)
        return values[np.isfinite(values)]

    @staticmethod
    def _add_spatial_stats(
        record: dict[str, float | pd.Timestamp],
        channel_name: str,
        values: np.ndarray,
        stats: list[str],
    ) -> None:
        prefix = f"weather_{channel_name}"
        if values.size == 0:
            for stat in stats:
                record[f"{prefix}_{stat}"] = np.nan
            return

        if "mean" in stats:
            record[f"{prefix}_mean"] = float(np.nanmean(values))
        if "std" in stats:
            record[f"{prefix}_std"] = float(np.nanstd(values))
        if "min" in stats:
            record[f"{prefix}_min"] = float(np.nanmin(values))
        if "max" in stats:
            record[f"{prefix}_max"] = float(np.nanmax(values))

    @staticmethod
    def _add_derived_weather_features(record: dict[str, float | pd.Timestamp]) -> None:
        u = record.get("weather_u100_mean")
        v = record.get("weather_v100_mean")
        if u is not None and v is not None and np.isfinite(u) and np.isfinite(v):
            record["weather_wind100_speed_mean"] = float(np.sqrt(float(u) ** 2 + float(v) ** 2))
            record["weather_wind100_dir_sin"] = float(float(v) / (record["weather_wind100_speed_mean"] + 1e-6))
            record["weather_wind100_dir_cos"] = float(float(u) / (record["weather_wind100_speed_mean"] + 1e-6))

        t2m = record.get("weather_t2m_mean")
        if t2m is not None and np.isfinite(t2m):
            record["weather_t2m_c_mean"] = float(t2m) - 273.15

    @staticmethod
    def _add_daily_weather_context(weather: pd.DataFrame) -> pd.DataFrame:
        output = weather.copy()
        output["weather_date_tmp"] = pd.to_datetime(output["weather_hour_tmp"]).dt.date
        weather_cols = [c for c in output.columns if c.startswith("weather_") and c not in {"weather_hour_tmp", "weather_date_tmp"}]
        for col in weather_cols:
            if not pd.api.types.is_numeric_dtype(output[col]):
                continue
            daily_mean = output.groupby("weather_date_tmp")[col].transform("mean")
            daily_std = output.groupby("weather_date_tmp")[col].transform("std").replace(0, np.nan)
            daily_min = output.groupby("weather_date_tmp")[col].transform("min")
            daily_max = output.groupby("weather_date_tmp")[col].transform("max")
            output[f"{col}_daily_mean"] = daily_mean
            output[f"{col}_daily_z"] = (output[col] - daily_mean) / (daily_std + 1e-6)
            output[f"{col}_daily_range_pos"] = (output[col] - daily_min) / (daily_max - daily_min + 1e-6)
        return output.drop(columns=["weather_date_tmp"])
