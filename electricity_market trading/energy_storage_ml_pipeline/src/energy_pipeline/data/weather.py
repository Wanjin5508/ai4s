"""
气象特征模块。

职责：
- 按配置读取赛题提供的 NWP nc 文件；
- 将发布日 D 的文件映射到 D+1 的北京时间小时特征；
- 对蒙西相关经纬度范围做空间聚合，避免把过大区域的天气噪声直接喂给模型；
- 以可选开关方式合并到训练/测试表，关闭时不影响原管线。

官方 nc 结构：
- time：第一个预报时刻，UTC；
- channel：变量维度，共 7 个变量；
- hour：从起报时刻起的小时数，0-23；
- lat/lon：空间网格。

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
            arr = self._select_weather_array(ds, raise_on_missing=False)
            if arr is not None:
                return self._load_channel_array(path, arr)
            return self._load_separate_variable_dataset(path, ds)

    def _load_channel_array(self, path: Path, arr) -> pd.DataFrame:
        """读取官方形如 (time, channel, hour, lat, lon) 的多通道 nc。

        赛题官方文件中 `time` 是起报时刻而不是样本维度；每个文件通常只包含
        一个起报时刻。这里先选取 `time[0]`，再按 `time + hour + UTC offset`
        生成北京时间小时。这样 20250101.nc 如果起报时刻是
        `2025-01-01 16:00 UTC`，会映射到北京时间 2025-01-02 00:00-23:00。

        兼容的维度别名：
        - time / forecast_reference_time
        - channel / variable / var
        - hour / step / lead_time / forecast_hour
        - lat / latitude
        - lon / longitude
        """
        channel_dim = self._find_dim(arr, ["channel", "channels", "variable", "variables", "var"])
        hour_dim = self._find_dim(arr, ["hour", "step", "lead_time", "forecast_hour"])
        if channel_dim is None or hour_dim is None:
            raise KeyError(
                f"气象数组维度无法识别: dims={arr.dims}, "
                "需要 channel/variable 和 hour/step 等维度。"
            )

        arr = self._select_first_forecast_time(arr, hour_dim=hour_dim)
        arr = self._select_region(arr)
        channel_names = self._channel_names(arr, channel_dim)
        variables = list(get_config(self.config, "weather.variables", channel_names))
        stats = list(get_config(self.config, "weather.spatial_stats", ["mean", "std"]))
        hour_values = self._forecast_hour_values(arr, hour_dim)
        valid_hours = self._valid_beijing_hours(path, arr, hour_dim, hour_values)

        records: list[dict[str, float | pd.Timestamp]] = []
        for hour_pos, valid_hour in enumerate(valid_hours):
            record: dict[str, float | pd.Timestamp] = {"weather_hour_tmp": valid_hour}
            for channel_idx, channel_name in enumerate(channel_names):
                if channel_name not in variables:
                    continue
                values = self._values_for_channel_hour(arr, channel_dim, channel_idx, hour_dim, hour_pos)
                self._add_spatial_stats(record, channel_name, values, stats)
            self._add_derived_weather_features(record)
            records.append(record)
        return pd.DataFrame(records)

    def _load_separate_variable_dataset(self, path: Path, ds) -> pd.DataFrame:
        """读取形如 `u100/v100/t2m/...` 分别作为 data_var 的 nc。

        很多 NWP nc 会把每个变量单独存成 data_var，并使用 `step` 或
        `valid_time` 作为预报时效维度，而不是赛题文档中的 channel/hour。
        这条路径让 weather loader 对实际文件结构更稳健。
        """
        variables = list(get_config(
            self.config,
            "weather.variables",
            ["u100", "v100", "t2m", "tp", "tcc", "sp", "ghi"],
        ))
        stats = list(get_config(self.config, "weather.spatial_stats", ["mean", "std"]))
        available = [var for var in variables if var in ds.data_vars]
        if not available:
            raise KeyError(
                "无法识别气象 nc 结构。"
                f"data_vars={list(ds.data_vars)}, dims={dict(ds.sizes)}, coords={list(ds.coords)}。"
                "若文件中变量名不同，请在 config.yaml 的 weather.variables/data_var 中配置。"
            )

        first = ds[available[0]]
        hour_dim = self._find_dim(first, ["hour", "step", "lead_time", "forecast_hour", "valid_time"])
        if hour_dim is None:
            # 有些文件把 24 个有效时刻直接放在 time 维度；若 time 长度 > 1，可作为 hour 维。
            time_dim = self._find_dim(first, ["time"])
            if time_dim is not None and int(first.sizes[time_dim]) > 1:
                hour_dim = time_dim
        if hour_dim is None:
            raise KeyError(
                f"无法识别气象预报时效维度: var={available[0]}, dims={first.dims}, coords={list(first.coords)}"
            )

        first = self._select_first_forecast_time(first, hour_dim=hour_dim)
        first = self._select_region(first)
        hour_values = self._forecast_hour_values(first, hour_dim)
        valid_hours = self._valid_beijing_hours(path, first, hour_dim, hour_values)

        records: list[dict[str, float | pd.Timestamp]] = []
        for hour_pos, valid_hour in enumerate(valid_hours):
            record: dict[str, float | pd.Timestamp] = {"weather_hour_tmp": valid_hour}
            for var in available:
                arr = self._select_first_forecast_time(ds[var], hour_dim=hour_dim)
                arr = self._select_region(arr)
                values = self._values_for_variable_hour(arr, hour_dim, hour_pos)
                self._add_spatial_stats(record, var, values, stats)
            self._add_derived_weather_features(record)
            records.append(record)
        return pd.DataFrame(records)

    def _select_weather_array(self, ds, raise_on_missing: bool = True):
        data_var = get_config(self.config, "weather.data_var", None)
        if data_var:
            if data_var not in ds.data_vars:
                raise KeyError(f"nc 文件缺少 weather.data_var={data_var}")
            return ds[data_var]

        for name, arr in ds.data_vars.items():
            channel_dim = self._find_dim(arr, ["channel", "channels", "variable", "variables", "var"])
            hour_dim = self._find_dim(arr, ["hour", "step", "lead_time", "forecast_hour"])
            if channel_dim is not None and hour_dim is not None:
                return arr
        if raise_on_missing:
            raise KeyError(
                "无法在 nc 文件中找到包含 channel/hour 维度的气象变量。"
                f"data_vars={list(ds.data_vars)}, dims={dict(ds.sizes)}, coords={list(ds.coords)}"
            )
        return None

    def _select_region(self, arr):
        lat_bounds = get_config(self.config, "weather.lat_bounds", None)
        lon_bounds = get_config(self.config, "weather.lon_bounds", None)

        lat_name = self._find_coord_or_dim(arr, ["lat", "latitude"])
        lon_name = self._find_coord_or_dim(arr, ["lon", "longitude"])

        if lat_bounds is not None and lat_name is not None:
            lo, hi = sorted([float(lat_bounds[0]), float(lat_bounds[1])])
            lat = arr[lat_name]
            mask = (lat >= lo) & (lat <= hi)
            arr = arr.sel({lat_name: lat[mask]})

        if lon_bounds is not None and lon_name is not None:
            lo, hi = sorted([float(lon_bounds[0]), float(lon_bounds[1])])
            lon = arr[lon_name]
            mask = (lon >= lo) & (lon <= hi)
            arr = arr.sel({lon_name: lon[mask]})

        return arr

    def _channel_names(self, arr, channel_dim: str) -> list[str]:
        configured = list(get_config(
            self.config,
            "weather.channel_names",
            ["u100", "v100", "t2m", "tp", "tcc", "sp", "ghi"],
        ))
        if channel_dim not in arr.coords:
            return configured

        raw = arr[channel_dim].values.tolist()
        names = [str(x) for x in raw]
        if all(name.isdigit() for name in names) or len(set(names) & set(configured)) == 0:
            return configured[: len(names)]
        return names

    def _forecast_hour_values(self, arr, hour_dim: str) -> list[Any]:
        if hour_dim in arr.coords:
            return arr[hour_dim].values.tolist()
        return list(range(int(arr.sizes[hour_dim])))

    def _select_first_forecast_time(self, arr, hour_dim: str):
        """选择官方 nc 的第一个起报时刻。

        `time` 在官方格式中表示 forecast reference time，不是 24 小时预报时效；
        `hour` 才是 0-23 的预报时效。因此当数组同时包含 `time` 和 `hour` 时，
        需要先固定 `time[0]`。如果某些文件没有 `hour`、而是直接把有效时刻展开
        在 `time` 维，则调用方会把 `hour_dim` 设为 `time`，此时不能再 isel。
        """
        time_dim = self._find_dim(arr, ["time", "forecast_reference_time"])
        if time_dim is None or time_dim == hour_dim:
            return arr
        if int(arr.sizes[time_dim]) < 1:
            raise ValueError(f"气象数组 time 维为空: dims={arr.dims}, sizes={dict(arr.sizes)}")
        if int(arr.sizes[time_dim]) > 1:
            self.logger.warning(
                "气象文件包含多个起报时刻，将使用第一个: time_dim=%s, size=%s",
                time_dim,
                int(arr.sizes[time_dim]),
            )
        return arr.isel({time_dim: 0})

    def _valid_beijing_hours(self, path: Path, arr, hour_dim: str, hour_values: list[Any]) -> list[pd.Timestamp]:
        timezone_offset = int(get_config(self.config, "weather.timezone_offset_hours", 8))

        # 优先使用 hour_dim 自己的 datetime 坐标，例如 valid_time/time 直接给出有效时刻。
        if hour_dim in arr.coords:
            try:
                raw_values = arr[hour_dim].values
                if np.issubdtype(np.asarray(raw_values).dtype, np.datetime64):
                    values = pd.to_datetime(raw_values)
                else:
                    values = None
                if values is not None and len(values) == len(hour_values) and not pd.isna(values[0]):
                    return [
                        (pd.Timestamp(v) + pd.Timedelta(hours=timezone_offset)).floor("h")
                        for v in values
                    ]
            except Exception:
                pass

        base_time = None
        time_name = self._find_coord_or_dim(arr, ["time", "forecast_reference_time"])
        if time_name is not None:
            try:
                values = pd.to_datetime(arr[time_name].values)
                if np.ndim(values) == 0:
                    base_time = pd.Timestamp(values)
                elif len(values) > 0 and not pd.isna(values[0]):
                    base_time = pd.Timestamp(values[0])
            except Exception:
                base_time = None

        if base_time is not None:
            return [
                (base_time + self._to_timedelta(h) + pd.Timedelta(hours=timezone_offset)).floor("h")
                for h in hour_values
            ]

        file_date = pd.to_datetime(path.stem, format="%Y%m%d")
        target_date = file_date + pd.Timedelta(days=int(get_config(self.config, "weather.forecast_date_offset_days", 1)))
        return [(target_date + pd.Timedelta(hours=i)).floor("h") for i in range(len(hour_values))]

    def _values_for_channel_hour(self, arr, channel_dim: str, channel_idx: int, hour_dim: str, hour_pos: int) -> np.ndarray:
        selected = arr.isel({channel_dim: channel_idx, hour_dim: hour_pos})
        values = np.asarray(selected.values, dtype=float)
        return values[np.isfinite(values)]

    def _values_for_variable_hour(self, arr, hour_dim: str, hour_pos: int) -> np.ndarray:
        selected = arr.isel({hour_dim: hour_pos})
        values = np.asarray(selected.values, dtype=float)
        return values[np.isfinite(values)]

    @staticmethod
    def _find_dim(arr, candidates: list[str]) -> str | None:
        dims = set(arr.dims)
        for name in candidates:
            if name in dims:
                return name
        return None

    @staticmethod
    def _find_coord_or_dim(arr, candidates: list[str]) -> str | None:
        names = set(arr.coords) | set(arr.dims)
        for name in candidates:
            if name in names:
                return name
        return None

    @staticmethod
    def _to_timedelta(value: Any) -> pd.Timedelta:
        if isinstance(value, np.timedelta64):
            return pd.to_timedelta(value)
        try:
            return pd.Timedelta(hours=float(value))
        except Exception:
            return pd.to_timedelta(value)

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
        u = WeatherFeatureBuilder._representative_record_value(record, "weather_u100")
        v = WeatherFeatureBuilder._representative_record_value(record, "weather_v100")
        if u is not None and v is not None and np.isfinite(u) and np.isfinite(v):
            record["weather_wind100_speed_mean"] = float(np.sqrt(float(u) ** 2 + float(v) ** 2))
            record["weather_wind100_dir_sin"] = float(float(v) / (record["weather_wind100_speed_mean"] + 1e-6))
            record["weather_wind100_dir_cos"] = float(float(u) / (record["weather_wind100_speed_mean"] + 1e-6))

        t2m = WeatherFeatureBuilder._representative_record_value(record, "weather_t2m")
        if t2m is not None and np.isfinite(t2m):
            record["weather_t2m_c_mean"] = float(t2m) - 273.15

    @staticmethod
    def _representative_record_value(record: dict[str, float | pd.Timestamp], prefix: str) -> float | None:
        """返回天气变量的代表值，兼容 mean 或仅 max/min 的低维天气配置。

        C 实验为控制特征数使用 `spatial_stats: [max, min]`，此时不会生成
        `weather_xxx_mean`。但风速、风向、摄氏温度等派生特征仍需要一个代表值。
        这里优先使用 mean；没有 mean 时使用 (min + max) / 2；再退化到 max/min。
        """
        mean = record.get(f"{prefix}_mean")
        if mean is not None and np.isfinite(mean):
            return float(mean)

        min_value = record.get(f"{prefix}_min")
        max_value = record.get(f"{prefix}_max")
        min_ok = min_value is not None and np.isfinite(min_value)
        max_ok = max_value is not None and np.isfinite(max_value)
        if min_ok and max_ok:
            return 0.5 * (float(min_value) + float(max_value))
        if max_ok:
            return float(max_value)
        if min_ok:
            return float(min_value)
        return None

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
