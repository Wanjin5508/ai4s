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
        self._regional_weight_specs: dict[str, dict[str, Any]] = {}
        self._regional_weights_fit_done = False
        self._city_weight_cache: dict[tuple[Any, ...], np.ndarray] = {}

    def reset_region_state(self) -> None:
        """清空区域权重缓存，用于不同验证折之间重新拟合。

        数据驱动新能源权重只能由当前训练折的官方风/光预测拟合。若 rolling
        validation 复用上一折权重，会把未来验证折的空间相关结构带入当前折，
        导致验证收益偏乐观。
        """
        self._regional_weight_specs = {}
        self._regional_weights_fit_done = False

    def fit_region_weights(self, df: pd.DataFrame) -> None:
        """基于训练期官方预测列拟合区域天气权重。

        负荷侧城市加权不需要拟合，只使用配置中的代表城市坐标和高斯核。

        新能源侧使用半监督的数据驱动方法：用训练期 `风电预测值` / `光伏预测值`
        作为系统级出力 proxy，与每个 nc 网格点的天气序列计算相关性，然后选出
        相关性最高的网格形成空间权重。这里没有使用真实出力、真实价格或测试标签，
        但仍必须只在训练折上拟合，否则验证集会间接受到自身分布影响。

        target 配置允许覆盖全局 `top_k/min_abs_corr/min_samples/lat_bounds/lon_bounds`。
        这用于 5.3 消融：风电和光伏的有效空间范围不同，统一 top_k 可能让
        光伏引入过多无关 GHI 网格，或让风电漏掉更分散的风资源区域。
        """
        self._regional_weight_specs = {}
        self._regional_weights_fit_done = True

        if not self.enabled or not self._regional_enabled():
            return
        if not bool(get_config(self.config, "weather.regional.renewable_data_driven.enabled", False)):
            return

        targets = self._renewable_target_configs()
        if not targets:
            return

        for target_cfg in targets:
            spec = self._fit_one_renewable_weight(df, target_cfg)
            if spec is not None:
                self._regional_weight_specs[str(spec["output_col"])] = spec

        if self._regional_weight_specs:
            summary = {
                name: {
                    "source": spec.get("source"),
                    "target_col": spec.get("target_col"),
                    "selected_grids": int(np.sum(np.asarray(spec["weights"]) > 0)),
                    "mean_abs_corr": round(float(spec.get("mean_abs_corr", 0.0)), 4),
                    "top_k": spec.get("top_k"),
                    "min_abs_corr": spec.get("min_abs_corr"),
                }
                for name, spec in self._regional_weight_specs.items()
            }
            self.logger.info("已拟合新能源数据驱动天气权重: %s", summary)

    def add_weather_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """按 times 左连接气象特征。

        输入 df 为 15 分钟分辨率，气象为逐小时预报；这里按北京时间小时 merge，
        同一小时内 4 个 15 分钟点共享同一组气象特征。
        """
        if not self.enabled:
            return df

        output = df.copy()
        output[self.datetime_col] = pd.to_datetime(output[self.datetime_col])
        if self._regional_enabled() and not self._regional_weights_fit_done:
            # 兼容直接调用 WeatherFeatureBuilder 的场景。主 DataPipeline 会显式用训练折
            # fit_region_weights；这里仅在包含真实价格列的训练表上兜底拟合，避免在测试集
            # 上重估空间权重造成实验定义漂移。
            target_col = str(get_config(self.config, "data.target_col", "A"))
            if target_col in output.columns:
                self.fit_region_weights(output)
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
        weather = self._add_regional_ramp_features(weather)

        include_daily = self._base_spatial_enabled() and bool(get_config(self.config, "weather.include_daily_summary", True))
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
        regional_arr = arr
        base_spatial_enabled = self._base_spatial_enabled()
        base_arr = self._select_region(arr) if base_spatial_enabled else arr
        channel_names = self._channel_names(base_arr, channel_dim)
        variables = self._model_weather_variables(channel_names)
        stats = list(get_config(self.config, "weather.spatial_stats", ["mean", "std"]))
        hour_values = self._forecast_hour_values(base_arr, hour_dim)
        valid_hours = self._valid_beijing_hours(path, base_arr, hour_dim, hour_values)

        records: list[dict[str, float | pd.Timestamp]] = []
        for hour_pos, valid_hour in enumerate(valid_hours):
            record: dict[str, float | pd.Timestamp] = {"weather_hour_tmp": valid_hour}
            if base_spatial_enabled:
                for channel_idx, channel_name in enumerate(channel_names):
                    if channel_name not in variables:
                        continue
                    values = self._values_for_channel_hour(base_arr, channel_dim, channel_idx, hour_dim, hour_pos)
                    self._add_spatial_stats(record, channel_name, values, stats)
            self._add_regional_weather_features(record, regional_arr, channel_dim, channel_names, hour_dim, hour_pos)
            if base_spatial_enabled:
                self._add_derived_weather_features(record)
            records.append(record)
        return pd.DataFrame(records)

    def _load_separate_variable_dataset(self, path: Path, ds) -> pd.DataFrame:
        """读取形如 `u100/v100/t2m/...` 分别作为 data_var 的 nc。

        很多 NWP nc 会把每个变量单独存成 data_var，并使用 `step` 或
        `valid_time` 作为预报时效维度，而不是赛题文档中的 channel/hour。
        这条路径让 weather loader 对实际文件结构更稳健。
        """
        load_variables = list(get_config(
            self.config,
            "weather.load_variables",
            get_config(
                self.config,
                "weather.variables",
                ["u100", "v100", "t2m", "tp", "tcc", "sp", "ghi"],
            ),
        ))
        model_variables = set(get_config(
            self.config,
            "weather.model_variables",
            get_config(
                self.config,
                "weather.variables",
                ["u100", "v100", "t2m", "tp", "tcc", "sp", "ghi"],
            ),
        ))
        variables = list(load_variables)
        if not variables:
            variables = [
                "u100",
                "v100",
                "t2m",
                "tp",
                "tcc",
                "sp",
                "ghi",
            ]

        base_spatial_enabled = self._base_spatial_enabled()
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
            if base_spatial_enabled:
                for var in available:
                    if var not in model_variables:
                        continue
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
        return self._select_region_with_bounds(arr, lat_bounds, lon_bounds)

    def _select_region_with_bounds(self, arr, lat_bounds, lon_bounds):
        """按经纬度边界裁剪 nc 网格。

        普通 `weather.lat_bounds/lon_bounds` 是粗区域聚合边界；区域加权特征会按
        自己的 candidate bounds 或城市点位从原始网格取值，避免粗边界误删关键城市
        或新能源相关网格。
        """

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

    def _regional_enabled(self) -> bool:
        return bool(get_config(self.config, "weather.regional.enabled", False))

    def _base_spatial_enabled(self) -> bool:
        """是否生成普通粗区域天气统计特征。

        该开关只控制 `weather_{var}_{stat}`、基于这些统计量的风速/风向/温度
        代表值，以及基于代表值的 daily summary。区域加权天气特征
        `weather_load_*` / `weather_renewable_*` 独立受 `weather.regional.*`
        控制，便于消融实验只保留新能源数据驱动天气。
        """
        return bool(get_config(self.config, "weather.base_spatial.enabled", True))

    def _model_weather_variables(self, fallback: list[str]) -> list[str]:
        """Return variables allowed to become raw `weather_{var}_{stat}` features.

        e12 needs to read all official NWP channels for physical derived features,
        but previous experiments showed that directly adding many raw weather
        statistics can hurt.  `weather.load_variables` controls what may be read
        from nc files; `weather.model_variables` controls which variables are
        exposed as raw spatial stats.  Archived configs without these new keys
        keep the old behavior by falling back to `weather.variables`.
        """
        variables = get_config(
            self.config,
            "weather.model_variables",
            get_config(self.config, "weather.variables", fallback),
        )
        return [str(var) for var in list(variables)]

    def _add_regional_weather_features(
        self,
        record: dict[str, float | pd.Timestamp],
        arr,
        channel_dim: str,
        channel_names: list[str],
        hour_dim: str,
        hour_pos: int,
    ) -> None:
        """新增物理分区天气特征。

        - 负荷侧：城市坐标 + 高斯核，模拟人口/工业负荷集中区域对天气的敏感性；
        - 新能源侧：训练期官方风/光预测与网格天气相关性学习出来的权重，避免用
          大范围均值稀释真正影响新能源出力的局地天气。
        """
        if not self._regional_enabled():
            return

        if bool(get_config(self.config, "weather.regional.load_city_weighted.enabled", False)):
            self._add_load_city_features(record, arr, channel_dim, channel_names, hour_dim, hour_pos)

        if bool(get_config(self.config, "weather.regional.renewable_data_driven.enabled", False)):
            self._add_renewable_weighted_features(record, arr, channel_dim, channel_names, hour_dim, hour_pos)

    def _add_load_city_features(
        self,
        record: dict[str, float | pd.Timestamp],
        arr,
        channel_dim: str,
        channel_names: list[str],
        hour_dim: str,
        hour_pos: int,
    ) -> None:
        city_cfg = get_config(self.config, "weather.regional.load_city_weighted.cities", [])
        cities = [self._as_dict(item) for item in city_cfg]
        if not cities:
            return

        sigma = float(get_config(self.config, "weather.regional.load_city_weighted.gaussian_sigma_deg", 0.45))
        min_weight = float(get_config(self.config, "weather.regional.load_city_weighted.min_total_weight", 1e-12))
        weights = self._gaussian_city_weights(arr, cities, sigma)
        if weights is None or float(np.nansum(weights)) <= min_weight:
            return

        features = set(get_config(
            self.config,
            "weather.regional.load_city_weighted.features",
            ["t2m", "wind100_speed", "ghi"],
        ))

        if "t2m" in features:
            values = self._source_grid_for_hour(arr, channel_dim, channel_names, "t2m", hour_dim, hour_pos)
            weighted = self._weighted_grid_mean(values, weights)
            if weighted is not None:
                record["weather_load_t2m_weighted"] = weighted
                temp_c = weighted - 273.15
                record["weather_load_t2m_c_weighted"] = temp_c
                cold = float(get_config(self.config, "weather.saturation.temperature_cold_c", -20.0))
                hot = float(get_config(self.config, "weather.saturation.temperature_hot_c", 35.0))
                record["weather_load_cold_degree"] = max(0.0, cold - temp_c)
                record["weather_load_hot_degree"] = max(0.0, temp_c - hot)
                record["weather_load_extreme_flag"] = int(temp_c < cold or temp_c > hot)

        if "wind100_speed" in features:
            values = self._source_grid_for_hour(arr, channel_dim, channel_names, "wind100_speed", hour_dim, hour_pos)
            weighted = self._weighted_grid_mean(values, weights)
            if weighted is not None:
                record["weather_load_wind100_speed_weighted"] = weighted

        if "ghi" in features:
            values = self._source_grid_for_hour(arr, channel_dim, channel_names, "ghi", hour_dim, hour_pos)
            weighted = self._weighted_grid_mean(values, weights)
            if weighted is not None:
                record["weather_load_ghi_weighted"] = weighted

    def _add_renewable_weighted_features(
        self,
        record: dict[str, float | pd.Timestamp],
        arr,
        channel_dim: str,
        channel_names: list[str],
        hour_dim: str,
        hour_pos: int,
    ) -> None:
        for output_col, spec in self._regional_weight_specs.items():
            source = str(spec["source"])
            region_arr = self._select_region_with_bounds(arr, spec.get("lat_bounds"), spec.get("lon_bounds"))
            values = self._source_grid_for_hour(region_arr, channel_dim, channel_names, source, hour_dim, hour_pos)
            weighted = self._weighted_grid_mean(values, spec["weights"])
            if weighted is not None:
                record[str(output_col)] = weighted
            if self._wind_power_density_enabled() and self._is_wind_region_spec(spec):
                self._add_wind_power_density_features(
                    record=record,
                    arr=region_arr,
                    channel_dim=channel_dim,
                    channel_names=channel_names,
                    hour_dim=hour_dim,
                    hour_pos=hour_pos,
                    weights=spec["weights"],
                )
            if self._wind_direction_regime_enabled() and self._is_wind_region_spec(spec):
                self._add_wind_direction_regime_features(
                    record=record,
                    arr=region_arr,
                    channel_dim=channel_dim,
                    channel_names=channel_names,
                    hour_dim=hour_dim,
                    hour_pos=hour_pos,
                    weights=spec["weights"],
                )
            if self._pv_effective_irradiance_enabled() and self._is_pv_region_spec(spec):
                self._add_pv_effective_irradiance_features(
                    record=record,
                    arr=region_arr,
                    channel_dim=channel_dim,
                    channel_names=channel_names,
                    hour_dim=hour_dim,
                    hour_pos=hour_pos,
                    weights=spec["weights"],
                )

    def _add_regional_ramp_features(self, weather: pd.DataFrame) -> pd.DataFrame:
        if not self._regional_enabled() or len(weather) == 0:
            return weather

        output = weather.copy()
        if bool(get_config(self.config, "weather.regional.renewable_data_driven.add_ramp_features", True)):
            for target_cfg in self._renewable_target_configs():
                output_col = str(target_cfg.get("output_col", ""))
                if output_col and output_col in output.columns:
                    output[f"{output_col}_hourly_diff"] = output[output_col].diff().fillna(0.0)
        if self._wind_power_density_enabled() and bool(get_config(
            self.config,
            "weather.full_channel_physics.wind_power_density.include_hourly_diff",
            True,
        )):
            col = "weather_wind_power_density_proxy"
            if col in output.columns:
                output["weather_wind_power_density_hourly_diff"] = output[col].diff().fillna(0.0)
        if self._wind_direction_regime_enabled() and bool(get_config(
            self.config,
            "weather.full_channel_physics.wind_direction_regime.include_hourly_change",
            True,
        )):
            sin_col = "weather_wind_dir_sin_weighted"
            cos_col = "weather_wind_dir_cos_weighted"
            if sin_col in output.columns and cos_col in output.columns:
                angle = np.arctan2(output[sin_col].astype(float), output[cos_col].astype(float))
                prev_angle = angle.shift(1)
                delta = np.arctan2(np.sin(angle - prev_angle), np.cos(angle - prev_angle))
                output["weather_wind_dir_change_1h"] = delta.fillna(0.0)
                output["weather_wind_dir_change_abs_1h"] = np.abs(delta).fillna(0.0)
        if self._pv_effective_irradiance_enabled() and bool(get_config(
            self.config,
            "weather.full_channel_physics.pv_effective_irradiance.include_hourly_diff",
            True,
        )):
            col = "weather_pv_effective_ghi"
            if col in output.columns:
                output["weather_pv_effective_ghi_hourly_diff"] = output[col].diff().fillna(0.0)
        return output

    def _wind_power_density_enabled(self) -> bool:
        return bool(get_config(
            self.config,
            "weather.full_channel_physics.wind_power_density.enabled",
            False,
        ))

    def _wind_direction_regime_enabled(self) -> bool:
        return bool(get_config(
            self.config,
            "weather.full_channel_physics.wind_direction_regime.enabled",
            False,
        ))

    def _pv_effective_irradiance_enabled(self) -> bool:
        return bool(get_config(
            self.config,
            "weather.full_channel_physics.pv_effective_irradiance.enabled",
            False,
        ))

    @staticmethod
    def _is_wind_region_spec(spec: dict[str, Any]) -> bool:
        source = str(spec.get("source", "")).lower()
        output_col = str(spec.get("output_col", "")).lower()
        target_col = str(spec.get("target_col", ""))
        return source == "wind100_speed" or "wind" in output_col or "风电" in target_col

    @staticmethod
    def _is_pv_region_spec(spec: dict[str, Any]) -> bool:
        source = str(spec.get("source", "")).lower()
        output_col = str(spec.get("output_col", "")).lower()
        target_col = str(spec.get("target_col", ""))
        return source == "ghi" or "pv" in output_col or "光伏" in target_col

    def _add_wind_power_density_features(
        self,
        *,
        record: dict[str, float | pd.Timestamp],
        arr,
        channel_dim: str,
        channel_names: list[str],
        hour_dim: str,
        hour_pos: int,
        weights: np.ndarray,
    ) -> None:
        """Add wind-region physics features from full NWP channels.

        W1 使用风电数据驱动网格权重，在同一组风电相关网格上提取 `sp/t2m/u100/v100`：

        - air density proxy: `sp / (R * t2m)`；
        - wind power density proxy: `air_density * wind_speed^3`；
        - capped power density: 将风速截到额定风速，表达风机额定平台；
        - turbine regime flags: 用区域加权风速判断 cut-in/rated/cut-out 区间。

        这些特征只使用测试集可得的 NWP 和官方预测拟合出的训练折空间权重，
        不使用价格标签，也不改变 052 已验证有效的 `weather_renewable_*` 特征。
        """
        wind_speed = self._source_grid_for_hour(arr, channel_dim, channel_names, "wind100_speed", hour_dim, hour_pos)
        sp = self._source_grid_for_hour(arr, channel_dim, channel_names, "sp", hour_dim, hour_pos)
        t2m = self._source_grid_for_hour(arr, channel_dim, channel_names, "t2m", hour_dim, hour_pos)
        if wind_speed is None or sp is None or t2m is None:
            return

        wind_speed = np.asarray(wind_speed, dtype=float)
        sp = np.asarray(sp, dtype=float)
        t2m = np.asarray(t2m, dtype=float)
        if wind_speed.shape != weights.shape or sp.shape != weights.shape or t2m.shape != weights.shape:
            return

        gas_constant = float(get_config(
            self.config,
            "weather.full_channel_physics.wind_power_density.air_gas_constant",
            287.05,
        ))
        cut_in = float(get_config(
            self.config,
            "weather.full_channel_physics.wind_power_density.cut_in_speed",
            3.0,
        ))
        rated = float(get_config(
            self.config,
            "weather.full_channel_physics.wind_power_density.rated_speed",
            12.0,
        ))
        cut_out = float(get_config(
            self.config,
            "weather.full_channel_physics.wind_power_density.cut_out_speed",
            25.0,
        ))
        include_power_density = bool(get_config(
            self.config,
            "weather.full_channel_physics.wind_power_density.include_power_density",
            True,
        ))
        include_flags = bool(get_config(
            self.config,
            "weather.full_channel_physics.wind_power_density.include_turbine_regime_flags",
            True,
        ))

        safe_t2m = np.where(np.isfinite(t2m) & (t2m > 150.0), t2m, np.nan)
        safe_sp = np.where(np.isfinite(sp) & (sp > 0.0), sp, np.nan)
        safe_speed = np.where(np.isfinite(wind_speed), np.clip(wind_speed, 0.0, None), np.nan)
        air_density = safe_sp / (gas_constant * safe_t2m)

        air_density_weighted = self._weighted_grid_mean(air_density, weights)
        wind_speed_weighted = self._weighted_grid_mean(safe_speed, weights)
        if air_density_weighted is not None:
            record["weather_wind_air_density_proxy"] = air_density_weighted

        if include_power_density:
            power_density = air_density * np.power(safe_speed, 3)
            capped_speed = np.minimum(safe_speed, rated)
            capped_power_density = air_density * np.power(capped_speed, 3)
            weighted_power = self._weighted_grid_mean(power_density, weights)
            weighted_capped_power = self._weighted_grid_mean(capped_power_density, weights)
            if weighted_power is not None:
                record["weather_wind_power_density_proxy"] = weighted_power
            if weighted_capped_power is not None:
                record["weather_wind_power_density_capped"] = weighted_capped_power

        if include_flags and wind_speed_weighted is not None:
            record["weather_wind_speed_cutin_flag"] = int(wind_speed_weighted >= cut_in)
            record["weather_wind_speed_rated_flag"] = int(cut_in <= wind_speed_weighted < cut_out and wind_speed_weighted >= rated)
            record["weather_wind_speed_cutout_risk_flag"] = int(wind_speed_weighted >= cut_out)
            record["weather_wind_speed_over_rated_excess"] = max(0.0, wind_speed_weighted - rated)

    def _add_wind_direction_regime_features(
        self,
        *,
        record: dict[str, float | pd.Timestamp],
        arr,
        channel_dim: str,
        channel_names: list[str],
        hour_dim: str,
        hour_pos: int,
        weights: np.ndarray,
    ) -> None:
        """Add wind-region direction regime features from weighted u/v vectors.

        W2 不假设风机叶片有固定朝向。真实风机会偏航对风，且当前没有风场布局、
        机型和机舱朝向数据，所以不能硬编码“某个夹角不做功”。这里把风向当作
        风资源区域、天气系统和地形通道的 regime proxy：

        - weighted direction sin/cos: 风电 selected grids 上的加权 u/v 方向；
        - vector consistency: 加权向量模长 / 加权风速，表示区域内风向是否一致；
        - hourly direction change: 小时级风向切换，作为天气系统变化强度 proxy。

        特征仍只使用训练折拟合出的风电空间权重和测试可得 NWP，不使用价格标签。
        """
        u = self._source_grid_for_hour(arr, channel_dim, channel_names, "u100", hour_dim, hour_pos)
        v = self._source_grid_for_hour(arr, channel_dim, channel_names, "v100", hour_dim, hour_pos)
        wind_speed = self._source_grid_for_hour(arr, channel_dim, channel_names, "wind100_speed", hour_dim, hour_pos)
        if u is None or v is None or wind_speed is None:
            return

        u = np.asarray(u, dtype=float)
        v = np.asarray(v, dtype=float)
        wind_speed = np.asarray(wind_speed, dtype=float)
        if u.shape != weights.shape or v.shape != weights.shape or wind_speed.shape != weights.shape:
            return

        weighted_u = self._weighted_grid_mean(u, weights)
        weighted_v = self._weighted_grid_mean(v, weights)
        weighted_speed = self._weighted_grid_mean(np.clip(wind_speed, 0.0, None), weights)
        if weighted_u is None or weighted_v is None:
            return

        vector_speed = float(np.sqrt(weighted_u ** 2 + weighted_v ** 2))
        record["weather_wind_dir_sin_weighted"] = weighted_v / (vector_speed + 1e-6)
        record["weather_wind_dir_cos_weighted"] = weighted_u / (vector_speed + 1e-6)

        if bool(get_config(
            self.config,
            "weather.full_channel_physics.wind_direction_regime.include_vector_consistency",
            True,
        )) and weighted_speed is not None:
            record["weather_wind_vector_consistency"] = vector_speed / (weighted_speed + 1e-6)

    def _add_pv_effective_irradiance_features(
        self,
        *,
        record: dict[str, float | pd.Timestamp],
        arr,
        channel_dim: str,
        channel_names: list[str],
        hour_dim: str,
        hour_pos: int,
        weights: np.ndarray,
    ) -> None:
        """Add PV-region effective irradiance features from full NWP channels.

        W3 在光伏数据驱动 selected grids 上提取 `ghi/tcc/t2m/tp`，用少量物理
        proxy 表达“可用光照”而不是粗暴加入 `weather_tcc_max/min` 或
        `weather_tp_max/min`：

        - effective GHI: GHI 乘以云量衰减和高温降额；
        - capped effective GHI / plateau flag: 光伏接近额定功率后的平台效应；
        - cloud attenuation: 云量对辐照的衰减强度；
        - rain cloud flag: 降水叠加高云量时的光伏不利天气 regime。

        这些特征只使用训练折拟合出的 PV 空间权重和测试可得 NWP，不使用价格标签。
        """
        ghi = self._source_grid_for_hour(arr, channel_dim, channel_names, "ghi", hour_dim, hour_pos)
        tcc = self._source_grid_for_hour(arr, channel_dim, channel_names, "tcc", hour_dim, hour_pos)
        t2m = self._source_grid_for_hour(arr, channel_dim, channel_names, "t2m", hour_dim, hour_pos)
        tp = self._source_grid_for_hour(arr, channel_dim, channel_names, "tp", hour_dim, hour_pos)
        if ghi is None or tcc is None or t2m is None:
            return

        ghi = np.asarray(ghi, dtype=float)
        tcc = np.asarray(tcc, dtype=float)
        t2m = np.asarray(t2m, dtype=float)
        if ghi.shape != weights.shape or tcc.shape != weights.shape or t2m.shape != weights.shape:
            return
        if tp is not None:
            tp = np.asarray(tp, dtype=float)
            if tp.shape != weights.shape:
                tp = None

        cloud_attenuation = float(get_config(
            self.config,
            "weather.full_channel_physics.pv_effective_irradiance.cloud_attenuation",
            0.75,
        ))
        rated_ghi = float(get_config(
            self.config,
            "weather.full_channel_physics.pv_effective_irradiance.rated_ghi",
            850.0,
        ))
        panel_temp_ref_c = float(get_config(
            self.config,
            "weather.full_channel_physics.pv_effective_irradiance.panel_temp_ref_c",
            25.0,
        ))
        temp_derate_per_c = float(get_config(
            self.config,
            "weather.full_channel_physics.pv_effective_irradiance.temp_derate_per_c",
            0.004,
        ))
        rain_threshold = float(get_config(
            self.config,
            "weather.full_channel_physics.pv_effective_irradiance.rain_threshold",
            0.1,
        ))
        rain_cloud_tcc_threshold = float(get_config(
            self.config,
            "weather.full_channel_physics.pv_effective_irradiance.rain_cloud_tcc_threshold",
            0.6,
        ))
        include_effective_ghi = bool(get_config(
            self.config,
            "weather.full_channel_physics.pv_effective_irradiance.include_effective_ghi",
            True,
        ))
        include_capped = bool(get_config(
            self.config,
            "weather.full_channel_physics.pv_effective_irradiance.include_capped",
            True,
        ))
        include_plateau_flag = bool(get_config(
            self.config,
            "weather.full_channel_physics.pv_effective_irradiance.include_plateau_flag",
            True,
        ))
        include_cloud_feature = bool(get_config(
            self.config,
            "weather.full_channel_physics.pv_effective_irradiance.include_cloud_attenuation",
            True,
        ))
        include_temp_derate = bool(get_config(
            self.config,
            "weather.full_channel_physics.pv_effective_irradiance.include_temp_derate",
            True,
        ))
        include_rain_cloud_flag = bool(get_config(
            self.config,
            "weather.full_channel_physics.pv_effective_irradiance.include_rain_cloud_flag",
            True,
        ))

        safe_ghi = np.where(np.isfinite(ghi), np.clip(ghi, 0.0, None), np.nan)
        safe_t2m = np.where(np.isfinite(t2m) & (t2m > 150.0), t2m, np.nan)
        tcc_norm = self._normalize_cloud_cover(tcc)
        cloud_loss = np.clip(cloud_attenuation * tcc_norm, 0.0, 1.0)
        cloud_factor = np.clip(1.0 - cloud_loss, 0.0, 1.0)
        temp_c = safe_t2m - 273.15
        temp_derate = 1.0 - temp_derate_per_c * np.clip(temp_c - panel_temp_ref_c, 0.0, None)
        temp_derate = np.clip(temp_derate, 0.70, 1.05)
        effective_ghi_grid = safe_ghi * cloud_factor * temp_derate

        effective_ghi = self._weighted_grid_mean(effective_ghi_grid, weights)
        if effective_ghi is not None:
            if include_effective_ghi:
                record["weather_pv_effective_ghi"] = effective_ghi
            if include_capped:
                record["weather_pv_effective_ghi_capped"] = min(effective_ghi, rated_ghi)
            if include_plateau_flag:
                record["weather_pv_plateau_flag"] = int(effective_ghi >= rated_ghi)

        if include_cloud_feature:
            cloud_loss_weighted = self._weighted_grid_mean(cloud_loss, weights)
            if cloud_loss_weighted is not None:
                record["weather_pv_cloud_attenuation"] = cloud_loss_weighted

        if include_temp_derate:
            temp_derate_weighted = self._weighted_grid_mean(temp_derate, weights)
            if temp_derate_weighted is not None:
                record["weather_pv_temp_derate_proxy"] = temp_derate_weighted

        if include_rain_cloud_flag and tp is not None:
            safe_tp = self._precip_to_mm(tp)
            tp_weighted = self._weighted_grid_mean(safe_tp, weights)
            tcc_weighted = self._weighted_grid_mean(tcc_norm, weights)
            if tp_weighted is not None and tcc_weighted is not None:
                record["weather_pv_rain_cloud_flag"] = int(
                    tp_weighted >= rain_threshold and tcc_weighted >= rain_cloud_tcc_threshold
                )

    @staticmethod
    def _normalize_cloud_cover(values: np.ndarray) -> np.ndarray:
        """Normalize total cloud cover to [0, 1].

        Official NWP products may encode total cloud cover either as 0-1 or
        0-100.  The current competition files are expected to carry named
        channels, but the unit is not guaranteed by the loader, so this helper
        detects the scale from finite values before clipping.
        """
        arr = np.asarray(values, dtype=float)
        finite = arr[np.isfinite(arr)]
        if finite.size == 0:
            return np.full_like(arr, np.nan, dtype=float)
        scale = 100.0 if float(np.nanpercentile(finite, 95)) > 1.5 else 1.0
        return np.clip(arr / scale, 0.0, 1.0)

    @staticmethod
    def _precip_to_mm(values: np.ndarray) -> np.ndarray:
        """Convert precipitation-like values to an approximate millimeter scale.

        `tp` is often encoded as meters in NWP products, but some processed
        files may already store millimeters.  W3 uses precipitation only as a
        coarse rain/cloud regime flag, so a scale heuristic is safer than
        treating the raw channel as a model feature.
        """
        arr = np.asarray(values, dtype=float)
        finite = arr[np.isfinite(arr)]
        if finite.size == 0:
            return np.full_like(arr, np.nan, dtype=float)
        clipped = np.where(np.isfinite(arr), np.clip(arr, 0.0, None), np.nan)
        scale = 1000.0 if float(np.nanpercentile(finite, 99)) <= 0.2 else 1.0
        return clipped * scale

    def _fit_one_renewable_weight(self, df: pd.DataFrame, target_cfg: dict[str, Any]) -> dict[str, Any] | None:
        target_col = str(target_cfg.get("target_col", ""))
        source = str(target_cfg.get("source", ""))
        output_col = str(target_cfg.get("output_col", ""))
        if not target_col or not source or not output_col:
            return None
        if target_col not in df.columns:
            self.logger.warning("跳过新能源天气权重拟合，训练表缺少列: %s", target_col)
            return None

        frame = df[[self.datetime_col, target_col]].copy()
        frame[self.datetime_col] = pd.to_datetime(frame[self.datetime_col])
        frame["weather_hour_tmp"] = frame[self.datetime_col].dt.floor("h")
        target_by_hour = frame.groupby("weather_hour_tmp")[target_col].mean().dropna()
        if len(target_by_hour) < 24:
            self.logger.warning("跳过新能源天气权重拟合，%s 可用小时过少: %s", output_col, len(target_by_hour))
            return None

        forecast_offset = int(get_config(self.config, "weather.forecast_date_offset_days", 1))
        file_dates = pd.date_range(
            target_by_hour.index.min() - pd.Timedelta(days=forecast_offset),
            target_by_hour.index.max() - pd.Timedelta(days=forecast_offset),
            freq="D",
        )

        accum: dict[str, np.ndarray] | None = None
        selected_shape: tuple[int, ...] | None = None
        lat_bounds = target_cfg.get("lat_bounds", get_config(
            self.config,
            "weather.regional.renewable_data_driven.candidate_lat_bounds",
            get_config(self.config, "weather.lat_bounds", None),
        ))
        lon_bounds = target_cfg.get("lon_bounds", get_config(
            self.config,
            "weather.regional.renewable_data_driven.candidate_lon_bounds",
            get_config(self.config, "weather.lon_bounds", None),
        ))

        for file_date in file_dates:
            path = self._path_for_file_date(pd.Timestamp(file_date))
            if not path.exists():
                continue
            try:
                arr_info = self._open_channel_array_for_region_weight(path)
            except Exception as exc:
                self.logger.warning("跳过气象权重文件 %s: %s", path.name, exc)
                continue
            if arr_info is None:
                continue
            arr, channel_dim, hour_dim, channel_names = arr_info
            arr = self._select_region_with_bounds(arr, lat_bounds, lon_bounds)
            hour_values = self._forecast_hour_values(arr, hour_dim)
            valid_hours = self._valid_beijing_hours(path, arr, hour_dim, hour_values)

            for hour_pos, valid_hour in enumerate(valid_hours):
                if valid_hour not in target_by_hour.index:
                    continue
                values = self._source_grid_for_hour(arr, channel_dim, channel_names, source, hour_dim, hour_pos)
                if values is None:
                    continue
                values = np.asarray(values, dtype=float)
                if selected_shape is None:
                    selected_shape = values.shape
                    accum = self._new_corr_accumulator(selected_shape)
                if accum is None or values.shape != selected_shape:
                    continue
                y = float(target_by_hour.loc[valid_hour])
                self._update_corr_accumulator(accum, values, y)

        if accum is None:
            self.logger.warning("未能拟合新能源天气权重: output_col=%s, source=%s", output_col, source)
            return None

        corr = self._corr_from_accumulator(accum)
        min_samples = int(self._target_or_global(
            target_cfg,
            "min_samples",
            "weather.regional.renewable_data_driven.min_samples",
            240,
        ))
        min_abs_corr = float(self._target_or_global(
            target_cfg,
            "min_abs_corr",
            "weather.regional.renewable_data_driven.min_abs_corr",
            0.05,
        ))
        top_k = int(self._target_or_global(
            target_cfg,
            "top_k",
            "weather.regional.renewable_data_driven.top_k",
            120,
        ))
        direction = str(target_cfg.get("corr_direction", "positive"))
        count = accum["count"]

        score = np.abs(corr)
        if direction == "positive":
            score = np.where(corr > 0, corr, 0.0)
        elif direction == "negative":
            score = np.where(corr < 0, -corr, 0.0)

        score = np.where((count >= min_samples) & np.isfinite(score) & (score >= min_abs_corr), score, 0.0)
        weights = self._topk_normalized_weights(score, top_k=top_k)
        if weights is None:
            self.logger.warning(
                "新能源天气权重无有效网格，回退为候选区域均匀权重: output_col=%s, source=%s",
                output_col,
                source,
            )
            weights = np.ones_like(score, dtype=float)
            weights = weights / float(np.nansum(weights))

        return {
            "output_col": output_col,
            "source": source,
            "target_col": target_col,
            "lat_bounds": lat_bounds,
            "lon_bounds": lon_bounds,
            "top_k": top_k,
            "min_samples": min_samples,
            "min_abs_corr": min_abs_corr,
            "weights": weights,
            "mean_abs_corr": float(np.nanmean(np.abs(corr[np.isfinite(weights) & (weights > 0)]))),
        }

    def _open_channel_array_for_region_weight(self, path: Path):
        try:
            import xarray as xr
        except Exception as exc:  # pragma: no cover - optional dependency
            raise ImportError("weather.enabled=true 需要安装可选依赖: xarray 和 netCDF4。") from exc

        with xr.open_dataset(path) as ds:
            arr = self._select_weather_array(ds, raise_on_missing=False)
            if arr is None:
                return None
            channel_dim = self._find_dim(arr, ["channel", "channels", "variable", "variables", "var"])
            hour_dim = self._find_dim(arr, ["hour", "step", "lead_time", "forecast_hour"])
            if channel_dim is None or hour_dim is None:
                return None
            arr = self._select_first_forecast_time(arr, hour_dim=hour_dim).load()
            channel_names = self._channel_names(arr, channel_dim)
            return arr, channel_dim, hour_dim, channel_names

    def _source_grid_for_hour(
        self,
        arr,
        channel_dim: str,
        channel_names: list[str],
        source: str,
        hour_dim: str,
        hour_pos: int,
    ) -> np.ndarray | None:
        if source == "wind100_speed":
            u = self._channel_grid_for_hour(arr, channel_dim, channel_names, "u100", hour_dim, hour_pos)
            v = self._channel_grid_for_hour(arr, channel_dim, channel_names, "v100", hour_dim, hour_pos)
            if u is None or v is None:
                return None
            return np.sqrt(u.astype(float) ** 2 + v.astype(float) ** 2)
        return self._channel_grid_for_hour(arr, channel_dim, channel_names, source, hour_dim, hour_pos)

    def _channel_grid_for_hour(
        self,
        arr,
        channel_dim: str,
        channel_names: list[str],
        channel_name: str,
        hour_dim: str,
        hour_pos: int,
    ) -> np.ndarray | None:
        if channel_name not in channel_names:
            return None
        channel_idx = channel_names.index(channel_name)
        selected = arr.isel({channel_dim: channel_idx, hour_dim: hour_pos})
        return np.asarray(selected.values, dtype=float)

    def _gaussian_city_weights(self, arr, cities: list[dict[str, Any]], sigma_deg: float) -> np.ndarray | None:
        lat_name = self._find_coord_or_dim(arr, ["lat", "latitude"])
        lon_name = self._find_coord_or_dim(arr, ["lon", "longitude"])
        if lat_name is None or lon_name is None:
            return None
        lats = np.asarray(arr[lat_name].values, dtype=float)
        lons = np.asarray(arr[lon_name].values, dtype=float)
        if lats.ndim != 1 or lons.ndim != 1:
            return None

        lat_grid = lats[:, None]
        lon_grid = lons[None, :]
        weights = np.zeros((len(lats), len(lons)), dtype=float)

        for city in cities:
            lat = float(city["lat"])
            lon = float(city["lon"])
            city_weight = float(city.get("weight", 1.0))
            if lat < float(np.nanmin(lats)) or lat > float(np.nanmax(lats)) or lon < float(np.nanmin(lons)) or lon > float(np.nanmax(lons)):
                self.logger.warning("城市点位超出 nc 网格范围，将跳过: %s", city)
                continue
            lon_scale = np.cos(np.deg2rad(lat))
            dist2 = (lat_grid - lat) ** 2 + ((lon_grid - lon) * lon_scale) ** 2
            weights += city_weight * np.exp(-dist2 / (2.0 * sigma_deg ** 2))

        total = float(np.nansum(weights))
        if total <= 0:
            return None
        return weights / total

    @staticmethod
    def _weighted_grid_mean(values: np.ndarray | None, weights: np.ndarray) -> float | None:
        if values is None:
            return None
        values = np.asarray(values, dtype=float)
        if values.shape != weights.shape:
            return None
        valid = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
        if not np.any(valid):
            return None
        denom = float(np.nansum(weights[valid]))
        if denom <= 0:
            return None
        return float(np.nansum(values[valid] * weights[valid]) / denom)

    @staticmethod
    def _new_corr_accumulator(shape: tuple[int, ...]) -> dict[str, np.ndarray]:
        return {
            "count": np.zeros(shape, dtype=float),
            "sum_x": np.zeros(shape, dtype=float),
            "sum_y": np.zeros(shape, dtype=float),
            "sum_x2": np.zeros(shape, dtype=float),
            "sum_y2": np.zeros(shape, dtype=float),
            "sum_xy": np.zeros(shape, dtype=float),
        }

    @staticmethod
    def _update_corr_accumulator(accum: dict[str, np.ndarray], values: np.ndarray, y: float) -> None:
        if not np.isfinite(y):
            return
        valid = np.isfinite(values)
        x = values[valid].astype(float)
        accum["count"][valid] += 1.0
        accum["sum_x"][valid] += x
        accum["sum_y"][valid] += y
        accum["sum_x2"][valid] += x * x
        accum["sum_y2"][valid] += y * y
        accum["sum_xy"][valid] += x * y

    @staticmethod
    def _corr_from_accumulator(accum: dict[str, np.ndarray]) -> np.ndarray:
        n = accum["count"]
        numerator = n * accum["sum_xy"] - accum["sum_x"] * accum["sum_y"]
        denom_x = n * accum["sum_x2"] - accum["sum_x"] ** 2
        denom_y = n * accum["sum_y2"] - accum["sum_y"] ** 2
        denominator = np.sqrt(np.maximum(denom_x, 0.0) * np.maximum(denom_y, 0.0))
        corr = np.full_like(n, np.nan, dtype=float)
        valid = denominator > 1e-12
        corr[valid] = numerator[valid] / denominator[valid]
        return corr

    @staticmethod
    def _topk_normalized_weights(score: np.ndarray, top_k: int) -> np.ndarray | None:
        flat = np.asarray(score, dtype=float).reshape(-1)
        valid = np.isfinite(flat) & (flat > 0)
        if not np.any(valid):
            return None
        valid_idx = np.flatnonzero(valid)
        k = min(max(1, int(top_k)), len(valid_idx))
        selected_local = np.argpartition(flat[valid_idx], -k)[-k:]
        selected_idx = valid_idx[selected_local]
        weights = np.zeros_like(flat, dtype=float)
        weights[selected_idx] = flat[selected_idx]
        total = float(np.nansum(weights))
        if total <= 0:
            return None
        return (weights / total).reshape(score.shape)

    def _renewable_target_configs(self) -> list[dict[str, Any]]:
        raw_targets = get_config(self.config, "weather.regional.renewable_data_driven.targets", [])
        return [self._as_dict(item) for item in raw_targets]

    def _target_or_global(self, target_cfg: dict[str, Any], key: str, global_path: str, default: Any) -> Any:
        """读取新能源 target 级参数，缺省时回退到全局配置。

        `weather.regional.renewable_data_driven.targets[*]` 用来描述 wind/pv 等
        不同新能源 proxy。5.3 消融需要只改变 pv 的 `top_k`，如果这里仍固定读取
        全局 `top_k`，配置文件看似生效但实际所有 target 仍共享同一组网格数量，
        会破坏实验可复现性。
        """
        if key in target_cfg and target_cfg[key] is not None:
            return target_cfg[key]
        return get_config(self.config, global_path, default)

    @staticmethod
    def _as_dict(obj: Any) -> dict[str, Any]:
        if obj is None:
            return {}
        if isinstance(obj, dict):
            return obj
        if hasattr(obj, "__dict__"):
            return dict(vars(obj))
        return {}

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
