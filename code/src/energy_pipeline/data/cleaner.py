"""Data cleaning utilities for timestamp sorting, duplicate handling, missing values, and physical boundary features."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..utils.config_utils import get_config


class DataCleaner:
    def __init__(self, config):
        self.config = config

    def clean(self, df: pd.DataFrame, require_target: bool = True) -> pd.DataFrame:
        datetime_col = self.config.data.datetime_col
        target_col = self.config.data.target_col

        output = df.copy()

        if datetime_col not in output.columns:
            raise KeyError(f"数据缺少时间字段: {datetime_col}")

        if require_target and target_col not in output.columns:
            raise KeyError(f"训练数据缺少目标列: {target_col}")

        output[datetime_col] = pd.to_datetime(output[datetime_col], errors="coerce")
        output = output.dropna(subset=[datetime_col])
        output = output.sort_values(datetime_col)

        if getattr(self.config.data, "drop_duplicate_timestamps", True):
            output = output.drop_duplicates(subset=[datetime_col], keep="last")

        # Keep this fill lightweight; final model-matrix imputation happens in FeatureEngineer.prepare_matrix().
        fill_method = getattr(self.config.data, "fill_method", "ffill")
        if fill_method == "ffill":
            output = output.ffill().bfill()
        elif fill_method == "bfill":
            output = output.bfill().ffill()
        elif fill_method == "zero":
            output = output.fillna(0)
        elif fill_method == "none":
            pass
        else:
            raise ValueError(f"未知 fill_method: {fill_method}")

        output = self.add_physical_boundary_features(output)

        return output.reset_index(drop=True)

    def add_physical_boundary_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """add_physical_boundary_features helper."""
        if not bool(get_config(self.config, "data.physical_cleaning.enabled", True)):
            return df

        output = df.copy()
        datetime_col = self.config.data.datetime_col
        if datetime_col in output.columns:
            hour = pd.to_datetime(output[datetime_col]).dt.hour
        else:
            hour = pd.Series(0, index=output.index)

        nonnegative_cols = list(get_config(
            self.config,
            "data.physical_cleaning.nonnegative_boundary_cols",
            [
                "系统负荷预测值",
                "风光总加预测值",
                "风电预测值",
                "光伏预测值",
                "水电预测值",
                "非市场化机组预测值",
            ],
        ))
        for col in nonnegative_cols:
            if col not in output.columns:
                continue
            values = pd.to_numeric(output[col], errors="coerce")
            output[f"{col}_nonneg"] = values.clip(lower=0)
            output[f"{col}_negative_flag"] = (values < 0).astype(int)
            output[f"{col}_negative_magnitude"] = (-values.clip(upper=0)).fillna(0.0)

        daylight_start, daylight_end = list(get_config(
            self.config,
            "data.physical_cleaning.solar_daylight_hours",
            [6, 20],
        ))
        is_solar_night = ~hour.between(int(daylight_start), int(daylight_end))
        output["is_solar_night"] = is_solar_night.astype(int)

        pv_col = "光伏预测值"
        if pv_col in output.columns:
            pv = pd.to_numeric(output[pv_col], errors="coerce")
            output[f"{pv_col}_night_negative_flag"] = ((pv < 0) & is_solar_night).astype(int)
            output[f"{pv_col}_night_negative_magnitude"] = ((-pv).where((pv < 0) & is_solar_night, 0)).clip(lower=0).fillna(0.0)
            output[f"{pv_col}_daylight_negative_flag"] = ((pv < 0) & ~is_solar_night).astype(int)

        self._add_wind_solar_consistency_features(output)
        return output

    def _add_wind_solar_consistency_features(self, output: pd.DataFrame) -> None:
        wind_solar_col = "风光总加预测值"
        wind_col = "风电预测值"
        pv_col = "光伏预测值"
        required = [wind_solar_col, wind_col, pv_col]
        if any(col not in output.columns for col in required):
            return

        threshold = float(get_config(
            self.config,
            "data.physical_cleaning.wind_solar_consistency_ratio_threshold",
            0.20,
        ))
        wind_solar = pd.to_numeric(output[wind_solar_col], errors="coerce")
        wind = pd.to_numeric(output[wind_col], errors="coerce")
        pv = pd.to_numeric(output[pv_col], errors="coerce")

        wind_solar_nonneg = output.get(f"{wind_solar_col}_nonneg", wind_solar.clip(lower=0))
        wind_nonneg = output.get(f"{wind_col}_nonneg", wind.clip(lower=0))
        pv_nonneg = output.get(f"{pv_col}_nonneg", pv.clip(lower=0))
        component_sum = wind_nonneg + pv_nonneg
        gap = wind_solar - (wind + pv)
        gap_nonneg = wind_solar_nonneg - component_sum
        denom = np.maximum(np.abs(wind_solar_nonneg), np.abs(component_sum)) + 1e-6
        ratio = np.abs(gap_nonneg) / denom

        output["风光分项合计预测值_nonneg"] = component_sum
        output["风光总加_分项合计_gap"] = gap
        output["风光总加_分项合计_gap_abs"] = np.abs(gap)
        output["风光总加_分项合计_gap_ratio"] = ratio
        output["风光总加_分项不一致_flag"] = (ratio > threshold).astype(int)
        output["风光总加_reconciled_pred"] = np.where(
            ratio > threshold,
            0.5 * wind_solar_nonneg + 0.5 * component_sum,
            wind_solar_nonneg,
        )
