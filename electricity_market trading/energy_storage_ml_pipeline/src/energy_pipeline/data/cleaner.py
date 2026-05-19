"""
数据清洗模块。

职责：
- 统一 times 字段类型；
- 按时间排序；
- 删除重复时间戳；
- 做轻量缺失值处理。
- 显式构造边界条件物理异常特征，但不删除负价、不覆盖原始预测列。

与其他模块的联动：
- DataLoader 输出原始训练/测试表；
- DataCleaner 输出干净的 DataFrame；
- FeatureEngineer 在清洗后的数据上构造特征。

注意：
- 本模块不负责模型矩阵的 median 填充；
- 训练集 fill_values 必须在 FeatureEngineer.prepare_matrix() 中计算，并复用到验证集和测试集。
- 负电价是电力市场真实现象，不能作为异常价格删除；
- 边界条件中的负出力、夜间光伏负值、风光总加与分项不一致等问题，
  通过新增特征暴露给模型，而不是粗暴清洗掉。
"""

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

        # 这里只做轻量填补，真正的模型矩阵填充在 FeatureEngineer.prepare_matrix() 中完成。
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
        """新增边界条件物理异常与修正特征。

        设计原则：
        1. 保留原始列。
           例如 `光伏预测值`、`风光总加预测值` 不被覆盖。树模型仍可学习原始
           调度预测值中的信息，后续也便于做特征重要性和消融实验。
        2. 新增物理可解释列。
           对理论上非负的出力/负荷列新增：
           - `<列名>_nonneg`: 负值截断为 0 的版本；
           - `<列名>_negative_flag`: 是否出现负值；
           - `<列名>_negative_magnitude`: 负值绝对幅度。
        3. 光伏夜间负值不直接删除。
           夜间光伏为负可能表示站用电或预测系统偏差，这本身可能和价格有关。
           因此新增 `光伏预测值_night_negative_flag/magnitude`，让模型判断它
           是否有用；`光伏预测值_nonneg` 则提供物理发电出力口径。
        4. 风光一致性显式建模。
           `风光总加预测值` 理论上应接近 `风电预测值 + 光伏预测值`。若二者
           差异过大，说明边界条件内部有口径差异或预测异常。新增 gap/ratio/flag，
           避免模型只能从隐含差值中自己摸索。
        5. 不处理目标价格异常。
           训练价格中的负价是新能源大发和火电不可停机等市场机制导致的有效信号。
           本方法只处理测试集也可得的边界条件特征，不会裁剪 `A`。
        """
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
