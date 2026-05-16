"""
数据清洗模块。

职责：
- 统一 times 字段类型；
- 按时间排序；
- 删除重复时间戳；
- 做轻量缺失值处理。

与其他模块的联动：
- DataLoader 输出原始训练/测试表；
- DataCleaner 输出干净的 DataFrame；
- FeatureEngineer 在清洗后的数据上构造特征。

注意：
- 本模块不负责模型矩阵的 median 填充；
- 训练集 fill_values 必须在 FeatureEngineer.prepare_matrix() 中计算，并复用到验证集和测试集。
"""

from __future__ import annotations

import pandas as pd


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

        # 如果启用了 anomaly pipeline，这里不再做 ffill/bfill。
        # 缺失填补、异常标记、分位数截尾全部交给 AnomalyProcessor。
        anomaly_cfg = getattr(self.config, "anomaly", None)
        anomaly_enabled = bool(getattr(anomaly_cfg, "enabled", False))

        if anomaly_enabled:
            return output.reset_index(drop=True)

        # 兼容旧逻辑：未启用 anomaly 时仍按 config.data.fill_method 处理。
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

        return output.reset_index(drop=True)