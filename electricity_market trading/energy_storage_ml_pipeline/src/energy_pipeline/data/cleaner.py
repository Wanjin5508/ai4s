"""
数据清洗模块。

职责：
- 统一时间戳类型；
- 按时间排序；
- 删除重复时间戳；
- 处理缺失值；
- 为后续特征工程和时间序列切分提供稳定输入。

与其他模块的联动：
- DataLoader 输出原始 DataFrame；
- DataCleaner.clean() 输出清洗后的 DataFrame；
- FeatureEngineer 接收清洗后的表并构造模型特征。
"""

from __future__ import annotations

import pandas as pd


class DataCleaner:
    def __init__(self, config):
        self.config = config

    def clean(self, df: pd.DataFrame) -> pd.DataFrame:
        datetime_col = self.config.data.datetime_col
        output = df.copy()

        output[datetime_col] = pd.to_datetime(output[datetime_col], errors="coerce")
        output = output.dropna(subset=[datetime_col])
        output = output.sort_values(datetime_col)

        if self.config.data.drop_duplicate_timestamps:
            output = output.drop_duplicates(subset=[datetime_col], keep="last")

        fill_method = self.config.data.fill_method
        if fill_method == "ffill":
            output = output.ffill().bfill()
        elif fill_method == "bfill":
            output = output.bfill().ffill()
        elif fill_method == "zero":
            output = output.fillna(0)
        else:
            output = output.dropna()

        return output.reset_index(drop=True)
