"""
特征工程模块。

职责：
- 构造时间特征，例如小时、星期、月份以及周期编码；
- 构造目标价格的滞后特征；
- 构造滚动统计特征；
- 输出训练/验证可直接使用的特征矩阵。

与其他模块的联动：
- DataCleaner 输出清洗后的时间序列表；
- FeatureEngineer.fit_transform() 在训练阶段生成建模表；
- TimeSeriesSplitter 根据本模块输出进行训练/验证切分；
- Trainer 使用 feature_cols 和 target_col 训练模型。

重要说明：
- 滞后和滚动特征会引入 NaN，因此本模块会在最后 dropna；
- 在真实竞赛测试集上，如果目标价格不可见，应避免使用未来真实 target 构造特征；
- 对于线上预测，应扩展成严格的 transform 接口，并通过历史价格缓存生成 lag 特征。
"""

from __future__ import annotations

import numpy as np
import pandas as pd


class FeatureEngineer:
    def __init__(self, config):
        self.config = config
        self.feature_cols_: list[str] = []

    def fit_transform(self, df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
        output = df.copy()
        datetime_col = self.config.data.datetime_col
        target_col = self.config.data.target_col

        if self.config.features.time_features:
            output = self._add_time_features(output, datetime_col)

        if self.config.features.lag_features:
            output = self._add_lag_features(output, target_col)

        if self.config.features.rolling_features:
            output = self._add_rolling_features(output, target_col)

        protected_cols = {datetime_col, target_col}
        feature_cols = [
            col
            for col in output.columns
            if col not in protected_cols and pd.api.types.is_numeric_dtype(output[col])
        ]

        output = output.dropna(subset=feature_cols + [target_col]).reset_index(drop=True)
        self.feature_cols_ = feature_cols
        return output, feature_cols

    def _add_time_features(self, df: pd.DataFrame, datetime_col: str) -> pd.DataFrame:
        output = df.copy()
        dt = output[datetime_col]

        output["hour"] = dt.dt.hour
        output["dayofweek"] = dt.dt.dayofweek
        output["month"] = dt.dt.month
        output["is_weekend"] = (dt.dt.dayofweek >= 5).astype(int)

        output["hour_sin"] = np.sin(2 * np.pi * output["hour"] / 24)
        output["hour_cos"] = np.cos(2 * np.pi * output["hour"] / 24)
        output["dow_sin"] = np.sin(2 * np.pi * output["dayofweek"] / 7)
        output["dow_cos"] = np.cos(2 * np.pi * output["dayofweek"] / 7)

        return output

    def _add_lag_features(self, df: pd.DataFrame, target_col: str) -> pd.DataFrame:
        output = df.copy()
        for window in self.config.features.lag_windows:
            output[f"{target_col}_lag_{window}"] = output[target_col].shift(window)
        return output

    def _add_rolling_features(self, df: pd.DataFrame, target_col: str) -> pd.DataFrame:
        output = df.copy()
        for window in self.config.features.rolling_windows:
            shifted = output[target_col].shift(1)
            output[f"{target_col}_roll_mean_{window}"] = shifted.rolling(window).mean()
            output[f"{target_col}_roll_std_{window}"] = shifted.rolling(window).std()
            output[f"{target_col}_roll_min_{window}"] = shifted.rolling(window).min()
            output[f"{target_col}_roll_max_{window}"] = shifted.rolling(window).max()
        return output
