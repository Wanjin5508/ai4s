"""
时间序列切分模块。

职责：
- 按完整日期切分训练集和验证集；
- 避免把同一天的 96 个点拆到训练集和验证集两侧；
- 保存训练、验证、特征列、填充值和价格画像等信息。

与其他模块的联动：
- DataPipeline 调用 split_frames_by_complete_days()；
- FeatureEngineer 在切分之后 fit/apply price_profile；
- Trainer 使用 X_train/y_train；
- Evaluator 使用 X_valid/y_valid；
- 阈值搜索和回测使用 valid_frame 中的 times、A 和预测值。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class DatasetBundle:
    train_frame: pd.DataFrame
    valid_frame: pd.DataFrame
    X_train: pd.DataFrame
    y_train: pd.Series
    X_valid: pd.DataFrame
    y_valid: pd.Series
    valid_meta: pd.DataFrame
    feature_cols: list[str]
    target_col: str
    datetime_col: str
    fill_values: pd.Series
    price_profile: dict


class TimeSeriesSplitter:
    def __init__(self, config):
        self.config = config

    def split_frames_by_complete_days(
        self,
        df: pd.DataFrame,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        datetime_col = self.config.data.datetime_col
        val_ratio = float(self.config.split.validation_ratio)

        output = df.copy().sort_values(datetime_col).reset_index(drop=True)
        output["date_tmp"] = pd.to_datetime(output[datetime_col]).dt.date

        dates = np.array(sorted(output["date_tmp"].unique()))

        if len(dates) < 2:
            raise ValueError("完整日期数量不足，无法切分训练集和验证集。")

        n_val_days = max(1, int(round(len(dates) * val_ratio)))

        if n_val_days >= len(dates):
            n_val_days = 1

        train_dates = set(dates[:-n_val_days])
        valid_dates = set(dates[-n_val_days:])

        train_df = (
            output[output["date_tmp"].isin(train_dates)]
            .drop(columns=["date_tmp"])
            .reset_index(drop=True)
        )

        valid_df = (
            output[output["date_tmp"].isin(valid_dates)]
            .drop(columns=["date_tmp"])
            .reset_index(drop=True)
        )

        return train_df, valid_df