"""
时间序列切分模块。

职责：
- 按时间顺序切分训练集和验证集；
- 避免随机切分导致未来信息泄露；
- 输出包含 X、y 和验证元信息的 DatasetBundle。

与其他模块的联动：
- FeatureEngineer 输出完整建模表和 feature_cols；
- TimeSeriesSplitter.split() 生成 DatasetBundle；
- Trainer 使用 X_train/y_train；
- Evaluator 使用 X_valid/y_valid/valid_meta；
- Backtester 使用 valid_meta 中的时间戳与真实价格进行收益回测。
"""

from __future__ import annotations

from dataclasses import dataclass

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


class TimeSeriesSplitter:
    def __init__(self, config):
        self.config = config

    def split(self, df: pd.DataFrame, feature_cols: list[str]) -> DatasetBundle:
        if self.config.split.method != "time":
            raise ValueError("Only time split is implemented in this project skeleton.")

        target_col = self.config.data.target_col
        datetime_col = self.config.data.datetime_col

        ordered = df.sort_values(datetime_col).reset_index(drop=True)
        n_valid = int(len(ordered) * self.config.split.validation_ratio)
        if n_valid <= 0 or n_valid >= len(ordered):
            raise ValueError("Invalid validation_ratio for current dataset size.")

        train_frame = ordered.iloc[:-n_valid].copy()
        valid_frame = ordered.iloc[-n_valid:].copy()

        return DatasetBundle(
            train_frame=train_frame,
            valid_frame=valid_frame,
            X_train=train_frame[feature_cols],
            y_train=train_frame[target_col],
            X_valid=valid_frame[feature_cols],
            y_valid=valid_frame[target_col],
            valid_meta=valid_frame[[datetime_col, target_col]].copy(),
            feature_cols=feature_cols,
            target_col=target_col,
            datetime_col=datetime_col,
        )
