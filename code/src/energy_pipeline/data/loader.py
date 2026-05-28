"""Data loading utilities for official train, label, and test CSV files."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from ..utils.logging import get_logger


class DataLoader:
    def __init__(self, config):
        self.config = config
        self.logger = get_logger(self.__class__.__name__)

    def load_training_data(self) -> pd.DataFrame:
        feature_path = Path(self.config.paths.train_features_path)
        label_path = Path(self.config.paths.train_labels_path)

        if not feature_path.exists():
            raise FileNotFoundError(f"训练特征文件不存在: {feature_path}")

        if not label_path.exists():
            raise FileNotFoundError(f"训练标签文件不存在: {label_path}")

        df_feat = pd.read_csv(feature_path)
        df_label = pd.read_csv(label_path)

        merge_on = self.config.data.merge_on
        datetime_col = self.config.data.datetime_col
        target_col = self.config.data.target_col

        if merge_on not in df_feat.columns:
            raise KeyError(f"训练特征文件缺少合并字段: {merge_on}")

        if merge_on not in df_label.columns:
            raise KeyError(f"训练标签文件缺少合并字段: {merge_on}")

        if target_col not in df_label.columns:
            raise KeyError(f"训练标签文件缺少目标列: {target_col}")

        df_train = pd.merge(
            df_feat,
            df_label,
            on=merge_on,
            how="inner",
        )

        df_train[datetime_col] = pd.to_datetime(df_train[datetime_col])
        df_train = df_train.sort_values(datetime_col).reset_index(drop=True)

        self.logger.info(
            "训练特征: %s, 标签: %s, 合并后: %s",
            df_feat.shape,
            df_label.shape,
            df_train.shape,
        )

        return df_train

    def load_test_data(self) -> pd.DataFrame:
        test_path = Path(self.config.paths.test_features_path)

        if not test_path.exists():
            raise FileNotFoundError(f"测试特征文件不存在: {test_path}")

        df_test = pd.read_csv(test_path)

        datetime_col = self.config.data.datetime_col
        if datetime_col not in df_test.columns:
            raise KeyError(f"测试特征文件缺少时间字段: {datetime_col}")

        df_test[datetime_col] = pd.to_datetime(df_test[datetime_col])
        df_test = df_test.sort_values(datetime_col).reset_index(drop=True)

        self.logger.info("测试特征: %s", df_test.shape)

        return df_test