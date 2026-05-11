"""
数据加载模块。

职责：
- 从配置文件指定路径读取训练特征、训练标签和测试特征；
- 按 merge_on 字段合并训练特征和标签；
- 在没有真实数据文件时生成一份可运行的 demo 数据，保证项目骨架可以直接跑通。

与其他模块的联动：
- DataPipeline 调用 DataLoader.load_training_data() 获取原始训练表；
- DataCleaner 接收本模块输出的 DataFrame；
- FeatureEngineer 在清洗后的数据基础上构造时间、滞后和滚动特征。

扩展建议：
- 如果竞赛天气数据为 NetCDF，可在这里新增 load_weather_data()；
- 如果多个 CSV 需要按时间戳或站点 ID 合并，也应该优先放在本模块中完成。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..utils.logging import get_logger


class DataLoader:
    def __init__(self, config):
        self.config = config
        self.logger = get_logger(self.__class__.__name__)

    def load_training_data(self) -> pd.DataFrame:
        feature_path = Path(self.config.paths.train_features_path)
        label_path = Path(self.config.paths.train_labels_path)

        if feature_path.exists() and label_path.exists():
            features = pd.read_csv(feature_path)
            labels = pd.read_csv(label_path)
            merged = features.merge(
                labels,
                on=self.config.data.merge_on,
                how="inner",
                validate="one_to_one",
            )
            self.logger.info("Loaded training data: %s", merged.shape)
            return merged

        if self.config.data.generate_demo_data_if_missing:
            self.logger.warning(
                "Training files not found. Generating demo data for pipeline smoke test."
            )
            return self._generate_demo_data()

        raise FileNotFoundError(
            f"Training files not found: {feature_path} and/or {label_path}"
        )

    def load_test_data(self) -> pd.DataFrame | None:
        test_path = Path(self.config.paths.test_features_path)
        if not test_path.exists():
            self.logger.warning("Test file not found: %s", test_path)
            return None
        return pd.read_csv(test_path)

    def _generate_demo_data(self) -> pd.DataFrame:
        rng = np.random.default_rng(self.config.project.random_seed)

        periods = 30 * 24 * 4
        timestamp = pd.date_range("2025-01-01", periods=periods, freq="15min")

        hour = timestamp.hour + timestamp.minute / 60
        daily_pattern = 20 * np.sin(2 * np.pi * (hour - 8) / 24)
        weekly_pattern = 8 * np.sin(2 * np.pi * timestamp.dayofweek / 7)
        temperature = 10 + 12 * np.sin(2 * np.pi * timestamp.dayofyear / 365) + rng.normal(0, 2, periods)
        load_forecast = 100 + 10 * daily_pattern + rng.normal(0, 10, periods)

        price = (
            60
            + daily_pattern
            + 0.05 * load_forecast
            - 0.3 * temperature
            + weekly_pattern
            + rng.normal(0, 8, periods)
        )

        return pd.DataFrame(
            {
                self.config.data.datetime_col: timestamp,
                "temperature": temperature,
                "load_forecast": load_forecast,
                "renewable_forecast": 50 + rng.normal(0, 5, periods),
                self.config.data.target_col: price,
            }
        )
