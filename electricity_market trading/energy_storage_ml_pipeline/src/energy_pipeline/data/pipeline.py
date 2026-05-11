"""
数据管线编排模块。

职责：
- 串联 DataLoader、DataCleaner、FeatureEngineer 和 TimeSeriesSplitter；
- 对外暴露 build() 方法，隐藏内部处理细节；
- 为训练模块提供标准化 DatasetBundle。

与其他模块的联动：
- run_pipeline.py 调用 DataPipeline.build()；
- Trainer、Evaluator、Backtester 均基于 DatasetBundle 或其派生结果运行；
- 如果新增天气数据、节假日数据或外部市场数据，推荐在 DataLoader/FeatureEngineer 中扩展，然后继续由本模块统一编排。
"""

from __future__ import annotations

from .loader import DataLoader
from .cleaner import DataCleaner
from .feature_engineering import FeatureEngineer
from .splitter import DatasetBundle, TimeSeriesSplitter


class DataPipeline:
    def __init__(self, config):
        self.config = config
        self.loader = DataLoader(config)
        self.cleaner = DataCleaner(config)
        self.feature_engineer = FeatureEngineer(config)
        self.splitter = TimeSeriesSplitter(config)

    def build(self) -> DatasetBundle:
        raw = self.loader.load_training_data()
        cleaned = self.cleaner.clean(raw)
        featured, feature_cols = self.feature_engineer.fit_transform(cleaned)
        return self.splitter.split(featured, feature_cols)
