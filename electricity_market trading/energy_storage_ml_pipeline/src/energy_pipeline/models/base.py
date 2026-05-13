"""
模型抽象基类模块。

职责：
- 定义所有价格预测模型必须遵守的统一接口；
- 使 Trainer/Evaluator 不关心具体算法类型；
- 为模型可插拔机制提供稳定契约。

与其他模块的联动：
- sklearn_models.py 中的所有模型都继承 BasePriceModel；
- ModelRegistry 存储 class_key 到模型类的映射；
- Trainer 通过注册表实例化模型，并只调用 fit()/predict()/save()。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import pandas as pd


class BasePriceModel(ABC):
    def __init__(self, name: str, params: dict[str, Any] | None = None):
        self.name = name
        self.params = params or {}

    @abstractmethod
    def fit(self, X: pd.DataFrame, y: pd.Series) -> "BasePriceModel":
        raise NotImplementedError

    @abstractmethod
    def predict(self, X: pd.DataFrame) -> pd.Series:
        raise NotImplementedError

    @abstractmethod
    def save(self, path: str | Path) -> None:
        raise NotImplementedError

    @classmethod
    @abstractmethod
    def load(cls, path: str | Path) -> "BasePriceModel":
        raise NotImplementedError
