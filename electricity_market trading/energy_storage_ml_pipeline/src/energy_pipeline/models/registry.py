"""
模型注册表模块。

职责：
- 实现 Registry / Factory 设计模式；
- 通过 class_key 将配置文件中的模型声明映射为真实模型类；
- 使模型新增、启用、禁用和参数配置都不需要修改训练主流程。

与其他模块的联动：
- run_pipeline.py 启动时调用 register_builtin_models()；
- Trainer 根据 config.models 中的 class_key 从 ModelRegistry 创建模型实例；
- 新增模型时，只需要注册一次，无需修改 Trainer/Evaluator。
"""

from __future__ import annotations

from typing import Type

from .base import BasePriceModel


class ModelRegistry:
    _models: dict[str, Type[BasePriceModel]] = {}

    @classmethod
    def register(cls, key: str, model_cls: Type[BasePriceModel]) -> None:
        if key in cls._models:
            raise KeyError(f"Model key already registered: {key}")
        cls._models[key] = model_cls

    @classmethod
    def create(cls, key: str, name: str, params: dict | None = None) -> BasePriceModel:
        if key not in cls._models:
            available = ", ".join(sorted(cls._models))
            raise KeyError(f"Unknown model key: {key}. Available models: {available}")
        return cls._models[key](name=name, params=params or {})

    @classmethod
    def available_models(cls) -> list[str]:
        return sorted(cls._models)


# * 每次新增模型，都要在这里注册
def register_builtin_models() -> None:
    from .sklearn_models import (
        BaselineMeanModel,
        GradientBoostingPriceModel,
        RandomForestPriceModel,
        SafeSklearnVotingPriceModel,
    )
    from .tcn_model import TCNPriceModel

    builtin = {
        "baseline_mean": BaselineMeanModel,
        "random_forest": RandomForestPriceModel,
        "gradient_boosting": GradientBoostingPriceModel,
        "safe_sklearn_voting": SafeSklearnVotingPriceModel,
        "tcn": TCNPriceModel,
    }

    for key, model_cls in builtin.items():
        if key not in ModelRegistry._models:
            ModelRegistry.register(key, model_cls)
