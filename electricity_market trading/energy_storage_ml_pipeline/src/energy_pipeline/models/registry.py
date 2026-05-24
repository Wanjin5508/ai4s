"""
模型注册表模块。

职责：
- 实现 Registry / Factory 设计模式；
- 通过 class_key 将配置文件中的模型声明映射为真实模型类；
- 使模型新增、启用、禁用和参数配置都不需要修改训练主流程。

新增模型规范：
1. 新模型继承 BasePriceModel，至少实现 fit()/predict()/save()/load()；
2. 在 register_builtin_models() 或项目启动时调用 ModelRegistry.register()；
3. 在 config.yaml 的 models 或 window_models 中使用对应 class_key。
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


def register_builtin_models() -> None:
    """注册内置模型。

    这些 key 同时可用于价格预测模型和窗口收益 rerank 模型。是否参与某一阶段，
    由 config.models 与 config.window_models 的 enabled 字段决定。
    """
    from .sklearn_models import (
        BaselineMeanModel,
        CatBoostPriceModel,
        ExtraTreesPriceModel,
        GradientBoostingPriceModel,
        HistGradientBoostingPriceModel,
        LightGBMPriceModel,
        RandomForestPriceModel,
        SafeSklearnVotingPriceModel,
        XGBoostPriceModel,
    )
    from .torch_sequence_models import (
        DLinearDailyPriceModel,
        DLinearHistoryPriceModel,
        LinearHistoryPriceModel,
        NBEATSHistoryPriceModel,
        NHiTSDailyPriceModel,
        NHiTSHistoryPriceModel,
        NLinearHistoryPriceModel,
        PatchTSTHistoryPriceModel,
    )

    builtin = {
        "baseline_mean": BaselineMeanModel,
        "random_forest": RandomForestPriceModel,
        "extra_trees": ExtraTreesPriceModel,
        "gradient_boosting": GradientBoostingPriceModel,
        "hist_gradient_boosting": HistGradientBoostingPriceModel,
        "hgb": HistGradientBoostingPriceModel,
        "safe_sklearn_voting": SafeSklearnVotingPriceModel,
        "lightgbm": LightGBMPriceModel,
        "catboost": CatBoostPriceModel,
        "xgboost": XGBoostPriceModel,
        "dlinear": DLinearDailyPriceModel,
        "linear_history": LinearHistoryPriceModel,
        "nlinear_history": NLinearHistoryPriceModel,
        "dlinear_history": DLinearHistoryPriceModel,
        "nhits": NHiTSDailyPriceModel,
        "nhits_history": NHiTSHistoryPriceModel,
        "nbeats_history": NBEATSHistoryPriceModel,
        "patchtst_history": PatchTSTHistoryPriceModel,
    }

    for key, model_cls in builtin.items():
        if key not in ModelRegistry._models:
            ModelRegistry.register(key, model_cls)
