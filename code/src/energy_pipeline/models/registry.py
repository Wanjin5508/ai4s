"""Model registry and factory for configured price and window models."""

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
    """register_builtin_models helper."""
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
