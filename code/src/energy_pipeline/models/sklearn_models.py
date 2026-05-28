"""Scikit-learn, LightGBM, CatBoost, and XGBoost model wrappers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
    VotingRegressor,
)

from .base import BasePriceModel


class _JoblibMixin:
    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: str | Path):
        return joblib.load(path)


class BaselineMeanModel(_JoblibMixin, BasePriceModel):
    """BaselineMeanModel implementation."""

    def __init__(self, name: str, params: dict[str, Any] | None = None):
        super().__init__(name, params)
        self.mean_: float | None = None

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "BaselineMeanModel":
        self.mean_ = float(y.mean())
        return self

    def predict(self, X: pd.DataFrame) -> pd.Series:
        if self.mean_ is None:
            raise RuntimeError("Model is not fitted.")
        return pd.Series([self.mean_] * len(X), index=X.index, name="y_pred")


class RandomForestPriceModel(_JoblibMixin, BasePriceModel):
    def __init__(self, name: str, params: dict[str, Any] | None = None):
        super().__init__(name, params)
        self.model = RandomForestRegressor(**self.params)

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "RandomForestPriceModel":
        self.model.fit(X, y)
        return self

    def predict(self, X: pd.DataFrame) -> pd.Series:
        return pd.Series(self.model.predict(X), index=X.index, name="y_pred")


class ExtraTreesPriceModel(_JoblibMixin, BasePriceModel):
    def __init__(self, name: str, params: dict[str, Any] | None = None):
        super().__init__(name, params)
        self.model = ExtraTreesRegressor(**self.params)

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "ExtraTreesPriceModel":
        self.model.fit(X, y)
        return self

    def predict(self, X: pd.DataFrame) -> pd.Series:
        return pd.Series(self.model.predict(X), index=X.index, name="y_pred")


class GradientBoostingPriceModel(_JoblibMixin, BasePriceModel):
    def __init__(self, name: str, params: dict[str, Any] | None = None):
        super().__init__(name, params)
        self.model = GradientBoostingRegressor(**self.params)

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "GradientBoostingPriceModel":
        self.model.fit(X, y)
        return self

    def predict(self, X: pd.DataFrame) -> pd.Series:
        return pd.Series(self.model.predict(X), index=X.index, name="y_pred")


class HistGradientBoostingPriceModel(_JoblibMixin, BasePriceModel):
    def __init__(self, name: str, params: dict[str, Any] | None = None):
        super().__init__(name, params)
        self.model = HistGradientBoostingRegressor(**self.params)

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "HistGradientBoostingPriceModel":
        self.model.fit(X, y)
        return self

    def predict(self, X: pd.DataFrame) -> pd.Series:
        return pd.Series(self.model.predict(X), index=X.index, name="y_pred")


class LightGBMPriceModel(_JoblibMixin, BasePriceModel):
    """LightGBMPriceModel implementation."""

    def __init__(self, name: str, params: dict[str, Any] | None = None):
        super().__init__(name, params)
        try:
            from lightgbm import LGBMRegressor
        except Exception as exc:  # pragma: no cover - optional dependency
            raise ImportError("启用了 lightgbm 模型，但当前环境未安装 lightgbm。") from exc
        self.model = LGBMRegressor(**self.params)

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "LightGBMPriceModel":
        self.model.fit(X, y)
        return self

    def predict(self, X: pd.DataFrame) -> pd.Series:
        return pd.Series(self.model.predict(X), index=X.index, name="y_pred")


class CatBoostPriceModel(_JoblibMixin, BasePriceModel):
    """CatBoostPriceModel implementation."""

    def __init__(self, name: str, params: dict[str, Any] | None = None):
        super().__init__(name, params)
        try:
            from catboost import CatBoostRegressor
        except Exception as exc:  # pragma: no cover - optional dependency
            raise ImportError("启用了 catboost 模型，但当前环境未安装 catboost。") from exc
        self.model = CatBoostRegressor(**self.params)

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "CatBoostPriceModel":
        self.model.fit(X, y)
        return self

    def predict(self, X: pd.DataFrame) -> pd.Series:
        return pd.Series(self.model.predict(X), index=X.index, name="y_pred")


class XGBoostPriceModel(_JoblibMixin, BasePriceModel):
    """XGBoostPriceModel implementation."""

    def __init__(self, name: str, params: dict[str, Any] | None = None):
        super().__init__(name, params)
        try:
            from xgboost import XGBRegressor
        except Exception as exc:  # pragma: no cover - optional dependency
            raise ImportError("启用了 xgboost 模型，但当前环境未安装 xgboost。") from exc
        self.model = XGBRegressor(**self.params)

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "XGBoostPriceModel":
        self.model.fit(X, y)
        return self

    def predict(self, X: pd.DataFrame) -> pd.Series:
        return pd.Series(self.model.predict(X), index=X.index, name="y_pred")


class SafeSklearnVotingPriceModel(_JoblibMixin, BasePriceModel):
    """SafeSklearnVotingPriceModel implementation."""

    def __init__(self, name: str, params: dict[str, Any] | None = None):
        super().__init__(name=name, params=params or {})
        self.model = self._build_model()

    def _build_model(self):
        use_ensemble = self.params.get("use_ensemble", True)

        hgb_params = self.params.get("hgb", {})
        gbr_params = self.params.get("gbr", {})
        etr_params = self.params.get("etr", {})
        weights_cfg = self.params.get("weights", {})

        hgb = HistGradientBoostingRegressor(**hgb_params)
        if not use_ensemble:
            return hgb

        gbr = GradientBoostingRegressor(**gbr_params)
        etr = ExtraTreesRegressor(**etr_params)

        weights = [
            float(weights_cfg.get("hgb", 0.45)),
            float(weights_cfg.get("gbr", 0.25)),
            float(weights_cfg.get("etr", 0.30)),
        ]

        return VotingRegressor(
            estimators=[("hgb", hgb), ("gbr", gbr), ("etr", etr)],
            weights=weights,
            n_jobs=None,
        )

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "SafeSklearnVotingPriceModel":
        self.model.fit(X, y)
        return self

    def predict(self, X: pd.DataFrame) -> pd.Series:
        return pd.Series(self.model.predict(X), index=X.index, name="y_pred")
