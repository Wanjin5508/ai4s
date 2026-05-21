"""
内置回归模型模块。

职责：
- 提供一组可直接用于价格预测和窗口收益 rerank 的回归器；
- 作为后续接入 LightGBM、CatBoost、XGBoost、PyTorch/深度学习模型的模板；
- 所有模型都遵守 BasePriceModel 接口，因此 Trainer、收益选模器和 reranker
  都只依赖 fit()/predict()/save()/load()，不依赖具体算法实现。

设计约定：
- class_key 控制“模型类型”，name 控制“一次实验配置”。同一个 class_key 可以
  在 config.yaml 中出现多次，配不同 params，即可形成多个候选模型。
- LightGBM/CatBoost/XGBoost 是可选依赖；只有启用对应 class_key 时才会导入。
"""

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
    """最简单的均值基线，用于检查管线是否可运行。"""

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
    """LightGBM 回归器包装。需要额外安装 lightgbm。"""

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
    """CatBoost 回归器包装。需要额外安装 catboost。"""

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
    """XGBoost 回归器包装。需要额外安装 xgboost。

    XGBoost 与 LightGBM/CatBoost 同属强树模型候选，适合用来验证 weather_1
    这类表格天气特征是否只是被 sklearn GBDT/ExtraTrees 低估。它仍然遵守
    BasePriceModel 接口，不改变主 pipeline、收益选模和策略导出逻辑。
    """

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
    """
    安全 sklearn 融合模型。

    职责：
    - 复现前期脚本中的 HGB + GBR + ETR 加权融合；
    - 只接收 FeatureEngineer 显式构造的安全特征；
    - 可以作为价格模型，也可以在 window_models 中作为窗口收益模型。
    """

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
