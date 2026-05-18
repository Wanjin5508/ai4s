"""
内置 sklearn 模型模块。

职责：
- 提供一组无需额外依赖的基础模型；
- 作为后续接入 LightGBM、XGBoost、CatBoost、深度学习模型的模板；
- 所有模型都遵守 BasePriceModel 接口。

与其他模块的联动：
- registry.py 中的 register_builtin_models() 会注册本模块模型；
- Trainer 通过 ModelRegistry 创建这些模型；
- Evaluator 对所有模型统一调用 predict()，不关心内部实现。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.ensemble import (
    ExtraTreesRegressor,
    HistGradientBoostingRegressor,
    VotingRegressor,
    GradientBoostingRegressor, 
    RandomForestRegressor
)

from .base import BasePriceModel

class BaselineMeanModel(BasePriceModel):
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

    def save(self, path: str | Path) -> None:
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: str | Path) -> "BaselineMeanModel":
        return joblib.load(path)


class RandomForestPriceModel(BasePriceModel):
    def __init__(self, name: str, params: dict[str, Any] | None = None):
        super().__init__(name, params)
        self.model = RandomForestRegressor(**self.params)

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "RandomForestPriceModel":
        self.model.fit(X, y)
        return self

    def predict(self, X: pd.DataFrame) -> pd.Series:
        return pd.Series(self.model.predict(X), index=X.index, name="y_pred")

    def save(self, path: str | Path) -> None:
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: str | Path) -> "RandomForestPriceModel":
        return joblib.load(path)


class GradientBoostingPriceModel(BasePriceModel):
    def __init__(self, name: str, params: dict[str, Any] | None = None):
        super().__init__(name, params)
        self.model = GradientBoostingRegressor(**self.params)

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "GradientBoostingPriceModel":
        self.model.fit(X, y)
        return self

    def predict(self, X: pd.DataFrame) -> pd.Series:
        return pd.Series(self.model.predict(X), index=X.index, name="y_pred")

    def save(self, path: str | Path) -> None:
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: str | Path) -> "GradientBoostingPriceModel":
        return joblib.load(path)
    


class SafeSklearnVotingPriceModel(BasePriceModel):
    """
    安全 sklearn 融合模型。

    职责：
    - 复现v4中的 HGB + GBR + ETR 加权融合模型；
    - 只接收 FeatureEngineer 显式构造的安全特征；
    - 作为当前阶段主力 sklearn 模型。

    与其他模块的联动：
    - ModelRegistry 通过 safe_sklearn_voting 注册该模型；
    - Trainer 根据 config.yaml 创建并训练该模型；
    - Evaluator 调用 predict() 生成验证集预测；
    - run_pipeline.py 全量重训后用于测试集推理。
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
            estimators=[
                ("hgb", hgb),
                ("gbr", gbr),
                ("etr", etr),
            ],
            weights=weights,
            n_jobs=None,
        )

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "SafeSklearnVotingPriceModel":
        self.model.fit(X, y)
        return self

    def predict(self, X: pd.DataFrame) -> pd.Series:
        return pd.Series(
            self.model.predict(X),
            index=X.index,
            name="y_pred",
        )

    def save(self, path: str | Path) -> None:
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: str | Path) -> "SafeSklearnVotingPriceModel":
        return joblib.load(path)