"""
模型训练模块。

职责：
- 读取 config.models 中 enabled=true 的模型配置；
- 通过 ModelRegistry 创建模型实例；
- 对所有启用模型统一执行 fit；
- 按配置保存模型文件。

与其他模块的联动：
- DataPipeline 输出 DatasetBundle；
- Trainer 使用 DatasetBundle.X_train 和 y_train；
- ModelRegistry 提供具体模型实例；
- Evaluator 接收 Trainer 输出的模型列表进行统一评估。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ..data.splitter import DatasetBundle
from ..models.base import BasePriceModel
from ..models.registry import ModelRegistry
from ..utils.logging import get_logger


@dataclass
class TrainedModel:
    name: str
    class_key: str
    model: BasePriceModel
    model_path: Path | None = None


class Trainer:
    def __init__(self, config):
        self.config = config
        self.logger = get_logger(self.__class__.__name__)

    def fit_all(self, dataset: DatasetBundle) -> list[TrainedModel]:
        trained: list[TrainedModel] = []

        for model_cfg in self.config.models:
            if not model_cfg.enabled:
                self.logger.info("Skipping disabled model: %s", model_cfg.name)
                continue

            self.logger.info("Training model: %s", model_cfg.name)
            # params = vars(model_cfg.params) if hasattr(model_cfg, "params") else {}
            params = self._namespace_to_dict(getattr(model_cfg, "params", {})) or {}
            model = ModelRegistry.create(
                key=model_cfg.class_key,
                name=model_cfg.name,
                params=params,
            )
            model.fit(dataset.X_train, dataset.y_train)

            model_path = None
            if self.config.training.save_models:
                model_dir = Path(self.config.paths.model_dir)
                model_dir.mkdir(parents=True, exist_ok=True)
                model_path = model_dir / f"{model_cfg.name}.joblib"
                model.save(model_path)

            trained.append(
                TrainedModel(
                    name=model_cfg.name,
                    class_key=model_cfg.class_key,
                    model=model,
                    model_path=model_path,
                )
            )

        if not trained:
            raise RuntimeError("No enabled models were trained. Check config.models.")

        return trained
    
    def _namespace_to_dict(self, obj):
        """
        将 SimpleNamespace 递归转换为 dict。

        注意：
        YAML 中的 null 会被解析成 Python None。
        这里必须保留 None，不能把 None 转成 {}。
        否则 sklearn 参数如 max_depth: null 会错误变成 max_depth={}。
        """
        if obj is None:
            return None

        if isinstance(obj, dict):
            return {
                k: self._namespace_to_dict(v)
                for k, v in obj.items()
            }

        if isinstance(obj, list):
            return [self._namespace_to_dict(v) for v in obj]

        if hasattr(obj, "__dict__"):
            return {
                k: self._namespace_to_dict(v)
                for k, v in vars(obj).items()
            }

        return obj
    
    def fit_one(
        self,
        model_name: str,
        class_key: str,
        params: dict,
        X,
        y,
        save_path=None,
    ):
        model = ModelRegistry.create(
            key=class_key,
            name=model_name,
            params=params,
        )

        model.fit(X, y)

        if save_path is not None:
            model.save(save_path)

        return model
