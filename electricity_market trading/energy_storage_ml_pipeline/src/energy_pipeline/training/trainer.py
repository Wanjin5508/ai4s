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
            params = vars(model_cfg.params) if hasattr(model_cfg, "params") else {}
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
