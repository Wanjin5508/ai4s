"""
配置加载模块。

职责：
- 从 YAML 文件读取项目配置；
- 将嵌套配置转成可通过属性访问的对象；
- 为数据、模型、评估和回测模块提供统一配置入口。

与其他模块的联动：
- run_pipeline.py 调用 load_config() 生成全局配置对象；
- DataPipeline、Trainer、Evaluator、Backtester、Exporter 都依赖该配置对象；
- 模型开关、模型参数、路径、字段名和储能约束都从该模块提供的配置中读取。
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping

import yaml


def _to_namespace(value: Any) -> Any:
    if isinstance(value, Mapping):
        return SimpleNamespace(**{k: _to_namespace(v) for k, v in value.items()})
    if isinstance(value, list):
        return [_to_namespace(v) for v in value]
    return value


def load_config(config_path: str | Path) -> SimpleNamespace:
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")

    with path.open("r", encoding="utf-8") as f:
        raw_config = yaml.safe_load(f)

    return _to_namespace(raw_config)
