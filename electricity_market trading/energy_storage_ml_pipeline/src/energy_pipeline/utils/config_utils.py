"""
配置辅助工具。

本项目的大部分实验都由 YAML 配置驱动。load_config() 会把 YAML 转成
SimpleNamespace，因此业务模块需要一个安全的属性读取和 namespace->dict
转换工具，避免每个模块重复实现。
"""

from __future__ import annotations

from typing import Any


def namespace_to_dict(obj: Any) -> Any:
    """递归地将 SimpleNamespace / dict / list 转成普通 Python 对象。

    注意：必须保留 None。YAML 中的 null 经常用于 sklearn 参数，例如
    max_depth: null。如果把 None 错误转换成 {}，模型会在初始化时报错。
    """
    if obj is None:
        return None
    if isinstance(obj, dict):
        return {k: namespace_to_dict(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [namespace_to_dict(v) for v in obj]
    if hasattr(obj, "__dict__"):
        return {k: namespace_to_dict(v) for k, v in vars(obj).items()}
    return obj


def get_config(obj: Any, path: str, default: Any = None) -> Any:
    """读取嵌套配置。

    示例：get_config(config, "backtest.strategy_params.points_per_day", 96)
    同时支持 dict 和 SimpleNamespace。
    """
    cur = obj
    for part in path.split("."):
        if cur is None:
            return default
        if isinstance(cur, dict):
            if part not in cur:
                return default
            cur = cur[part]
        else:
            if not hasattr(cur, part):
                return default
            cur = getattr(cur, part)
    return cur


def get_model_cfg_by_name(config: Any, model_name: str, section: str = "models") -> Any:
    """在 config.models 或 config.window_models 中按 name 查找模型配置。"""
    for model_cfg in getattr(config, section):
        if model_cfg.name == model_name:
            return model_cfg
    raise KeyError(f"在 config.{section} 中找不到模型配置: {model_name}")
