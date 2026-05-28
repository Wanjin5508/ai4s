"""Helpers for nested configuration access and namespace conversion."""

from __future__ import annotations

from typing import Any


def namespace_to_dict(obj: Any) -> Any:
    """namespace_to_dict helper."""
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
    """get_config helper."""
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
    """get_model_cfg_by_name helper."""
    for model_cfg in getattr(config, section):
        if model_cfg.name == model_name:
            return model_cfg
    raise KeyError(f"在 config.{section} 中找不到模型配置: {model_name}")
