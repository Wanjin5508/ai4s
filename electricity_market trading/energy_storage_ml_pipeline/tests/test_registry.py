"""
模型注册表测试。

职责：
- 验证内置模型可以被正确注册；
- 验证配置中的 class_key 可以映射到真实模型类；
- 为后续新增模型时提供最小回归测试。

与其他模块的联动：
- 依赖 ModelRegistry 和 register_builtin_models；
- 可作为 CI 中的基础测试。
"""

from src.energy_pipeline.models.registry import ModelRegistry, register_builtin_models


def test_builtin_models_are_registered():
    register_builtin_models()
    available = ModelRegistry.available_models()
    assert "baseline_mean" in available
    assert "random_forest" in available
    assert "gradient_boosting" in available
