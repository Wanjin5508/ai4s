"""
储能电池参数模块。

职责：
- 用 BatterySpec 描述储能系统的容量、功率、SOC 和效率约束；
- 为将来的物理仿真回测提供统一的约束对象；
- 避免在策略和回测代码中散落大量硬编码参数。

与其他模块的联动：
- 当前竞赛主流程使用简化 fixed-window 策略和赛题收益口径，不依赖 BatterySpec；
- 若后续扩展到真实 MW/MWh 物理仿真，可以复用本 dataclass。
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class BatterySpec:
    capacity_mwh: float
    max_power_mw: float
    min_soc_mwh: float
    max_soc_mwh: float
    initial_soc_mwh: float
    charge_efficiency: float
    discharge_efficiency: float

    @classmethod
    def from_config(cls, battery_cfg) -> "BatterySpec":
        return cls(
            capacity_mwh=float(battery_cfg.capacity_mwh),
            max_power_mw=float(battery_cfg.max_power_mw),
            min_soc_mwh=float(battery_cfg.min_soc_mwh),
            max_soc_mwh=float(battery_cfg.max_soc_mwh),
            initial_soc_mwh=float(battery_cfg.initial_soc_mwh),
            charge_efficiency=float(battery_cfg.charge_efficiency),
            discharge_efficiency=float(battery_cfg.discharge_efficiency),
        )
