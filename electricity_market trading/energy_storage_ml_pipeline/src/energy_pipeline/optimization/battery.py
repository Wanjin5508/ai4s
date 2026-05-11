"""
储能电池参数模块。

职责：
- 用 BatterySpec 描述储能系统的容量、功率、SOC 和效率约束；
- 为回测器提供统一的物理约束对象；
- 避免在策略和回测代码中散落大量硬编码参数。

与其他模块的联动：
- Backtester 从 config.backtest.battery 构造 BatterySpec；
- DispatchStrategy 根据 BatterySpec 生成动作；
- Backtester 根据 BatterySpec 计算 SOC 演化和实际收益。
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
