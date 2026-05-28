"""Battery specification data structures for future physical simulations."""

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
