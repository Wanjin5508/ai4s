"""
储能收益回测模块。

职责：
- 根据预测结果和调度策略生成充放电动作；
- 严格按照电池功率、容量、SOC 和效率约束修正动作；
- 使用真实价格计算收益；
- 输出每个时间点的 SOC、动作、现金流和总收益。

与其他模块的联动：
- Evaluator 提供 best_prediction_frame；
- BatterySpec 提供物理约束；
- DispatchStrategy 提供目标动作；
- ExperimentExporter 导出回测明细和汇总结果。

约定：
- action_mw > 0 表示放电卖电，产生正现金流；
- action_mw < 0 表示充电买电，产生负现金流；
- price_col 使用真实市场价格，而 prediction_col 只用于生成动作。
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from .battery import BatterySpec
from .strategy import DailySpreadStrategy, DispatchStrategy


@dataclass
class BacktestResult:
    detail_frame: pd.DataFrame
    total_profit: float
    total_charged_mwh: float
    total_discharged_mwh: float
    final_soc_mwh: float


class Backtester:
    def __init__(self, config):
        self.config = config
        self.battery = BatterySpec.from_config(config.backtest.battery)
        self.strategy = self._build_strategy(config)

    def run(self, prediction_frame: pd.DataFrame) -> BacktestResult:
        cfg = self.config.backtest
        frame = prediction_frame.copy()
        frame[cfg.datetime_col] = pd.to_datetime(frame[cfg.datetime_col])
        frame = frame.sort_values(cfg.datetime_col).reset_index(drop=True)

        target_actions = self.strategy.generate_actions(
            prediction_frame=frame,
            battery=self.battery,
            datetime_col=cfg.datetime_col,
            prediction_col=cfg.prediction_col,
            timestep_hours=float(cfg.timestep_hours),
        ).reset_index(drop=True)

        detail = self._simulate(frame, target_actions)

        return BacktestResult(
            detail_frame=detail,
            total_profit=float(detail["cashflow"].sum()),
            total_charged_mwh=float(detail["charged_grid_mwh"].sum()),
            total_discharged_mwh=float(detail["discharged_grid_mwh"].sum()),
            final_soc_mwh=float(detail["soc_mwh"].iloc[-1]),
        )

    def _build_strategy(self, config) -> DispatchStrategy:
        if config.backtest.strategy != "daily_spread":
            raise ValueError("Only daily_spread strategy is implemented in this skeleton.")

        params = vars(config.backtest.strategy_params)
        return DailySpreadStrategy(**params)

    def _simulate(self, frame: pd.DataFrame, target_actions: pd.Series) -> pd.DataFrame:
        cfg = self.config.backtest
        battery = self.battery
        timestep_hours = float(cfg.timestep_hours)

        soc = battery.initial_soc_mwh

        rows = []
        for i, row in frame.iterrows():
            price = float(row[cfg.price_col])
            target_power = float(target_actions.iloc[i])

            charged_grid_mwh = 0.0
            discharged_grid_mwh = 0.0
            actual_action_mw = 0.0

            if target_power < 0:
                # 充电：从电网购买 energy_grid，进入电池的能量为 energy_grid * efficiency
                requested_grid_mwh = min(abs(target_power) * timestep_hours, battery.max_power_mw * timestep_hours)
                available_room_mwh = battery.max_soc_mwh - soc
                max_grid_by_capacity = available_room_mwh / battery.charge_efficiency
                charged_grid_mwh = max(0.0, min(requested_grid_mwh, max_grid_by_capacity))
                soc += charged_grid_mwh * battery.charge_efficiency
                actual_action_mw = -charged_grid_mwh / timestep_hours

            elif target_power > 0:
                # 放电：电池减少 energy_battery，送到电网的能量为 energy_battery * efficiency
                requested_grid_mwh = min(target_power * timestep_hours, battery.max_power_mw * timestep_hours)
                available_battery_mwh = soc - battery.min_soc_mwh
                max_grid_by_soc = available_battery_mwh * battery.discharge_efficiency
                discharged_grid_mwh = max(0.0, min(requested_grid_mwh, max_grid_by_soc))
                soc -= discharged_grid_mwh / battery.discharge_efficiency
                actual_action_mw = discharged_grid_mwh / timestep_hours

            cashflow = discharged_grid_mwh * price - charged_grid_mwh * price

            result_row = row.to_dict()
            result_row.update(
                {
                    "target_action_mw": target_power,
                    "actual_action_mw": actual_action_mw,
                    "charged_grid_mwh": charged_grid_mwh,
                    "discharged_grid_mwh": discharged_grid_mwh,
                    "soc_mwh": soc,
                    "cashflow": cashflow,
                }
            )
            rows.append(result_row)

        return pd.DataFrame(rows)
