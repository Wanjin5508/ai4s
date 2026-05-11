"""
储能调度策略模块。

职责：
- 定义 DispatchStrategy 抽象接口；
- 提供 DailySpreadStrategy 作为基础回测策略；
- 将“如何根据预测价格产生充放电计划”与“如何计算收益”解耦。

与其他模块的联动：
- Backtester 调用策略的 generate_actions()；
- 策略输出 action_mw，正数代表放电卖电，负数代表充电买电；
- Backtester 根据 action_mw、真实价格和 BatterySpec 计算实际收益与 SOC。

重要说明：
- 当前 DailySpreadStrategy 是规则策略，不是最优控制；
- 后续可替换成线性规划、动态规划、强化学习或 MILP 调度器；
- 策略层是从“预测性分析”进入“处方性分析”的关键位置。
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import pandas as pd

from .battery import BatterySpec


class DispatchStrategy(ABC):
    @abstractmethod
    def generate_actions(
        self,
        prediction_frame: pd.DataFrame,
        battery: BatterySpec,
        datetime_col: str,
        prediction_col: str,
        timestep_hours: float,
    ) -> pd.Series:
        raise NotImplementedError


class DailySpreadStrategy(DispatchStrategy):
    def __init__(
        self,
        charge_intervals_per_day: int,
        discharge_intervals_per_day: int,
        min_spread: float = 0.0,
    ):
        self.charge_intervals_per_day = int(charge_intervals_per_day)
        self.discharge_intervals_per_day = int(discharge_intervals_per_day)
        self.min_spread = float(min_spread)

    def generate_actions(
        self,
        prediction_frame: pd.DataFrame,
        battery: BatterySpec,
        datetime_col: str,
        prediction_col: str,
        timestep_hours: float,
    ) -> pd.Series:
        frame = prediction_frame.copy()
        frame[datetime_col] = pd.to_datetime(frame[datetime_col])
        frame["date"] = frame[datetime_col].dt.date
        actions = pd.Series(0.0, index=frame.index, name="action_mw")

        for _, group in frame.groupby("date", sort=True):
            if len(group) < self.charge_intervals_per_day + self.discharge_intervals_per_day:
                continue

            low = group.nsmallest(self.charge_intervals_per_day, prediction_col)
            high = group.nlargest(self.discharge_intervals_per_day, prediction_col)

            predicted_spread = high[prediction_col].mean() - low[prediction_col].mean()
            if predicted_spread < self.min_spread:
                continue

            actions.loc[low.index] = -battery.max_power_mw
            actions.loc[high.index] = battery.max_power_mw

        return actions
