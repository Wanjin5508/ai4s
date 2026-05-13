"""
储能调度策略模块。

职责：
- 根据预测价格生成充放电策略；
- 当前核心策略为 fixed_window_daily_spread；
- 每天搜索连续充电窗口和连续放电窗口；
- 只有预测收益超过阈值时才交易。

与其他模块的联动：
- threshold_search.py 使用同样的窗口搜索逻辑选择 best_threshold；
- run_pipeline.py 在测试集预测完成后调用本策略生成 output.csv；
- Exporter 负责保存最终提交文件。
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import pandas as pd

from .threshold_search import optimize_one_day_strategy


class DispatchStrategy(ABC):
    @abstractmethod
    def generate_actions(self, prediction_frame: pd.DataFrame) -> pd.DataFrame:
        raise NotImplementedError


class FixedWindowDailySpreadStrategy(DispatchStrategy):
    def __init__(
        self,
        datetime_col: str,
        prediction_col: str,
        points_per_day: int = 96,
        charge_window_size: int = 8,
        discharge_window_size: int = 8,
        power_abs: int = 1000,
        min_predicted_profit: float = 0.0,
    ):
        self.datetime_col = datetime_col
        self.prediction_col = prediction_col
        self.points_per_day = int(points_per_day)
        self.charge_window_size = int(charge_window_size)
        self.discharge_window_size = int(discharge_window_size)
        self.power_abs = int(power_abs)
        self.min_predicted_profit = float(min_predicted_profit)

    def generate_actions(self, prediction_frame: pd.DataFrame) -> pd.DataFrame:
        df = prediction_frame.copy()
        df[self.datetime_col] = pd.to_datetime(df[self.datetime_col])
        df = df.sort_values(self.datetime_col).reset_index(drop=True)
        df["date"] = df[self.datetime_col].dt.date

        results = []

        for date, group in df.groupby("date", sort=True):
            if len(group) != self.points_per_day:
                continue

            power, pred_profit, best_tc, best_td = optimize_one_day_strategy(
                group[self.prediction_col].values,
                points_per_day=self.points_per_day,
                charge_window_size=self.charge_window_size,
                discharge_window_size=self.discharge_window_size,
                power_abs=self.power_abs,
                min_predicted_profit=self.min_predicted_profit,
            )

            day_result = pd.DataFrame(
                {
                    self.datetime_col: group[self.datetime_col].values,
                    "实时价格": group[self.prediction_col].values,
                    "power": power,
                    "predicted_day_profit": pred_profit,
                    "best_charge_start": best_tc,
                    "best_discharge_start": best_td,
                }
            )

            results.append(day_result)

        if not results:
            return pd.DataFrame(
                columns=[
                    self.datetime_col,
                    "实时价格",
                    "power",
                    "predicted_day_profit",
                    "best_charge_start",
                    "best_discharge_start",
                ]
            )

        return pd.concat(results, axis=0).reset_index(drop=True)