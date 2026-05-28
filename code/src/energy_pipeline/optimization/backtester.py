"""Backtesting utilities for applying a power strategy to realized prices."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..utils.config_utils import namespace_to_dict
from .strategy import FixedWindowDailySpreadStrategy


@dataclass
class BacktestResult:
    """BacktestResult implementation."""

    detail_frame: pd.DataFrame
    total_profit: float
    total_charged_mwh: float
    total_discharged_mwh: float
    final_soc_mwh: float


class Backtester:
    """Backtester implementation."""

    def __init__(self, config):
        self.config = config

    def run(self, prediction_frame: pd.DataFrame) -> BacktestResult:
        """run helper."""
        datetime_col = self.config.data.datetime_col
        target_col = self.config.data.target_col
        prediction_col = self.config.backtest.prediction_col

        frame = prediction_frame.copy()
        if datetime_col not in frame.columns:
            raise KeyError(f"回测数据缺少时间列: {datetime_col}")
        if target_col not in frame.columns:
            raise KeyError(f"回测数据缺少真实价格列: {target_col}")
        if prediction_col not in frame.columns:
            if "y_pred" in frame.columns:
                frame[prediction_col] = frame["y_pred"]
            else:
                raise KeyError(f"回测数据缺少预测价格列: {prediction_col}")

        frame[datetime_col] = pd.to_datetime(frame[datetime_col])
        frame = frame.sort_values(datetime_col).reset_index(drop=True)

        strategy_params = namespace_to_dict(self.config.backtest.strategy_params) or {}
        strategy = FixedWindowDailySpreadStrategy(
            datetime_col=datetime_col,
            prediction_col=prediction_col,
            points_per_day=int(strategy_params.get("points_per_day", 96)),
            charge_window_size=int(strategy_params.get("charge_window_size", 8)),
            discharge_window_size=int(strategy_params.get("discharge_window_size", 8)),
            power_abs=int(strategy_params.get("power_abs", 1000)),
            min_predicted_profit=float(strategy_params.get("min_predicted_profit", 0.0)),
        )

        actions = strategy.generate_actions(frame[[datetime_col, prediction_col]])
        detail = pd.merge(
            frame[[datetime_col, target_col, prediction_col]],
            actions[[datetime_col, "power", "predicted_day_profit", "best_charge_start", "best_discharge_start"]],
            on=datetime_col,
            how="inner",
        )
        detail["profit"] = detail[target_col].astype(float) * detail["power"].astype(float)

        charged = np.where(detail["power"].to_numpy(dtype=float) < 0, -detail["power"].to_numpy(dtype=float), 0.0)
        discharged = np.where(detail["power"].to_numpy(dtype=float) > 0, detail["power"].to_numpy(dtype=float), 0.0)
        detail["soc_units"] = np.cumsum(charged - discharged)

        return BacktestResult(
            detail_frame=detail,
            total_profit=float(detail["profit"].sum()),
            total_charged_mwh=float(charged.sum()),
            total_discharged_mwh=float(discharged.sum()),
            final_soc_mwh=float(detail["soc_units"].iloc[-1]) if len(detail) > 0 else 0.0,
        )
