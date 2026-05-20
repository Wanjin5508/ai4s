"""
储能策略回测模块。

当前主流程的收益评估主要在 `threshold_search.py` 和 `window_rerank.py` 中完成；
本模块保留为一个轻量、可导入、与当前配置一致的辅助回测器，避免旧骨架误导新人。

清理过的设计约定：
- 不再引用旧的 `DailySpreadStrategy`，该类在当前项目中不存在；
- 不再读取旧配置字段 `backtest.datetime_col`、`backtest.price_col`、
  `backtest.timestep_hours`，这些字段也不在 `configs/config.yaml` 中；
- 使用当前管线真实存在的字段：
  - `config.data.datetime_col`
  - `config.data.target_col`
  - `config.backtest.prediction_col`
  - `config.backtest.strategy_params`
- 策略统一使用当前项目主策略 `FixedWindowDailySpreadStrategy`；
- 收益口径严格按赛题：`profit = sum(true_price * power)`，不额外乘 0.25。

为什么要保留而不是删除：
`ExperimentExporter.export_backtest()` 仍引用 `BacktestResult` 类型；保留这个模块
可以维持公共接口稳定，同时避免遗留代码在被新人调用时直接 NameError。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..utils.config_utils import namespace_to_dict
from .strategy import FixedWindowDailySpreadStrategy


@dataclass
class BacktestResult:
    """回测结果。

    字段名 `total_charged_mwh/total_discharged_mwh/final_soc_mwh` 为兼容旧 exporter
    保留。赛题中每个 15 分钟动作已经以 `power=±1000` 表示提交能量单位，
    因此这里的数值是按提交 power 单位累计的简化 SOC，而不是物理 MWh 仿真。
    """

    detail_frame: pd.DataFrame
    total_profit: float
    total_charged_mwh: float
    total_discharged_mwh: float
    final_soc_mwh: float


class Backtester:
    """使用当前 fixed-window 策略做赛题口径回测。"""

    def __init__(self, config):
        self.config = config

    def run(self, prediction_frame: pd.DataFrame) -> BacktestResult:
        """生成策略动作并用真实价格计算收益。

        `prediction_frame` 至少需要包含：
        - datetime 列：`config.data.datetime_col`
        - 真实价格列：`config.data.target_col`
        - 预测价格列：优先使用 `config.backtest.prediction_col`，若不存在则兼容 `y_pred`

        注意：本函数用于本地验证和诊断，不参与正式提交生成。正式 output 仍由
        `run_pipeline.py` 中的收益导向流程导出。
        """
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
