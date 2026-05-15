"""
收益阈值搜索模块。

职责：
- 根据验证集预测价格构造 threshold 候选；
- 对每个 threshold 在验证集真实价格上回测；
- 选择 mean_daily_profit 最高、负收益交易日更少的 threshold；
- 为 price-only、v2 收益导向选模、v3/v3.1 rerank 提供统一收益口径。

收益口径说明：
- 与前期 baseline/v2/v3 脚本保持一致：actual_profit = sum(true_price * power)，不额外乘 0.25。
- power_abs = 1000 时，窗口收益近似为 price * power 的逐点求和。
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def optimize_one_day_strategy(
    prices,
    points_per_day: int = 96,
    charge_window_size: int = 8,
    discharge_window_size: int = 8,
    power_abs: int = 1000,
    min_predicted_profit: float = 0.0,
):
    """在单日预测价格上搜索一个合法充电窗口和一个合法放电窗口。

    约束：
    - 先充电、后放电；
    - 充电和放电窗口都是连续窗口；
    - 只有预测收益大于 min_predicted_profit 时才交易。
    """
    prices = np.asarray(prices, dtype=float)
    power = np.zeros(points_per_day, dtype=int)

    if len(prices) != points_per_day:
        return power, 0.0, -1, -1

    cumsum = np.concatenate([[0.0], np.cumsum(prices)])
    charge_window_sum = cumsum[charge_window_size:] - cumsum[:-charge_window_size]
    discharge_window_sum = cumsum[discharge_window_size:] - cumsum[:-discharge_window_size]

    best_profit = -np.inf
    best_tc = -1
    best_td = -1

    max_charge_start = points_per_day - charge_window_size - discharge_window_size
    max_discharge_start = points_per_day - discharge_window_size

    for tc in range(0, max_charge_start + 1):
        charge_sum = charge_window_sum[tc]
        first_discharge_start = tc + charge_window_size
        for td in range(first_discharge_start, max_discharge_start + 1):
            discharge_sum = discharge_window_sum[td]
            profit = float(power_abs) * (discharge_sum - charge_sum)
            if profit > best_profit:
                best_profit = profit
                best_tc = tc
                best_td = td

    if best_profit > min_predicted_profit:
        power[best_tc : best_tc + charge_window_size] = -power_abs
        power[best_td : best_td + discharge_window_size] = power_abs
        return power, float(best_profit), int(best_tc), int(best_td)

    return power, 0.0, -1, -1


def make_strategy_df_for_backtest(
    times,
    pred_price,
    datetime_col: str,
    prediction_col: str,
    points_per_day: int,
    charge_window_size: int,
    discharge_window_size: int,
    power_abs: int,
    min_predicted_profit: float,
) -> pd.DataFrame:
    tmp = pd.DataFrame({datetime_col: pd.to_datetime(times), prediction_col: pred_price})
    tmp = tmp.sort_values(datetime_col).reset_index(drop=True)
    tmp["date"] = tmp[datetime_col].dt.date

    outputs = []
    for _, group in tmp.groupby("date", sort=True):
        if len(group) != points_per_day:
            continue
        power, pred_profit, best_tc, best_td = optimize_one_day_strategy(
            group[prediction_col].values,
            points_per_day=points_per_day,
            charge_window_size=charge_window_size,
            discharge_window_size=discharge_window_size,
            power_abs=power_abs,
            min_predicted_profit=min_predicted_profit,
        )
        outputs.append(
            pd.DataFrame(
                {
                    datetime_col: group[datetime_col].values,
                    "power": power,
                    "predicted_day_profit": pred_profit,
                    "best_charge_start": best_tc,
                    "best_discharge_start": best_td,
                }
            )
        )

    if not outputs:
        return pd.DataFrame(
            columns=[datetime_col, "power", "predicted_day_profit", "best_charge_start", "best_discharge_start"]
        )
    return pd.concat(outputs, axis=0).reset_index(drop=True)


def build_threshold_grid(
    times,
    pred_price,
    datetime_col: str,
    prediction_col: str,
    points_per_day: int,
    charge_window_size: int,
    discharge_window_size: int,
    power_abs: int,
    max_profit_ratio: float = 0.95,
    num_linear: int = 45,
    percentiles: list[float] | tuple[float, ...] | None = None,
) -> np.ndarray:
    """根据每日预测最优收益生成阈值网格。"""
    if percentiles is None:
        percentiles = [10, 20, 30, 40, 50, 60, 70, 80, 85, 90, 95]

    tmp = pd.DataFrame({datetime_col: pd.to_datetime(times), prediction_col: pred_price})
    tmp["date"] = tmp[datetime_col].dt.date

    best_profits = []
    for _, group in tmp.groupby("date", sort=True):
        if len(group) != points_per_day:
            continue
        _, best_profit, _, _ = optimize_one_day_strategy(
            group[prediction_col].values,
            points_per_day=points_per_day,
            charge_window_size=charge_window_size,
            discharge_window_size=discharge_window_size,
            power_abs=power_abs,
            min_predicted_profit=-np.inf,
        )
        best_profits.append(best_profit)

    if len(best_profits) == 0:
        return np.array([0.0])

    best_profits = np.asarray(best_profits, dtype=float)
    max_profit = max(1.0, float(np.nanmax(best_profits)))
    grid = np.unique(
        np.concatenate(
            [
                np.array([0.0]),
                np.linspace(0.0, float(max_profit_ratio) * max_profit, int(num_linear)),
                np.nanpercentile(best_profits, percentiles),
            ]
        )
    )
    return np.sort(np.maximum(grid[np.isfinite(grid)], 0.0))


def backtest_thresholds(
    prediction_frame: pd.DataFrame,
    threshold_grid: np.ndarray,
    datetime_col: str,
    target_col: str,
    prediction_col: str,
    points_per_day: int,
    charge_window_size: int,
    discharge_window_size: int,
    power_abs: int,
) -> pd.DataFrame:
    val_truth = prediction_frame[[datetime_col, target_col]].copy()
    val_truth[datetime_col] = pd.to_datetime(val_truth[datetime_col])

    records = []
    for th in threshold_grid:
        strategy = make_strategy_df_for_backtest(
            times=prediction_frame[datetime_col].values,
            pred_price=prediction_frame[prediction_col].values,
            datetime_col=datetime_col,
            prediction_col=prediction_col,
            points_per_day=points_per_day,
            charge_window_size=charge_window_size,
            discharge_window_size=discharge_window_size,
            power_abs=power_abs,
            min_predicted_profit=float(th),
        )

        merged = pd.merge(strategy, val_truth, on=datetime_col, how="inner")
        if len(merged) == 0:
            records.append(
                {
                    "threshold": float(th),
                    "mean_daily_profit": 0.0,
                    "total_profit": 0.0,
                    "std_daily_profit": 0.0,
                    "trade_days": 0,
                    "negative_profit_days": 0,
                    "total_days": 0,
                }
            )
            continue

        merged["date"] = merged[datetime_col].dt.date
        merged["profit"] = merged[target_col] * merged["power"]
        daily_profit = merged.groupby("date")["profit"].sum()
        daily_traded = merged.groupby("date")["power"].apply(lambda s: bool(np.any(s != 0)))

        records.append(
            {
                "threshold": float(th),
                "mean_daily_profit": float(daily_profit.mean()),
                "total_profit": float(daily_profit.sum()),
                "std_daily_profit": float(daily_profit.std(ddof=0)),
                "trade_days": int(daily_traded.sum()),
                "negative_profit_days": int(((daily_profit < 0) & daily_traded).sum()),
                "total_days": int(merged["date"].nunique()),
            }
        )

    return (
        pd.DataFrame(records)
        .sort_values(["mean_daily_profit", "negative_profit_days"], ascending=[False, True])
        .reset_index(drop=True)
    )


def search_best_threshold(
    prediction_frame: pd.DataFrame,
    datetime_col: str,
    target_col: str,
    prediction_col: str,
    points_per_day: int,
    charge_window_size: int,
    discharge_window_size: int,
    power_abs: int,
) -> tuple[float, pd.DataFrame]:
    threshold_grid = build_threshold_grid(
        times=prediction_frame[datetime_col].values,
        pred_price=prediction_frame[prediction_col].values,
        datetime_col=datetime_col,
        prediction_col=prediction_col,
        points_per_day=points_per_day,
        charge_window_size=charge_window_size,
        discharge_window_size=discharge_window_size,
        power_abs=power_abs,
    )

    threshold_result = backtest_thresholds(
        prediction_frame=prediction_frame,
        threshold_grid=threshold_grid,
        datetime_col=datetime_col,
        target_col=target_col,
        prediction_col=prediction_col,
        points_per_day=points_per_day,
        charge_window_size=charge_window_size,
        discharge_window_size=discharge_window_size,
        power_abs=power_abs,
    )

    best_threshold = float(threshold_result.iloc[0]["threshold"])
    return best_threshold, threshold_result
