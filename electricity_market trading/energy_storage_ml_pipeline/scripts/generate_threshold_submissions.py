from pathlib import Path
import numpy as np
import pandas as pd


POINTS_PER_DAY = 96
WINDOW_SIZE = 8
POWER_ABS = 1000


def optimize_one_day_strategy(
    prices,
    min_predicted_profit: float = 0.0,
    points_per_day: int = POINTS_PER_DAY,
    window_size: int = WINDOW_SIZE,
    power_abs: int = POWER_ABS,
):
    prices = np.asarray(prices, dtype=float)
    power = np.zeros(points_per_day, dtype=int)

    if len(prices) != points_per_day:
        return power, 0.0, -1, -1

    cumsum = np.concatenate([[0.0], np.cumsum(prices)])
    window_sum = cumsum[window_size:] - cumsum[:-window_size]

    best_profit = -np.inf
    best_tc = -1
    best_td = -1

    for tc in range(0, points_per_day - 2 * window_size + 1):
        charge_sum = window_sum[tc]
        first_td = tc + window_size

        for td in range(first_td, points_per_day - window_size + 1):
            discharge_sum = window_sum[td]
            profit = power_abs * (discharge_sum - charge_sum)

            if profit > best_profit:
                best_profit = profit
                best_tc = tc
                best_td = td

    if best_profit > min_predicted_profit:
        power[best_tc:best_tc + window_size] = -power_abs
        power[best_td:best_td + window_size] = power_abs
        return power, float(best_profit), int(best_tc), int(best_td)

    return power, 0.0, -1, -1


def make_submission_from_prediction(
    pred_df: pd.DataFrame,
    datetime_col: str,
    price_col: str,
    threshold: float,
) -> pd.DataFrame:
    df = pred_df[[datetime_col, price_col]].copy()
    df[datetime_col] = pd.to_datetime(df[datetime_col])
    df = df.sort_values(datetime_col).reset_index(drop=True)
    df["date"] = df[datetime_col].dt.date

    outputs = []

    for _, g in df.groupby("date", sort=True):
        if len(g) != POINTS_PER_DAY:
            continue

        power, pred_profit, tc, td = optimize_one_day_strategy(
            g[price_col].values,
            min_predicted_profit=threshold,
        )

        outputs.append(
            pd.DataFrame(
                {
                    datetime_col: g[datetime_col].values,
                    "实时价格": g[price_col].values,
                    "power": power,
                }
            )
        )

    return pd.concat(outputs, axis=0).reset_index(drop=True)


def export_threshold_variants():
    pred_path = Path("outputs/predictions/sklearn_baseline_output.csv")
    out_dir = Path("outputs/submissions/threshold_variants")
    out_dir.mkdir(parents=True, exist_ok=True)

    pred_df = pd.read_csv(pred_path)

    datetime_col = "times"

    # 兼容两种可能列名：A 或 实时价格
    if "A" in pred_df.columns:
        price_col = "A"
    elif "实时价格" in pred_df.columns:
        price_col = "实时价格"
    else:
        raise KeyError(f"预测文件中找不到价格列。当前列: {list(pred_df.columns)}")

    thresholds = [
        0.0,
        300.0,
        600.0,
        900.0,
        1200.0,
        1500.0,
        1800.0,
        2200.0,
    ]

    summary = []

    for th in thresholds:
        sub = make_submission_from_prediction(
            pred_df=pred_df,
            datetime_col=datetime_col,
            price_col=price_col,
            threshold=th,
        )

        trade_days = (
            sub.assign(date=pd.to_datetime(sub[datetime_col]).dt.date)
            .groupby("date")["power"]
            .apply(lambda s: bool((s != 0).any()))
            .sum()
        )

        out_path = out_dir / f"output_threshold_{int(th)}.csv"
        sub.to_csv(out_path, index=False)

        summary.append(
            {
                "threshold": th,
                "trade_days": int(trade_days),
                "path": str(out_path),
            }
        )

    summary_df = pd.DataFrame(summary)
    summary_df.to_csv(out_dir / "threshold_variants_summary.csv", index=False)
    print(summary_df.to_string(index=False))

def export_top_percent_trade_variants():
    pred_path = Path("outputs/predictions/sklearn_baseline_output.csv")
    out_dir = Path("outputs/submissions/top_percent_variants")
    out_dir.mkdir(parents=True, exist_ok=True)

    pred_df = pd.read_csv(pred_path)

    datetime_col = "times"

    if "A" in pred_df.columns:
        price_col = "A"
    elif "实时价格" in pred_df.columns:
        price_col = "实时价格"
    else:
        raise KeyError(f"预测文件中找不到价格列。当前列: {list(pred_df.columns)}")

    df = pred_df[[datetime_col, price_col]].copy()
    df[datetime_col] = pd.to_datetime(df[datetime_col])
    df = df.sort_values(datetime_col).reset_index(drop=True)
    df["date"] = df[datetime_col].dt.date

    day_records = []

    for date, g in df.groupby("date", sort=True):
        if len(g) != POINTS_PER_DAY:
            continue

        power, pred_profit, tc, td = optimize_one_day_strategy(
            g[price_col].values,
            min_predicted_profit=-np.inf,
        )

        day_records.append(
            {
                "date": date,
                "predicted_day_profit": pred_profit,
                "tc": tc,
                "td": td,
            }
        )

    day_df = pd.DataFrame(day_records)
    day_df = day_df.sort_values("predicted_day_profit", ascending=False).reset_index(drop=True)

    keep_ratios = [1.0, 0.9, 0.8, 0.7, 0.6]
    summary = []

    for ratio in keep_ratios:
        n_keep = max(1, int(round(len(day_df) * ratio)))
        keep_dates = set(day_df.head(n_keep)["date"])

        outputs = []

        for date, g in df.groupby("date", sort=True):
            if len(g) != POINTS_PER_DAY:
                continue

            if date in keep_dates:
                power, pred_profit, tc, td = optimize_one_day_strategy(
                    g[price_col].values,
                    min_predicted_profit=-np.inf,
                )
            else:
                power = np.zeros(POINTS_PER_DAY, dtype=int)

            outputs.append(
                pd.DataFrame(
                    {
                        datetime_col: g[datetime_col].values,
                        "实时价格": g[price_col].values,
                        "power": power,
                    }
                )
            )

        sub = pd.concat(outputs, axis=0).reset_index(drop=True)

        out_path = out_dir / f"output_top_{int(ratio * 100)}pct_days.csv"
        sub.to_csv(out_path, index=False)

        summary.append(
            {
                "keep_ratio": ratio,
                "trade_days": n_keep,
                "path": str(out_path),
            }
        )

    summary_df = pd.DataFrame(summary)
    summary_df.to_csv(out_dir / "top_percent_variants_summary.csv", index=False)
    print(summary_df.to_string(index=False))
    
    
if __name__ == "__main__":
    # export_threshold_variants()
    export_top_percent_trade_variants()