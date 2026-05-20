#!/usr/bin/env python
"""
Regret attribution for validation strategies.

This script is intentionally independent from the training pipeline. It reads
true prices from the configured training data, optionally reads prediction and
submission CSV files, then compares the model strategy with the oracle strategy
day by day.

Typical usage:

    python scripts/analyze_regret.py \
      --config configs/config.yaml \
      --prediction outputs/submissions/experiment_xxx/predictions/valid_predictions.csv \
      --output-dir outputs/submissions/experiment_xxx/reports

    python scripts/analyze_regret.py \
      --config configs/config.yaml \
      --submission outputs/submissions/experiment_xxx/output.csv \
      --output-dir outputs/submissions/experiment_xxx/reports

If --experiment is provided, missing --prediction / --submission / --output-dir
are inferred from that experiment directory when possible.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.energy_pipeline.config import load_config  # noqa: E402
from src.energy_pipeline.optimization.threshold_search import optimize_one_day_strategy  # noqa: E402
from src.energy_pipeline.utils.config_utils import get_config, namespace_to_dict  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze daily regret for validation predictions/submissions.")
    parser.add_argument("--config", default="configs/config.yaml", help="Path to config.yaml.")
    parser.add_argument("--experiment", default=None, help="Experiment directory under outputs/submissions.")
    parser.add_argument("--prediction", default=None, help="CSV with times and predicted price.")
    parser.add_argument("--submission", default=None, help="CSV with times, realtime price and power.")
    parser.add_argument("--output-dir", default=None, help="Directory for regret reports.")
    parser.add_argument("--split", default="validation", choices=["validation", "all"], help="Truth split to analyze.")
    parser.add_argument("--threshold", type=float, default=None, help="Min predicted daily profit for prediction mode.")
    parser.add_argument("--near-oracle-ratio", type=float, default=0.8, help="Profit ratio treated as near oracle.")
    parser.add_argument("--pred-price-col", default=None, help="Prediction price column. Auto-detected when omitted.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    experiment_dir = Path(args.experiment) if args.experiment else None

    prediction_path = Path(args.prediction) if args.prediction else None
    submission_path = infer_submission_path(args.submission, experiment_dir)
    output_dir = Path(args.output_dir) if args.output_dir else infer_output_dir(experiment_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    threshold = args.threshold
    if threshold is None:
        threshold = infer_threshold(experiment_dir, default=0.0)

    truth = load_truth_frame(config, split=args.split)
    prediction = load_inferred_prediction_frame(
        config=config,
        explicit_path=prediction_path,
        experiment_dir=experiment_dir,
        pred_price_col=args.pred_price_col,
    )
    submission = (
        load_submission_frame(config, submission_path)
        if submission_path and (args.submission is not None or prediction is None)
        else None
    )

    if prediction is None and submission is None:
        raise ValueError("必须提供 --prediction 或 --submission，或提供包含这些文件的 --experiment。")

    daily = analyze_regret(
        config=config,
        truth=truth,
        prediction=prediction,
        submission=submission,
        threshold=float(threshold),
        near_oracle_ratio=float(args.near_oracle_ratio),
    )
    if len(daily) == 0:
        raise ValueError(
            "没有可分析的重叠日期。请确认 prediction/submission 时间戳属于训练验证集，"
            "测试集 output.csv 没有真实标签，无法做 regret 归因。"
        )

    summary = build_summary(daily)
    by_error_type = (
        daily.groupby("error_type", as_index=False)
        .agg(
            days=("date", "nunique"),
            mean_oracle_profit=("oracle_profit", "mean"),
            mean_model_profit=("model_profit", "mean"),
            mean_regret=("regret", "mean"),
            total_regret=("regret", "sum"),
            loss_trade_days=("is_loss_trade", "sum"),
        )
        .sort_values("total_regret", ascending=False)
    )
    by_month = (
        daily.assign(month=pd.to_datetime(daily["date"]).dt.month)
        .groupby("month", as_index=False)
        .agg(
            days=("date", "nunique"),
            mean_oracle_profit=("oracle_profit", "mean"),
            mean_model_profit=("model_profit", "mean"),
            mean_regret=("regret", "mean"),
            capture_ratio=("capture_ratio", "mean"),
            loss_trade_days=("is_loss_trade", "sum"),
        )
    )
    by_weekday = (
        daily.assign(weekday=pd.to_datetime(daily["date"]).dt.dayofweek)
        .groupby("weekday", as_index=False)
        .agg(
            days=("date", "nunique"),
            mean_oracle_profit=("oracle_profit", "mean"),
            mean_model_profit=("model_profit", "mean"),
            mean_regret=("regret", "mean"),
            capture_ratio=("capture_ratio", "mean"),
            loss_trade_days=("is_loss_trade", "sum"),
        )
    )

    daily.to_csv(output_dir / "regret_daily.csv", index=False, encoding="utf-8-sig")
    by_error_type.to_csv(output_dir / "regret_by_error_type.csv", index=False, encoding="utf-8-sig")
    by_month.to_csv(output_dir / "regret_by_month.csv", index=False, encoding="utf-8-sig")
    by_weekday.to_csv(output_dir / "regret_by_weekday.csv", index=False, encoding="utf-8-sig")
    with (output_dir / "regret_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"[regret] daily rows: {len(daily)}")
    print(f"[regret] output_dir: {output_dir}")
    print(
        "[regret] mean_model_profit={:.3f}, mean_oracle_profit={:.3f}, capture_ratio={:.4f}, loss_trade_days={}".format(
            summary["mean_model_profit"],
            summary["mean_oracle_profit"],
            summary["capture_ratio"],
            summary["loss_trade_days"],
        )
    )


def load_inferred_prediction_frame(
    config: Any,
    explicit_path: Path | None,
    experiment_dir: Path | None,
    pred_price_col: str | None,
) -> pd.DataFrame | None:
    """读取或推断验证集预测。

    regret 归因需要真实标签，因此最可靠输入是 `*_valid_predictions.csv`。
    实验目录里的 `output.csv` 和 `predictions/sklearn_baseline_output.csv` 通常是测试集
    提交文件，不能直接归因；当使用 --experiment 时，本函数优先根据
    reports/best_price_candidate.json 找到对应的验证预测。如果最佳候选是 blend，则
    读取成员模型的 valid_predictions 并按保存的权重合成，避免误用测试集输出。
    """

    if explicit_path is not None:
        return load_prediction_frame(config, explicit_path, pred_price_col)

    if experiment_dir is None:
        return None

    candidate = load_best_candidate(experiment_dir)
    if candidate:
        frame = build_candidate_prediction_frame(config, candidate, pred_price_col)
        if frame is not None:
            return frame

    candidates = sorted((experiment_dir / "predictions").glob("*.csv"))
    if candidates:
        return load_prediction_frame(config, candidates[0], pred_price_col)
    return None


def load_best_candidate(experiment_dir: Path) -> dict[str, Any] | None:
    path = experiment_dir / "reports" / "best_price_candidate.json"
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        candidate = data.get("best_price_candidate", data)
        return candidate if isinstance(candidate, dict) else None
    except Exception:
        return None


def build_candidate_prediction_frame(
    config: Any,
    candidate: dict[str, Any],
    pred_price_col: str | None,
) -> pd.DataFrame | None:
    datetime_col = config.data.datetime_col
    prediction_dir = PROJECT_ROOT / "outputs" / "predictions"

    model_names = candidate.get("model_names")
    weights = candidate.get("weights")
    if model_names and weights and len(model_names) == len(weights):
        blended: pd.DataFrame | None = None
        total_weight = float(np.sum(weights))
        if total_weight <= 0:
            return None
        for idx, (model_name, weight) in enumerate(zip(model_names, weights)):
            path = prediction_dir / f"{model_name}_valid_predictions.csv"
            if not path.exists():
                return None
            part = load_prediction_frame(config, path, pred_price_col)
            part = part.rename(columns={"pred_price": f"pred_{idx}"})
            blended = part if blended is None else blended.merge(part, on=datetime_col, how="inner")
        if blended is None or len(blended) == 0:
            return None
        pred_cols = [f"pred_{idx}" for idx in range(len(model_names))]
        norm_weights = np.asarray(weights, dtype=float) / total_weight
        blended["pred_price"] = np.dot(blended[pred_cols].to_numpy(dtype=float), norm_weights)
        return blended[[datetime_col, "pred_price"]].copy()

    name = candidate.get("name")
    if name:
        path = prediction_dir / f"{name}_valid_predictions.csv"
        if path.exists():
            return load_prediction_frame(config, path, pred_price_col)
    return None


def infer_submission_path(path: str | None, experiment_dir: Path | None) -> Path | None:
    if path:
        return Path(path)
    if experiment_dir is None:
        return None
    path = experiment_dir / "output.csv"
    return path if path.exists() else None


def infer_output_dir(experiment_dir: Path | None) -> Path:
    if experiment_dir is not None:
        return experiment_dir / "reports"
    return Path("outputs/reports")


def infer_threshold(experiment_dir: Path | None, default: float = 0.0) -> float:
    if experiment_dir is None:
        return float(default)
    path = experiment_dir / "reports" / "best_price_candidate.json"
    if not path.exists():
        return float(default)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return float(data["best_price_candidate"]["best_threshold"])
    except Exception:
        return float(default)


def load_truth_frame(config: Any, split: str) -> pd.DataFrame:
    datetime_col = config.data.datetime_col
    target_col = config.data.target_col
    feature_path = Path(config.paths.train_features_path)
    label_path = Path(config.paths.train_labels_path)

    features = pd.read_csv(feature_path, usecols=[datetime_col])
    labels = pd.read_csv(label_path)
    df = pd.merge(features, labels, on=datetime_col, how="inner")
    df[datetime_col] = pd.to_datetime(df[datetime_col])
    df = df.sort_values(datetime_col).drop_duplicates(subset=[datetime_col]).reset_index(drop=True)
    df = filter_complete_days(config, df, dataset_name="train")

    if split == "validation":
        valid_dates = validation_dates_from_config(config, df)
        df = df[df[datetime_col].dt.date.isin(valid_dates)].reset_index(drop=True)

    return df[[datetime_col, target_col]].copy()


def filter_complete_days(config: Any, df: pd.DataFrame, dataset_name: str) -> pd.DataFrame:
    if not bool(get_config(config, "data.complete_day_filter.enabled", True)):
        return df
    datetime_col = config.data.datetime_col
    points_per_day = int(get_config(config, "data.complete_day_filter.points_per_day", 96))
    output = df.copy()
    output["date_tmp"] = output[datetime_col].dt.date
    day_counts = output.groupby("date_tmp").size()
    complete_dates = set(day_counts[day_counts == points_per_day].index)
    dropped = day_counts[day_counts != points_per_day]
    if len(dropped):
        print(f"[regret] {dataset_name} drop incomplete days: { {str(k): int(v) for k, v in dropped.items()} }")
    return output[output["date_tmp"].isin(complete_dates)].drop(columns=["date_tmp"]).reset_index(drop=True)


def validation_dates_from_config(config: Any, df: pd.DataFrame) -> set:
    datetime_col = config.data.datetime_col
    strategy = str(get_config(config, "split.validation_strategy", "tail_ratio"))
    tmp = df[[datetime_col]].copy()
    tmp["date_tmp"] = tmp[datetime_col].dt.date
    tmp["month_tmp"] = tmp[datetime_col].dt.month
    dates = np.array(sorted(tmp["date_tmp"].unique()))

    if strategy == "tail_ratio":
        val_ratio = float(get_config(config, "split.validation_ratio", 0.2))
        n_val_days = max(1, int(round(len(dates) * val_ratio)))
        if n_val_days >= len(dates):
            n_val_days = 1
        return set(dates[-n_val_days:])

    if strategy == "target_months":
        target_months = {int(m) for m in list(get_config(config, "split.target_months", [1, 2]))}
        return set(tmp.loc[tmp["month_tmp"].isin(target_months), "date_tmp"].unique())

    raise ValueError(f"未知 split.validation_strategy: {strategy}")


def load_prediction_frame(config: Any, path: Path, pred_price_col: str | None) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"prediction file not found: {path}")
    datetime_col = config.data.datetime_col
    target_col = config.data.target_col
    df = pd.read_csv(path)
    if datetime_col not in df.columns:
        raise KeyError(f"prediction 缺少时间列: {datetime_col}")

    if pred_price_col is None:
        candidates = [
            "pred_price",
            "y_pred",
            "实时价格",
            target_col,
        ]
        pred_price_col = next((col for col in candidates if col in df.columns), None)
    if pred_price_col is None or pred_price_col not in df.columns:
        raise KeyError(f"无法识别预测价格列。columns={list(df.columns)}")

    output = df[[datetime_col, pred_price_col]].copy()
    output[datetime_col] = pd.to_datetime(output[datetime_col])
    output = output.rename(columns={pred_price_col: "pred_price"})
    return output.sort_values(datetime_col).drop_duplicates(subset=[datetime_col]).reset_index(drop=True)


def load_submission_frame(config: Any, path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"submission file not found: {path}")
    datetime_col = config.data.datetime_col
    required_cols = [datetime_col, "power"]
    df = pd.read_csv(path)
    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        raise KeyError(f"submission 缺少必要列: {missing}")
    output = df.copy()
    output[datetime_col] = pd.to_datetime(output[datetime_col])
    if "实时价格" in output.columns:
        output = output[[datetime_col, "实时价格", "power"]]
    else:
        output = output[[datetime_col, "power"]]
    return output.sort_values(datetime_col).drop_duplicates(subset=[datetime_col]).reset_index(drop=True)


def analyze_regret(
    config: Any,
    truth: pd.DataFrame,
    prediction: pd.DataFrame | None,
    submission: pd.DataFrame | None,
    threshold: float,
    near_oracle_ratio: float,
) -> pd.DataFrame:
    datetime_col = config.data.datetime_col
    target_col = config.data.target_col
    strategy_cfg = strategy_params(config)

    frame = truth.copy()
    if prediction is not None:
        frame = frame.merge(prediction, on=datetime_col, how="inner")
    if submission is not None:
        frame = frame.merge(submission[[datetime_col, "power"]], on=datetime_col, how="inner")

    if len(frame) == 0:
        return pd.DataFrame()

    frame = frame.sort_values(datetime_col).reset_index(drop=True)
    frame["date"] = frame[datetime_col].dt.date

    records = []
    for date, group in frame.groupby("date", sort=True):
        if len(group) != int(strategy_cfg["points_per_day"]):
            continue
        true_price = group[target_col].to_numpy(dtype=float)
        oracle_power, oracle_profit, oracle_tc, oracle_td = optimize_one_day_strategy(
            true_price,
            points_per_day=int(strategy_cfg["points_per_day"]),
            charge_window_size=int(strategy_cfg["charge_window_size"]),
            discharge_window_size=int(strategy_cfg["discharge_window_size"]),
            power_abs=int(strategy_cfg["power_abs"]),
            min_predicted_profit=0.0,
        )

        if "power" in group.columns:
            model_power = group["power"].to_numpy(dtype=int)
            model_tc, model_td = infer_window_starts(model_power)
        elif "pred_price" in group.columns:
            model_power, _, model_tc, model_td = optimize_one_day_strategy(
                group["pred_price"].to_numpy(dtype=float),
                points_per_day=int(strategy_cfg["points_per_day"]),
                charge_window_size=int(strategy_cfg["charge_window_size"]),
                discharge_window_size=int(strategy_cfg["discharge_window_size"]),
                power_abs=int(strategy_cfg["power_abs"]),
                min_predicted_profit=float(threshold),
            )
        else:
            continue

        is_trade = bool(np.any(model_power != 0))
        model_profit = float(np.sum(true_price * model_power))
        model_predicted_profit = (
            float(np.sum(group["pred_price"].to_numpy(dtype=float) * model_power))
            if "pred_price" in group.columns
            else np.nan
        )
        oracle_profit = float(oracle_profit)
        captured_profit = max(model_profit, 0.0)
        regret = max(oracle_profit - captured_profit, 0.0)
        capture_ratio = captured_profit / (oracle_profit + 1e-6) if oracle_profit > 0 else 1.0
        error_type = classify_error(
            is_trade=is_trade,
            model_profit=model_profit,
            oracle_profit=oracle_profit,
            capture_ratio=capture_ratio,
            near_oracle_ratio=near_oracle_ratio,
        )

        records.append(
            {
                "date": str(date),
                "oracle_profit": oracle_profit,
                "oracle_charge_start": int(oracle_tc),
                "oracle_discharge_start": int(oracle_td),
                "model_profit": model_profit,
                "model_predicted_profit": model_predicted_profit,
                "model_charge_start": int(model_tc),
                "model_discharge_start": int(model_td),
                "regret": regret,
                "regret_ratio": regret / (oracle_profit + 1e-6) if oracle_profit > 0 else 0.0,
                "capture_ratio": capture_ratio,
                "error_type": error_type,
                "is_trade": is_trade,
                "is_loss_trade": bool(is_trade and model_profit < 0),
                "charge_start_error": int(abs(model_tc - oracle_tc)) if model_tc >= 0 and oracle_tc >= 0 else np.nan,
                "discharge_start_error": int(abs(model_td - oracle_td)) if model_td >= 0 and oracle_td >= 0 else np.nan,
                "mean_true_price": float(np.mean(true_price)),
                "std_true_price": float(np.std(true_price)),
                "min_true_price": float(np.min(true_price)),
                "max_true_price": float(np.max(true_price)),
            }
        )

    return pd.DataFrame(records)


def strategy_params(config: Any) -> dict[str, Any]:
    params = namespace_to_dict(get_config(config, "backtest.strategy_params", {})) or {}
    return {
        "points_per_day": int(params.get("points_per_day", 96)),
        "charge_window_size": int(params.get("charge_window_size", 8)),
        "discharge_window_size": int(params.get("discharge_window_size", 8)),
        "power_abs": int(params.get("power_abs", 1000)),
    }


def infer_window_starts(power: np.ndarray) -> tuple[int, int]:
    power = np.asarray(power)
    charge_idx = np.flatnonzero(power < 0)
    discharge_idx = np.flatnonzero(power > 0)
    charge_start = int(charge_idx[0]) if len(charge_idx) else -1
    discharge_start = int(discharge_idx[0]) if len(discharge_idx) else -1
    return charge_start, discharge_start


def classify_error(
    is_trade: bool,
    model_profit: float,
    oracle_profit: float,
    capture_ratio: float,
    near_oracle_ratio: float,
) -> str:
    if oracle_profit <= 0 and not is_trade:
        return "no_trade_correct"
    if oracle_profit <= 0 and is_trade:
        return "unnecessary_trade"
    if not is_trade:
        return "missed_trade"
    if model_profit < 0:
        return "trade_loss"
    if capture_ratio >= near_oracle_ratio:
        return "near_oracle"
    if model_profit > 0:
        return "profitable_suboptimal"
    return "trade_zero_profit"


def build_summary(daily: pd.DataFrame) -> dict[str, Any]:
    trade_days = int(daily["is_trade"].sum())
    loss_trade_days = int(daily["is_loss_trade"].sum())
    missed_trade_days = int((daily["error_type"] == "missed_trade").sum())
    near_oracle_days = int((daily["error_type"] == "near_oracle").sum())
    worst = daily.sort_values("regret", ascending=False).head(10)
    total_oracle = float(daily["oracle_profit"].sum())
    total_model = float(daily["model_profit"].sum())
    return {
        "days": int(len(daily)),
        "mean_oracle_profit": float(daily["oracle_profit"].mean()),
        "mean_model_profit": float(daily["model_profit"].mean()),
        "mean_regret": float(daily["regret"].mean()),
        "total_oracle_profit": total_oracle,
        "total_model_profit": total_model,
        "total_regret": float(daily["regret"].sum()),
        "capture_ratio": float(max(total_model, 0.0) / (total_oracle + 1e-6)) if total_oracle > 0 else 1.0,
        "trade_days": trade_days,
        "loss_trade_days": loss_trade_days,
        "missed_trade_days": missed_trade_days,
        "near_oracle_days": near_oracle_days,
        "error_type_counts": {str(k): int(v) for k, v in daily["error_type"].value_counts().items()},
        "worst_10_days": worst[
            [
                "date",
                "oracle_profit",
                "model_profit",
                "regret",
                "error_type",
                "model_charge_start",
                "model_discharge_start",
                "oracle_charge_start",
                "oracle_discharge_start",
            ]
        ].to_dict(orient="records"),
    }


if __name__ == "__main__":
    main()
