"""
窗口候选生成与 rerank 模块。

本模块把原先 v3 / v3.1 脚本中的 window rerank 逻辑纳入标准管线。
核心思想：
1. 价格 backbone 先为每天生成 top-k 合法充放电窗口候选；
2. pure window rerank 直接预测每个候选窗口的真实收益；
3. hybrid residual rerank 学习 target_profit - price_pred_profit 的残差，再用
   hybrid_score = price_pred_profit + alpha * residual_pred 做保守校正；
4. 在验证集上搜索每种 rerank 方案的 threshold，并与 price-only 自动比较。

该层属于“策略候选排序层”，与价格预测模型解耦。后续替换为神经网络价格模型时，
只要能输出每个时间点的预测价格，本模块无需修改。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..models.base import BasePriceModel
from ..models.registry import ModelRegistry
from ..training.profit_selection import PriceCandidateResult
from ..utils.config_utils import get_config, namespace_to_dict
from ..utils.logging import get_logger


@dataclass
class WindowRerankResult:
    name: str
    window_model_name: str
    mode: str
    best_threshold: float
    mean_daily_profit: float
    total_profit: float
    trade_days: int
    negative_profit_days: int
    total_days: int
    alpha: float | None = None
    delta_vs_price_only: float | None = None


@dataclass
class WindowSelectionResult:
    best_window: WindowRerankResult | None
    best_hybrid: WindowRerankResult | None
    final_mode: str
    final_score: float
    pure_results: list[WindowRerankResult]
    hybrid_results: list[WindowRerankResult]
    window_feature_cols: list[str]
    trained_window_models: dict[str, BasePriceModel]
    trained_hybrid_models: dict[str, BasePriceModel]


def window_stats(arr: np.ndarray, start: int, window_size: int) -> dict[str, float]:
    w = np.asarray(arr[start : start + window_size], dtype=float)
    return {
        "mean": float(np.mean(w)),
        "std": float(np.std(w)),
        "min": float(np.min(w)),
        "max": float(np.max(w)),
        "sum": float(np.sum(w)),
        "first": float(w[0]),
        "last": float(w[-1]),
        "slope": float(w[-1] - w[0]),
    }


def get_topk_candidates_by_pred_price(
    prices,
    k: int,
    points_per_day: int,
    charge_window_size: int,
    discharge_window_size: int,
    power_abs: int,
) -> list[tuple[int, int, float]]:
    """返回按预测价差收益排序的 top-k 合法 (tc, td, pred_profit)。"""
    prices = np.asarray(prices, dtype=float)
    cumsum = np.concatenate([[0.0], np.cumsum(prices)])
    charge_window_sum = cumsum[charge_window_size:] - cumsum[:-charge_window_size]
    discharge_window_sum = cumsum[discharge_window_size:] - cumsum[:-discharge_window_size]

    records: list[tuple[int, int, float]] = []
    max_charge_start = points_per_day - charge_window_size - discharge_window_size
    max_discharge_start = points_per_day - discharge_window_size
    for tc in range(0, max_charge_start + 1):
        charge_sum = charge_window_sum[tc]
        for td in range(tc + charge_window_size, max_discharge_start + 1):
            discharge_sum = discharge_window_sum[td]
            pred_profit = float(power_abs) * (discharge_sum - charge_sum)
            records.append((int(tc), int(td), float(pred_profit)))
    records.sort(key=lambda x: x[2], reverse=True)
    return records[: int(k)]


def get_window_curve_cols(df: pd.DataFrame) -> list[str]:
    """用于窗口统计的曲线列。

    这里故意保持克制，避免候选窗口特征过多导致验证集过拟合。
    """
    preferred = [
        "系统负荷预测值",
        "风光总加预测值",
        "联络线预测值",
        "风电预测值",
        "光伏预测值",
        "水电预测值",
        "非市场化机组预测值",
        "net_load_pred",
        "supply_demand_gap",
        "renewable_ratio",
        "price_profile_blend",
        "price_profile_rank_by_slot",
        "系统负荷预测值_daily_z",
        "风光总加预测值_daily_z",
        "net_load_pred_daily_z",
        "supply_demand_gap_daily_z",
        "系统负荷预测值_daily_rank_pct",
        "风光总加预测值_daily_rank_pct",
        "net_load_pred_daily_rank_pct",
        "supply_demand_gap_daily_rank_pct",
    ]
    return [c for c in preferred if c in df.columns]


def build_one_day_topk_candidates(
    day_df: pd.DataFrame,
    pred_prices: np.ndarray,
    datetime_col: str,
    target_col: str | None,
    topk: int,
    points_per_day: int,
    charge_window_size: int,
    discharge_window_size: int,
    power_abs: int,
    window_curve_cols: list[str] | None = None,
) -> pd.DataFrame:
    day_df = day_df.sort_values(datetime_col).reset_index(drop=True)
    pred_prices = np.asarray(pred_prices, dtype=float)
    if len(day_df) != points_per_day or len(pred_prices) != points_per_day:
        return pd.DataFrame()

    if window_curve_cols is None:
        window_curve_cols = get_window_curve_cols(day_df)

    candidates = get_topk_candidates_by_pred_price(
        pred_prices,
        k=topk,
        points_per_day=points_per_day,
        charge_window_size=charge_window_size,
        discharge_window_size=discharge_window_size,
        power_abs=power_abs,
    )
    best_price_profit = candidates[0][2] if candidates else 0.0

    arrays: dict[str, np.ndarray] = {"pred_price": pred_prices}
    for col in window_curve_cols:
        arrays[col] = day_df[col].values.astype(float)

    true_price = None
    if target_col is not None and target_col in day_df.columns:
        true_price = day_df[target_col].values.astype(float)

    t0 = pd.to_datetime(day_df[datetime_col].iloc[0])
    rows = []
    for rank, (tc, td, price_pred_profit) in enumerate(candidates, start=1):
        row: dict[str, Any] = {
            "date": t0.date(),
            "tc": int(tc),
            "td": int(td),
            "candidate_rank_by_price": int(rank),
            "gap_slots": int(td - tc),
            "charge_hour": float(tc / 4.0),
            "discharge_hour": float(td / 4.0),
            "dayofweek": int(t0.dayofweek),
            "month": int(t0.month),
            "is_weekend": int(t0.dayofweek >= 5),
            "price_pred_profit": float(price_pred_profit),
            "price_pred_profit_gap_to_best": float(best_price_profit - price_pred_profit),
            "price_pred_profit_ratio_to_best": float(price_pred_profit / (abs(best_price_profit) + 1e-6)),
        }

        for col, arr in arrays.items():
            cstats = window_stats(arr, tc, charge_window_size)
            dstats = window_stats(arr, td, discharge_window_size)
            for stat_name in ["mean", "std", "min", "max", "sum", "slope"]:
                row[f"charge_{col}_{stat_name}"] = cstats[stat_name]
                row[f"discharge_{col}_{stat_name}"] = dstats[stat_name]
            row[f"diff_{col}_sum"] = dstats["sum"] - cstats["sum"]
            row[f"diff_{col}_mean"] = dstats["mean"] - cstats["mean"]
            row[f"ratio_{col}_mean"] = dstats["mean"] / (abs(cstats["mean"]) + 1e-6)

        if true_price is not None:
            charge_sum = true_price[tc : tc + charge_window_size].sum()
            discharge_sum = true_price[td : td + discharge_window_size].sum()
            row["target_profit"] = float(power_abs * (discharge_sum - charge_sum))
        rows.append(row)

    return pd.DataFrame(rows)


def build_topk_candidate_dataset(
    frame: pd.DataFrame,
    pred_price: np.ndarray,
    datetime_col: str,
    target_col: str | None,
    topk: int,
    points_per_day: int,
    charge_window_size: int,
    discharge_window_size: int,
    power_abs: int,
) -> pd.DataFrame:
    df = frame.copy().sort_values(datetime_col).reset_index(drop=True)
    pred_price = np.asarray(pred_price, dtype=float)
    if len(df) != len(pred_price):
        raise ValueError(f"frame 长度 {len(df)} 与 pred_price 长度 {len(pred_price)} 不一致")

    df["__pred_for_candidate__"] = pred_price
    df["date_tmp"] = pd.to_datetime(df[datetime_col]).dt.date
    window_curve_cols = get_window_curve_cols(df)

    outputs = []
    for _, day_df in df.groupby("date_tmp", sort=True):
        if len(day_df) != points_per_day:
            continue
        cand = build_one_day_topk_candidates(
            day_df=day_df.drop(columns=["date_tmp"]),
            pred_prices=day_df["__pred_for_candidate__"].values,
            datetime_col=datetime_col,
            target_col=target_col,
            topk=topk,
            points_per_day=points_per_day,
            charge_window_size=charge_window_size,
            discharge_window_size=discharge_window_size,
            power_abs=power_abs,
            window_curve_cols=window_curve_cols,
        )
        if len(cand) > 0:
            outputs.append(cand)

    if not outputs:
        return pd.DataFrame()
    return pd.concat(outputs, axis=0).reset_index(drop=True)


def get_window_feature_cols(candidate_df: pd.DataFrame) -> list[str]:
    excluded = {"date", "target_profit"}
    return [
        col
        for col in candidate_df.columns
        if col not in excluded and pd.api.types.is_numeric_dtype(candidate_df[col])
    ]


def prepare_window_matrix(
    candidate_df: pd.DataFrame,
    feature_cols: list[str],
    fill_values: pd.Series | None = None,
) -> tuple[pd.DataFrame, pd.Series]:
    missing = [c for c in feature_cols if c not in candidate_df.columns]
    if missing:
        raise KeyError(f"window candidate 缺少特征列: {missing}")
    X = candidate_df[feature_cols].replace([np.inf, -np.inf], np.nan)
    if fill_values is None:
        fill_values = X.median(numeric_only=True).fillna(0)
    X = X.fillna(fill_values)
    return X, fill_values


def build_window_threshold_grid(candidate_df: pd.DataFrame) -> np.ndarray:
    daily_max = candidate_df.groupby("date")["window_pred_profit"].max().values.astype(float)
    if len(daily_max) == 0:
        return np.array([0.0])
    max_profit = max(1.0, float(np.nanmax(daily_max)))
    grid = np.unique(
        np.concatenate(
            [
                np.array([0.0]),
                np.linspace(0.0, 0.95 * max_profit, 45),
                np.nanpercentile(daily_max, [10, 20, 30, 40, 50, 60, 70, 80, 85, 90, 95]),
            ]
        )
    )
    return np.sort(np.maximum(grid[np.isfinite(grid)], 0.0))


def add_extra_thresholds(grid: np.ndarray, extra_thresholds: list[float] | None = None) -> np.ndarray:
    if extra_thresholds is None:
        extra_thresholds = []
    extra = np.asarray([x for x in extra_thresholds if np.isfinite(x) and x >= 0], dtype=float)
    if len(extra) == 0:
        return np.sort(np.unique(grid))
    return np.sort(np.unique(np.concatenate([grid, extra])))


def evaluate_window_rerank_thresholds(candidate_df: pd.DataFrame, threshold_grid: np.ndarray) -> pd.DataFrame:
    records = []
    for th in threshold_grid:
        daily_profits = []
        trade_days = 0
        negative_days = 0
        for _, group in candidate_df.groupby("date", sort=True):
            if len(group) == 0:
                continue
            best_idx = group["window_pred_profit"].values.argmax()
            best_row = group.iloc[int(best_idx)]
            pred_profit = float(best_row["window_pred_profit"])
            if pred_profit > th:
                actual_profit = float(best_row["target_profit"])
                trade_days += 1
                if actual_profit < 0:
                    negative_days += 1
            else:
                actual_profit = 0.0
            daily_profits.append(actual_profit)

        if daily_profits:
            records.append(
                {
                    "threshold": float(th),
                    "mean_daily_profit": float(np.mean(daily_profits)),
                    "total_profit": float(np.sum(daily_profits)),
                    "trade_days": int(trade_days),
                    "negative_profit_days": int(negative_days),
                    "total_days": int(len(daily_profits)),
                }
            )
    return pd.DataFrame(records).sort_values(
        ["mean_daily_profit", "negative_profit_days"], ascending=[False, True]
    ).reset_index(drop=True)


def make_submission_from_window_candidates(
    test_frame: pd.DataFrame,
    test_candidate_df: pd.DataFrame,
    window_pred_profit: np.ndarray,
    threshold: float,
    pred_price: np.ndarray,
    datetime_col: str,
    points_per_day: int,
    charge_window_size: int,
    discharge_window_size: int,
    power_abs: int,
) -> pd.DataFrame:
    df_time = test_frame.copy().sort_values(datetime_col).reset_index(drop=True)
    df_time["__pred_price__"] = np.asarray(pred_price, dtype=float)
    df_time["date"] = pd.to_datetime(df_time[datetime_col]).dt.date

    cand = test_candidate_df.copy()
    cand["window_pred_profit"] = np.asarray(window_pred_profit, dtype=float)

    outputs = []
    for date, day_df in df_time.groupby("date", sort=True):
        if len(day_df) != points_per_day:
            continue
        day_cand = cand[cand["date"] == date]
        power = np.zeros(points_per_day, dtype=int)
        pred_profit = 0.0
        best_tc = -1
        best_td = -1
        if len(day_cand) > 0:
            best_idx = day_cand["window_pred_profit"].values.argmax()
            best_row = day_cand.iloc[int(best_idx)]
            pred_profit = float(best_row["window_pred_profit"])
            if pred_profit > threshold:
                best_tc = int(best_row["tc"])
                best_td = int(best_row["td"])
                power[best_tc : best_tc + charge_window_size] = -power_abs
                power[best_td : best_td + discharge_window_size] = power_abs
        outputs.append(
            pd.DataFrame(
                {
                    datetime_col: day_df[datetime_col].values,
                    "实时价格": day_df["__pred_price__"].values,
                    "power": power,
                    "predicted_day_profit": pred_profit,
                    "best_charge_start": best_tc,
                    "best_discharge_start": best_td,
                }
            )
        )
    if not outputs:
        return pd.DataFrame(columns=[datetime_col, "实时价格", "power"])
    return pd.concat(outputs, axis=0).reset_index(drop=True)


class WindowRerankSelector:
    """负责 pure window rerank 与 hybrid residual rerank 的训练、评估和选择。"""

    def __init__(self, config: Any):
        self.config = config
        self.logger = get_logger(self.__class__.__name__)
        self.strategy_cfg = self._strategy_params()
        self.topk = int(get_config(config, "window_rerank.topk_candidates", 60))

    def build_candidates(
        self,
        frame: pd.DataFrame,
        pred_price: np.ndarray,
        datetime_col: str,
        target_col: str | None,
    ) -> pd.DataFrame:
        return build_topk_candidate_dataset(
            frame=frame,
            pred_price=pred_price,
            datetime_col=datetime_col,
            target_col=target_col,
            topk=self.topk,
            points_per_day=int(self.strategy_cfg["points_per_day"]),
            charge_window_size=int(self.strategy_cfg["charge_window_size"]),
            discharge_window_size=int(self.strategy_cfg["discharge_window_size"]),
            power_abs=int(self.strategy_cfg["power_abs"]),
        )

    def fit_select(
        self,
        train_candidates: pd.DataFrame,
        valid_candidates: pd.DataFrame,
        price_only: PriceCandidateResult,
    ) -> WindowSelectionResult:
        if len(train_candidates) == 0 or len(valid_candidates) == 0:
            raise RuntimeError("window candidate 数据为空，请检查日期完整性或 top-k 生成逻辑。")

        feature_cols = get_window_feature_cols(train_candidates)
        X_train, fill_values = prepare_window_matrix(train_candidates, feature_cols)
        X_valid, _ = prepare_window_matrix(valid_candidates, feature_cols, fill_values=fill_values)
        y_train = train_candidates["target_profit"].values.astype(float)

        pure_results: list[WindowRerankResult] = []
        hybrid_results: list[WindowRerankResult] = []
        trained_window_models: dict[str, BasePriceModel] = {}
        trained_hybrid_models: dict[str, BasePriceModel] = {}

        for model_cfg in getattr(self.config, "window_models", []):
            if not getattr(model_cfg, "enabled", False):
                continue
            params = namespace_to_dict(getattr(model_cfg, "params", {})) or {}
            self.logger.info("训练 pure window rerank 模型: %s", model_cfg.name)
            model = ModelRegistry.create(model_cfg.class_key, model_cfg.name, params=params)
            model.fit(X_train, pd.Series(y_train))
            pred = np.asarray(model.predict(X_valid), dtype=float)
            trained_window_models[model_cfg.name] = model

            tmp = valid_candidates.copy()
            tmp["window_pred_profit"] = pred
            threshold_result = evaluate_window_rerank_thresholds(tmp, build_window_threshold_grid(tmp))
            best_row = threshold_result.iloc[0]
            result = WindowRerankResult(
                name=model_cfg.name,
                window_model_name=model_cfg.name,
                mode="window_rerank",
                best_threshold=float(best_row["threshold"]),
                mean_daily_profit=float(best_row["mean_daily_profit"]),
                total_profit=float(best_row["total_profit"]),
                trade_days=int(best_row["trade_days"]),
                negative_profit_days=int(best_row["negative_profit_days"]),
                total_days=int(best_row["total_days"]),
                delta_vs_price_only=float(best_row["mean_daily_profit"] - price_only.mean_daily_profit),
            )
            pure_results.append(result)
            self.logger.info("  -> val_profit=%.6f, best_th=%.2f", result.mean_daily_profit, result.best_threshold)

        enable_hybrid = bool(get_config(self.config, "window_rerank.enable_hybrid_residual", True))
        if enable_hybrid:
            residual_target = (
                train_candidates["target_profit"].values.astype(float)
                - train_candidates["price_pred_profit"].values.astype(float)
            )
            alpha_grid = list(get_config(
                self.config,
                "window_rerank.residual_alpha_grid",
                [0.0, 0.03, 0.05, 0.08, 0.10, 0.15, 0.20, 0.30, 0.50, 0.80, 1.00],
            ))

            for model_cfg in getattr(self.config, "window_models", []):
                if not getattr(model_cfg, "enabled", False):
                    continue
                params = namespace_to_dict(getattr(model_cfg, "params", {})) or {}
                self.logger.info("训练 hybrid residual 模型: %s", model_cfg.name)
                model = ModelRegistry.create(model_cfg.class_key, f"hybrid_residual_{model_cfg.name}", params=params)
                model.fit(X_train, pd.Series(residual_target))
                residual_pred = np.asarray(model.predict(X_valid), dtype=float)
                trained_hybrid_models[model_cfg.name] = model

                for alpha in alpha_grid:
                    tmp = valid_candidates.copy()
                    tmp["window_pred_profit"] = (
                        tmp["price_pred_profit"].values.astype(float)
                        + float(alpha) * residual_pred
                    )
                    grid = add_extra_thresholds(build_window_threshold_grid(tmp), [price_only.best_threshold])
                    threshold_result = evaluate_window_rerank_thresholds(tmp, grid)
                    best_row = threshold_result.iloc[0]
                    hybrid_results.append(
                        WindowRerankResult(
                            name=f"hybrid_residual_{model_cfg.name}_alpha_{float(alpha):.2f}",
                            window_model_name=model_cfg.name,
                            mode="hybrid_residual",
                            best_threshold=float(best_row["threshold"]),
                            mean_daily_profit=float(best_row["mean_daily_profit"]),
                            total_profit=float(best_row["total_profit"]),
                            trade_days=int(best_row["trade_days"]),
                            negative_profit_days=int(best_row["negative_profit_days"]),
                            total_days=int(best_row["total_days"]),
                            alpha=float(alpha),
                            delta_vs_price_only=float(best_row["mean_daily_profit"] - price_only.mean_daily_profit),
                        )
                    )

        pure_results = sorted(pure_results, key=lambda r: (r.mean_daily_profit, -r.negative_profit_days), reverse=True)
        hybrid_results = sorted(hybrid_results, key=lambda r: (r.mean_daily_profit, -r.negative_profit_days), reverse=True)
        best_window = pure_results[0] if pure_results else None
        best_hybrid = hybrid_results[0] if hybrid_results else None

        final_mode_cfg = str(get_config(self.config, "profit_pipeline.final_mode", "auto"))
        candidates_for_final = [("price_only", price_only.mean_daily_profit)]
        if best_window is not None:
            candidates_for_final.append(("window_rerank", best_window.mean_daily_profit))
        if best_hybrid is not None:
            candidates_for_final.append(("hybrid_residual", best_hybrid.mean_daily_profit))

        if final_mode_cfg == "auto":
            final_mode, final_score = max(candidates_for_final, key=lambda x: x[1])
        else:
            allowed = {name: score for name, score in candidates_for_final}
            if final_mode_cfg not in allowed:
                raise ValueError(f"final_mode={final_mode_cfg} 不可用。当前可选: {sorted(allowed)}")
            final_mode, final_score = final_mode_cfg, allowed[final_mode_cfg]

        self.logger.info("最终提交模式: %s, 验证收益=%.6f", final_mode, final_score)
        return WindowSelectionResult(
            best_window=best_window,
            best_hybrid=best_hybrid,
            final_mode=final_mode,
            final_score=float(final_score),
            pure_results=pure_results,
            hybrid_results=hybrid_results,
            window_feature_cols=feature_cols,
            trained_window_models=trained_window_models,
            trained_hybrid_models=trained_hybrid_models,
        )

    def refit_predict_window(
        self,
        selected_model_name: str,
        train_candidates: pd.DataFrame,
        test_candidates: pd.DataFrame,
        feature_cols: list[str],
        target_mode: str,
    ) -> tuple[np.ndarray, BasePriceModel]:
        """全量重训 pure window 或 residual window 模型，并预测测试候选分数。"""
        X_train, fill_values = prepare_window_matrix(train_candidates, feature_cols)
        X_test, _ = prepare_window_matrix(test_candidates, feature_cols, fill_values=fill_values)

        model_cfg = next(cfg for cfg in self.config.window_models if cfg.name == selected_model_name)
        params = namespace_to_dict(getattr(model_cfg, "params", {})) or {}
        model = ModelRegistry.create(model_cfg.class_key, f"{selected_model_name}_full_{target_mode}", params=params)

        if target_mode == "target_profit":
            y_train = train_candidates["target_profit"].values.astype(float)
        elif target_mode == "residual_profit":
            y_train = (
                train_candidates["target_profit"].values.astype(float)
                - train_candidates["price_pred_profit"].values.astype(float)
            )
        else:
            raise ValueError(f"未知 window 训练目标: {target_mode}")

        model.fit(X_train, pd.Series(y_train))
        pred = np.asarray(model.predict(X_test), dtype=float)
        return pred, model

    def make_submission(
        self,
        test_frame: pd.DataFrame,
        test_candidates: pd.DataFrame,
        window_score: np.ndarray,
        threshold: float,
        pred_price: np.ndarray,
        datetime_col: str,
    ) -> pd.DataFrame:
        return make_submission_from_window_candidates(
            test_frame=test_frame,
            test_candidate_df=test_candidates,
            window_pred_profit=window_score,
            threshold=threshold,
            pred_price=pred_price,
            datetime_col=datetime_col,
            points_per_day=int(self.strategy_cfg["points_per_day"]),
            charge_window_size=int(self.strategy_cfg["charge_window_size"]),
            discharge_window_size=int(self.strategy_cfg["discharge_window_size"]),
            power_abs=int(self.strategy_cfg["power_abs"]),
        )

    def _strategy_params(self) -> dict[str, Any]:
        params = namespace_to_dict(get_config(self.config, "backtest.strategy_params", {})) or {}
        return {
            "points_per_day": int(params.get("points_per_day", 96)),
            "charge_window_size": int(params.get("charge_window_size", 8)),
            "discharge_window_size": int(params.get("discharge_window_size", 8)),
            "power_abs": int(params.get("power_abs", 1000)),
        }
