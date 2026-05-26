"""
窗口候选生成与 rerank 模块。

本模块把原先 v3 / v3.1 脚本中的 window rerank 逻辑纳入标准管线，并实现
不引入气象数据条件下的 C/D/E 三类涨分改造：

C. 多路候选召回：不仅按预测价差 top-k，还可按低充电价、高放电价、rank 组合等方式召回候选；
D. trade/no-trade gate：训练候选盈利概率分类器，在高风险日抑制交易；
E. residual hybrid 细化：更细 alpha 搜索，并可对残差预测做分位数裁剪，降低过拟合。

该层属于“策略候选排序层”，与价格预测模型解耦。后续替换为神经网络价格模型时，
只要能输出每个时间点的预测价格，本模块无需修改。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from ..models.base import BasePriceModel
from ..models.registry import ModelRegistry
from ..utils.config_utils import get_config, namespace_to_dict
from ..utils.logging import get_logger

if TYPE_CHECKING:
    from ..training.profit_selection import PriceCandidateResult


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
    used_trade_gate: bool = False
    gate_min_probability: float | None = None
    used_day_risk_gate: bool = False
    day_risk_threshold: float | None = None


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
    trade_gate_enabled: bool = False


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


def enumerate_legal_window_records(
    prices,
    points_per_day: int,
    charge_window_size: int,
    discharge_window_size: int,
    power_abs: int,
) -> pd.DataFrame:
    """枚举所有合法 (tc, td) 窗口并计算预测价差收益。

    返回表包含：tc、td、charge_sum、discharge_sum、price_pred_profit。
    这是多路召回的基础表。
    """
    prices = np.asarray(prices, dtype=float)
    cumsum = np.concatenate([[0.0], np.cumsum(prices)])
    charge_window_sum = cumsum[charge_window_size:] - cumsum[:-charge_window_size]
    discharge_window_sum = cumsum[discharge_window_size:] - cumsum[:-discharge_window_size]

    rows: list[dict[str, float | int]] = []
    max_charge_start = points_per_day - charge_window_size - discharge_window_size
    max_discharge_start = points_per_day - discharge_window_size
    for tc in range(0, max_charge_start + 1):
        charge_sum = float(charge_window_sum[tc])
        for td in range(tc + charge_window_size, max_discharge_start + 1):
            discharge_sum = float(discharge_window_sum[td])
            rows.append(
                {
                    "tc": int(tc),
                    "td": int(td),
                    "charge_sum": charge_sum,
                    "discharge_sum": discharge_sum,
                    "price_pred_profit": float(power_abs) * (discharge_sum - charge_sum),
                }
            )
    out = pd.DataFrame(rows)
    if len(out) == 0:
        return out
    out["price_rank"] = out["price_pred_profit"].rank(method="first", ascending=False).astype(int)
    out["charge_low_rank"] = out["charge_sum"].rank(method="first", ascending=True).astype(int)
    out["discharge_high_rank"] = out["discharge_sum"].rank(method="first", ascending=False).astype(int)
    out["rank_combo_score"] = out["charge_low_rank"] + out["discharge_high_rank"]
    std = float(out["price_pred_profit"].std(ddof=0))
    mean = float(out["price_pred_profit"].mean())
    out["spread_zscore"] = 0.0 if std <= 1e-12 else (out["price_pred_profit"] - mean) / std
    return out


def get_multirecall_candidates_by_pred_price(
    prices,
    topk: int,
    points_per_day: int,
    charge_window_size: int,
    discharge_window_size: int,
    power_abs: int,
    recall_methods: list[str] | None = None,
    topk_per_method: int | None = None,
    max_total_candidates: int | None = None,
    extra_price_curves: dict[str, np.ndarray] | None = None,
    extra_curve_topk: int | None = None,
) -> list[dict[str, Any]]:
    """多路召回合法窗口候选。

    默认行为兼容旧版：若只配置 price_spread，则等价于原 top-k predicted profit。
    多路召回可提高候选 recall，避免真正高收益窗口因价格模型局部误差被排除在 top-k 外。
    """
    if recall_methods is None:
        recall_methods = ["price_spread"]
    if topk_per_method is None:
        topk_per_method = topk
    if max_total_candidates is None:
        max_total_candidates = max(topk, int(topk_per_method) * max(1, len(recall_methods)))

    all_df = enumerate_legal_window_records(
        prices=prices,
        points_per_day=points_per_day,
        charge_window_size=charge_window_size,
        discharge_window_size=discharge_window_size,
        power_abs=power_abs,
    )
    if len(all_df) == 0:
        return []
    base_by_key = {(int(r["tc"]), int(r["td"])): r.to_dict() for _, r in all_df.iterrows()}

    selected: dict[tuple[int, int], dict[str, Any]] = {}

    def add_rows(rows: pd.DataFrame, method: str) -> None:
        for _, r in rows.iterrows():
            key = (int(r["tc"]), int(r["td"]))
            if key not in selected:
                selected[key] = r.to_dict()
                selected[key]["recall_sources"] = set()
            selected[key]["recall_sources"].add(method)

    for method in recall_methods:
        if method == "price_spread":
            rows = all_df.sort_values("price_pred_profit", ascending=False).head(int(topk_per_method))
        elif method == "charge_low":
            rows = all_df.sort_values(["charge_sum", "price_pred_profit"], ascending=[True, False]).head(int(topk_per_method))
        elif method == "discharge_high":
            rows = all_df.sort_values(["discharge_sum", "price_pred_profit"], ascending=[False, False]).head(int(topk_per_method))
        elif method == "spread_zscore":
            rows = all_df.sort_values("spread_zscore", ascending=False).head(int(topk_per_method))
        elif method == "rank_combo":
            rows = all_df.sort_values(["rank_combo_score", "price_pred_profit"], ascending=[True, False]).head(int(topk_per_method))
        else:
            raise ValueError(f"未知 window candidate recall method: {method}")
        add_rows(rows, method)

    if extra_price_curves:
        curve_topk = int(extra_curve_topk or topk_per_method or topk)
        for curve_name, curve_values in extra_price_curves.items():
            curve_prices = np.asarray(curve_values, dtype=float)
            if len(curve_prices) != points_per_day or not np.isfinite(curve_prices).all():
                continue
            curve_df = enumerate_legal_window_records(
                prices=curve_prices,
                points_per_day=points_per_day,
                charge_window_size=charge_window_size,
                discharge_window_size=discharge_window_size,
                power_abs=power_abs,
            )
            if len(curve_df) == 0:
                continue
            method = f"aux_{curve_name}"
            for _, r in curve_df.sort_values("price_pred_profit", ascending=False).head(curve_topk).iterrows():
                key = (int(r["tc"]), int(r["td"]))
                base_rec = base_by_key.get(key)
                if base_rec is None:
                    continue
                if key not in selected:
                    selected[key] = dict(base_rec)
                    selected[key]["recall_sources"] = set()
                selected[key]["recall_sources"].add(method)
                selected[key][f"{curve_name}_recall_profit"] = float(r["price_pred_profit"])

    records = list(selected.values())
    all_recall_methods = list(recall_methods)
    if extra_price_curves:
        all_recall_methods.extend(f"aux_{curve_name}" for curve_name in extra_price_curves)

    for rec in records:
        sources = set(rec.pop("recall_sources"))
        rec["recall_source_count"] = int(len(sources))
        for method in all_recall_methods:
            safe_method = str(method).replace(":", "_").replace("/", "_")
            rec[f"recall_from_{safe_method}"] = int(method in sources)

    records.sort(key=lambda x: float(x["price_pred_profit"]), reverse=True)
    return records[: int(max_total_candidates)]


def get_window_curve_cols(df: pd.DataFrame) -> list[str]:
    """用于窗口统计的曲线列。"""
    preferred = [
        "系统负荷预测值",
        "风光总加预测值",
        "联络线预测值",
        "风电预测值",
        "光伏预测值",
        "水电预测值",
        "非市场化机组预测值",
        "net_load_pred",
        "bidding_space_pred",
        "bidding_space_physical_pred",
        "supply_demand_gap",
        "renewable_ratio",
        "风光总加_分项合计_gap_ratio",
        "风光总加_分项不一致_flag",
        "光伏预测值_night_negative_magnitude",
        "风光总加_reconciled_pred",
        "price_profile_blend",
        "price_profile_rank_by_slot",
        "系统负荷预测值_daily_z",
        "风光总加预测值_daily_z",
        "net_load_pred_daily_z",
        "bidding_space_pred_daily_z",
        "bidding_space_physical_pred_daily_z",
        "supply_demand_gap_daily_z",
        "系统负荷预测值_daily_rank_pct",
        "风光总加预测值_daily_rank_pct",
        "net_load_pred_daily_rank_pct",
        "bidding_space_pred_daily_rank_pct",
        "bidding_space_physical_pred_daily_rank_pct",
        "supply_demand_gap_daily_rank_pct",
    ]
    cols = [c for c in preferred if c in df.columns]
    weather_cols = [
        c
        for c in df.columns
        if c.startswith("weather_")
        and c not in cols
        and pd.api.types.is_numeric_dtype(df[c])
    ]
    aux_price_cols = [
        c
        for c in df.columns
        if c.startswith("aux_price_")
        and c not in cols
        and pd.api.types.is_numeric_dtype(df[c])
    ]
    price_regime_cols = [
        c
        for c in df.columns
        if c.startswith("price_regime_")
        and c not in cols
        and pd.api.types.is_numeric_dtype(df[c])
    ]
    return cols + weather_cols + aux_price_cols + price_regime_cols


def build_one_day_candidates(
    day_df: pd.DataFrame,
    pred_prices: np.ndarray,
    datetime_col: str,
    target_col: str | None,
    topk: int,
    points_per_day: int,
    charge_window_size: int,
    discharge_window_size: int,
    power_abs: int,
    recall_methods: list[str] | None = None,
    topk_per_method: int | None = None,
    max_total_candidates: int | None = None,
    window_curve_cols: list[str] | None = None,
    aux_price_recall_cols: list[str] | None = None,
    aux_price_topk_per_curve: int | None = None,
) -> pd.DataFrame:
    day_df = day_df.sort_values(datetime_col).reset_index(drop=True)
    pred_prices = np.asarray(pred_prices, dtype=float)
    if len(day_df) != points_per_day or len(pred_prices) != points_per_day:
        return pd.DataFrame()

    if window_curve_cols is None:
        window_curve_cols = get_window_curve_cols(day_df)

    arrays: dict[str, np.ndarray] = {"pred_price": pred_prices}
    for col in window_curve_cols:
        arrays[col] = day_df[col].values.astype(float)
    aux_price_cols = [col for col in arrays if str(col).startswith("aux_price_")]
    if aux_price_recall_cols:
        allowed_aux = set(aux_price_recall_cols)
        aux_price_cols = [col for col in aux_price_cols if col in allowed_aux]
    extra_price_curves = {col: arrays[col] for col in aux_price_cols}

    candidates = get_multirecall_candidates_by_pred_price(
        prices=pred_prices,
        topk=topk,
        points_per_day=points_per_day,
        charge_window_size=charge_window_size,
        discharge_window_size=discharge_window_size,
        power_abs=power_abs,
        recall_methods=recall_methods,
        topk_per_method=topk_per_method,
        max_total_candidates=max_total_candidates,
        extra_price_curves=extra_price_curves,
        extra_curve_topk=aux_price_topk_per_curve,
    )
    if not candidates:
        return pd.DataFrame()

    best_price_profit = max(float(c["price_pred_profit"]) for c in candidates)
    risk_context_cols = [
        c
        for c in day_df.columns
        if str(c).startswith("risk_") and pd.api.types.is_numeric_dtype(day_df[c])
    ]

    true_price = None
    if target_col is not None and target_col in day_df.columns:
        true_price = day_df[target_col].values.astype(float)

    t0 = pd.to_datetime(day_df[datetime_col].iloc[0])
    aux_price_cols = [col for col in arrays if str(col).startswith("aux_price_")]
    rows = []
    for local_rank, rec in enumerate(candidates, start=1):
        tc = int(rec["tc"])
        td = int(rec["td"])
        price_pred_profit = float(rec["price_pred_profit"])
        row: dict[str, Any] = {
            "date": t0.date(),
            "tc": tc,
            "td": td,
            "candidate_rank_by_price": int(rec.get("price_rank", local_rank)),
            "candidate_rank_in_pool": int(local_rank),
            "gap_slots": int(td - tc),
            "charge_hour": float(tc / 4.0),
            "discharge_hour": float(td / 4.0),
            "dayofweek": int(t0.dayofweek),
            "month": int(t0.month),
            "is_weekend": int(t0.dayofweek >= 5),
            "price_pred_profit": price_pred_profit,
            "price_pred_profit_gap_to_best": float(best_price_profit - price_pred_profit),
            "price_pred_profit_ratio_to_best": float(price_pred_profit / (abs(best_price_profit) + 1e-6)),
            "charge_pred_price_sum": float(rec["charge_sum"]),
            "discharge_pred_price_sum": float(rec["discharge_sum"]),
            "charge_low_rank": int(rec["charge_low_rank"]),
            "discharge_high_rank": int(rec["discharge_high_rank"]),
            "rank_combo_score": float(rec["rank_combo_score"]),
            "spread_zscore": float(rec["spread_zscore"]),
            "recall_source_count": int(rec.get("recall_source_count", 1)),
        }
        for k, v in rec.items():
            if str(k).startswith("recall_from_"):
                row[str(k)] = int(v)

        for col in risk_context_cols:
            row[col] = float(pd.to_numeric(day_df[col], errors="coerce").mean())

        for col, arr in arrays.items():
            cstats = window_stats(arr, tc, charge_window_size)
            dstats = window_stats(arr, td, discharge_window_size)
            for stat_name in ["mean", "std", "min", "max", "sum", "slope"]:
                row[f"charge_{col}_{stat_name}"] = cstats[stat_name]
                row[f"discharge_{col}_{stat_name}"] = dstats[stat_name]
            row[f"diff_{col}_sum"] = dstats["sum"] - cstats["sum"]
            row[f"diff_{col}_mean"] = dstats["mean"] - cstats["mean"]
            row[f"ratio_{col}_mean"] = dstats["mean"] / (abs(cstats["mean"]) + 1e-6)
            if str(col).startswith("aux_price_"):
                aux_profit = float(power_abs) * float(dstats["sum"] - cstats["sum"])
                row[f"{col}_window_profit"] = aux_profit
                row[f"{col}_profit_gap_to_price"] = aux_profit - price_pred_profit
                row[f"{col}_profit_ratio_to_price"] = aux_profit / (abs(price_pred_profit) + 1e-6)
                row[f"{col}_profit_sign_agree"] = int((aux_profit > 0) == (price_pred_profit > 0))

        if true_price is not None:
            charge_sum = true_price[tc : tc + charge_window_size].sum()
            discharge_sum = true_price[td : td + discharge_window_size].sum()
            row["target_profit"] = float(power_abs * (discharge_sum - charge_sum))
        rows.append(row)

    out = pd.DataFrame(rows)
    if len(out) > 0:
        for col in aux_price_cols:
            profit_col = f"{col}_window_profit"
            if profit_col not in out.columns:
                continue
            out[f"{col}_profit_rank"] = out[profit_col].rank(method="first", ascending=False).astype(int)
            out[f"{col}_profit_rank_gap_to_price"] = out[f"{col}_profit_rank"] - out["candidate_rank_by_price"]
            best_aux_profit = float(out[profit_col].max())
            out[f"{col}_profit_gap_to_aux_best"] = best_aux_profit - out[profit_col].astype(float)
            out[f"{col}_profit_ratio_to_aux_best"] = out[profit_col].astype(float) / (abs(best_aux_profit) + 1e-6)
    return out


def build_candidate_dataset(
    frame: pd.DataFrame,
    pred_price: np.ndarray,
    datetime_col: str,
    target_col: str | None,
    topk: int,
    points_per_day: int,
    charge_window_size: int,
    discharge_window_size: int,
    power_abs: int,
    recall_methods: list[str] | None = None,
    topk_per_method: int | None = None,
    max_total_candidates: int | None = None,
    aux_price_recall_cols: list[str] | None = None,
    aux_price_topk_per_curve: int | None = None,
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
        cand = build_one_day_candidates(
            day_df=day_df.drop(columns=["date_tmp"]),
            pred_prices=day_df["__pred_for_candidate__"].values,
            datetime_col=datetime_col,
            target_col=target_col,
            topk=topk,
            points_per_day=points_per_day,
            charge_window_size=charge_window_size,
            discharge_window_size=discharge_window_size,
            power_abs=power_abs,
            recall_methods=recall_methods,
            topk_per_method=topk_per_method,
            max_total_candidates=max_total_candidates,
            window_curve_cols=window_curve_cols,
            aux_price_recall_cols=aux_price_recall_cols,
            aux_price_topk_per_curve=aux_price_topk_per_curve,
        )
        if len(cand) > 0:
            outputs.append(cand)

    if not outputs:
        return pd.DataFrame()
    return pd.concat(outputs, axis=0).reset_index(drop=True)


def get_window_feature_cols(candidate_df: pd.DataFrame) -> list[str]:
    excluded = {"date", "target_profit", "window_pred_profit", "gate_profit_prob", "day_risk_score"}
    return [
        col
        for col in candidate_df.columns
        if col not in excluded
        and not col.startswith("risk_")
        and pd.api.types.is_numeric_dtype(candidate_df[col])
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
                np.nanpercentile(daily_max, [5, 10, 20, 30, 40, 50, 60, 70, 80, 85, 90, 95]),
            ]
        )
    )
    return np.sort(np.maximum(grid[np.isfinite(grid)], 0.0))


def _rank_confidence(values: pd.Series, higher_is_better: bool = True) -> pd.Series:
    """把任意日级信号转成 0-1 置信度分位数。"""
    values = pd.to_numeric(values, errors="coerce")
    if values.notna().sum() <= 1:
        return pd.Series(0.5, index=values.index, dtype=float)
    return values.rank(pct=True, ascending=higher_is_better).fillna(0.5).astype(float)


def add_day_risk_scores(candidate_df: pd.DataFrame, score_col: str = "window_pred_profit") -> pd.DataFrame:
    """为每天附加日级风险/置信度分数。

    这个 gate 解决的问题与 trade_gate 不同：
    - trade_gate 是候选级分类器，判断某个 (tc, td) 窗口是否可能盈利；
    - day_risk_score 是日级信心评分，回答“今天是否应该交易”。

    为什么需要日级信心：
    赛题收益不是逐点 RMSE，而是每天只允许一次完整充放电。如果价格曲线整体
    猜不准，即使某个候选窗口分数很高，也可能高买低卖。此时最优动作往往是
    不交易。日级 risk gate 用验证集搜索一个最低置信度阈值，低于阈值的日子
    整天不交易。

    当前内置的可部署风险信号：
    1. risk_candidate_margin：
       当天最高窗口分数与第二高窗口分数的差距。margin 大表示最优窗口更明确；
       margin 小表示多个窗口难分伯仲，策略对预测误差更敏感。
    2. risk_predicted_profit_strength：
       当天最高窗口分数的相对强度。预测套利空间越弱，越应该谨慎。
    3. risk_price_support：
       rerank 选中的窗口与 price-only 价差收益是否一致。若 rerank 选中窗口的
       price_pred_profit 远低于当天 price-only 最优窗口，说明 rerank 在强行反转
       价格模型排序，过拟合风险更高。
    4. risk_model_disagreement：
       若上游传入该列，表示价格 backbone 组件模型的日级分歧。分歧越大，价格
       曲线越不可靠，置信度越低。
    5. risk_predicted_abs_residual：
       若未来新增残差/误差模型，可传入该列。预测残差越大，置信度越低。
    6. risk_weather_anomaly：
       若候选中存在 weather_*_daily_z 统计，自动计算天气异常强度。极端天气下
       风光出力和价格关系更容易失真，置信度应降低。

    注意：真实测试集没有真实价格，因此不能使用真实残差做 gate。这里所有信号
    都必须是提交日前可得或可由模型预测得到的量。
    """
    if len(candidate_df) == 0 or score_col not in candidate_df.columns:
        return candidate_df

    rows = []
    for date, group in candidate_df.groupby("date", sort=True):
        group = group.copy()
        scores = group[score_col].to_numpy(dtype=float)
        order = np.argsort(scores)[::-1]
        best = group.iloc[int(order[0])]
        best_score = float(scores[order[0]])
        second_score = float(scores[order[1]]) if len(order) > 1 else 0.0
        margin = best_score - second_score
        margin_ratio = margin / (abs(best_score) + 1e-6)

        max_price_profit = float(group["price_pred_profit"].max()) if "price_pred_profit" in group.columns else best_score
        selected_price_profit = float(best.get("price_pred_profit", best_score))
        price_support = selected_price_profit / (abs(max_price_profit) + 1e-6)

        weather_cols = [
            c
            for c in group.columns
            if "weather_" in c and "daily_z" in c and pd.api.types.is_numeric_dtype(group[c])
        ]
        if weather_cols:
            weather_anomaly = float(np.nanmax(np.abs(pd.to_numeric(best[weather_cols], errors="coerce").to_numpy(dtype=float))))
        else:
            weather_anomaly = np.nan

        model_disagreement = float(best["risk_model_disagreement"]) if "risk_model_disagreement" in group.columns else np.nan
        predicted_abs_residual = float(best["risk_predicted_abs_residual"]) if "risk_predicted_abs_residual" in group.columns else np.nan

        rows.append(
            {
                "date": date,
                "risk_candidate_margin": margin,
                "risk_candidate_margin_ratio": margin_ratio,
                "risk_predicted_profit_strength": best_score,
                "risk_price_support": price_support,
                "risk_model_disagreement": model_disagreement,
                "risk_predicted_abs_residual": predicted_abs_residual,
                "risk_weather_anomaly": weather_anomaly,
            }
        )

    daily = pd.DataFrame(rows)
    signals: dict[str, pd.Series] = {
        "margin": _rank_confidence(daily["risk_candidate_margin_ratio"], higher_is_better=True),
        "profit_strength": _rank_confidence(daily["risk_predicted_profit_strength"], higher_is_better=True),
        "price_support": daily["risk_price_support"].clip(lower=0.0, upper=1.0).fillna(0.5),
    }

    if daily["risk_model_disagreement"].notna().any():
        signals["model_disagreement"] = _rank_confidence(daily["risk_model_disagreement"], higher_is_better=False)
    if daily["risk_predicted_abs_residual"].notna().any():
        signals["predicted_residual"] = _rank_confidence(daily["risk_predicted_abs_residual"], higher_is_better=False)
    if daily["risk_weather_anomaly"].notna().any():
        signals["weather_anomaly"] = _rank_confidence(daily["risk_weather_anomaly"], higher_is_better=False)

    weights = {
        "margin": 0.35,
        "profit_strength": 0.25,
        "price_support": 0.20,
        "model_disagreement": 0.10,
        "predicted_residual": 0.10,
        "weather_anomaly": 0.10,
    }
    total_weight = sum(weights[k] for k in signals)
    score = sum(weights[k] * signals[k] for k in signals) / max(total_weight, 1e-6)
    daily["day_risk_score"] = score.clip(lower=0.0, upper=1.0)

    daily_cols = ["date"] + [c for c in daily.columns if c != "date" and c not in candidate_df.columns]
    return pd.merge(candidate_df, daily[daily_cols], on="date", how="left")


def build_day_risk_threshold_grid(candidate_df: pd.DataFrame) -> np.ndarray:
    if "day_risk_score" not in candidate_df.columns:
        return np.array([0.0])
    daily_score = candidate_df.groupby("date")["day_risk_score"].first().dropna().to_numpy(dtype=float)
    if len(daily_score) == 0:
        return np.array([0.0])
    grid = np.unique(
        np.concatenate(
            [
                np.array([0.0]),
                np.nanpercentile(daily_score, [5, 10, 20, 30, 40, 50, 60, 70]),
            ]
        )
    )
    return np.sort(np.clip(grid[np.isfinite(grid)], 0.0, 1.0))


def add_extra_thresholds(grid: np.ndarray, extra_thresholds: list[float] | None = None) -> np.ndarray:
    if extra_thresholds is None:
        extra_thresholds = []
    extra = np.asarray([x for x in extra_thresholds if np.isfinite(x) and x >= 0], dtype=float)
    if len(extra) == 0:
        return np.sort(np.unique(grid))
    return np.sort(np.unique(np.concatenate([grid, extra])))


def evaluate_window_rerank_thresholds(
    candidate_df: pd.DataFrame,
    threshold_grid: np.ndarray,
    gate_prob_col: str | None = None,
    min_gate_probability: float = 0.0,
    day_risk_score_col: str | None = None,
    day_risk_threshold_grid: np.ndarray | None = None,
) -> pd.DataFrame:
    records = []
    use_gate = gate_prob_col is not None and gate_prob_col in candidate_df.columns and min_gate_probability > 0.0
    use_day_risk = day_risk_score_col is not None and day_risk_score_col in candidate_df.columns
    if day_risk_threshold_grid is None or not use_day_risk:
        day_risk_threshold_grid = np.array([0.0])

    for day_risk_th in day_risk_threshold_grid:
        for th in threshold_grid:
            daily_profits = []
            trade_days = 0
            negative_days = 0
            for _, group in candidate_df.groupby("date", sort=True):
                if len(group) == 0:
                    continue
                day_risk_score = float(group[day_risk_score_col].iloc[0]) if use_day_risk else 1.0
                if use_day_risk and day_risk_score < float(day_risk_th):
                    daily_profits.append(0.0)
                    continue
                if use_gate:
                    group = group[group[gate_prob_col] >= min_gate_probability]
                    if len(group) == 0:
                        daily_profits.append(0.0)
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
                        "day_risk_threshold": float(day_risk_th),
                        "mean_daily_profit": float(np.mean(daily_profits)),
                        "total_profit": float(np.sum(daily_profits)),
                        "trade_days": int(trade_days),
                        "negative_profit_days": int(negative_days),
                        "total_days": int(len(daily_profits)),
                    }
                )
    return pd.DataFrame(records).sort_values(["mean_daily_profit", "negative_profit_days"], ascending=[False, True]).reset_index(drop=True)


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
    gate_probability: np.ndarray | None = None,
    min_gate_probability: float = 0.0,
    day_risk_score: np.ndarray | None = None,
    min_day_risk_score: float = 0.0,
) -> pd.DataFrame:
    df_time = test_frame.copy().sort_values(datetime_col).reset_index(drop=True)
    df_time["__pred_price__"] = np.asarray(pred_price, dtype=float)
    df_time["date"] = pd.to_datetime(df_time[datetime_col]).dt.date

    cand = test_candidate_df.copy()
    cand["window_pred_profit"] = np.asarray(window_pred_profit, dtype=float)
    if gate_probability is not None:
        cand["gate_profit_prob"] = np.asarray(gate_probability, dtype=float)
    if day_risk_score is not None:
        cand["day_risk_score"] = np.asarray(day_risk_score, dtype=float)

    outputs = []
    use_gate = gate_probability is not None and min_gate_probability > 0.0
    use_day_risk = day_risk_score is not None and min_day_risk_score > 0.0
    for date, day_df in df_time.groupby("date", sort=True):
        if len(day_df) != points_per_day:
            continue
        day_cand = cand[cand["date"] == date]
        if use_day_risk and len(day_cand) > 0:
            score = float(day_cand["day_risk_score"].iloc[0])
            if score < float(min_day_risk_score):
                day_cand = day_cand.iloc[0:0]
        if use_gate and len(day_cand) > 0:
            day_cand = day_cand[day_cand["gate_profit_prob"] >= min_gate_probability]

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
    """负责 pure window rerank、hybrid residual rerank 和 trade gate 的训练、评估和选择。"""

    def __init__(self, config: Any):
        self.config = config
        self.logger = get_logger(self.__class__.__name__)
        self.strategy_cfg = self._strategy_params()
        self.topk = int(get_config(config, "window_rerank.topk_candidates", 60))
        self.recall_methods = list(get_config(config, "window_rerank.candidate_recall.methods", ["price_spread"]))
        self.topk_per_method = int(get_config(config, "window_rerank.candidate_recall.topk_per_method", self.topk))
        self.max_total_candidates = int(get_config(config, "window_rerank.candidate_recall.max_total_candidates", self.topk))

    def build_candidates(self, frame: pd.DataFrame, pred_price: np.ndarray, datetime_col: str, target_col: str | None) -> pd.DataFrame:
        return build_candidate_dataset(
            frame=frame,
            pred_price=pred_price,
            datetime_col=datetime_col,
            target_col=target_col,
            topk=self.topk,
            points_per_day=int(self.strategy_cfg["points_per_day"]),
            charge_window_size=int(self.strategy_cfg["charge_window_size"]),
            discharge_window_size=int(self.strategy_cfg["discharge_window_size"]),
            power_abs=int(self.strategy_cfg["power_abs"]),
            recall_methods=self.recall_methods,
            topk_per_method=self.topk_per_method,
            max_total_candidates=self.max_total_candidates,
        )

    def fit_select(self, train_candidates: pd.DataFrame, valid_candidates: pd.DataFrame, price_only: PriceCandidateResult) -> WindowSelectionResult:
        if len(train_candidates) == 0 or len(valid_candidates) == 0:
            raise RuntimeError("window candidate 数据为空，请检查日期完整性或候选生成逻辑。")

        feature_cols = get_window_feature_cols(train_candidates)
        X_train, fill_values = prepare_window_matrix(train_candidates, feature_cols)
        X_valid, _ = prepare_window_matrix(valid_candidates, feature_cols, fill_values=fill_values)
        y_train = train_candidates["target_profit"].values.astype(float)

        gate_enabled = bool(get_config(self.config, "trade_gate.enabled", False))
        gate_min_prob = float(get_config(self.config, "trade_gate.min_probability", 0.55))
        day_risk_enabled = bool(get_config(self.config, "risk_control.enabled", True))
        gate_valid_prob: np.ndarray | None = None
        if gate_enabled:
            gate_valid_prob, _ = self.fit_predict_trade_gate_from_matrices(X_train, y_train, X_valid)
            self.logger.info("trade gate 已启用: min_probability=%.3f", gate_min_prob)
        if day_risk_enabled:
            self.logger.info("day risk gate 已启用: 将在验证集搜索日级最低置信度阈值")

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
            if gate_enabled and gate_valid_prob is not None:
                tmp["gate_profit_prob"] = gate_valid_prob
            if day_risk_enabled:
                tmp = add_day_risk_scores(tmp, score_col="window_pred_profit")
            threshold_result = evaluate_window_rerank_thresholds(
                tmp,
                build_window_threshold_grid(tmp),
                gate_prob_col="gate_profit_prob" if gate_enabled else None,
                min_gate_probability=gate_min_prob if gate_enabled else 0.0,
                day_risk_score_col="day_risk_score" if day_risk_enabled else None,
                day_risk_threshold_grid=build_day_risk_threshold_grid(tmp) if day_risk_enabled else None,
            )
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
                used_trade_gate=gate_enabled,
                gate_min_probability=gate_min_prob if gate_enabled else None,
                used_day_risk_gate=day_risk_enabled,
                day_risk_threshold=float(best_row.get("day_risk_threshold", 0.0)) if day_risk_enabled else None,
            )
            pure_results.append(result)
            self.logger.info("  -> val_profit=%.6f, best_th=%.2f", result.mean_daily_profit, result.best_threshold)

        enable_hybrid = bool(get_config(self.config, "window_rerank.enable_hybrid_residual", True))
        if enable_hybrid:
            residual_target = train_candidates["target_profit"].values.astype(float) - train_candidates["price_pred_profit"].values.astype(float)
            alpha_grid = list(get_config(
                self.config,
                "window_rerank.residual_alpha_grid",
                [0.0, 0.01, 0.02, 0.03, 0.05, 0.08, 0.10, 0.15, 0.20, 0.30, 0.50, 0.80, 1.00],
            ))

            for model_cfg in getattr(self.config, "window_models", []):
                if not getattr(model_cfg, "enabled", False):
                    continue
                params = namespace_to_dict(getattr(model_cfg, "params", {})) or {}
                self.logger.info("训练 hybrid residual 模型: %s", model_cfg.name)
                model = ModelRegistry.create(model_cfg.class_key, f"hybrid_residual_{model_cfg.name}", params=params)
                model.fit(X_train, pd.Series(residual_target))
                residual_pred = np.asarray(model.predict(X_valid), dtype=float)
                residual_pred = self.clip_residual_prediction(residual_pred, train_candidates)
                trained_hybrid_models[model_cfg.name] = model

                for alpha in alpha_grid:
                    tmp = valid_candidates.copy()
                    tmp["window_pred_profit"] = tmp["price_pred_profit"].values.astype(float) + float(alpha) * residual_pred
                    if gate_enabled and gate_valid_prob is not None:
                        tmp["gate_profit_prob"] = gate_valid_prob
                    if day_risk_enabled:
                        tmp = add_day_risk_scores(tmp, score_col="window_pred_profit")
                    grid = add_extra_thresholds(build_window_threshold_grid(tmp), [price_only.best_threshold])
                    threshold_result = evaluate_window_rerank_thresholds(
                        tmp,
                        grid,
                        gate_prob_col="gate_profit_prob" if gate_enabled else None,
                        min_gate_probability=gate_min_prob if gate_enabled else 0.0,
                        day_risk_score_col="day_risk_score" if day_risk_enabled else None,
                        day_risk_threshold_grid=build_day_risk_threshold_grid(tmp) if day_risk_enabled else None,
                    )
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
                            used_trade_gate=gate_enabled,
                            gate_min_probability=gate_min_prob if gate_enabled else None,
                            used_day_risk_gate=day_risk_enabled,
                            day_risk_threshold=float(best_row.get("day_risk_threshold", 0.0)) if day_risk_enabled else None,
                        )
                    )

        pure_results = sorted(pure_results, key=lambda r: (r.mean_daily_profit, -r.negative_profit_days), reverse=True)
        hybrid_results = sorted(hybrid_results, key=lambda r: (r.mean_daily_profit, -r.negative_profit_days), reverse=True)
        best_window = pure_results[0] if pure_results else None
        best_hybrid = hybrid_results[0] if hybrid_results else None
        final_mode, final_score = self._choose_final_mode(price_only, best_window, best_hybrid)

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
            trade_gate_enabled=gate_enabled,
        )

    def _choose_final_mode(
        self,
        price_only: PriceCandidateResult,
        best_window: WindowRerankResult | None,
        best_hybrid: WindowRerankResult | None,
    ) -> tuple[str, float]:
        """选择最终提交模式。

        `window_rerank` 和 `hybrid_residual` 的自由度明显高于 price-only：
        它们在同一条价格预测曲线上额外学习“哪个窗口更赚钱”，有效样本数接近
        日期数而不是候选窗口行数。因此验证集上的小幅领先很容易来自候选相关性、
        单月噪声或 residual 过拟合。这里对复杂策略使用更严格的准入门槛：

        - 收益必须同时满足绝对提升和相对提升；
        - 负收益日不能超过 price-only 的容忍增量；
        - 交易天数不能无约束增加，否则“多交易”可能只是把验证集噪声当成机会。

        配置上可以用 `*_by_mode` 为 hybrid 设置比 pure rerank 更高的门槛。
        """
        final_mode_cfg = str(get_config(self.config, "profit_pipeline.final_mode", "auto"))
        candidates: dict[str, tuple[float, int, int]] = {
            "price_only": (
                price_only.mean_daily_profit,
                price_only.negative_profit_days,
                price_only.trade_days,
            )
        }
        if best_window is not None:
            candidates["window_rerank"] = (
                best_window.mean_daily_profit,
                best_window.negative_profit_days,
                best_window.trade_days,
            )
        if best_hybrid is not None:
            candidates["hybrid_residual"] = (
                best_hybrid.mean_daily_profit,
                best_hybrid.negative_profit_days,
                best_hybrid.trade_days,
            )

        if final_mode_cfg != "auto":
            if final_mode_cfg not in candidates:
                raise ValueError(f"final_mode={final_mode_cfg} 不可用。当前可选: {sorted(candidates)}")
            return final_mode_cfg, candidates[final_mode_cfg][0]

        conservative = bool(get_config(self.config, "profit_pipeline.final_selection.conservative_enabled", True))
        if not conservative:
            mode, (score, _, _) = max(candidates.items(), key=lambda x: x[1][0])
            return mode, score

        min_abs = float(get_config(self.config, "profit_pipeline.final_selection.min_improvement_abs", 0.0))
        min_ratio = float(get_config(self.config, "profit_pipeline.final_selection.min_improvement_ratio", 0.0))
        min_abs_by_mode = namespace_to_dict(get_config(self.config, "profit_pipeline.final_selection.min_improvement_abs_by_mode", {})) or {}
        min_ratio_by_mode = namespace_to_dict(get_config(self.config, "profit_pipeline.final_selection.min_improvement_ratio_by_mode", {})) or {}
        max_neg_inc = int(get_config(self.config, "profit_pipeline.final_selection.max_negative_day_increase", 0))
        max_neg_inc_by_mode = namespace_to_dict(get_config(self.config, "profit_pipeline.final_selection.max_negative_day_increase_by_mode", {})) or {}
        max_trade_inc = int(get_config(self.config, "profit_pipeline.final_selection.max_trade_day_increase", 0))
        max_trade_inc_by_mode = namespace_to_dict(get_config(self.config, "profit_pipeline.final_selection.max_trade_day_increase_by_mode", {})) or {}
        base_score = price_only.mean_daily_profit
        base_neg = price_only.negative_profit_days
        base_trade_days = price_only.trade_days

        eligible: dict[str, tuple[float, int, int]] = {"price_only": (base_score, base_neg, base_trade_days)}
        for mode in ["window_rerank", "hybrid_residual"]:
            if mode not in candidates:
                continue
            score, neg, trade_days = candidates[mode]
            required_abs = float(min_abs_by_mode.get(mode, min_abs))
            required_ratio = float(min_ratio_by_mode.get(mode, min_ratio))
            allowed_neg_inc = int(max_neg_inc_by_mode.get(mode, max_neg_inc))
            allowed_trade_inc = int(max_trade_inc_by_mode.get(mode, max_trade_inc))

            pass_abs = score >= base_score + required_abs
            pass_ratio = score >= base_score * (1.0 + required_ratio)
            pass_neg = neg <= base_neg + allowed_neg_inc
            pass_trade = trade_days <= base_trade_days + allowed_trade_inc
            if pass_abs and pass_ratio and pass_neg and pass_trade:
                eligible[mode] = (score, neg, trade_days)
            else:
                self.logger.info(
                    "保守 final selection 拒绝 %s: score=%.4f, base=%.4f, "
                    "required_abs=%.4f, required_ratio=%.4f, neg=%s, base_neg=%s, "
                    "trade_days=%s, base_trade_days=%s",
                    mode,
                    score,
                    base_score,
                    required_abs,
                    required_ratio,
                    neg,
                    base_neg,
                    trade_days,
                    base_trade_days,
                )
        mode, (score, _, _) = max(eligible.items(), key=lambda x: x[1][0])
        return mode, score

    def fit_predict_trade_gate_from_matrices(self, X_train: pd.DataFrame, target_profit: np.ndarray, X_valid: pd.DataFrame) -> tuple[np.ndarray, Any | None]:
        """训练候选级 trade gate，并返回验证/测试候选盈利概率。"""
        profit_floor = float(get_config(self.config, "trade_gate.positive_profit_floor", 0.0))
        y_gate = (np.asarray(target_profit, dtype=float) > profit_floor).astype(int)
        if len(np.unique(y_gate)) < 2:
            # 若训练折只有一个类别，分类器无意义；返回全通过概率。
            return np.ones(len(X_valid), dtype=float), None

        model_type = str(get_config(self.config, "trade_gate.model_type", "extra_trees"))
        params = namespace_to_dict(get_config(self.config, "trade_gate.params", {})) or {}
        if model_type == "extra_trees":
            from sklearn.ensemble import ExtraTreesClassifier
            default = {"n_estimators": 300, "min_samples_leaf": 3, "max_features": 0.85, "random_state": 42, "n_jobs": -1}
            default.update(params)
            clf = ExtraTreesClassifier(**default)
        elif model_type == "gradient_boosting":
            from sklearn.ensemble import GradientBoostingClassifier
            default = {"n_estimators": 120, "learning_rate": 0.04, "max_depth": 3, "random_state": 42}
            default.update(params)
            clf = GradientBoostingClassifier(**default)
        else:
            raise ValueError(f"未知 trade_gate.model_type: {model_type}")
        clf.fit(X_train, y_gate)
        return self._predict_gate_probability(clf, X_valid), clf

    def refit_predict_trade_gate(self, train_candidates: pd.DataFrame, test_candidates: pd.DataFrame, feature_cols: list[str]) -> tuple[np.ndarray, Any | None]:
        """全量重训 trade gate，并预测测试候选盈利概率。"""
        X_train, fill_values = prepare_window_matrix(train_candidates, feature_cols)
        X_test, _ = prepare_window_matrix(test_candidates, feature_cols, fill_values=fill_values)
        target_profit = train_candidates["target_profit"].values.astype(float)
        return self.fit_predict_trade_gate_from_matrices(X_train, target_profit, X_test)

    @staticmethod
    def _predict_gate_probability(clf: Any, X: pd.DataFrame) -> np.ndarray:
        if clf is None:
            return np.ones(len(X), dtype=float)
        if hasattr(clf, "predict_proba"):
            proba = clf.predict_proba(X)
            if proba.shape[1] == 1:
                return np.ones(len(X), dtype=float) if int(clf.classes_[0]) == 1 else np.zeros(len(X), dtype=float)
            positive_index = list(clf.classes_).index(1)
            return proba[:, positive_index].astype(float)
        return np.asarray(clf.predict(X), dtype=float)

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
            y_train = train_candidates["target_profit"].values.astype(float) - train_candidates["price_pred_profit"].values.astype(float)
        else:
            raise ValueError(f"未知 window 训练目标: {target_mode}")

        model.fit(X_train, pd.Series(y_train))
        pred = np.asarray(model.predict(X_test), dtype=float)
        if target_mode == "residual_profit":
            pred = self.clip_residual_prediction(pred, train_candidates)
        return pred, model

    def clip_residual_prediction(self, residual_pred: np.ndarray, train_candidates: pd.DataFrame) -> np.ndarray:
        """对 residual 预测做分位数裁剪，降低 window residual 过拟合导致的极端分数。"""
        enabled = bool(get_config(self.config, "window_rerank.residual_clip.enabled", True))
        if not enabled:
            return np.asarray(residual_pred, dtype=float)
        qs = list(get_config(self.config, "window_rerank.residual_clip.quantiles", [0.01, 0.99]))
        if len(qs) != 2:
            return np.asarray(residual_pred, dtype=float)
        residual_target = train_candidates["target_profit"].values.astype(float) - train_candidates["price_pred_profit"].values.astype(float)
        lo, hi = np.nanquantile(residual_target, [float(qs[0]), float(qs[1])])
        return np.clip(np.asarray(residual_pred, dtype=float), lo, hi)

    def make_submission(
        self,
        test_frame: pd.DataFrame,
        test_candidates: pd.DataFrame,
        window_score: np.ndarray,
        threshold: float,
        pred_price: np.ndarray,
        datetime_col: str,
        gate_probability: np.ndarray | None = None,
        day_risk_threshold: float | None = None,
    ) -> pd.DataFrame:
        gate_enabled = bool(get_config(self.config, "trade_gate.enabled", False)) and gate_probability is not None
        gate_min_prob = float(get_config(self.config, "trade_gate.min_probability", 0.55)) if gate_enabled else 0.0
        day_risk_enabled = bool(get_config(self.config, "risk_control.enabled", True))
        day_risk_score = None
        min_day_risk_score = 0.0
        if day_risk_enabled and day_risk_threshold is not None:
            scored = add_day_risk_scores(
                test_candidates.assign(window_pred_profit=np.asarray(window_score, dtype=float)),
                score_col="window_pred_profit",
            )
            day_risk_score = scored["day_risk_score"].to_numpy(dtype=float)
            min_day_risk_score = float(day_risk_threshold)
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
            gate_probability=gate_probability if gate_enabled else None,
            min_gate_probability=gate_min_prob,
            day_risk_score=day_risk_score,
            min_day_risk_score=min_day_risk_score,
        )

    def _strategy_params(self) -> dict[str, Any]:
        params = namespace_to_dict(get_config(self.config, "backtest.strategy_params", {})) or {}
        return {
            "points_per_day": int(params.get("points_per_day", 96)),
            "charge_window_size": int(params.get("charge_window_size", 8)),
            "discharge_window_size": int(params.get("discharge_window_size", 8)),
            "power_abs": int(params.get("power_abs", 1000)),
        }
