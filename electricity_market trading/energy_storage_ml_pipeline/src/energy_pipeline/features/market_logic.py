"""
v4.1 市场逻辑特征模块。

核心目标：
1. 将电价形成逻辑显式编码为特征；
2. 使用测试集也会提供的预测边界条件列；
3. 不使用任何“实际值”字段，避免数据泄漏；
4. 为后续 v4.2 NWP 和 v4.3 候选窗口策略提供稳定的市场状态变量。

核心公式：
    bidding_space =
        系统负荷预测值
        - 风光总加预测值
        - 水电预测值
        + 联络线预测值
        - 非市场化机组预测值
"""

from __future__ import annotations

import numpy as np
import pandas as pd


REQUIRED_PREDICTION_COLS = [
    "系统负荷预测值",
    "风光总加预测值",
    "联络线预测值",
    "风电预测值",
    "光伏预测值",
    "水电预测值",
    "非市场化机组预测值",
]


MARKET_LOGIC_FEATURE_COLS = [
    "bidding_space",
    "bidding_space_ratio",
    "zero_marginal_supply",
    "zero_marginal_ratio",
    "thermal_need_ratio",
    "renewable_surplus_score",
    "renewable_surplus_ratio",
    "tie_pressure_ratio",
    "hydro_zero_marginal_ratio",
    "non_market_zero_marginal_ratio",
    "wind_solar_zero_marginal_ratio",
    "bidding_space_minus_net_load",
    "bidding_space_minus_supply_gap",
    "wind_pv_consistency_gap_v4",
]


MARKET_LOGIC_CONTEXT_COLS = [
    "bidding_space",
    "bidding_space_ratio",
    "zero_marginal_ratio",
    "thermal_need_ratio",
    "renewable_surplus_score",
]


MARKET_LOGIC_RANK_COLS = [
    "bidding_space",
    "bidding_space_ratio",
    "zero_marginal_ratio",
    "thermal_need_ratio",
    "renewable_surplus_score",
]


MARKET_LOGIC_INTERACTION_COLS = [
    "bidding_space_x_slot_sin",
    "bidding_space_x_slot_cos",
    "thermal_need_x_is_peak_hour",
    "zero_marginal_x_slot_sin",
    "zero_marginal_x_slot_cos",
    "renewable_surplus_x_is_peak_hour",
]


def validate_market_logic_inputs(df: pd.DataFrame) -> None:
    """
    检查 v4.1 市场逻辑特征所需的预测列是否存在。

    注意：
    这里只允许使用预测边界条件列，不使用任何“实际值”列。
    """
    missing = [col for col in REQUIRED_PREDICTION_COLS if col not in df.columns]
    if missing:
        raise KeyError(f"v4.1 市场逻辑特征缺少必要预测列: {missing}")

    actual_cols = [col for col in df.columns if "实际值" in col]
    # 这里不直接报错，因为训练原始表中可能确实有实际值列。
    # 真正进入模型矩阵的特征列仍由 FeatureEngineer.get_model_features() 白名单控制。
    # 该函数只负责提醒调用者：不要把这些列加入特征白名单。
    if actual_cols:
        pass


def safe_divide(numerator, denominator, eps: float = 1e-6):
    return numerator / (np.abs(denominator) + eps)


def add_market_logic_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    新增 v4.1 市场逻辑特征。

    特征解释：
    - bidding_space: 需要由市场化高边际成本机组竞争满足的发电空间；
    - zero_marginal_supply: 风光、水电、非市场化机组形成的低边际成本/固定供给；
    - thermal_need_ratio: 火电/市场化机组需求压力；
    - renewable_surplus_score: 低边际成本供给相对负荷的过剩程度。
    """
    validate_market_logic_inputs(df)

    out = df.copy()
    eps = 1e-6

    load = out["系统负荷预测值"].astype(float)
    wind_solar = out["风光总加预测值"].astype(float)
    tie = out["联络线预测值"].astype(float)
    wind = out["风电预测值"].astype(float)
    pv = out["光伏预测值"].astype(float)
    hydro = out["水电预测值"].astype(float)
    non_market = out["非市场化机组预测值"].astype(float)

    # 竞价空间：v4.1 核心市场逻辑特征
    out["bidding_space"] = load - wind_solar - hydro + tie - non_market

    # 低边际成本 / 固定供给
    out["zero_marginal_supply"] = wind_solar + hydro + non_market

    # 比例类特征
    out["bidding_space_ratio"] = safe_divide(out["bidding_space"], load, eps)
    out["zero_marginal_ratio"] = safe_divide(out["zero_marginal_supply"], load, eps)
    out["thermal_need_ratio"] = safe_divide(out["bidding_space"], load, eps)

    # 风光 / 水电 / 非市场化机组占负荷比例
    out["wind_solar_zero_marginal_ratio"] = safe_divide(wind_solar, load, eps)
    out["hydro_zero_marginal_ratio"] = safe_divide(hydro, load, eps)
    out["non_market_zero_marginal_ratio"] = safe_divide(non_market, load, eps)

    # 联络线压力：按照用户推导，联络线预测值作为竞价空间正向项
    out["tie_pressure_ratio"] = safe_divide(tie, load, eps)

    # 低边际成本供给相对负荷的过剩程度
    out["renewable_surplus_score"] = out["zero_marginal_supply"] - load
    out["renewable_surplus_ratio"] = safe_divide(out["renewable_surplus_score"], load, eps)

    # 与旧特征的差异，用于让模型自己判断旧 gap 和新 bidding_space 的关系
    if "net_load_pred" in out.columns:
        out["bidding_space_minus_net_load"] = out["bidding_space"] - out["net_load_pred"]
    else:
        out["bidding_space_minus_net_load"] = 0.0

    if "supply_demand_gap" in out.columns:
        out["bidding_space_minus_supply_gap"] = out["bidding_space"] - out["supply_demand_gap"]
    else:
        out["bidding_space_minus_supply_gap"] = 0.0

    # 风光总加与风电 + 光伏之间的一致性检查
    out["wind_pv_consistency_gap_v4"] = wind_solar - wind - pv

    return out


def get_market_logic_feature_cols() -> list[str]:
    return list(MARKET_LOGIC_FEATURE_COLS)


def get_market_logic_context_cols() -> list[str]:
    return list(MARKET_LOGIC_CONTEXT_COLS)


def get_market_logic_rank_cols() -> list[str]:
    return list(MARKET_LOGIC_RANK_COLS)


def get_market_logic_interaction_cols() -> list[str]:
    return list(MARKET_LOGIC_INTERACTION_COLS)


def summarize_market_logic_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    输出 v4.1 市场逻辑特征诊断摘要。

    用途：
    - 检查缺失率；
    - 检查极值是否异常；
    - 在终端和报告中判断新特征是否构造成功。
    """
    cols = [col for col in MARKET_LOGIC_FEATURE_COLS if col in df.columns]
    records = []

    for col in cols:
        s = pd.to_numeric(df[col], errors="coerce")
        records.append(
            {
                "feature": col,
                "missing_ratio": float(s.isna().mean()),
                "mean": float(s.mean()) if s.notna().any() else np.nan,
                "std": float(s.std(ddof=0)) if s.notna().any() else np.nan,
                "min": float(s.min()) if s.notna().any() else np.nan,
                "p05": float(s.quantile(0.05)) if s.notna().any() else np.nan,
                "p50": float(s.quantile(0.50)) if s.notna().any() else np.nan,
                "p95": float(s.quantile(0.95)) if s.notna().any() else np.nan,
                "max": float(s.max()) if s.notna().any() else np.nan,
            }
        )

    return pd.DataFrame(records)