"""
特征工程模块。

职责：
- 构造竞赛安全特征；
- 只使用测试集也会提供的预测边界条件列；
- 构造时间周期特征、电力系统供需特征、日内上下文特征、价格画像特征；
- 显式返回模型特征列，避免把训练集中的“实际值”列误加入模型；
- 生成训练/验证/测试所需的模型矩阵。

与其他模块的联动：
- DataPipeline 先调用 build_basic_features()；
- Splitter 完整日期切分之后，再调用 fit_price_profile() 和 apply_price_profile()；
- Trainer 使用 prepare_matrix() 输出的 X_train/y_train；
- 测试集推理复用全量训练集得到的 profile 和 fill_values。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..features.market_logic import (
    add_market_logic_features,
    get_market_logic_context_cols,
    get_market_logic_feature_cols,
    get_market_logic_interaction_cols,
    get_market_logic_rank_cols,
)

MINIMAL_TIME_COLS = [
    "hour",
    "minute",
    "dayofweek",
    "month",
    "day",
    "is_weekend",
    "slot",
    "slot_sin",
    "slot_cos",
    "dow_sin",
    "dow_cos",
    "month_sin",
    "month_cos",
    "is_morning_peak",
    "is_evening_peak",
    "is_peak_hour",
]

CORE_MARKET_COLS = [
    "bidding_space",
    "bidding_space_ratio",
    "zero_marginal_supply",
    "zero_marginal_ratio",
    "thermal_need_ratio",
    "renewable_surplus_score",
    "renewable_surplus_ratio",
    "tie_pressure_ratio",
]

D_RANK_BASE_COLS = [
    "bidding_space",
    "thermal_need_ratio",
    "zero_marginal_ratio",
]

RANK_SUFFIXES = [
    "daily_rank_pct",
    "is_daily_top8",
    "is_daily_bottom8",
]


class FeatureEngineer:
    def __init__(self, config, nwp_builder=None):
        self.config = config
        self.nwp_builder = nwp_builder
        
    # =========================
    # v4.1 feature flags
    # =========================
    def _feature_flag(self, name: str, default: bool = True) -> bool:
        """
        从 config.feature_flags 读取特征开关。

        如果 config.yaml 里暂时没有 feature_flags，则使用 default。
        这样可以保证旧配置文件仍然能运行。
        """
        feature_flags = getattr(self.config, "feature_flags", None)
        if feature_flags is None:
            return default
        return bool(getattr(feature_flags, name, default))

    def _use_market_logic_features(self) -> bool:
        return self._feature_flag("use_market_logic_features", True)

    def _use_market_logic_context_features(self) -> bool:
        return self._feature_flag("use_market_logic_context_features", True)

    def _use_market_logic_rank_features(self) -> bool:
        return self._feature_flag("use_market_logic_rank_features", True)

    def _use_market_logic_interactions(self) -> bool:
        return self._feature_flag("use_market_logic_interactions", True)

    def _get_feature_set_name(self) -> str:
        feature_set_name = getattr(getattr(self.config, "profit_pipeline", None), "feature_set_name", "full")
        return str(feature_set_name or "full")

    @staticmethod
    def _dedupe_keep_order(cols: list[str]) -> list[str]:
        seen = set()
        output = []
        for col in cols:
            if col not in seen:
                seen.add(col)
                output.append(col)
        return output

    @staticmethod
    def _make_rank_feature_cols(base_cols: list[str]) -> list[str]:
        return [f"{col}_{suffix}" for col in base_cols for suffix in RANK_SUFFIXES]

    def _get_nwp_slot_feature_cols_from_available(self, available_cols: list[str]) -> list[str]:
        nwp_cfg = getattr(self.config, "nwp", None)
        nwp_enabled = bool(getattr(nwp_cfg, "enabled", False)) if nwp_cfg is not None else False
        if not nwp_enabled:
            return []

        available = set(available_cols)
        cfg_cols = list(getattr(self.config.competition_features, "nwp_slot_feature_cols", []))
        nwp_cols = [col for col in cfg_cols if col in available]
        if "nwp_missing_flag" in available:
            nwp_cols.append("nwp_missing_flag")
        return self._dedupe_keep_order(nwp_cols)

    def get_feature_set_columns(
        self,
        available_cols: list[str],
        feature_set_name: str | None = None,
    ) -> list[str]:
        """按配置返回正式 pipeline 可用的特征 preset。"""
        feature_set_name = str(feature_set_name or self._get_feature_set_name())
        available = set(available_cols)
        raw_cols = [col for col in list(self.config.competition_features.raw_feature_cols) if col in available]
        time_cols = [col for col in MINIMAL_TIME_COLS if col in available]
        core_cols = [col for col in CORE_MARKET_COLS if col in available]
        rank_cols = [
            col for col in self._make_rank_feature_cols(D_RANK_BASE_COLS) if col in available
        ]
        nwp_cols = self._get_nwp_slot_feature_cols_from_available(available_cols)
        compact_include_nwp = bool(
            getattr(getattr(self.config, "profit_pipeline", None), "compact_include_nwp_when_enabled", True)
        )
        compact_tail_cols = nwp_cols if compact_include_nwp else []

        presets = {
            "full": list(available_cols),
            "A_raw_forecast": raw_cols,
            "B_raw_time": raw_cols + time_cols + compact_tail_cols,
            "C_market_core_compact": raw_cols + time_cols + core_cols + compact_tail_cols,
            "D_rank_compact_40": raw_cols + time_cols + core_cols + rank_cols + compact_tail_cols,
            "D_market_rank_compact": raw_cols + time_cols + core_cols + rank_cols + compact_tail_cols,
        }

        if feature_set_name not in presets:
            valid = ", ".join(sorted(presets))
            raise ValueError(f"未知 feature_set_name: {feature_set_name}。可选: {valid}")

        return self._dedupe_keep_order(presets[feature_set_name])

    # =========================
    # 主特征构造入口
    # =========================
    def build_basic_features(self, df: pd.DataFrame) -> pd.DataFrame:
        output = df.copy()
        output = self.add_time_features(output)
        output = self.add_power_system_features(output)

        # v4.1: 在基础电力系统特征之后，加入市场逻辑特征。
        # 原因：
        # - market_logic 会复用 net_load_pred / supply_demand_gap 等旧特征；
        # - 后续 intraday context / rank / interaction 会继续基于 market_logic 特征派生。
        if self._use_market_logic_features():
            output = add_market_logic_features(output)

        output = self.add_intraday_context_features(output)
        output = self.add_intraday_rank_features(output)
        output = self.add_interaction_features(output)
        return output

    # =========================
    # 时间特征
    # =========================
    def add_time_features(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        datetime_col = self.config.data.datetime_col

        df[datetime_col] = pd.to_datetime(df[datetime_col])

        df["hour"] = df[datetime_col].dt.hour
        df["minute"] = df[datetime_col].dt.minute
        df["dayofweek"] = df[datetime_col].dt.dayofweek
        df["month"] = df[datetime_col].dt.month
        df["day"] = df[datetime_col].dt.day
        df["is_weekend"] = (df["dayofweek"] >= 5).astype(int)

        # 15 分钟分辨率下，一天 96 个点。
        df["slot"] = df["hour"] * 4 + df["minute"] // 15

        df["slot_sin"] = np.sin(2 * np.pi * df["slot"] / 96)
        df["slot_cos"] = np.cos(2 * np.pi * df["slot"] / 96)
        df["dow_sin"] = np.sin(2 * np.pi * df["dayofweek"] / 7)
        df["dow_cos"] = np.cos(2 * np.pi * df["dayofweek"] / 7)
        df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
        df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)

        # 简单峰段标记，后续可根据赛题业务规则进一步细化。
        df["is_morning_peak"] = df["hour"].between(7, 10).astype(int)
        df["is_evening_peak"] = df["hour"].between(17, 21).astype(int)
        df["is_peak_hour"] = ((df["is_morning_peak"] == 1) | (df["is_evening_peak"] == 1)).astype(int)

        return df

    # =========================
    # 电力系统供需结构特征
    # =========================
    def add_power_system_features(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        eps = 1e-6

        load = df["系统负荷预测值"]
        wind_solar = df["风光总加预测值"]
        tie = df["联络线预测值"]
        wind = df["风电预测值"]
        pv = df["光伏预测值"]
        hydro = df["水电预测值"]
        non_market = df["非市场化机组预测值"]

        df["net_load_pred"] = load - wind_solar
        df["supply_pred"] = wind + pv + hydro + non_market + tie
        df["supply_demand_gap"] = load - df["supply_pred"]

        df["renewable_ratio"] = wind_solar / (np.abs(load) + eps)
        df["wind_ratio_in_renewable"] = wind / (np.abs(wind_solar) + eps)
        df["pv_ratio_in_renewable"] = pv / (np.abs(wind_solar) + eps)

        df["tie_load_ratio"] = tie / (np.abs(load) + eps)
        df["hydro_load_ratio"] = hydro / (np.abs(load) + eps)
        df["non_market_load_ratio"] = non_market / (np.abs(load) + eps)

        df["wind_pv_consistency_gap"] = wind_solar - wind - pv

        return df

    # =========================
    # 日内上下文特征
    # =========================
    def add_intraday_context_features(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        datetime_col = self.config.data.datetime_col
        df["date_tmp"] = pd.to_datetime(df[datetime_col]).dt.date

        context_cols = [
            "系统负荷预测值",
            "风光总加预测值",
            "风电预测值",
            "光伏预测值",
            "net_load_pred",
            "supply_demand_gap",
        ]

        # v4.1: 对竞价空间、火电需求压力、新能源过剩程度做日内上下文统计。
        # 这些变量真正决定套利窗口的相对位置，因此必须做 daily_z / rank / diff。
        if self._use_market_logic_features() and self._use_market_logic_context_features():
            context_cols.extend(
                [col for col in get_market_logic_context_cols() if col in df.columns]
            )

        for col in context_cols:
            daily_mean = df.groupby("date_tmp")[col].transform("mean")
            daily_std = df.groupby("date_tmp")[col].transform("std").replace(0, np.nan)
            daily_min = df.groupby("date_tmp")[col].transform("min")
            daily_max = df.groupby("date_tmp")[col].transform("max")

            df[f"{col}_daily_mean"] = daily_mean
            df[f"{col}_daily_z"] = (df[col] - daily_mean) / (daily_std + 1e-6)
            df[f"{col}_daily_range_pos"] = (df[col] - daily_min) / (daily_max - daily_min + 1e-6)

            df[f"{col}_diff1"] = df.groupby("date_tmp")[col].diff(1).fillna(0)
            df[f"{col}_diff4"] = df.groupby("date_tmp")[col].diff(4).fillna(0)
            df[f"{col}_diff8"] = df.groupby("date_tmp")[col].diff(8).fillna(0)
            df[f"{col}_diff16"] = df.groupby("date_tmp")[col].diff(16).fillna(0)

        df = df.drop(columns=["date_tmp"])
        return df

    # =========================
    # 日内 rank / top-bottom 特征
    # =========================
    def add_intraday_rank_features(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        datetime_col = self.config.data.datetime_col
        df["date_tmp"] = pd.to_datetime(df[datetime_col]).dt.date

        rank_cols = [
            "系统负荷预测值",
            "风光总加预测值",
            "net_load_pred",
            "supply_demand_gap",
            "renewable_ratio",
        ]

        # v4.1: 新增市场逻辑变量的日内排序。
        # 例如：
        # - bidding_space 当日最低窗口更可能适合充电；
        # - bidding_space 当日最高窗口更可能适合放电；
        # - zero_marginal_ratio 高时更可能出现低价/负价。
        if self._use_market_logic_features() and self._use_market_logic_rank_features():
            rank_cols.extend(
                [col for col in get_market_logic_rank_cols() if col in df.columns]
            )

        for col in rank_cols:
            df[f"{col}_daily_rank_pct"] = df.groupby("date_tmp")[col].rank(pct=True)

            daily_rank_desc = df.groupby("date_tmp")[col].rank(method="first", ascending=False)
            daily_rank_asc = df.groupby("date_tmp")[col].rank(method="first", ascending=True)

            df[f"{col}_is_daily_top8"] = (daily_rank_desc <= 8).astype(int)
            df[f"{col}_is_daily_bottom8"] = (daily_rank_asc <= 8).astype(int)

        df = df.drop(columns=["date_tmp"])
        return df

    # =========================
    # 交互特征
    # =========================
    def add_interaction_features(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()

        df["net_load_x_slot_sin"] = df["net_load_pred"] * df["slot_sin"]
        df["net_load_x_slot_cos"] = df["net_load_pred"] * df["slot_cos"]
        df["renewable_ratio_x_slot_sin"] = df["renewable_ratio"] * df["slot_sin"]
        df["renewable_ratio_x_slot_cos"] = df["renewable_ratio"] * df["slot_cos"]
        df["supply_gap_x_is_peak_hour"] = df["supply_demand_gap"] * df["is_peak_hour"]

        # v4.1: 市场逻辑特征与日内时段/峰段的交互。
        # 电价不是只由供需压力决定，也强烈依赖“同样的供需压力发生在一天中的哪个时段”。
        if self._use_market_logic_features() and self._use_market_logic_interactions():
            if "bidding_space" in df.columns:
                df["bidding_space_x_slot_sin"] = df["bidding_space"] * df["slot_sin"]
                df["bidding_space_x_slot_cos"] = df["bidding_space"] * df["slot_cos"]

            if "thermal_need_ratio" in df.columns:
                df["thermal_need_x_is_peak_hour"] = df["thermal_need_ratio"] * df["is_peak_hour"]

            if "zero_marginal_ratio" in df.columns:
                df["zero_marginal_x_slot_sin"] = df["zero_marginal_ratio"] * df["slot_sin"]
                df["zero_marginal_x_slot_cos"] = df["zero_marginal_ratio"] * df["slot_cos"]

            if "renewable_surplus_score" in df.columns:
                df["renewable_surplus_x_is_peak_hour"] = (
                    df["renewable_surplus_score"] * df["is_peak_hour"]
                )

        return df

    # =========================
    # 历史价格画像
    # =========================
    def fit_price_profile(self, df: pd.DataFrame) -> dict:
        target_col = self.config.data.target_col

        tmp = df.copy()
        price = pd.to_numeric(tmp[target_col], errors="coerce")

        # 注意：
        # 这里仅用训练集真实价格构造历史画像；
        # apply 到验证/测试时只按 slot/dow/month 映射，不使用验证/测试真实 A。
        global_median = float(price.median())

        global_p01 = float(price.quantile(0.01))
        global_p99 = float(price.quantile(0.99))

        tmp["is_negative_price"] = (price < 0).astype(float)
        tmp["is_extreme_low_price"] = (price <= global_p01).astype(float)
        tmp["is_extreme_high_price"] = (price >= global_p99).astype(float)

        return {
            "global_median": global_median,
            "global_negative_rate": float(tmp["is_negative_price"].mean()),
            "global_extreme_low_rate": float(tmp["is_extreme_low_price"].mean()),
            "global_extreme_high_rate": float(tmp["is_extreme_high_price"].mean()),
            "global_p01": global_p01,
            "global_p99": global_p99,

            "slot_median": tmp.groupby("slot")[target_col].median().to_dict(),
            "dow_slot_median": tmp.groupby(["dayofweek", "slot"])[target_col].median().to_dict(),
            "month_slot_median": tmp.groupby(["month", "slot"])[target_col].median().to_dict(),

            "slot_negative_rate": tmp.groupby("slot")["is_negative_price"].mean().to_dict(),
            "dow_slot_negative_rate": tmp.groupby(["dayofweek", "slot"])["is_negative_price"].mean().to_dict(),
            "month_slot_negative_rate": tmp.groupby(["month", "slot"])["is_negative_price"].mean().to_dict(),

            "slot_extreme_low_rate": tmp.groupby("slot")["is_extreme_low_price"].mean().to_dict(),
            "dow_slot_extreme_low_rate": tmp.groupby(["dayofweek", "slot"])["is_extreme_low_price"].mean().to_dict(),
            "month_slot_extreme_low_rate": tmp.groupby(["month", "slot"])["is_extreme_low_price"].mean().to_dict(),

            "slot_extreme_high_rate": tmp.groupby("slot")["is_extreme_high_price"].mean().to_dict(),
            "dow_slot_extreme_high_rate": tmp.groupby(["dayofweek", "slot"])["is_extreme_high_price"].mean().to_dict(),
            "month_slot_extreme_high_rate": tmp.groupby(["month", "slot"])["is_extreme_high_price"].mean().to_dict(),
        }

    def apply_price_profile(self, df: pd.DataFrame, profile: dict) -> pd.DataFrame:
        df = df.copy()
        global_median = profile["global_median"]

        df["price_profile_slot"] = df["slot"].map(profile["slot_median"]).fillna(global_median)

        df["price_profile_dow_slot"] = [
            profile["dow_slot_median"].get((dow, slot), global_median)
            for dow, slot in zip(df["dayofweek"], df["slot"])
        ]

        df["price_profile_month_slot"] = [
            profile["month_slot_median"].get((month, slot), global_median)
            for month, slot in zip(df["month"], df["slot"])
        ]

        df["price_profile_blend"] = (
            0.40 * df["price_profile_slot"]
            + 0.35 * df["price_profile_dow_slot"]
            + 0.25 * df["price_profile_month_slot"]
        )

        df["price_profile_slot_minus_global"] = df["price_profile_slot"] - global_median
        df["price_profile_dow_slot_minus_slot"] = (
            df["price_profile_dow_slot"] - df["price_profile_slot"]
        )
        df["price_profile_month_slot_minus_slot"] = (
            df["price_profile_month_slot"] - df["price_profile_slot"]
        )

        slot_profile = pd.Series(profile["slot_median"])
        slot_rank = slot_profile.rank(pct=True).to_dict()
        df["price_profile_rank_by_slot"] = df["slot"].map(slot_rank).fillna(0.5)

        # =========================
        # 负电价历史画像
        # =========================
        global_neg_rate = profile.get("global_negative_rate", 0.0)

        df["price_profile_negative_rate_slot"] = (
            df["slot"].map(profile.get("slot_negative_rate", {})).fillna(global_neg_rate)
        )

        df["price_profile_negative_rate_dow_slot"] = [
            profile.get("dow_slot_negative_rate", {}).get((dow, slot), global_neg_rate)
            for dow, slot in zip(df["dayofweek"], df["slot"])
        ]

        df["price_profile_negative_rate_month_slot"] = [
            profile.get("month_slot_negative_rate", {}).get((month, slot), global_neg_rate)
            for month, slot in zip(df["month"], df["slot"])
        ]

        df["price_profile_negative_rate_blend"] = (
            0.40 * df["price_profile_negative_rate_slot"]
            + 0.35 * df["price_profile_negative_rate_dow_slot"]
            + 0.25 * df["price_profile_negative_rate_month_slot"]
        )

        # =========================
        # 极端低价 / 极端高价历史画像
        # =========================
        global_low_rate = profile.get("global_extreme_low_rate", 0.0)
        global_high_rate = profile.get("global_extreme_high_rate", 0.0)

        df["price_profile_extreme_low_rate_slot"] = (
            df["slot"].map(profile.get("slot_extreme_low_rate", {})).fillna(global_low_rate)
        )

        df["price_profile_extreme_low_rate_dow_slot"] = [
            profile.get("dow_slot_extreme_low_rate", {}).get((dow, slot), global_low_rate)
            for dow, slot in zip(df["dayofweek"], df["slot"])
        ]

        df["price_profile_extreme_low_rate_month_slot"] = [
            profile.get("month_slot_extreme_low_rate", {}).get((month, slot), global_low_rate)
            for month, slot in zip(df["month"], df["slot"])
        ]

        df["price_profile_extreme_low_rate_blend"] = (
            0.40 * df["price_profile_extreme_low_rate_slot"]
            + 0.35 * df["price_profile_extreme_low_rate_dow_slot"]
            + 0.25 * df["price_profile_extreme_low_rate_month_slot"]
        )

        df["price_profile_extreme_high_rate_slot"] = (
            df["slot"].map(profile.get("slot_extreme_high_rate", {})).fillna(global_high_rate)
        )

        df["price_profile_extreme_high_rate_dow_slot"] = [
            profile.get("dow_slot_extreme_high_rate", {}).get((dow, slot), global_high_rate)
            for dow, slot in zip(df["dayofweek"], df["slot"])
        ]

        df["price_profile_extreme_high_rate_month_slot"] = [
            profile.get("month_slot_extreme_high_rate", {}).get((month, slot), global_high_rate)
            for month, slot in zip(df["month"], df["slot"])
        ]

        df["price_profile_extreme_high_rate_blend"] = (
            0.40 * df["price_profile_extreme_high_rate_slot"]
            + 0.35 * df["price_profile_extreme_high_rate_dow_slot"]
            + 0.25 * df["price_profile_extreme_high_rate_month_slot"]
        )

        return df

    # =========================
    # 显式特征列
    # =========================
    def get_model_features(self) -> list[str]:
        raw_feature_cols = list(self.config.competition_features.raw_feature_cols)
        anomaly_features = []

        anomaly_cfg = getattr(self.config, "anomaly", None)
        anomaly_enabled = bool(getattr(anomaly_cfg, "enabled", False))

        if anomaly_enabled:
            add_indicator_features = bool(
                getattr(anomaly_cfg, "add_indicator_features", True)
            )
            add_robust_z_features = bool(
                getattr(anomaly_cfg, "add_robust_z_features", True)
            )

            for col in raw_feature_cols:
                if add_indicator_features:
                    anomaly_features.extend(
                        [
                            f"{col}_was_missing",
                            f"{col}_is_low_outlier",
                            f"{col}_is_high_outlier",
                            f"{col}_is_outlier",
                        ]
                    )

                if add_robust_z_features:
                    anomaly_features.append(f"{col}_robust_z")

        time_features = [
            "hour",
            "minute",
            "dayofweek",
            "month",
            "day",
            "is_weekend",
            "slot",
            "slot_sin",
            "slot_cos",
            "dow_sin",
            "dow_cos",
            "month_sin",
            "month_cos",
            "is_morning_peak",
            "is_evening_peak",
            "is_peak_hour",
        ]

        system_features = [
            "net_load_pred",
            "supply_pred",
            "supply_demand_gap",
            "renewable_ratio",
            "wind_ratio_in_renewable",
            "pv_ratio_in_renewable",
            "tie_load_ratio",
            "hydro_load_ratio",
            "non_market_load_ratio",
            "wind_pv_consistency_gap",
        ]
        
        market_logic_features = []
        if self._use_market_logic_features():
            market_logic_features = get_market_logic_feature_cols()

        context_base_cols = [
            "系统负荷预测值",
            "风光总加预测值",
            "风电预测值",
            "光伏预测值",
            "net_load_pred",
            "supply_demand_gap",
        ]

        if self._use_market_logic_features() and self._use_market_logic_context_features():
            context_base_cols.extend(get_market_logic_context_cols())

        context_features = []
        for col in context_base_cols:
            context_features.extend(
                [
                    f"{col}_daily_mean",
                    f"{col}_daily_z",
                    f"{col}_daily_range_pos",
                    f"{col}_diff1",
                    f"{col}_diff4",
                    f"{col}_diff8",
                    f"{col}_diff16",
                ]
            )

        rank_base_cols = [
            "系统负荷预测值",
            "风光总加预测值",
            "net_load_pred",
            "supply_demand_gap",
            "renewable_ratio",
        ]

        if self._use_market_logic_features() and self._use_market_logic_rank_features():
            rank_base_cols.extend(get_market_logic_rank_cols())

        rank_features = []
        for col in rank_base_cols:
            rank_features.extend(
                [
                    f"{col}_daily_rank_pct",
                    f"{col}_is_daily_top8",
                    f"{col}_is_daily_bottom8",
                ]
            )

        interaction_features = [
            "net_load_x_slot_sin",
            "net_load_x_slot_cos",
            "renewable_ratio_x_slot_sin",
            "renewable_ratio_x_slot_cos",
            "supply_gap_x_is_peak_hour",
        ]

        if self._use_market_logic_features() and self._use_market_logic_interactions():
            interaction_features.extend(get_market_logic_interaction_cols())

        profile_features = [
            "price_profile_slot",
            "price_profile_dow_slot",
            "price_profile_month_slot",
            "price_profile_blend",
            "price_profile_slot_minus_global",
            "price_profile_dow_slot_minus_slot",
            "price_profile_month_slot_minus_slot",
            "price_profile_rank_by_slot",

            # 负电价历史画像
            "price_profile_negative_rate_slot",
            "price_profile_negative_rate_dow_slot",
            "price_profile_negative_rate_month_slot",
            "price_profile_negative_rate_blend",

            # 极端低价历史画像
            "price_profile_extreme_low_rate_slot",
            "price_profile_extreme_low_rate_dow_slot",
            "price_profile_extreme_low_rate_month_slot",
            "price_profile_extreme_low_rate_blend",

            # 极端高价历史画像
            "price_profile_extreme_high_rate_slot",
            "price_profile_extreme_high_rate_dow_slot",
            "price_profile_extreme_high_rate_month_slot",
            "price_profile_extreme_high_rate_blend",
        ]
        
        # ── NWP slot 级气象特征 ─────────────────────────────
        nwp_slot_features = []

        nwp_cfg = getattr(self.config, "nwp", None)
        nwp_enabled = bool(getattr(nwp_cfg, "enabled", False)) if nwp_cfg is not None else False

        if nwp_enabled:
            cfg_cols = getattr(
                self.config.competition_features,
                "nwp_slot_feature_cols",
                [],
            )

            if cfg_cols:
                nwp_slot_features = list(cfg_cols)
            elif self.nwp_builder is not None:
                nwp_slot_features = self.nwp_builder.get_slot_feature_cols()

            # NWP 合并时生成的缺失标记也进入模型
            nwp_slot_features.append("nwp_missing_flag")

            # 去重，避免 config 里以后也手动写入 nwp_missing_flag
            nwp_slot_features = list(dict.fromkeys(nwp_slot_features))

        features = (
            list(raw_feature_cols)
            + time_features
            + system_features
            + market_logic_features
            + context_features
            + rank_features
            + interaction_features
            + profile_features
            + nwp_slot_features
        )

        forbidden_keywords = list(
            getattr(self.config.competition_features, "forbidden_keywords", ["实际值"])
        )

        bad_features = [
            col
            for col in features
            if any(keyword in col for keyword in forbidden_keywords)
        ]

        if bad_features:
            raise ValueError(f"模型特征中不允许包含这些列: {bad_features}")

        return self.get_feature_set_columns(
            available_cols=self._dedupe_keep_order(features),
            feature_set_name=self._get_feature_set_name(),
        )

    # =========================
    # 模型矩阵准备
    # =========================
    def prepare_matrix(
        self,
        df: pd.DataFrame,
        features: list[str],
        fill_values: pd.Series | None = None,
    ) -> tuple[pd.DataFrame, pd.Series]:
        missing = [col for col in features if col not in df.columns]
        if missing:
            raise KeyError(f"当前数据缺少以下模型特征列: {missing}")

        X = df[features].replace([np.inf, -np.inf], np.nan)

        if fill_values is None:
            fill_values = X.median(numeric_only=True).fillna(0)

        X = X.fillna(fill_values)

        return X, fill_values
