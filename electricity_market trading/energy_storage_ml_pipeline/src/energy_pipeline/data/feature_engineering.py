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

from ..utils.config_utils import get_config
from .feature_catalog import apply_feature_selection


class FeatureEngineer:
    def __init__(self, config):
        self.config = config

    # =========================
    # 主特征构造入口
    # =========================
    def build_basic_features(self, df: pd.DataFrame) -> pd.DataFrame:
        output = df.copy()
        output = self.add_time_features(output)
        output = self.add_power_system_features(output)
        output = self.add_weather_saturation_features(output)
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
        dt = df[datetime_col]

        df["hour"] = dt.dt.hour
        df["minute"] = dt.dt.minute
        df["dayofweek"] = dt.dt.dayofweek
        df["month"] = dt.dt.month
        df["day"] = dt.dt.day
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

        if self._calendar_regime_features_enabled():
            df = self.add_calendar_regime_features(df)

        return df

    @staticmethod
    def _bucket_days_from_year_start(days: pd.Series) -> pd.Series:
        bins = [-1, 2, 6, 13, 20, 30, 44, 59, 89, 366]
        labels = list(range(len(bins) - 1))
        return pd.cut(days.astype(int), bins=bins, labels=labels).astype(float).fillna(len(labels) - 1)

    def add_calendar_regime_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """构造纯日期 regime 特征。

        CAL-A 诊断显示，052 price-only 的收益和 regret 在月初/月末、周内、
        月内第几周等日期分层上存在差异，但所有验证日仍为正收益，因此不适合
        直接做 no-trade gate。CAL-FE-A 将这些纯日期 regime 作为价格模型输入，
        让价格模型自行学习这些日期结构对 96 点价格曲线的影响。

        这些特征只依赖 `times`，不使用真实价格、官方节假日表或外部调休数据：
        - is_month_start / is_month_end: 月初/月末窗口；
        - week_of_month / day_bucket_7d_id: 月内粗分段；
        - days_from_year_start / days_from_year_start_bucket_id: 测试集 1-2 月相对年初位置；
        - *_id composite features: CAL-A 中观察到的纯日期组合 regime。

        默认不进入模型，必须通过
        `feature_engineering.calendar_regime_features.enabled=true` 显式打开。
        """
        output = df.copy()
        datetime_col = self.config.data.datetime_col
        dt = pd.to_datetime(output[datetime_col])
        month_start_window = int(get_config(
            self.config,
            "feature_engineering.calendar_regime_features.month_start_window_days",
            3,
        ))
        month_end_window = int(get_config(
            self.config,
            "feature_engineering.calendar_regime_features.month_end_window_days",
            3,
        ))

        day = dt.dt.day.astype(int)
        month_start = dt.dt.to_period("M").dt.to_timestamp()
        month_end = month_start + pd.offsets.MonthEnd(0)
        year_start = pd.to_datetime(dt.dt.year.astype(str) + "-01-01")
        days_to_month_end = (month_end.dt.normalize() - dt.dt.normalize()).dt.days.astype(int)
        days_from_year_start = (dt.dt.normalize() - year_start.dt.normalize()).dt.days.astype(int)

        output["is_month_start"] = (day <= month_start_window).astype(int)
        output["is_month_end"] = (days_to_month_end < month_end_window).astype(int)
        output["week_of_month"] = ((day - 1) // 7 + 1).astype(int)
        output["day_bucket_7d_id"] = ((day - 1) // 7).clip(lower=0, upper=4).astype(int)
        output["days_to_month_end"] = days_to_month_end
        output["days_from_year_start"] = days_from_year_start
        output["days_from_year_start_bucket_id"] = self._bucket_days_from_year_start(days_from_year_start).astype(int)

        if bool(get_config(self.config, "feature_engineering.calendar_regime_features.include_composite_ids", True)):
            output["month_dayofweek_id"] = (output["month"].astype(int) * 10 + output["dayofweek"].astype(int)).astype(int)
            output["month_weekend_id"] = (output["month"].astype(int) * 2 + output["is_weekend"].astype(int)).astype(int)
            output["week_of_month_dayofweek_id"] = (
                output["week_of_month"].astype(int) * 10 + output["dayofweek"].astype(int)
            ).astype(int)
            output["day_bucket_7d_weekend_id"] = (
                output["day_bucket_7d_id"].astype(int) * 2 + output["is_weekend"].astype(int)
            ).astype(int)

        if bool(get_config(self.config, "feature_engineering.calendar_regime_features.include_peak_interactions", True)):
            output["month_start_x_peak_hour"] = output["is_month_start"].astype(int) * output["is_peak_hour"].astype(int)
            output["month_end_x_peak_hour"] = output["is_month_end"].astype(int) * output["is_peak_hour"].astype(int)
            output["weekend_x_peak_hour"] = output["is_weekend"].astype(int) * output["is_peak_hour"].astype(int)

        return output

    # =========================
    # 电力系统供需结构特征
    # =========================
    def add_power_system_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """构造电力市场供需与竞价空间特征。

        变量名与原始特征列对应关系：
        - load: 系统负荷预测值，表示预期用电需求；
        - wind_solar: 风光总加预测值，表示风电与光伏总预测出力；
        - tie: 联络线预测值，按攻略公式作为外送/联络线需求侧增量，使用正号；
        - wind: 风电预测值，表示风电预测出力；
        - pv: 光伏预测值，表示光伏预测出力；
        - hydro: 水电预测值，表示水电预测出力；
        - non_market: 非市场化机组预测值，表示优先出清或固定出力。

        核心业务公式：
        bidding_space_pred = load - wind_solar - hydro + tie - non_market

        `bidding_space_pred` 与赛题攻略的“竞价空间”公式严格一致：
        预期负荷 - 风光总加预测值 - 水电预测值 + 联络线预测值 - 非市场化机组预测值。
        注意联络线在攻略口径中使用正号。

        `legacy_supply_demand_gap` 是早期留下的特征名，当前通过 YAML 显式控制：
        - `feature_engineering.bidding_space_features.legacy_supply_demand_gap_mode=guide_alias`
          时，它等于 `bidding_space_pred`，即攻略口径；
        - `legacy_supply_demand_gap_mode=old` 时，它恢复旧口径：
          load - wind_solar - hydro - tie - non_market。

        这个开关保留的原因是线上实验显示旧口径可能更贴合 `联络线预测值` 在 CSV
        中的实际方向含义。`bidding_space_pred` 始终保持攻略公式不变，避免业务
        口径和实验口径混在同一个特征名里；只有 legacy 命名的特征允许用于复现实验
        和验证联络线符号假设。

        可选联络线方向特征：
        `feature_engineering.tie_direction_features.enabled=true` 时，会额外构造一组
        明确命名的联络线假设与方向特征：
        - bidding_space_tie_minus_pred: 备选符号口径，假设正联络线代表外部输入；
        - bidding_space_tie_effect: 攻略口径与备选口径之差，等于 2 * tie，保留方向；
        - tie_export_flag / tie_import_flag: 显式输电方向；
        - tie_bidding_ratio: 联络线相对竞价空间的有符号比例。

        这些列默认不进入模型，必须由 YAML 显式打开，避免旧实验归档配置在新代码
        下重跑时自动改变特征空间。

        该公式刻画需要由市场化机组竞价覆盖的剩余空间。竞价空间越大，
        越可能需要高边际成本机组出清；竞价空间越小，新能源/固定出力挤压
        火电空间，负价或低价概率上升。
        """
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
        df["bidding_space_pred"] = load - wind_solar - hydro + tie - non_market
        df["bidding_space_physical_pred"] = (
            df.get("系统负荷预测值_nonneg", load.clip(lower=0))
            - df.get("风光总加_reconciled_pred", wind_solar.clip(lower=0))
            - df.get("水电预测值_nonneg", hydro.clip(lower=0))
            + tie
            - df.get("非市场化机组预测值_nonneg", non_market.clip(lower=0))
        )

        legacy_mode = str(
            get_config(
                self.config,
                "feature_engineering.bidding_space_features.legacy_supply_demand_gap_mode",
                "guide_alias",
            )
        )
        if legacy_mode == "guide_alias":
            legacy_gap = df["bidding_space_pred"]
        elif legacy_mode == "old":
            legacy_gap = load - wind_solar - hydro - tie - non_market
        else:
            raise ValueError(
                "feature_engineering.bidding_space_features.legacy_supply_demand_gap_mode "
                f"仅支持 guide_alias / old，当前为: {legacy_mode}"
            )

        # 兼容旧特征名：列名保留给下游历史逻辑，数值由 YAML 控制。
        df["legacy_supply_demand_gap"] = legacy_gap
        df["supply_demand_gap"] = legacy_gap

        # 可解释的供给侧聚合：不直接用于公式，但用于树模型学习分量贡献。
        df["free_supply_pred"] = wind_solar + hydro + non_market
        df["supply_pred"] = df["free_supply_pred"] - tie

        df["renewable_ratio"] = wind_solar / (np.abs(load) + eps)
        df["bidding_space_load_ratio"] = df["bidding_space_pred"] / (np.abs(load) + eps)
        df["bidding_space_physical_load_ratio"] = df["bidding_space_physical_pred"] / (np.abs(load) + eps)
        df["free_supply_load_ratio"] = df["free_supply_pred"] / (np.abs(load) + eps)
        df["wind_ratio_in_renewable"] = wind / (np.abs(wind_solar) + eps)
        df["pv_ratio_in_renewable"] = pv / (np.abs(wind_solar) + eps)

        df["tie_load_ratio"] = tie / (np.abs(load) + eps)
        df["hydro_load_ratio"] = hydro / (np.abs(load) + eps)
        df["non_market_load_ratio"] = non_market / (np.abs(load) + eps)

        if self._tie_direction_features_enabled():
            if bool(get_config(self.config, "feature_engineering.tie_direction_features.include_minus_bidding_space", True)):
                df["bidding_space_tie_minus_pred"] = load - wind_solar - hydro - tie - non_market
            if bool(get_config(self.config, "feature_engineering.tie_direction_features.include_tie_effect", True)):
                tie_minus = df.get("bidding_space_tie_minus_pred", load - wind_solar - hydro - tie - non_market)
                df["bidding_space_tie_effect"] = df["bidding_space_pred"] - tie_minus
            if bool(get_config(self.config, "feature_engineering.tie_direction_features.include_direction_flags", True)):
                df["tie_export_flag"] = (tie > 0).astype(int)
                df["tie_import_flag"] = (tie < 0).astype(int)
            if bool(get_config(self.config, "feature_engineering.tie_direction_features.include_tie_bidding_ratio", True)):
                df["tie_bidding_ratio"] = tie / (np.abs(df["bidding_space_pred"]) + eps)

        df["wind_pv_consistency_gap"] = wind_solar - wind - pv
        df["bidding_minus_net_load"] = df["bidding_space_pred"] - df["net_load_pred"]
        df["bidding_physical_minus_raw"] = df["bidding_space_physical_pred"] - df["bidding_space_pred"]

        return df

    def add_weather_saturation_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """构造极端天气饱和区间特征。

        业务原因：
        - 风速并非越大风电越高。风机存在额定风速和切出风速，极端大风可能触发
          限功率或停机，因此原始风速和风电/价格之间是非线性、饱和关系。
        - GHI/辐照度也不是无限线性增加。光伏组件达到额定功率后，继续增强的
          光照不会等比例提高出力，且高温会降低效率。
        - 温度极端会同时影响负荷和设备效率。

        本方法不修改原始 weather_* 特征，只新增 capped/flag/degree 特征：
        - weather_wind100_speed_capped / over_cap_flag
        - weather_ghi_capped / over_cap_flag
        - weather_t2m_cold_degree / hot_degree

        这些特征只有 weather.enabled=true 且相应 weather 列存在时才生成。
        """
        if not bool(get_config(self.config, "weather.saturation.enabled", True)):
            return df
        output = df.copy()

        wind_cap = float(get_config(self.config, "weather.saturation.wind_speed_cap", 25.0))
        wind = self._representative_weather_series(output, "weather_wind100_speed")
        if wind is None:
            u = self._representative_weather_series(output, "weather_u100")
            v = self._representative_weather_series(output, "weather_v100")
            if u is not None and v is not None:
                wind = np.sqrt(u.astype(float) ** 2 + v.astype(float) ** 2)
                output["weather_wind100_speed_mean"] = wind
                output["weather_wind100_dir_sin"] = v.astype(float) / (wind + 1e-6)
                output["weather_wind100_dir_cos"] = u.astype(float) / (wind + 1e-6)
        if wind is not None:
            output["weather_wind100_speed_capped"] = wind.clip(lower=0, upper=wind_cap)
            output["weather_wind100_speed_over_cap_flag"] = (wind > wind_cap).astype(int)
            output["weather_wind100_speed_cap_excess"] = (wind - wind_cap).clip(lower=0)

        ghi_cap = float(get_config(self.config, "weather.saturation.ghi_cap", 1000.0))
        ghi = self._representative_weather_series(output, "weather_ghi")
        if ghi is not None:
            output["weather_ghi_capped"] = ghi.clip(lower=0, upper=ghi_cap)
            output["weather_ghi_over_cap_flag"] = (ghi > ghi_cap).astype(int)
            output["weather_ghi_cap_excess"] = (ghi - ghi_cap).clip(lower=0)

        cold = float(get_config(self.config, "weather.saturation.temperature_cold_c", -20.0))
        hot = float(get_config(self.config, "weather.saturation.temperature_hot_c", 35.0))
        temp = self._representative_weather_series(output, "weather_t2m_c")
        if temp is None:
            t2m = self._representative_weather_series(output, "weather_t2m")
            if t2m is not None:
                temp = t2m - 273.15
                output["weather_t2m_c_mean"] = temp
        if temp is not None:
            output["weather_t2m_cold_degree"] = (cold - temp).clip(lower=0)
            output["weather_t2m_hot_degree"] = (temp - hot).clip(lower=0)
            output["weather_t2m_extreme_flag"] = ((temp < cold) | (temp > hot)).astype(int)

        return output

    @staticmethod
    def _representative_weather_series(df: pd.DataFrame, prefix: str) -> pd.Series | None:
        """返回天气变量代表序列，兼容 mean 或仅 max/min 的低维配置。

        当 `weather.spatial_stats=[max, min]` 时，原始 `weather_xxx_mean` 不存在；
        但 capped/flag/degree 等饱和特征仍应可生成。这里优先使用 mean，没有
        mean 时使用 (min + max) / 2，再退化到 max 或 min。
        """
        mean_col = f"{prefix}_mean"
        if mean_col in df.columns:
            return pd.to_numeric(df[mean_col], errors="coerce")

        min_col = f"{prefix}_min"
        max_col = f"{prefix}_max"
        has_min = min_col in df.columns
        has_max = max_col in df.columns
        if has_min and has_max:
            min_value = pd.to_numeric(df[min_col], errors="coerce")
            max_value = pd.to_numeric(df[max_col], errors="coerce")
            return 0.5 * (min_value + max_value)
        if has_max:
            return pd.to_numeric(df[max_col], errors="coerce")
        if has_min:
            return pd.to_numeric(df[min_col], errors="coerce")
        return None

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
            "bidding_space_pred",
            "bidding_space_physical_pred",
            "supply_demand_gap",
        ]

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
            "bidding_space_pred",
            "bidding_space_physical_pred",
            "supply_demand_gap",
            "renewable_ratio",
        ]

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
        df["bidding_space_x_slot_sin"] = df["bidding_space_pred"] * df["slot_sin"]
        df["bidding_space_x_slot_cos"] = df["bidding_space_pred"] * df["slot_cos"]
        df["bidding_physical_x_slot_sin"] = df["bidding_space_physical_pred"] * df["slot_sin"]
        df["bidding_physical_x_slot_cos"] = df["bidding_space_physical_pred"] * df["slot_cos"]
        df["renewable_ratio_x_slot_sin"] = df["renewable_ratio"] * df["slot_sin"]
        df["renewable_ratio_x_slot_cos"] = df["renewable_ratio"] * df["slot_cos"]
        df["supply_gap_x_is_peak_hour"] = df["supply_demand_gap"] * df["is_peak_hour"]
        df["bidding_space_x_is_peak_hour"] = df["bidding_space_pred"] * df["is_peak_hour"]
        df["bidding_physical_x_is_peak_hour"] = df["bidding_space_physical_pred"] * df["is_peak_hour"]

        return df

    # =========================
    # 电力市场派生特征
    # =========================
    def fit_market_derived_features(self, df: pd.DataFrame) -> dict:
        """Fit train-only parameters for market-derived features.

        M1 的 supply regime 特征需要用训练集分布定义“高净负荷/低新能源/高竞价
        空间”的阈值。阈值如果在验证集或测试集上重新计算，会把目标月份自身的供需
        分布泄漏进特征，导致验证收益偏乐观，且线上不可复现。

        M3 的天气-官方预测偏差特征需要把天气代理量缩放到风电/光伏预测的量级。
        缩放系数只能在训练折上拟合，再应用到验证/测试。否则验证月份自身的风光
        预测分布会参与特征定义，形成隐蔽的数据泄漏。

        返回的 profile 只包含从当前训练折可安全得到的统计量，不包含价格标签。
        """
        if not self._market_derived_features_enabled():
            return {}

        profile: dict = {}
        if self._supply_regime_enabled():
            required = ["net_load_pred", "bidding_space_pred", "renewable_ratio"]
            missing = [col for col in required if col not in df.columns]
            if missing:
                raise KeyError(f"供需 regime 特征拟合缺少基础列: {missing}")

            low_q = float(get_config(
                self.config,
                "feature_engineering.market_derived_features.supply_regime.low_quantile",
                0.20,
            ))
            high_q = float(get_config(
                self.config,
                "feature_engineering.market_derived_features.supply_regime.high_quantile",
                0.80,
            ))
            extreme_high_q = float(get_config(
                self.config,
                "feature_engineering.market_derived_features.supply_regime.extreme_high_quantile",
                0.90,
            ))

            thresholds = {}
            for col in required:
                values = pd.to_numeric(df[col], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
                if values.empty:
                    thresholds[col] = {"low": 0.0, "high": 0.0, "extreme_high": 0.0}
                    continue
                thresholds[col] = {
                    "low": float(values.quantile(low_q)),
                    "high": float(values.quantile(high_q)),
                    "extreme_high": float(values.quantile(extreme_high_q)),
                }
            profile["supply_regime"] = thresholds

        if self._weather_forecast_deviation_enabled():
            profile["weather_forecast_deviation"] = self._fit_weather_forecast_deviation_profile(df)

        return profile

    def apply_market_derived_features(self, df: pd.DataFrame, profile: dict | None) -> pd.DataFrame:
        """Apply market-derived features using train-fitted parameters.

        当前支持三类由 YAML 显式控制的电力市场派生特征。

        M1 供需紧张 regime 特征：
        - net_load_pred_quantile: 训练分布下净负荷所处区间；
        - bidding_space_pred_quantile: 训练分布下竞价空间所处区间；
        - renewable_ratio_quantile: 训练分布下新能源占负荷比例所处区间；
        - is_high_net_load: 净负荷处于训练分布高位；
        - is_low_renewable: 新能源比例处于训练分布低位；
        - is_high_net_load_low_renewable: 高净负荷与低新能源叠加；
        - is_high_bidding_space: 竞价空间处于训练分布高位；
        - is_high_bidding_space_peak_hour: 高竞价空间与峰时段叠加。

        这些特征表达电力市场中“供需紧张区间”的非线性状态。电价常常不是随
        净负荷线性变化，而是在高净负荷、低新能源、峰时段等状态叠加时出现边际
        机组成本跳变。树模型可以直接利用这些 flag 做稳定切分。

        M2 ramp_pressure 刻画供需压力的日内变化速度。

        M3 weather_forecast_deviation 刻画“天气代理量支持的新能源出力”与官方
        风/光预测之间的差异。它的目的不是重新预测新能源，而是告诉价格模型：
        当前官方风光预测是否相对天气条件偏乐观或偏保守。该特征只使用天气特征和
        官方预测边界条件，不使用电价标签。
        """
        if not self._market_derived_features_enabled():
            return df

        output = df.copy()
        if self._supply_regime_enabled():
            supply_profile = (profile or {}).get("supply_regime")
            if not supply_profile:
                raise ValueError("供需 regime 特征已启用，但缺少训练集拟合得到的 supply_regime profile。")
            output = self._apply_supply_regime_features(output, supply_profile)
        if self._ramp_pressure_enabled():
            output = self._apply_ramp_pressure_features(output)
        if self._weather_forecast_deviation_enabled():
            weather_profile = (profile or {}).get("weather_forecast_deviation")
            if not weather_profile:
                raise ValueError(
                    "天气-官方预测偏差特征已启用，但缺少训练集拟合得到的 "
                    "weather_forecast_deviation profile。"
                )
            output = self._apply_weather_forecast_deviation_features(output, weather_profile)

        return output

    def _apply_supply_regime_features(self, df: pd.DataFrame, thresholds: dict) -> pd.DataFrame:
        output = df.copy()
        include_quantile = bool(get_config(
            self.config,
            "feature_engineering.market_derived_features.supply_regime.include_quantile_features",
            True,
        ))
        include_flags = bool(get_config(
            self.config,
            "feature_engineering.market_derived_features.supply_regime.include_flag_features",
            True,
        ))
        include_peak_interactions = bool(get_config(
            self.config,
            "feature_engineering.market_derived_features.supply_regime.include_peak_interactions",
            True,
        ))

        required = ["net_load_pred", "bidding_space_pred", "renewable_ratio"]
        missing = [col for col in required if col not in output.columns]
        if missing:
            raise KeyError(f"供需 regime 特征应用缺少基础列: {missing}")

        if include_quantile:
            output["net_load_pred_quantile"] = self._quantile_bucket(output["net_load_pred"], thresholds["net_load_pred"])
            output["bidding_space_pred_quantile"] = self._quantile_bucket(
                output["bidding_space_pred"],
                thresholds["bidding_space_pred"],
            )
            output["renewable_ratio_quantile"] = self._quantile_bucket(
                output["renewable_ratio"],
                thresholds["renewable_ratio"],
            )

        if include_flags:
            output["is_high_net_load"] = (
                pd.to_numeric(output["net_load_pred"], errors="coerce") >= thresholds["net_load_pred"]["high"]
            ).astype(int)
            output["is_low_renewable"] = (
                pd.to_numeric(output["renewable_ratio"], errors="coerce") <= thresholds["renewable_ratio"]["low"]
            ).astype(int)
            output["is_high_net_load_low_renewable"] = (
                (output["is_high_net_load"] == 1) & (output["is_low_renewable"] == 1)
            ).astype(int)
            output["is_high_bidding_space"] = (
                pd.to_numeric(output["bidding_space_pred"], errors="coerce")
                >= thresholds["bidding_space_pred"]["high"]
            ).astype(int)

            if include_peak_interactions:
                if "is_peak_hour" not in output.columns:
                    raise KeyError("供需 regime 峰时段交互缺少基础列: is_peak_hour")
                output["is_high_bidding_space_peak_hour"] = (
                    (output["is_high_bidding_space"] == 1) & (output["is_peak_hour"] == 1)
                ).astype(int)

        return output

    @staticmethod
    def _quantile_bucket(series: pd.Series, thresholds: dict) -> pd.Series:
        """Map values to train-fitted low/mid/high/extreme buckets."""
        values = pd.to_numeric(series, errors="coerce")
        bucket = pd.Series(np.ones(len(values), dtype=int), index=series.index)
        bucket[values <= float(thresholds["low"])] = 0
        bucket[values >= float(thresholds["high"])] = 2
        bucket[values >= float(thresholds["extreme_high"])] = 3
        return bucket

    def _apply_ramp_pressure_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply intraday ramp-pressure features.

        M2 的 ramp 特征刻画“日内爬坡压力”，用于表达电价尖峰的动态成因：
        - 净负荷快速上升时，系统需要额外调动边际机组；
        - 风光快速下降叠加峰时段时，新能源对价格的压制减弱；
        - 竞价空间快速扩大时，市场化机组的出清压力上升。

        057 的 directional pressure 特征不删除任何原始 ramp，而是把电价更敏感
        的同向压力显式抽出来：净负荷上行、新能源下行、竞价空间扩大。这样保留
        052 已证明有效的完整新能源 ramp，同时给树模型一个更直接的尖峰压力切分。

        所有 ramp 都按自然日分组计算，首个窗口用 0 填充，避免前一天 23:45 与
        当天 00:00 被错误相减。这里不需要训练标签或训练分布阈值，因此只要
        输入边界条件和时间列可用，验证集/测试集都可以安全生成。
        """
        output = df.copy()
        datetime_col = self.config.data.datetime_col
        required = [
            datetime_col,
            "net_load_pred",
            "风电预测值",
            "光伏预测值",
            "风光总加预测值",
            "bidding_space_pred",
        ]
        missing = [col for col in required if col not in output.columns]
        if missing:
            raise KeyError(f"ramp 压力特征缺少基础列: {missing}")

        step_1h = int(get_config(
            self.config,
            "feature_engineering.market_derived_features.ramp_pressure.ramp_1h_steps",
            4,
        ))
        step_4h = int(get_config(
            self.config,
            "feature_engineering.market_derived_features.ramp_pressure.ramp_4h_steps",
            16,
        ))
        include_abs = bool(get_config(
            self.config,
            "feature_engineering.market_derived_features.ramp_pressure.include_abs_ramp",
            True,
        ))
        include_peak_interactions = bool(get_config(
            self.config,
            "feature_engineering.market_derived_features.ramp_pressure.include_peak_interactions",
            True,
        ))
        include_directional_pressure = bool(get_config(
            self.config,
            "feature_engineering.market_derived_features.ramp_pressure.include_directional_pressure",
            False,
        ))
        include_pressure_peak_interaction = bool(get_config(
            self.config,
            "feature_engineering.market_derived_features.ramp_pressure.include_pressure_peak_interaction",
            True,
        ))

        output[datetime_col] = pd.to_datetime(output[datetime_col])
        date_key = output[datetime_col].dt.date

        output["net_load_ramp_1h"] = self._daily_diff(output, date_key, "net_load_pred", step_1h)
        output["net_load_ramp_4h"] = self._daily_diff(output, date_key, "net_load_pred", step_4h)
        if include_abs:
            output["abs_net_load_ramp_1h"] = output["net_load_ramp_1h"].abs()

        output["wind_ramp_1h"] = self._daily_diff(output, date_key, "风电预测值", step_1h)
        output["pv_ramp_1h"] = self._daily_diff(output, date_key, "光伏预测值", step_1h)
        output["renewable_ramp_1h"] = self._daily_diff(output, date_key, "风光总加预测值", step_1h)
        output["bidding_space_ramp_1h"] = self._daily_diff(output, date_key, "bidding_space_pred", step_1h)
        output["bidding_space_ramp_4h"] = self._daily_diff(output, date_key, "bidding_space_pred", step_4h)

        if include_directional_pressure:
            output["renewable_drop_1h"] = (-output["renewable_ramp_1h"]).clip(lower=0)
            output["wind_drop_1h"] = (-output["wind_ramp_1h"]).clip(lower=0)
            output["pv_drop_1h"] = (-output["pv_ramp_1h"]).clip(lower=0)
            output["net_load_up_1h"] = output["net_load_ramp_1h"].clip(lower=0)
            output["bidding_space_up_1h"] = output["bidding_space_ramp_1h"].clip(lower=0)
            output["ramp_pressure_score"] = (
                output["net_load_up_1h"]
                + output["renewable_drop_1h"]
                + output["bidding_space_up_1h"]
            )

        if include_peak_interactions:
            if "is_peak_hour" not in output.columns:
                raise KeyError("ramp 压力峰时段交互缺少基础列: is_peak_hour")
            peak = pd.to_numeric(output["is_peak_hour"], errors="coerce").fillna(0)
            output["net_load_ramp_x_peak_hour"] = output["net_load_ramp_1h"] * peak
            output["renewable_drop_x_peak_hour"] = (-output["renewable_ramp_1h"]).clip(lower=0) * peak
            output["bidding_space_ramp_x_peak_hour"] = output["bidding_space_ramp_1h"] * peak
            if include_directional_pressure and include_pressure_peak_interaction:
                output["ramp_pressure_score_x_peak_hour"] = output["ramp_pressure_score"] * peak
        elif include_directional_pressure and include_pressure_peak_interaction:
            if "is_peak_hour" not in output.columns:
                raise KeyError("ramp 压力同向压力峰时段交互缺少基础列: is_peak_hour")
            peak = pd.to_numeric(output["is_peak_hour"], errors="coerce").fillna(0)
            output["ramp_pressure_score_x_peak_hour"] = output["ramp_pressure_score"] * peak

        return output

    @staticmethod
    def _daily_diff(df: pd.DataFrame, date_key: pd.Series, col: str, periods: int) -> pd.Series:
        values = pd.to_numeric(df[col], errors="coerce")
        return values.groupby(date_key).diff(periods).fillna(0)

    def _fit_weather_forecast_deviation_profile(self, df: pd.DataFrame) -> dict:
        """Fit train-only weather proxy scaling for M3.

        区域天气特征和官方风光预测不在同一量纲：风速是 m/s，GHI 是 W/m2，
        而风电/光伏预测是系统级功率。这里在训练折上拟合一个简单的无截距缩放：

        - wind_scaled = scale_wind * wind_weather_proxy ** wind_power_exponent
        - pv_scaled = scale_pv * pv_weather_proxy

        这个缩放不使用电价标签，只用于构造“天气支持的出力 proxy”和官方预测之间
        的偏差。若不缩放就直接相减，特征会被量纲差异主导；若在验证/测试上重新
        缩放，则会把目标月份的预测分布泄漏进特征。
        """
        cfg_path = "feature_engineering.market_derived_features.weather_forecast_deviation"
        wind_weather_col = str(get_config(
            self.config,
            f"{cfg_path}.wind_weather_col",
            "weather_renewable_wind_speed_weighted",
        ))
        pv_weather_col = str(get_config(
            self.config,
            f"{cfg_path}.pv_weather_col",
            "weather_renewable_pv_ghi_weighted",
        ))
        wind_forecast_col = str(get_config(
            self.config,
            f"{cfg_path}.wind_forecast_col",
            "风电预测值_nonneg",
        ))
        pv_forecast_col = str(get_config(
            self.config,
            f"{cfg_path}.pv_forecast_col",
            "光伏预测值_nonneg",
        ))
        renewable_forecast_col = str(get_config(
            self.config,
            f"{cfg_path}.renewable_forecast_col",
            "风光总加_reconciled_pred",
        ))
        wind_power_exponent = float(get_config(self.config, f"{cfg_path}.wind_power_exponent", 3.0))
        min_proxy = float(get_config(self.config, f"{cfg_path}.min_proxy_for_scale", 1.0e-6))

        required = [
            wind_weather_col,
            pv_weather_col,
            wind_forecast_col,
            pv_forecast_col,
            renewable_forecast_col,
        ]
        missing = [col for col in required if col not in df.columns]
        if missing:
            raise KeyError(f"天气-官方预测偏差特征拟合缺少基础列: {missing}")

        wind_proxy = self._weather_power_proxy(df[wind_weather_col], exponent=wind_power_exponent)
        pv_proxy = self._weather_power_proxy(df[pv_weather_col], exponent=1.0)

        return {
            "wind_weather_col": wind_weather_col,
            "pv_weather_col": pv_weather_col,
            "wind_forecast_col": wind_forecast_col,
            "pv_forecast_col": pv_forecast_col,
            "renewable_forecast_col": renewable_forecast_col,
            "wind_power_exponent": wind_power_exponent,
            "wind_scale": self._fit_no_intercept_scale(wind_proxy, df[wind_forecast_col], min_proxy=min_proxy),
            "pv_scale": self._fit_no_intercept_scale(pv_proxy, df[pv_forecast_col], min_proxy=min_proxy),
        }

    @staticmethod
    def _weather_power_proxy(series: pd.Series, exponent: float) -> pd.Series:
        values = pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0.0)
        values = values.clip(lower=0.0)
        return values.pow(exponent)

    @staticmethod
    def _fit_no_intercept_scale(proxy: pd.Series, forecast: pd.Series, min_proxy: float) -> float:
        proxy_values = pd.to_numeric(proxy, errors="coerce").replace([np.inf, -np.inf], np.nan)
        forecast_values = pd.to_numeric(forecast, errors="coerce").replace([np.inf, -np.inf], np.nan)
        mask = proxy_values.gt(min_proxy) & forecast_values.notna()
        if not mask.any():
            return 1.0

        ratio = (forecast_values[mask].clip(lower=0.0) / proxy_values[mask]).replace([np.inf, -np.inf], np.nan).dropna()
        if not ratio.empty:
            scale = float(ratio.median())
            if np.isfinite(scale) and scale > 0:
                return scale

        numerator = float((proxy_values[mask] * forecast_values[mask].clip(lower=0.0)).sum())
        denominator = float((proxy_values[mask] * proxy_values[mask]).sum())
        if denominator <= 0:
            return 1.0
        scale = numerator / denominator
        return float(scale) if np.isfinite(scale) and scale > 0 else 1.0

    def _apply_weather_forecast_deviation_features(self, df: pd.DataFrame, profile: dict) -> pd.DataFrame:
        """Apply M3 weather-vs-forecast deviation features.

        新增列含义：
        - wind_weather_proxy_minus_wind_forecast:
          训练折缩放后的风速三次方 proxy 减官方风电预测；
        - wind_weather_proxy_ratio_to_wind_forecast:
          风天气 proxy / 官方风电预测，用于表达官方预测是否相对天气偏高/偏低；
        - pv_ghi_proxy_minus_pv_forecast:
          训练折缩放后的 GHI proxy 减官方光伏预测；
        - pv_ghi_proxy_ratio_to_pv_forecast:
          GHI proxy / 官方光伏预测，低出力时用最小分母和 clip 控制爆炸；
        - renewable_weather_proxy_minus_forecast:
          风、光天气 proxy 合计减官方风光预测；
        - renewable_weather_proxy_ratio_to_forecast:
          风、光天气 proxy 合计 / 官方风光预测；
        - renewable_weather_proxy_daily_z:
          合计天气 proxy 在当日 96 点中的 z-score，表达日内相对异常。
        """
        output = df.copy()
        datetime_col = self.config.data.datetime_col
        cfg_path = "feature_engineering.market_derived_features.weather_forecast_deviation"
        ratio_denominator_floor = float(get_config(self.config, f"{cfg_path}.ratio_denominator_floor", 1.0))
        ratio_clip = float(get_config(self.config, f"{cfg_path}.ratio_clip", 5.0))
        include_daily_z = bool(get_config(self.config, f"{cfg_path}.include_daily_z", True))

        required = [
            datetime_col,
            profile["wind_weather_col"],
            profile["pv_weather_col"],
            profile["wind_forecast_col"],
            profile["pv_forecast_col"],
            profile["renewable_forecast_col"],
        ]
        missing = [col for col in required if col not in output.columns]
        if missing:
            raise KeyError(f"天气-官方预测偏差特征应用缺少基础列: {missing}")

        wind_proxy = self._weather_power_proxy(output[profile["wind_weather_col"]], profile["wind_power_exponent"])
        pv_proxy = self._weather_power_proxy(output[profile["pv_weather_col"]], 1.0)
        wind_scaled = wind_proxy * float(profile["wind_scale"])
        pv_scaled = pv_proxy * float(profile["pv_scale"])

        wind_forecast = pd.to_numeric(output[profile["wind_forecast_col"]], errors="coerce").fillna(0.0).clip(lower=0.0)
        pv_forecast = pd.to_numeric(output[profile["pv_forecast_col"]], errors="coerce").fillna(0.0).clip(lower=0.0)
        renewable_forecast = (
            pd.to_numeric(output[profile["renewable_forecast_col"]], errors="coerce").fillna(0.0).clip(lower=0.0)
        )
        renewable_proxy = wind_scaled + pv_scaled

        output["wind_weather_proxy_minus_wind_forecast"] = wind_scaled - wind_forecast
        output["wind_weather_proxy_ratio_to_wind_forecast"] = self._safe_ratio(
            wind_scaled,
            wind_forecast,
            denominator_floor=ratio_denominator_floor,
            clip=ratio_clip,
        )
        output["pv_ghi_proxy_minus_pv_forecast"] = pv_scaled - pv_forecast
        output["pv_ghi_proxy_ratio_to_pv_forecast"] = self._safe_ratio(
            pv_scaled,
            pv_forecast,
            denominator_floor=ratio_denominator_floor,
            clip=ratio_clip,
        )
        output["renewable_weather_proxy_minus_forecast"] = renewable_proxy - renewable_forecast
        output["renewable_weather_proxy_ratio_to_forecast"] = self._safe_ratio(
            renewable_proxy,
            renewable_forecast,
            denominator_floor=ratio_denominator_floor,
            clip=ratio_clip,
        )

        if include_daily_z:
            output[datetime_col] = pd.to_datetime(output[datetime_col])
            date_key = output[datetime_col].dt.date
            daily_mean = renewable_proxy.groupby(date_key).transform("mean")
            daily_std = renewable_proxy.groupby(date_key).transform("std").replace(0, np.nan)
            output["renewable_weather_proxy_daily_z"] = ((renewable_proxy - daily_mean) / daily_std).fillna(0.0)

        return output

    @staticmethod
    def _safe_ratio(
        numerator: pd.Series,
        denominator: pd.Series,
        *,
        denominator_floor: float,
        clip: float,
    ) -> pd.Series:
        den = pd.to_numeric(denominator, errors="coerce").fillna(0.0).clip(lower=denominator_floor)
        ratio = pd.to_numeric(numerator, errors="coerce").fillna(0.0) / den
        return ratio.replace([np.inf, -np.inf], np.nan).fillna(0.0).clip(lower=0.0, upper=clip)

    # =========================
    # 历史价格画像
    # =========================
    def fit_price_profile(self, df: pd.DataFrame) -> dict:
        target_col = self.config.data.target_col

        return {
            "global_median": float(df[target_col].median()),
            "slot_median": df.groupby("slot")[target_col].median().to_dict(),
            "dow_slot_median": df.groupby(["dayofweek", "slot"])[target_col].median().to_dict(),
            "month_slot_median": df.groupby(["month", "slot"])[target_col].median().to_dict(),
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

        # slot 历史价格画像在一天 96 个点中的相对排序。
        slot_profile = pd.Series(profile["slot_median"])
        slot_rank = slot_profile.rank(pct=True).to_dict()
        df["price_profile_rank_by_slot"] = df["slot"].map(slot_rank).fillna(0.5)

        return df

    # =========================
    # 显式特征列
    # =========================
    def get_model_features(self) -> list[str]:
        raw_feature_cols = list(self.config.competition_features.raw_feature_cols)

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
        time_features.extend(self._get_calendar_regime_feature_names())

        system_features = [
            "net_load_pred",
            "bidding_space_pred",
            "bidding_space_physical_pred",
            "supply_pred",
            "free_supply_pred",
            "supply_demand_gap",
            "legacy_supply_demand_gap",
            "renewable_ratio",
            "bidding_space_load_ratio",
            "bidding_space_physical_load_ratio",
            "free_supply_load_ratio",
            "wind_ratio_in_renewable",
            "pv_ratio_in_renewable",
            "tie_load_ratio",
            "hydro_load_ratio",
            "non_market_load_ratio",
            "wind_pv_consistency_gap",
            "bidding_minus_net_load",
            "bidding_physical_minus_raw",
        ]
        system_features.extend(self._get_tie_direction_feature_names())
        system_features.extend(self._get_physical_cleaning_feature_names())

        context_base_cols = [
            "系统负荷预测值",
            "风光总加预测值",
            "风电预测值",
            "光伏预测值",
            "net_load_pred",
            "bidding_space_pred",
            "bidding_space_physical_pred",
            "supply_demand_gap",
        ]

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

        rank_features = []
        for col in [
            "系统负荷预测值",
            "风光总加预测值",
            "net_load_pred",
            "bidding_space_pred",
            "bidding_space_physical_pred",
            "supply_demand_gap",
            "renewable_ratio",
        ]:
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
            "bidding_space_x_slot_sin",
            "bidding_space_x_slot_cos",
            "bidding_physical_x_slot_sin",
            "bidding_physical_x_slot_cos",
            "renewable_ratio_x_slot_sin",
            "renewable_ratio_x_slot_cos",
            "supply_gap_x_is_peak_hour",
            "bidding_space_x_is_peak_hour",
            "bidding_physical_x_is_peak_hour",
        ]

        profile_features = [
            "price_profile_slot",
            "price_profile_dow_slot",
            "price_profile_month_slot",
            "price_profile_blend",
            "price_profile_slot_minus_global",
            "price_profile_dow_slot_minus_slot",
            "price_profile_month_slot_minus_slot",
            "price_profile_rank_by_slot",
        ]

        features = (
            raw_feature_cols
            + time_features
            + system_features
            + context_features
            + rank_features
            + interaction_features
            + self._get_market_derived_feature_names()
            + profile_features
            + self._get_weather_feature_names()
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

        return apply_feature_selection(features, self.config)

    def _calendar_regime_features_enabled(self) -> bool:
        """是否将纯日期 regime 作为价格模型特征。

        089 / CAL-A 证明日期 regime 更适合作为价格模型的上下文输入，而不是
        直接做日级 no-trade 过滤。这里默认关闭，只有配置文件显式打开时才改变
        特征空间，确保历史实验可复现。
        """
        return bool(get_config(self.config, "feature_engineering.calendar_regime_features.enabled", False))

    def _get_calendar_regime_feature_names(self) -> list[str]:
        """返回 YAML 控制的纯日期 regime 特征名。"""
        if not self._calendar_regime_features_enabled():
            return []

        cfg_path = "feature_engineering.calendar_regime_features"
        names: list[str] = []
        if bool(get_config(self.config, f"{cfg_path}.include_month_start_end", True)):
            names.extend(["is_month_start", "is_month_end", "days_to_month_end"])
        if bool(get_config(self.config, f"{cfg_path}.include_week_of_month", True)):
            names.append("week_of_month")
        if bool(get_config(self.config, f"{cfg_path}.include_day_bucket_7d", True)):
            names.append("day_bucket_7d_id")
        if bool(get_config(self.config, f"{cfg_path}.include_days_from_year_start", True)):
            names.extend(["days_from_year_start", "days_from_year_start_bucket_id"])
        if bool(get_config(self.config, f"{cfg_path}.include_composite_ids", True)):
            names.extend(
                [
                    "month_dayofweek_id",
                    "month_weekend_id",
                    "week_of_month_dayofweek_id",
                    "day_bucket_7d_weekend_id",
                ]
            )
        if bool(get_config(self.config, f"{cfg_path}.include_peak_interactions", True)):
            names.extend(
                [
                    "month_start_x_peak_hour",
                    "month_end_x_peak_hour",
                    "weekend_x_peak_hour",
                ]
            )
        return names

    def _market_derived_features_enabled(self) -> bool:
        """是否启用电力市场派生特征。

        默认关闭，确保旧实验归档配置在新代码下重跑时不会自动改变特征空间。
        """
        return bool(get_config(self.config, "feature_engineering.market_derived_features.enabled", False))

    def _supply_regime_enabled(self) -> bool:
        return self._market_derived_features_enabled() and bool(get_config(
            self.config,
            "feature_engineering.market_derived_features.supply_regime.enabled",
            False,
        ))

    def _ramp_pressure_enabled(self) -> bool:
        return self._market_derived_features_enabled() and bool(get_config(
            self.config,
            "feature_engineering.market_derived_features.ramp_pressure.enabled",
            False,
        ))

    def _weather_forecast_deviation_enabled(self) -> bool:
        return self._market_derived_features_enabled() and bool(get_config(
            self.config,
            "feature_engineering.market_derived_features.weather_forecast_deviation.enabled",
            False,
        ))

    def _get_market_derived_feature_names(self) -> list[str]:
        """返回由 YAML 显式控制的电力市场派生特征名。"""
        if not self._market_derived_features_enabled():
            return []

        names: list[str] = []
        if self._supply_regime_enabled():
            include_quantile = bool(get_config(
                self.config,
                "feature_engineering.market_derived_features.supply_regime.include_quantile_features",
                True,
            ))
            include_flags = bool(get_config(
                self.config,
                "feature_engineering.market_derived_features.supply_regime.include_flag_features",
                True,
            ))
            include_peak_interactions = bool(get_config(
                self.config,
                "feature_engineering.market_derived_features.supply_regime.include_peak_interactions",
                True,
            ))
            if include_quantile:
                names.extend(
                    [
                        "net_load_pred_quantile",
                        "bidding_space_pred_quantile",
                        "renewable_ratio_quantile",
                    ]
                )
            if include_flags:
                names.extend(
                    [
                        "is_high_net_load",
                        "is_low_renewable",
                        "is_high_net_load_low_renewable",
                        "is_high_bidding_space",
                    ]
                )
                if include_peak_interactions:
                    names.append("is_high_bidding_space_peak_hour")
        if self._ramp_pressure_enabled():
            names.extend(
                [
                    "net_load_ramp_1h",
                    "net_load_ramp_4h",
                    "wind_ramp_1h",
                    "pv_ramp_1h",
                    "renewable_ramp_1h",
                    "bidding_space_ramp_1h",
                    "bidding_space_ramp_4h",
                ]
            )
            if bool(get_config(
                self.config,
                "feature_engineering.market_derived_features.ramp_pressure.include_abs_ramp",
                True,
            )):
                names.append("abs_net_load_ramp_1h")
            if bool(get_config(
                self.config,
                "feature_engineering.market_derived_features.ramp_pressure.include_peak_interactions",
                True,
            )):
                names.extend(
                    [
                        "net_load_ramp_x_peak_hour",
                        "renewable_drop_x_peak_hour",
                        "bidding_space_ramp_x_peak_hour",
                    ]
                )
            if bool(get_config(
                self.config,
                "feature_engineering.market_derived_features.ramp_pressure.include_directional_pressure",
                False,
            )):
                names.extend(
                    [
                        "renewable_drop_1h",
                        "wind_drop_1h",
                        "pv_drop_1h",
                        "net_load_up_1h",
                        "bidding_space_up_1h",
                        "ramp_pressure_score",
                    ]
                )
                if bool(get_config(
                    self.config,
                    "feature_engineering.market_derived_features.ramp_pressure.include_pressure_peak_interaction",
                    True,
                )):
                    names.append("ramp_pressure_score_x_peak_hour")

        if self._weather_forecast_deviation_enabled():
            names.extend(
                [
                    "wind_weather_proxy_minus_wind_forecast",
                    "wind_weather_proxy_ratio_to_wind_forecast",
                    "pv_ghi_proxy_minus_pv_forecast",
                    "pv_ghi_proxy_ratio_to_pv_forecast",
                    "renewable_weather_proxy_minus_forecast",
                    "renewable_weather_proxy_ratio_to_forecast",
                ]
            )
            if bool(get_config(
                self.config,
                "feature_engineering.market_derived_features.weather_forecast_deviation.include_daily_z",
                True,
            )):
                names.append("renewable_weather_proxy_daily_z")

        return names

    def _tie_direction_features_enabled(self) -> bool:
        """是否启用新增联络线方向特征。

        默认值必须是 False。旧实验的 `config.yaml` 没有
        `feature_engineering.tie_direction_features` 配置，如果默认打开，旧实验即使
        使用当时归档的配置文件，也会在新代码下得到不同的模型输入。
        """
        return bool(get_config(self.config, "feature_engineering.tie_direction_features.enabled", False))

    def _get_tie_direction_feature_names(self) -> list[str]:
        """返回由 YAML 显式控制的联络线方向特征列名。"""
        if not self._tie_direction_features_enabled():
            return []

        feature_names: list[str] = []
        if bool(get_config(self.config, "feature_engineering.tie_direction_features.include_minus_bidding_space", True)):
            feature_names.append("bidding_space_tie_minus_pred")
        if bool(get_config(self.config, "feature_engineering.tie_direction_features.include_tie_effect", True)):
            feature_names.append("bidding_space_tie_effect")
        if bool(get_config(self.config, "feature_engineering.tie_direction_features.include_direction_flags", True)):
            feature_names.extend(["tie_export_flag", "tie_import_flag"])
        if bool(get_config(self.config, "feature_engineering.tie_direction_features.include_tie_bidding_ratio", True)):
            feature_names.append("tie_bidding_ratio")
        return feature_names

    def _get_physical_cleaning_feature_names(self) -> list[str]:
        """返回 DataCleaner 生成的物理异常特征名。

        这些特征来自测试集也可得的边界条件预测值，因此是竞赛安全特征。
        它们用于让模型显式感知异常，而不是依赖树模型从原始列中隐式推断：
        - *_nonneg: 非负物理口径；
        - *_negative_flag/magnitude: 负值异常或站用电信号；
        - 光伏夜间负值: 区分夜间站用电与白天预测异常；
        - 风光一致性: 风光总加与风电+光伏之间的口径差异。
        """
        if not bool(get_config(self.config, "data.physical_cleaning.enabled", True)):
            return []

        cols = []
        boundary_cols = list(get_config(
            self.config,
            "data.physical_cleaning.nonnegative_boundary_cols",
            [
                "系统负荷预测值",
                "风光总加预测值",
                "风电预测值",
                "光伏预测值",
                "水电预测值",
                "非市场化机组预测值",
            ],
        ))
        for col in boundary_cols:
            cols.extend(
                [
                    f"{col}_nonneg",
                    f"{col}_negative_flag",
                    f"{col}_negative_magnitude",
                ]
            )

        cols.extend(
            [
                "is_solar_night",
                "光伏预测值_night_negative_flag",
                "光伏预测值_night_negative_magnitude",
                "光伏预测值_daylight_negative_flag",
                "风光分项合计预测值_nonneg",
                "风光总加_分项合计_gap",
                "风光总加_分项合计_gap_abs",
                "风光总加_分项合计_gap_ratio",
                "风光总加_分项不一致_flag",
                "风光总加_reconciled_pred",
            ]
        )
        return cols

    def _get_weather_feature_names(self) -> list[str]:
        """按配置返回气象特征列名。

        WeatherFeatureBuilder 负责实际生成列；这里显式列出模型可用列，保持
        “只用安全特征”的约束。weather.enabled=false 时返回空列表。
        """
        if not bool(get_config(self.config, "weather.enabled", False)):
            return []

        base_spatial_enabled = bool(get_config(self.config, "weather.base_spatial.enabled", True))
        variables = list(get_config(
            self.config,
            "weather.model_variables",
            get_config(
                self.config,
                "weather.variables",
                ["u100", "v100", "t2m", "tp", "tcc", "sp", "ghi"],
            ),
        ))
        stats = list(get_config(self.config, "weather.spatial_stats", ["mean", "std"]))

        base_features: list[str] = []
        if base_spatial_enabled:
            for var in variables:
                for stat in stats:
                    base_features.append(f"weather_{var}_{stat}")

            if "u100" in variables and "v100" in variables:
                base_features.extend(
                    [
                        "weather_wind100_speed_mean",
                        "weather_wind100_dir_sin",
                        "weather_wind100_dir_cos",
                    ]
                )
            if "t2m" in variables:
                base_features.append("weather_t2m_c_mean")

        daily_context_base_features = list(base_features)

        if base_spatial_enabled and bool(get_config(self.config, "weather.saturation.enabled", True)):
            if "u100" in variables and "v100" in variables:
                base_features.extend(
                    [
                        "weather_wind100_speed_capped",
                        "weather_wind100_speed_over_cap_flag",
                        "weather_wind100_speed_cap_excess",
                    ]
                )
            if "ghi" in variables:
                base_features.extend(
                    [
                        "weather_ghi_capped",
                        "weather_ghi_over_cap_flag",
                        "weather_ghi_cap_excess",
                    ]
                )
            if "t2m" in variables:
                base_features.extend(
                    [
                        "weather_t2m_cold_degree",
                        "weather_t2m_hot_degree",
                        "weather_t2m_extreme_flag",
                    ]
                )

        if base_spatial_enabled and bool(get_config(self.config, "weather.include_daily_summary", True)):
            daily_features = []
            for col in daily_context_base_features:
                daily_features.extend(
                    [
                        f"{col}_daily_mean",
                        f"{col}_daily_z",
                        f"{col}_daily_range_pos",
                    ]
                )
            base_features.extend(daily_features)

        base_features.extend(self._get_regional_weather_feature_names())
        base_features.extend(self._get_full_channel_physics_feature_names())
        return base_features

    def _get_full_channel_physics_feature_names(self) -> list[str]:
        """返回完整 nc 通道派生出的物理天气特征名。

        这些特征不是粗区域 `weather_sp_max/min` 之类的原始统计量，而是使用
        完整通道在新能源数据驱动风电网格上计算的物理 proxy。默认关闭，只有
        `weather.full_channel_physics.*.enabled=true` 时才进入模型，保证旧实验可复现。
        """
        features: list[str] = []
        if bool(get_config(self.config, "weather.full_channel_physics.wind_power_density.enabled", False)):
            if bool(get_config(
                self.config,
                "weather.full_channel_physics.wind_power_density.include_power_density",
                True,
            )):
                features.extend(
                    [
                        "weather_wind_air_density_proxy",
                        "weather_wind_power_density_proxy",
                        "weather_wind_power_density_capped",
                    ]
                )
                if bool(get_config(
                    self.config,
                    "weather.full_channel_physics.wind_power_density.include_hourly_diff",
                    True,
                )):
                    features.append("weather_wind_power_density_hourly_diff")
            if bool(get_config(
                self.config,
                "weather.full_channel_physics.wind_power_density.include_turbine_regime_flags",
                True,
            )):
                features.extend(
                    [
                        "weather_wind_speed_cutin_flag",
                        "weather_wind_speed_rated_flag",
                        "weather_wind_speed_cutout_risk_flag",
                        "weather_wind_speed_over_rated_excess",
                    ]
                )
        if bool(get_config(self.config, "weather.full_channel_physics.wind_direction_regime.enabled", False)):
            features.extend(
                [
                    "weather_wind_dir_sin_weighted",
                    "weather_wind_dir_cos_weighted",
                ]
            )
            if bool(get_config(
                self.config,
                "weather.full_channel_physics.wind_direction_regime.include_vector_consistency",
                True,
            )):
                features.append("weather_wind_vector_consistency")
            if bool(get_config(
                self.config,
                "weather.full_channel_physics.wind_direction_regime.include_hourly_change",
                True,
            )):
                features.extend(
                    [
                        "weather_wind_dir_change_1h",
                        "weather_wind_dir_change_abs_1h",
                    ]
                )
        if bool(get_config(self.config, "weather.full_channel_physics.pv_effective_irradiance.enabled", False)):
            if bool(get_config(
                self.config,
                "weather.full_channel_physics.pv_effective_irradiance.include_effective_ghi",
                True,
            )):
                features.append("weather_pv_effective_ghi")
            if bool(get_config(
                self.config,
                "weather.full_channel_physics.pv_effective_irradiance.include_capped",
                True,
            )):
                features.append("weather_pv_effective_ghi_capped")
            if bool(get_config(
                self.config,
                "weather.full_channel_physics.pv_effective_irradiance.include_plateau_flag",
                True,
            )):
                features.append("weather_pv_plateau_flag")
            if bool(get_config(
                self.config,
                "weather.full_channel_physics.pv_effective_irradiance.include_cloud_attenuation",
                True,
            )):
                features.append("weather_pv_cloud_attenuation")
            if bool(get_config(
                self.config,
                "weather.full_channel_physics.pv_effective_irradiance.include_temp_derate",
                True,
            )):
                features.append("weather_pv_temp_derate_proxy")
            if bool(get_config(
                self.config,
                "weather.full_channel_physics.pv_effective_irradiance.include_rain_cloud_flag",
                True,
            )):
                features.append("weather_pv_rain_cloud_flag")
            if bool(get_config(
                self.config,
                "weather.full_channel_physics.pv_effective_irradiance.include_hourly_diff",
                True,
            )) and "weather_pv_effective_ghi" in features:
                features.append("weather_pv_effective_ghi_hourly_diff")
        return features

    def _get_regional_weather_feature_names(self) -> list[str]:
        """返回区域加权天气特征列名。

        这些特征与普通 `weather_xxx_mean/max/min` 的含义不同：
        - `weather_load_*` 是负荷侧城市高斯核加权天气，强调人口/工业负荷集中地；
        - `weather_renewable_*` 是新能源侧数据驱动权重天气，权重只应由训练折的
          官方风/光预测与 nc 网格天气相关性拟合，避免验证/测试分布参与权重选择。
        """
        if not bool(get_config(self.config, "weather.regional.enabled", False)):
            return []

        features: list[str] = []
        if bool(get_config(self.config, "weather.regional.load_city_weighted.enabled", False)):
            load_features = set(get_config(
                self.config,
                "weather.regional.load_city_weighted.features",
                ["t2m", "wind100_speed", "ghi"],
            ))
            if "t2m" in load_features:
                features.extend(
                    [
                        "weather_load_t2m_weighted",
                        "weather_load_t2m_c_weighted",
                        "weather_load_cold_degree",
                        "weather_load_hot_degree",
                        "weather_load_extreme_flag",
                    ]
                )
            if "wind100_speed" in load_features:
                features.append("weather_load_wind100_speed_weighted")
            if "ghi" in load_features:
                features.append("weather_load_ghi_weighted")

        if bool(get_config(self.config, "weather.regional.renewable_data_driven.enabled", False)):
            add_ramp = bool(get_config(self.config, "weather.regional.renewable_data_driven.add_ramp_features", True))
            targets = list(get_config(self.config, "weather.regional.renewable_data_driven.targets", []))
            for target in targets:
                if isinstance(target, dict):
                    output_col = target.get("output_col")
                else:
                    output_col = getattr(target, "output_col", None)
                if output_col:
                    features.append(str(output_col))
                    if add_ramp:
                        features.append(f"{output_col}_hourly_diff")

        return features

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
