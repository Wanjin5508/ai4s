"""
nwp_feature_engineer.py
=======================
气象 NWP 特征工程模块 —— 完整可接入版本

设计原则：
  1. 与现有 FeatureEngineer 解耦，作为独立的预处理步骤产出一张
     (date, slot) 索引的气象特征 DataFrame，再由外部调用方
     left-join 到主特征表。
  2. 严格遵守"发布日 → 预报日"偏移规则：
     文件 20240101.nc 预报的是 2024-01-02 的气象，
     join 键必须是预报日，不是文件日期。
  3. 所有特征列名使用纯英文 + 下划线，不触发 forbidden_keywords。
  4. 对经纬度空间做聚合（mean/max/std），输出逐小时标量，
     再线性插值到 15 分钟（96 slot/天），与主特征表对齐。
  5. 派生特征紧贴电力市场物理机理，不堆砌无意义组合。
  6. 日级别汇总特征单独输出，供 window rerank 候选特征扩展使用。

依赖：
  pip install netCDF4 xarray scipy numpy pandas
  （xarray 读 nc；scipy 仅用于可选的三次样条插值）
"""

from __future__ import annotations

import logging
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------

# nc 文件中 channel 维度顺序（来自赛题说明）
NWP_CHANNEL_NAMES: List[str] = ["u100", "v100", "t2m", "tp", "tcc", "sp", "ghi"]

# 逐 15 分钟的 slot 偏移（0..95），对应北京时间 00:00..23:45
SLOTS_PER_DAY = 96
HOURS_PER_DAY = 24
SLOTS_PER_HOUR = SLOTS_PER_DAY // HOURS_PER_DAY  # = 4

# 开尔文转摄氏度偏移
KELVIN_OFFSET = 273.15

# 供暖 / 制冷负荷的温度基准（摄氏度），可按实际区域调整
HEATING_BASE_C = 18.0
COOLING_BASE_C = 26.0


# ---------------------------------------------------------------------------
# Step 1：读取单个 nc 文件，返回逐小时空间聚合 DataFrame
# ---------------------------------------------------------------------------

def _load_one_nc(nc_path: Path) -> Optional[pd.DataFrame]:
    """
    读取一个 NWP nc 文件，对经纬度做空间聚合（mean/max/std），
    返回 shape=(24, n_stats) 的 DataFrame，index 为 hour(0..23)。

    返回列命名规则：{channel}_{stat}
    例如：u100_mean, u100_max, u100_std, ghi_mean, ...
    """
    try:
        import xarray as xr
    except ImportError:
        raise ImportError("请先安装 xarray：pip install xarray netCDF4")

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ds = xr.open_dataset(nc_path, engine="netcdf4")
    except Exception as e:
        logger.warning(f"无法读取 {nc_path}：{e}")
        return None

    # data 维度：(time=1, channel=7, hour=24, lat, lon)
    # 兼容不同维度顺序
    if "data" not in ds:
        logger.warning(f"{nc_path} 中未找到 'data' 变量，跳过")
        return None

    data_var = ds["data"]

    # 确定 channel 名称
    if "channel" in ds.coords:
        channels = [str(c) for c in ds["channel"].values]
    else:
        channels = NWP_CHANNEL_NAMES

    # 强制转为 numpy，shape: (time, channel, hour, lat, lon)
    arr = data_var.values
    if arr.ndim == 5:
        arr = arr[0]          # 去掉 time 维 → (channel, hour, lat, lon)
    elif arr.ndim == 4:
        pass                  # (channel, hour, lat, lon)
    else:
        logger.warning(f"{nc_path} 数据维度异常：{arr.shape}，跳过")
        return None

    n_channels, n_hours = arr.shape[0], arr.shape[1]

    rows = []
    for h in range(n_hours):
        row: Dict[str, float] = {"hour": h}
        for ci in range(min(n_channels, len(channels))):
            field = arr[ci, h]           # (lat, lon)
            flat = field.ravel()
            flat = flat[np.isfinite(flat)]
            ch = channels[ci]
            if len(flat) == 0:
                row[f"{ch}_mean"] = np.nan
                row[f"{ch}_max"] = np.nan
                row[f"{ch}_std"] = np.nan
            else:
                row[f"{ch}_mean"] = float(np.mean(flat))
                row[f"{ch}_max"] = float(np.max(flat))
                row[f"{ch}_std"] = float(np.std(flat))
        rows.append(row)

    ds.close()
    df = pd.DataFrame(rows).set_index("hour")
    return df


# ---------------------------------------------------------------------------
# Step 2：小时级 → 15分钟级插值
# ---------------------------------------------------------------------------

def _interpolate_to_15min(df_hourly: pd.DataFrame) -> pd.DataFrame:
    """
    将逐小时(24行)的气象 DataFrame 线性插值到 96 个 15 分钟点。

    插值逻辑：
      - 以 slot=0..95 为目标，对应小数小时 0.00, 0.25, 0.50, ..., 23.75
      - 原始小时数据在 hour=0..23（整点）
      - 超出范围端点用最近值外推（pad）
    """
    # 原始 index: 0..23（整点小时）
    src_hours = df_hourly.index.values.astype(float)
    # 目标：slot i 对应北京时间 i * 15min，换算成小数小时
    tgt_hours = np.arange(SLOTS_PER_DAY) / SLOTS_PER_HOUR   # 0.00, 0.25, ...

    result: Dict[str, np.ndarray] = {}
    for col in df_hourly.columns:
        src_vals = df_hourly[col].values.astype(float)
        # 用 numpy 线性插值，超出范围用边界值
        interp_vals = np.interp(tgt_hours, src_hours, src_vals)
        result[col] = interp_vals

    df_15m = pd.DataFrame(result)
    df_15m["slot"] = np.arange(SLOTS_PER_DAY)
    df_15m.index = pd.RangeIndex(SLOTS_PER_DAY)
    return df_15m


# ---------------------------------------------------------------------------
# Step 3：构造派生特征（物理机理驱动）
# ---------------------------------------------------------------------------

def _add_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    在插值后的 15 分钟气象 DataFrame 上，添加与电力市场直接相关的派生特征。
    所有操作均为 pandas 列运算，不依赖日期信息。
    """
    df = df.copy()

    # ── 风速与风功率 ──────────────────────────────────────────────────────────
    if "u100_mean" in df.columns and "v100_mean" in df.columns:
        df["wind_speed_100m"] = np.sqrt(
            df["u100_mean"] ** 2 + df["v100_mean"] ** 2
        )
        # 风功率密度 ∝ v³，是风电出力的物理代理变量
        df["wind_power_proxy"] = df["wind_speed_100m"] ** 3
        # 风向（sin/cos 编码，保持周期性）
        wind_dir_rad = np.arctan2(df["v100_mean"], df["u100_mean"])
        df["wind_dir_sin"] = np.sin(wind_dir_rad)
        df["wind_dir_cos"] = np.cos(wind_dir_rad)
        # 风速变化率（捕捉风电爬坡事件，影响价格跳变）
        df["wind_speed_diff4"] = df["wind_speed_100m"].diff(4).fillna(0)   # 1小时
        df["wind_speed_diff8"] = df["wind_speed_100m"].diff(8).fillna(0)   # 2小时

    # ── 温度与负荷代理 ────────────────────────────────────────────────────────
    if "t2m_mean" in df.columns:
        df["t2m_celsius"] = df["t2m_mean"] - KELVIN_OFFSET
        # 制冷 / 供暖负荷代理（非线性，与电力需求直接相关）
        df["cooling_load_proxy"] = np.maximum(df["t2m_celsius"] - COOLING_BASE_C, 0.0)
        df["heating_load_proxy"] = np.maximum(HEATING_BASE_C - df["t2m_celsius"], 0.0)
        # 温度变化率（用于捕捉负荷爬坡）
        df["t2m_diff4"] = df["t2m_celsius"].diff(4).fillna(0)

    # ── 辐照与光伏代理 ────────────────────────────────────────────────────────
    if "ghi_mean" in df.columns:
        # 有效辐照 = 实际辐照 × (1 - 云量折减)
        if "tcc_mean" in df.columns:
            df["effective_ghi"] = df["ghi_mean"] * (1.0 - 0.7 * df["tcc_mean"].clip(0, 1))
        else:
            df["effective_ghi"] = df["ghi_mean"]
        # 辐照变化率（光伏出力急变 → 价格急变）
        df["ghi_diff4"] = df["ghi_mean"].diff(4).fillna(0)
        df["effective_ghi_diff4"] = df["effective_ghi"].diff(4).fillna(0)

    # ── 云量 ──────────────────────────────────────────────────────────────────
    if "tcc_mean" in df.columns:
        df["tcc_celsius"] = df["tcc_mean"]    # 保留原始 (0-1)
        # 多云标记（强云遮 → 光伏崩塌风险）
        df["is_heavy_cloud"] = (df["tcc_mean"] > 0.7).astype(float)

    return df


# ---------------------------------------------------------------------------
# Step 4：日内相对位置特征（对标现有 FeatureEngineer 的 daily_z 体系）
# ---------------------------------------------------------------------------

def _add_intraday_relative_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    对气象特征列构造日内 z-score 和 rank_pct，
    与现有 net_load_pred_daily_z 等特征形成同一语义空间。

    注意：此函数操作的 df 已经是单日 96 行的数据，
    或者在多日合并后的全量 df 上按 date 分组调用。
    """
    df = df.copy()
    target_cols = [
        c for c in [
            "wind_speed_100m", "wind_power_proxy",
            "effective_ghi", "t2m_celsius",
            "cooling_load_proxy", "heating_load_proxy",
        ]
        if c in df.columns
    ]
    for col in target_cols:
        mean_ = df[col].mean()
        std_ = df[col].std()
        if std_ > 1e-8:
            df[f"{col}_daily_z"] = (df[col] - mean_) / std_
        else:
            df[f"{col}_daily_z"] = 0.0

        min_ = df[col].min()
        max_ = df[col].max()
        rng = max_ - min_
        if rng > 1e-8:
            df[f"{col}_daily_range_pos"] = (df[col] - min_) / rng
        else:
            df[f"{col}_daily_range_pos"] = 0.5

        df[f"{col}_daily_rank_pct"] = df[col].rank(pct=True)

    return df


# ---------------------------------------------------------------------------
# Step 5：日级别汇总特征（用于 window rerank 候选特征）
# ---------------------------------------------------------------------------

def compute_day_level_features(df_day: pd.DataFrame) -> Dict[str, float]:
    """
    给定单日 96 行气象 DataFrame，返回日级别标量特征字典。
    这些特征会被追加到 window rerank 候选特征中。
    """
    feats: Dict[str, float] = {}

    # 风速汇总
    if "wind_speed_100m" in df_day.columns:
        ws = df_day["wind_speed_100m"]
        feats["day_wind_mean"] = float(ws.mean())
        feats["day_wind_max"] = float(ws.max())
        feats["day_wind_min"] = float(ws.min())
        feats["day_wind_std"] = float(ws.std())
        feats["day_wind_cv"] = feats["day_wind_std"] / (feats["day_wind_mean"] + 1e-6)
        # 高风速时段比例（风速>10m/s，风电出力强，价格趋低）
        feats["day_high_wind_ratio"] = float((ws > 10.0).mean())
        # 低风速时段比例（风速<3m/s，风电几乎停机）
        feats["day_low_wind_ratio"] = float((ws < 3.0).mean())

    # 辐照汇总
    if "effective_ghi" in df_day.columns:
        ghi = df_day["effective_ghi"]
        feats["day_ghi_mean"] = float(ghi.mean())
        feats["day_ghi_max"] = float(ghi.max())
        feats["day_ghi_sum"] = float(ghi.sum())   # 日总辐照量（与光伏日发电量正相关）
        feats["day_solar_hours"] = float((ghi > 50).sum()) / SLOTS_PER_HOUR  # 有效日照小时数

    # 云量汇总
    if "tcc_mean" in df_day.columns:
        tcc = df_day["tcc_mean"]
        feats["day_cloud_mean"] = float(tcc.mean())
        feats["day_heavy_cloud_ratio"] = float((tcc > 0.7).mean())
        # 云量变化剧烈程度（标准差大 → 光伏出力剧烈波动 → 价格难预测）
        feats["day_cloud_std"] = float(tcc.std())

    # 温度汇总
    if "t2m_celsius" in df_day.columns:
        t = df_day["t2m_celsius"]
        feats["day_temp_mean"] = float(t.mean())
        feats["day_temp_max"] = float(t.max())
        feats["day_temp_range"] = float(t.max() - t.min())
        feats["day_cooling_degree"] = float(df_day.get("cooling_load_proxy", pd.Series(0)).sum())
        feats["day_heating_degree"] = float(df_day.get("heating_load_proxy", pd.Series(0)).sum())

    # 综合判断：预期价格波动率代理
    # 高净负荷压力 + 低风速 + 多云 → 价格波动大 → 套利机会更多但风险更高
    wind_pressure = 1.0 - feats.get("day_high_wind_ratio", 0.5)
    solar_pressure = 1.0 - min(feats.get("day_solar_hours", 6.0) / 12.0, 1.0)
    cloud_pressure = feats.get("day_heavy_cloud_ratio", 0.3)
    feats["day_price_volatility_proxy"] = (
        0.4 * wind_pressure + 0.35 * solar_pressure + 0.25 * cloud_pressure
    )

    return feats


# ---------------------------------------------------------------------------
# 主类：NWPFeatureBuilder
# ---------------------------------------------------------------------------

class NWPFeatureBuilder:
    """
    批量处理 NWP nc 文件目录，输出两张 DataFrame：

    1. slot_features：(date, slot=0..95) 级别的气象特征，
       用于 left-join 到现有主特征表（按 date + slot 对齐）。

    2. day_features：(date,) 级别的日汇总特征，
       用于追加到 window rerank 候选特征中。

    典型用法：
        builder = NWPFeatureBuilder(nwp_dir="data/all_nc")
        builder.build(date_range=pd.date_range("2024-01-01", "2024-12-31"))
        slot_df = builder.slot_features   # 索引: MultiIndex(date, slot)
        day_df  = builder.day_features    # 索引: date
    """

    def __init__(
        self,
        nwp_dir: str,
        nc_date_format: str = "%Y%m%d",
        interpolation: str = "linear",
    ):
        """
        Parameters
        ----------
        nwp_dir : str
            存放 nc 文件的目录，例如 "data/all_nc"。
            文件命名示例：20240101.nc（发布日）。
        nc_date_format : str
            文件名中日期的 strftime 格式，默认 "%Y%m%d"。
        interpolation : str
            时间插值方式，"linear"（默认）或 "cubic"。
        """
        self.nwp_dir = Path(nwp_dir)
        self.nc_date_format = nc_date_format
        self.interpolation = interpolation
        self.slot_features: Optional[pd.DataFrame] = None
        self.day_features: Optional[pd.DataFrame] = None
        self._built = False

    # ------------------------------------------------------------------
    # 内部：扫描目录，建立 {forecast_date: nc_path} 映射
    # ------------------------------------------------------------------
    def _scan_nc_files(self) -> Dict[pd.Timestamp, Path]:
        """
        扫描 nwp_dir，返回 {预报日期: nc文件路径} 字典。
        文件名为发布日，预报日 = 发布日 + 1天。
        """
        mapping: Dict[pd.Timestamp, Path] = {}
        if not self.nwp_dir.exists():
            raise FileNotFoundError(f"NWP 目录不存在：{self.nwp_dir}")

        for nc_file in sorted(self.nwp_dir.glob("*.nc")):
            stem = nc_file.stem
            try:
                publish_date = pd.to_datetime(stem, format=self.nc_date_format)
                forecast_date = publish_date + pd.Timedelta(days=1)
                mapping[forecast_date] = nc_file
            except ValueError:
                logger.debug(f"无法解析文件名日期：{nc_file.name}，跳过")
                continue

        logger.info(f"扫描到 {len(mapping)} 个 NWP 文件，日期范围："
                    f"{min(mapping) if mapping else 'N/A'} ~ "
                    f"{max(mapping) if mapping else 'N/A'}")
        return mapping

    # ------------------------------------------------------------------
    # 内部：处理单日，返回 (slot_df_96行, day_feat_dict)
    # ------------------------------------------------------------------
    def _process_one_day(
        self, forecast_date: pd.Timestamp, nc_path: Path
    ) -> Tuple[Optional[pd.DataFrame], Optional[Dict[str, float]]]:

        df_hourly = _load_one_nc(nc_path)
        if df_hourly is None:
            return None, None

        # 插值到 15 分钟
        df_15m = _interpolate_to_15min(df_hourly)

        # 添加物理派生特征
        df_15m = _add_derived_features(df_15m)

        # 添加日内相对位置特征
        df_15m = _add_intraday_relative_features(df_15m)

        # 日级别汇总
        day_feats = compute_day_level_features(df_15m)

        # 加入 date 列，方便后续 join
        df_15m["date"] = forecast_date.date()

        return df_15m, day_feats

    # ------------------------------------------------------------------
    # 公开：build()
    # ------------------------------------------------------------------
    def build(
        self,
        date_range: Optional[pd.DatetimeIndex] = None,
    ) -> "NWPFeatureBuilder":
        """
        批量构建所有日期的气象特征。

        Parameters
        ----------
        date_range : Optional[pd.DatetimeIndex]
            指定需要的预报日期范围。None 则处理目录中所有文件。
        """
        nc_map = self._scan_nc_files()

        if date_range is not None:
            date_set = set(pd.Timestamp(d).normalize() for d in date_range)
            nc_map = {
                d: p for d, p in nc_map.items()
                if pd.Timestamp(d).normalize() in date_set
            }
            logger.info(f"筛选后剩余 {len(nc_map)} 个文件匹配指定日期范围")

        slot_records: List[pd.DataFrame] = []
        day_records: List[Dict] = []

        for forecast_date, nc_path in sorted(nc_map.items()):
            df_slot, day_feats = self._process_one_day(forecast_date, nc_path)
            if df_slot is not None:
                slot_records.append(df_slot)
            if day_feats is not None:
                day_feats["date"] = forecast_date.date()
                day_records.append(day_feats)

        if not slot_records:
            logger.warning("未成功处理任何 NWP 文件，slot_features 为空")
            self.slot_features = pd.DataFrame()
            self.day_features = pd.DataFrame()
        else:
            self.slot_features = pd.concat(slot_records, ignore_index=True)
            self.day_features = pd.DataFrame(day_records).set_index("date")

        self._built = True
        logger.info(
            f"NWP 特征构建完成："
            f"slot_features shape={self.slot_features.shape}, "
            f"day_features shape={self.day_features.shape}"
        )
        return self

    # ------------------------------------------------------------------
    # 公开：get_slot_feature_cols()
    # ------------------------------------------------------------------
    def get_slot_feature_cols(self) -> List[str]:
        """返回 slot_features 中用于模型的特征列名（排除 date/slot）。"""
        if not self._built or self.slot_features is None:
            return []
        exclude = {"date", "slot"}
        return [c for c in self.slot_features.columns if c not in exclude]

    def get_day_feature_cols(self) -> List[str]:
        """返回 day_features 中的特征列名（排除 date）。"""
        if not self._built or self.day_features is None:
            return []
        return list(self.day_features.columns)


# ---------------------------------------------------------------------------
# 接入现有管线的工具函数
# ---------------------------------------------------------------------------

def merge_nwp_into_main_df(
    main_df: pd.DataFrame,
    nwp_builder: NWPFeatureBuilder,
    date_col: str = "date",
    slot_col: str = "slot",
) -> pd.DataFrame:
    """
    将 NWP slot_features 左连接到现有主特征 DataFrame。

    Parameters
    ----------
    main_df : pd.DataFrame
        现有主特征表，必须包含 date_col 和 slot_col 两列。
        date_col 应为 datetime.date 或可转换为 date 的类型。
    nwp_builder : NWPFeatureBuilder
        已调用 build() 的实例。
    date_col, slot_col : str
        主表中日期列和 slot 列的列名。

    Returns
    -------
    pd.DataFrame
        拼入气象特征后的主表（行数不变，新增气象列）。
        NWP 缺失值保留为 NaN，并额外生成 nwp_missing_flag。
        后续由 FeatureEngineer.prepare_matrix() 使用训练集 median 统一填充。
    """
    if not nwp_builder._built or nwp_builder.slot_features is None:
        raise RuntimeError("NWPFeatureBuilder 尚未调用 build()，请先执行 build()")

    slot_feats = nwp_builder.slot_features.copy()

    # 统一 date 类型为 python date
    slot_feats["date"] = pd.to_datetime(slot_feats["date"]).dt.date
    main_df = main_df.copy()
    main_df[date_col] = pd.to_datetime(main_df[date_col]).dt.date

    # 左连接
    merged = main_df.merge(
        slot_feats,
        left_on=[date_col, slot_col],
        right_on=["date", "slot"],
        how="left",
        suffixes=("", "_nwp_dup"),
    )

    # 删除重复的 date/slot 列（来自右表）
    dup_cols = [c for c in merged.columns if c.endswith("_nwp_dup")]
    drop_cols = dup_cols.copy()
    if "date_nwp" in merged.columns:
        drop_cols.append("date_nwp")
    if "slot_nwp" in merged.columns:
        drop_cols.append("slot_nwp")

    merged.drop(columns=drop_cols, errors="ignore", inplace=True)

    # 气象特征缺失（该日无 nc 文件）填 0
    nwp_cols = nwp_builder.get_slot_feature_cols()
    existing_nwp_cols = [c for c in nwp_cols if c in merged.columns]
    # merged[existing_nwp_cols] = merged[existing_nwp_cols].fillna(0.0)
    if existing_nwp_cols:
        merged["nwp_missing_flag"] = (
            merged[existing_nwp_cols].isna().all(axis=1).astype(int)
        )

    # 不要在这里 fillna(0.0)
    # 后续由 prepare_matrix() 使用训练集 median 统一填充。

    logger.info(
        f"NWP 特征已合并到主表："
        f"主表行数={len(main_df)}，合并后={len(merged)}，"
        f"新增 NWP 特征列数={len(existing_nwp_cols)}"
    )
    return merged


def merge_nwp_day_into_window_candidates(
    candidates_df: pd.DataFrame,
    nwp_builder: NWPFeatureBuilder,
    date_col: str = "date",
) -> pd.DataFrame:
    """
    将 NWP day_features（日级别汇总）左连接到 window rerank 候选 DataFrame。

    候选表每行一个 (date, tc, td) 三元组，
    day_features 的每个日级特征会被广播到当天所有候选行。

    Parameters
    ----------
    candidates_df : pd.DataFrame
        window rerank 候选表，必须包含 date_col。
    nwp_builder : NWPFeatureBuilder
        已调用 build() 的实例。
    date_col : str
        候选表中日期列的列名。

    Returns
    -------
    pd.DataFrame
        追加了 day_features 的候选表。
    """
    if not nwp_builder._built or nwp_builder.day_features is None:
        raise RuntimeError("NWPFeatureBuilder 尚未调用 build()，请先执行 build()")

    day_feats = nwp_builder.day_features.reset_index()
    day_feats["date"] = pd.to_datetime(day_feats["date"]).dt.date

    candidates = candidates_df.copy()
    candidates[date_col] = pd.to_datetime(candidates[date_col]).dt.date

    merged = candidates.merge(
        day_feats,
        left_on=date_col,
        right_on="date",
        how="left",
        suffixes=("", "_day_dup"),
    )

    dup_cols = [c for c in merged.columns if c.endswith("_day_dup")]
    merged.drop(columns=dup_cols, errors="ignore", inplace=True)
    if "date_y" in merged.columns:
        merged.drop(columns=["date_y"], inplace=True)
    if "date_x" in merged.columns:
        merged.rename(columns={"date_x": date_col}, inplace=True)

    day_cols = nwp_builder.get_day_feature_cols()
    existing_day_cols = [c for c in day_cols if c in merged.columns]
    merged[existing_day_cols] = merged[existing_day_cols].fillna(0.0)

    logger.info(
        f"NWP 日特征已合并到候选表：新增列数={len(existing_day_cols)}"
    )
    return merged


# ---------------------------------------------------------------------------
# config.yaml 片段生成工具
# ---------------------------------------------------------------------------

def generate_config_snippet(nwp_builder: NWPFeatureBuilder) -> str:
    """
    根据实际构建的特征列，生成对应的 config.yaml 片段，
    方便粘贴到 configs/config.yaml 的 competition_features 下。
    """
    slot_cols = nwp_builder.get_slot_feature_cols()
    day_cols = nwp_builder.get_day_feature_cols()

    lines = [
        "# ── 自动生成的 NWP 特征配置片段 ──",
        "# 粘贴到 config.yaml 的 competition_features 下",
        "",
        "competition_features:",
        "  nwp_slot_feature_cols:",
    ]
    for c in sorted(slot_cols):
        lines.append(f"    - {c}")
    lines += [
        "",
        "  nwp_day_feature_cols:",
    ]
    for c in sorted(day_cols):
        lines.append(f"    - {c}")

    return "\n".join(lines)

def build_or_load_nwp_features(
    nwp_dir: str,
    parquet_dir: str = "data/processed/nwp",
    force_rebuild: bool = False,
    nc_date_format: str = "%Y%m%d",
) -> NWPFeatureBuilder:
    """
    构建或读取 NWP parquet 缓存。

    第一次运行：
      - 从原始 .nc 文件读取；
      - 做空间聚合、15分钟插值、派生特征；
      - 保存为 parquet。

    后续运行：
      - 直接读取 parquet；
      - 避免每次训练都重新扫描 13GB nc 文件。

    Returns
    -------
    NWPFeatureBuilder
        已经设置好 slot_features / day_features / _built 的 builder。
    """
    parquet_dir = Path(parquet_dir)
    parquet_dir.mkdir(parents=True, exist_ok=True)

    slot_path = parquet_dir / "nwp_slot_features.parquet"
    day_path = parquet_dir / "nwp_day_features.parquet"

    builder = NWPFeatureBuilder(
        nwp_dir=nwp_dir,
        nc_date_format=nc_date_format,
    )

    if (
        not force_rebuild
        and slot_path.exists()
        and day_path.exists()
    ):
        slot_features = pd.read_parquet(slot_path)
        day_features = pd.read_parquet(day_path)

        # 统一 date 类型，保证后续 merge 稳定。
        if "date" not in slot_features.columns:
            raise KeyError(f"{slot_path} 缺少 date 列")

        slot_features["date"] = pd.to_datetime(slot_features["date"]).dt.date
        slot_features["slot"] = slot_features["slot"].astype(int)

        # day_features 可能以 index 保存，也可能以 date 列保存，二者都兼容。
        if "date" in day_features.columns:
            day_features["date"] = pd.to_datetime(day_features["date"]).dt.date
            day_features = day_features.set_index("date")
        else:
            day_features.index = pd.to_datetime(day_features.index).date

        builder.slot_features = slot_features
        builder.day_features = day_features
        builder._built = True

        logger.info(
            "已从 parquet 读取 NWP 特征：slot=%s, day=%s",
            builder.slot_features.shape,
            builder.day_features.shape,
        )
        return builder

    # 第一次或强制重建：从 nc 构建。
    logger.info("开始从原始 nc 构建 NWP 特征：%s", nwp_dir)
    builder.build()

    if builder.slot_features is None or builder.slot_features.empty:
        raise RuntimeError("NWP slot_features 为空，请检查 nc 目录和文件格式。")

    builder.slot_features.to_parquet(slot_path, index=False)
    builder.day_features.to_parquet(day_path, index=True)

    logger.info("NWP slot 特征已保存到：%s", slot_path)
    logger.info("NWP day 特征已保存到：%s", day_path)

    return builder

# ---------------------------------------------------------------------------
# FeatureEngineer 补丁：apply_nwp_patch()
# ---------------------------------------------------------------------------

def apply_nwp_patch_to_feature_engineer(
    feature_engineer_instance,
    nwp_builder: NWPFeatureBuilder,
) -> None:
    """
    对现有 FeatureEngineer 实例打补丁，在其 transform() 调用后
    自动追加 NWP 特征。

    使用方式（在 data/feature_engineering.py 的 FeatureEngineer 外部调用）：

        fe = FeatureEngineer(config)
        nwp_builder = NWPFeatureBuilder("data/all_nc").build()
        apply_nwp_patch_to_feature_engineer(fe, nwp_builder)

        # 之后正常调用 fe.transform(df) 即可，NWP 特征会自动加入

    原理：猴子补丁替换 transform() 方法，在原始逻辑执行后追加 merge。
    注意：这不修改任何源文件，不需要改动现有代码结构。
    """
    original_transform = feature_engineer_instance.transform

    def patched_transform(df, *args, **kwargs):
        result = original_transform(df, *args, **kwargs)
        result = merge_nwp_into_main_df(result, nwp_builder)
        return result

    feature_engineer_instance.transform = patched_transform
    logger.info("NWP 补丁已应用到 FeatureEngineer.transform()")


# ---------------------------------------------------------------------------
# 独立测试入口
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
    )

    if len(sys.argv) < 2:
        print("用法：python nwp_feature_engineer.py <nwp_dir> [output_dir]")
        print("示例：python nwp_feature_engineer.py data/all_nc data/nwp_features")
        sys.exit(0)

    nwp_dir = sys.argv[1]
    output_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("data/nwp_features")
    output_dir.mkdir(parents=True, exist_ok=True)

    builder = NWPFeatureBuilder(nwp_dir=nwp_dir)
    builder.build()

    if not builder.slot_features.empty:
        slot_path = output_dir / "nwp_slot_features.parquet"
        day_path = output_dir / "nwp_day_features.parquet"
        builder.slot_features.to_parquet(slot_path, index=False)
        builder.day_features.to_parquet(day_path)
        logger.info(f"slot_features 已保存：{slot_path}")
        logger.info(f"day_features 已保存：{day_path}")

        # 打印 config 片段
        print("\n" + "=" * 60)
        print(generate_config_snippet(builder))
        print("=" * 60)

        # 打印前5行预览
        print("\n[slot_features 前5行预览]")
        print(builder.slot_features.head())
        print("\n[day_features 前3行预览]")
        print(builder.day_features.head(3))
    else:
        logger.error("未生成任何特征，请检查 nwp_dir 路径和文件格式")
