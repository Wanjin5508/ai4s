# Feature Inventory

本文档对齐当前 `configs/config.yaml` 与
`src/energy_pipeline/data/feature_engineering.py::FeatureEngineer.get_model_features()`，
列出当前进入价格模型训练矩阵的特征，并说明每个主要配置开关会影响哪些特征。

024 锚点配置下，模型特征总数为 **191**。消融实验分支会临时调整
`configs/config.yaml`，具体实验特征数以第 5 节对应实验记录为准。

## 1. 特征入口

模型特征只从以下入口产生：

- 原始边界条件列：`competition_features.raw_feature_cols`
- 时间特征：`FeatureEngineer.add_time_features()`
- 电力系统供需特征：`FeatureEngineer.add_power_system_features()`
- 物理清洗衍生特征：`data.physical_cleaning`
- 日内上下文特征：`FeatureEngineer.add_intraday_context_features()`
- 日内 rank/top-bottom 特征：`FeatureEngineer.add_intraday_rank_features()`
- 交互特征：`FeatureEngineer.add_interaction_features()`
- 历史价格画像特征：`FeatureEngineer.apply_price_profile()`
- 气象特征：`weather.*`

`competition_features.forbidden_keywords: [实际值]` 会阻止包含真实值泄漏的列进入模型。

## 2. 当前实际启用特征

### 2.1 原始边界条件特征

配置来源：

```yaml
competition_features.raw_feature_cols
```

当前启用 7 个：

```text
系统负荷预测值
风光总加预测值
联络线预测值
风电预测值
光伏预测值
水电预测值
非市场化机组预测值
```

### 2.2 时间特征

当前没有独立 YAML 开关，始终进入模型。

当前启用 16 个：

```text
hour
minute
dayofweek
month
day
is_weekend
slot
slot_sin
slot_cos
dow_sin
dow_cos
month_sin
month_cos
is_morning_peak
is_evening_peak
is_peak_hour
```

### 2.3 电力系统供需特征

配置来源：

```yaml
feature_engineering.bidding_space_features.legacy_supply_demand_gap_mode
feature_engineering.tie_direction_features
```

当前 `legacy_supply_demand_gap_mode: old`，因此：

- `bidding_space_pred` 始终使用攻略公式：
  `系统负荷预测值 - 风光总加预测值 - 水电预测值 + 联络线预测值 - 非市场化机组预测值`
- `legacy_supply_demand_gap` / `supply_demand_gap` 使用旧实验口径：
  `系统负荷预测值 - 风光总加预测值 - 水电预测值 - 联络线预测值 - 非市场化机组预测值`

当前 `tie_direction_features.enabled: false`，所以联络线方向扩展特征不进入模型。

当前启用 19 个：

```text
net_load_pred
bidding_space_pred
bidding_space_physical_pred
supply_pred
free_supply_pred
supply_demand_gap
legacy_supply_demand_gap
renewable_ratio
bidding_space_load_ratio
bidding_space_physical_load_ratio
free_supply_load_ratio
wind_ratio_in_renewable
pv_ratio_in_renewable
tie_load_ratio
hydro_load_ratio
non_market_load_ratio
wind_pv_consistency_gap
bidding_minus_net_load
bidding_physical_minus_raw
```

如果开启：

```yaml
feature_engineering.tie_direction_features.enabled: true
```

并保持子开关为 `true`，会额外加入：

```text
bidding_space_tie_minus_pred
bidding_space_tie_effect
tie_export_flag
tie_import_flag
tie_bidding_ratio
```

### 2.4 物理清洗衍生特征

配置来源：

```yaml
data.physical_cleaning.enabled: true
data.physical_cleaning.nonnegative_boundary_cols
data.physical_cleaning.solar_daylight_hours
data.physical_cleaning.wind_solar_consistency_ratio_threshold
```

当前启用 28 个。

每个 `nonnegative_boundary_cols` 中的列都会生成 3 个特征：

```text
{col}_nonneg
{col}_negative_flag
{col}_negative_magnitude
```

当前对应列：

```text
系统负荷预测值_nonneg
系统负荷预测值_negative_flag
系统负荷预测值_negative_magnitude
风光总加预测值_nonneg
风光总加预测值_negative_flag
风光总加预测值_negative_magnitude
风电预测值_nonneg
风电预测值_negative_flag
风电预测值_negative_magnitude
光伏预测值_nonneg
光伏预测值_negative_flag
光伏预测值_negative_magnitude
水电预测值_nonneg
水电预测值_negative_flag
水电预测值_negative_magnitude
非市场化机组预测值_nonneg
非市场化机组预测值_negative_flag
非市场化机组预测值_negative_magnitude
```

额外物理一致性特征：

```text
is_solar_night
光伏预测值_night_negative_flag
光伏预测值_night_negative_magnitude
光伏预测值_daylight_negative_flag
风光分项合计预测值_nonneg
风光总加_分项合计_gap
风光总加_分项合计_gap_abs
风光总加_分项合计_gap_ratio
风光总加_分项不一致_flag
风光总加_reconciled_pred
```

如果关闭：

```yaml
data.physical_cleaning.enabled: false
```

以上 28 个特征不会进入模型，同时 `bidding_space_physical_pred` 会退化使用原始列的非负 clip 逻辑。

### 2.5 日内上下文特征

当前没有独立 YAML 开关，始终进入模型。

基础列：

```text
系统负荷预测值
风光总加预测值
风电预测值
光伏预测值
net_load_pred
bidding_space_pred
bidding_space_physical_pred
supply_demand_gap
```

每个基础列生成：

```text
{col}_daily_mean
{col}_daily_z
{col}_daily_range_pos
{col}_diff1
{col}_diff4
{col}_diff8
{col}_diff16
```

当前启用 56 个：

```text
系统负荷预测值_daily_mean
系统负荷预测值_daily_z
系统负荷预测值_daily_range_pos
系统负荷预测值_diff1
系统负荷预测值_diff4
系统负荷预测值_diff8
系统负荷预测值_diff16
风光总加预测值_daily_mean
风光总加预测值_daily_z
风光总加预测值_daily_range_pos
风光总加预测值_diff1
风光总加预测值_diff4
风光总加预测值_diff8
风光总加预测值_diff16
风电预测值_daily_mean
风电预测值_daily_z
风电预测值_daily_range_pos
风电预测值_diff1
风电预测值_diff4
风电预测值_diff8
风电预测值_diff16
光伏预测值_daily_mean
光伏预测值_daily_z
光伏预测值_daily_range_pos
光伏预测值_diff1
光伏预测值_diff4
光伏预测值_diff8
光伏预测值_diff16
net_load_pred_daily_mean
net_load_pred_daily_z
net_load_pred_daily_range_pos
net_load_pred_diff1
net_load_pred_diff4
net_load_pred_diff8
net_load_pred_diff16
bidding_space_pred_daily_mean
bidding_space_pred_daily_z
bidding_space_pred_daily_range_pos
bidding_space_pred_diff1
bidding_space_pred_diff4
bidding_space_pred_diff8
bidding_space_pred_diff16
bidding_space_physical_pred_daily_mean
bidding_space_physical_pred_daily_z
bidding_space_physical_pred_daily_range_pos
bidding_space_physical_pred_diff1
bidding_space_physical_pred_diff4
bidding_space_physical_pred_diff8
bidding_space_physical_pred_diff16
supply_demand_gap_daily_mean
supply_demand_gap_daily_z
supply_demand_gap_daily_range_pos
supply_demand_gap_diff1
supply_demand_gap_diff4
supply_demand_gap_diff8
supply_demand_gap_diff16
```

### 2.6 日内 rank/top-bottom 特征

当前没有独立 YAML 开关，始终进入模型。

基础列：

```text
系统负荷预测值
风光总加预测值
net_load_pred
bidding_space_pred
bidding_space_physical_pred
supply_demand_gap
renewable_ratio
```

每个基础列生成：

```text
{col}_daily_rank_pct
{col}_is_daily_top8
{col}_is_daily_bottom8
```

当前启用 21 个：

```text
系统负荷预测值_daily_rank_pct
系统负荷预测值_is_daily_top8
系统负荷预测值_is_daily_bottom8
风光总加预测值_daily_rank_pct
风光总加预测值_is_daily_top8
风光总加预测值_is_daily_bottom8
net_load_pred_daily_rank_pct
net_load_pred_is_daily_top8
net_load_pred_is_daily_bottom8
bidding_space_pred_daily_rank_pct
bidding_space_pred_is_daily_top8
bidding_space_pred_is_daily_bottom8
bidding_space_physical_pred_daily_rank_pct
bidding_space_physical_pred_is_daily_top8
bidding_space_physical_pred_is_daily_bottom8
supply_demand_gap_daily_rank_pct
supply_demand_gap_is_daily_top8
supply_demand_gap_is_daily_bottom8
renewable_ratio_daily_rank_pct
renewable_ratio_is_daily_top8
renewable_ratio_is_daily_bottom8
```

### 2.7 交互特征

当前没有独立 YAML 开关，始终进入模型。

当前启用 11 个：

```text
net_load_x_slot_sin
net_load_x_slot_cos
bidding_space_x_slot_sin
bidding_space_x_slot_cos
bidding_physical_x_slot_sin
bidding_physical_x_slot_cos
renewable_ratio_x_slot_sin
renewable_ratio_x_slot_cos
supply_gap_x_is_peak_hour
bidding_space_x_is_peak_hour
bidding_physical_x_is_peak_hour
```

### 2.8 历史价格画像特征

当前没有独立 YAML 开关，始终进入模型。

注意：这些特征只由训练折拟合出的价格 profile 生成，验证/测试复用训练折 profile，避免标签泄漏。

当前启用 8 个：

```text
price_profile_slot
price_profile_dow_slot
price_profile_month_slot
price_profile_blend
price_profile_slot_minus_global
price_profile_dow_slot_minus_slot
price_profile_month_slot_minus_slot
price_profile_rank_by_slot
```

### 2.9 气象特征

总开关：

```yaml
weather.enabled: true
```

若关闭 `weather.enabled`，所有 `weather_*` 特征都不会进入模型。

当前气象相关特征共 25 个。

#### 2.9.1 粗区域空间统计天气特征

配置来源：

```yaml
weather.variables: [ghi, t2m, u100, v100]
weather.lat_bounds: [37.0, 43.5]
weather.lon_bounds: [97.0, 112.0]
weather.spatial_stats: [max, min]
```

其中：

- `weather.variables` 决定变量集合；
- `weather.spatial_stats` 决定列名后缀；
- `weather.lat_bounds/lon_bounds` 只影响聚合区域，不改变列名。

当前启用 8 个：

```text
weather_ghi_max
weather_ghi_min
weather_t2m_max
weather_t2m_min
weather_u100_max
weather_u100_min
weather_v100_max
weather_v100_min
```

#### 2.9.2 天气派生代表值特征

配置来源：

```yaml
weather.variables
weather.spatial_stats
```

当前 `u100/v100/t2m` 存在，因此生成 4 个代表值特征：

```text
weather_wind100_speed_mean
weather_wind100_dir_sin
weather_wind100_dir_cos
weather_t2m_c_mean
```

注意：当前 `spatial_stats: [max, min]` 不会直接生成 `weather_xxx_mean`，但代码会用 `(min + max) / 2` 作为代表值来生成上述派生特征。

#### 2.9.3 极端天气饱和特征

配置来源：

```yaml
weather.saturation.enabled: true
weather.saturation.wind_speed_cap: 25.0
weather.saturation.ghi_cap: 1000.0
weather.saturation.temperature_cold_c: -20.0
weather.saturation.temperature_hot_c: 35.0
```

当前启用 9 个：

```text
weather_wind100_speed_capped
weather_wind100_speed_over_cap_flag
weather_wind100_speed_cap_excess
weather_ghi_capped
weather_ghi_over_cap_flag
weather_ghi_cap_excess
weather_t2m_cold_degree
weather_t2m_hot_degree
weather_t2m_extreme_flag
```

如果关闭：

```yaml
weather.saturation.enabled: false
```

以上 9 个特征不会进入模型。

#### 2.9.4 天气日级 summary 特征

配置来源：

```yaml
weather.include_daily_summary: false
```

当前关闭，因此没有 `weather_*_daily_mean` / `weather_*_daily_z` /
`weather_*_daily_range_pos` 进入模型。

如果开启，在当前 `variables=[ghi,t2m,u100,v100]` 与 `spatial_stats=[max,min]`
下，会基于以下 12 个天气基础列：

```text
weather_ghi_max
weather_ghi_min
weather_t2m_max
weather_t2m_min
weather_u100_max
weather_u100_min
weather_v100_max
weather_v100_min
weather_wind100_speed_mean
weather_wind100_dir_sin
weather_wind100_dir_cos
weather_t2m_c_mean
```

为每列生成：

```text
{col}_daily_mean
{col}_daily_z
{col}_daily_range_pos
```

即额外增加 36 个天气日级 summary 特征。

#### 2.9.5 区域加权天气总开关

配置来源：

```yaml
weather.regional.enabled: true
```

如果关闭 `weather.regional.enabled`，以下两类区域加权天气特征均不会进入模型：

- `weather_load_*`
- `weather_renewable_*`

#### 2.9.6 负荷侧城市高斯核天气特征

配置来源：

```yaml
weather.regional.load_city_weighted.enabled: false
weather.regional.load_city_weighted.features: [t2m, wind100_speed, ghi]
```

当前关闭，因此没有 `weather_load_*` 特征进入模型。

如果开启，并保持当前 `features`，会加入 7 个：

```text
weather_load_t2m_weighted
weather_load_t2m_c_weighted
weather_load_cold_degree
weather_load_hot_degree
weather_load_extreme_flag
weather_load_wind100_speed_weighted
weather_load_ghi_weighted
```

其中 `cities`、`gaussian_sigma_deg`、`min_total_weight` 只影响加权数值，不改变列名。

#### 2.9.7 新能源侧数据驱动区域天气特征

配置来源：

```yaml
weather.regional.renewable_data_driven.enabled: true
weather.regional.renewable_data_driven.candidate_lat_bounds: [37.0, 43.5]
weather.regional.renewable_data_driven.candidate_lon_bounds: [97.0, 113.5]
weather.regional.renewable_data_driven.top_k: 120
weather.regional.renewable_data_driven.min_samples: 240
weather.regional.renewable_data_driven.min_abs_corr: 0.05
weather.regional.renewable_data_driven.add_ramp_features: true
weather.regional.renewable_data_driven.targets
```

当前启用 4 个：

```text
weather_renewable_wind_speed_weighted
weather_renewable_wind_speed_weighted_hourly_diff
weather_renewable_pv_ghi_weighted
weather_renewable_pv_ghi_weighted_hourly_diff
```

其中：

- `targets[].output_col` 决定基础列名；
- `add_ramp_features: true` 决定是否增加 `{output_col}_hourly_diff`；
- `candidate_lat_bounds/candidate_lon_bounds/top_k/min_samples/min_abs_corr/corr_direction`
  只影响数据驱动权重，不改变列名；
- 权重只应由训练折拟合，再复用到验证/测试，避免验证集或测试集分布参与空间权重选择。

## 3. 当前总特征清单

以下是当前 `FeatureEngineer.get_model_features()` 返回的完整 191 列：

```text
系统负荷预测值
风光总加预测值
联络线预测值
风电预测值
光伏预测值
水电预测值
非市场化机组预测值
hour
minute
dayofweek
month
day
is_weekend
slot
slot_sin
slot_cos
dow_sin
dow_cos
month_sin
month_cos
is_morning_peak
is_evening_peak
is_peak_hour
net_load_pred
bidding_space_pred
bidding_space_physical_pred
supply_pred
free_supply_pred
supply_demand_gap
legacy_supply_demand_gap
renewable_ratio
bidding_space_load_ratio
bidding_space_physical_load_ratio
free_supply_load_ratio
wind_ratio_in_renewable
pv_ratio_in_renewable
tie_load_ratio
hydro_load_ratio
non_market_load_ratio
wind_pv_consistency_gap
bidding_minus_net_load
bidding_physical_minus_raw
系统负荷预测值_nonneg
系统负荷预测值_negative_flag
系统负荷预测值_negative_magnitude
风光总加预测值_nonneg
风光总加预测值_negative_flag
风光总加预测值_negative_magnitude
风电预测值_nonneg
风电预测值_negative_flag
风电预测值_negative_magnitude
光伏预测值_nonneg
光伏预测值_negative_flag
光伏预测值_negative_magnitude
水电预测值_nonneg
水电预测值_negative_flag
水电预测值_negative_magnitude
非市场化机组预测值_nonneg
非市场化机组预测值_negative_flag
非市场化机组预测值_negative_magnitude
is_solar_night
光伏预测值_night_negative_flag
光伏预测值_night_negative_magnitude
光伏预测值_daylight_negative_flag
风光分项合计预测值_nonneg
风光总加_分项合计_gap
风光总加_分项合计_gap_abs
风光总加_分项合计_gap_ratio
风光总加_分项不一致_flag
风光总加_reconciled_pred
系统负荷预测值_daily_mean
系统负荷预测值_daily_z
系统负荷预测值_daily_range_pos
系统负荷预测值_diff1
系统负荷预测值_diff4
系统负荷预测值_diff8
系统负荷预测值_diff16
风光总加预测值_daily_mean
风光总加预测值_daily_z
风光总加预测值_daily_range_pos
风光总加预测值_diff1
风光总加预测值_diff4
风光总加预测值_diff8
风光总加预测值_diff16
风电预测值_daily_mean
风电预测值_daily_z
风电预测值_daily_range_pos
风电预测值_diff1
风电预测值_diff4
风电预测值_diff8
风电预测值_diff16
光伏预测值_daily_mean
光伏预测值_daily_z
光伏预测值_daily_range_pos
光伏预测值_diff1
光伏预测值_diff4
光伏预测值_diff8
光伏预测值_diff16
net_load_pred_daily_mean
net_load_pred_daily_z
net_load_pred_daily_range_pos
net_load_pred_diff1
net_load_pred_diff4
net_load_pred_diff8
net_load_pred_diff16
bidding_space_pred_daily_mean
bidding_space_pred_daily_z
bidding_space_pred_daily_range_pos
bidding_space_pred_diff1
bidding_space_pred_diff4
bidding_space_pred_diff8
bidding_space_pred_diff16
bidding_space_physical_pred_daily_mean
bidding_space_physical_pred_daily_z
bidding_space_physical_pred_daily_range_pos
bidding_space_physical_pred_diff1
bidding_space_physical_pred_diff4
bidding_space_physical_pred_diff8
bidding_space_physical_pred_diff16
supply_demand_gap_daily_mean
supply_demand_gap_daily_z
supply_demand_gap_daily_range_pos
supply_demand_gap_diff1
supply_demand_gap_diff4
supply_demand_gap_diff8
supply_demand_gap_diff16
系统负荷预测值_daily_rank_pct
系统负荷预测值_is_daily_top8
系统负荷预测值_is_daily_bottom8
风光总加预测值_daily_rank_pct
风光总加预测值_is_daily_top8
风光总加预测值_is_daily_bottom8
net_load_pred_daily_rank_pct
net_load_pred_is_daily_top8
net_load_pred_is_daily_bottom8
bidding_space_pred_daily_rank_pct
bidding_space_pred_is_daily_top8
bidding_space_pred_is_daily_bottom8
bidding_space_physical_pred_daily_rank_pct
bidding_space_physical_pred_is_daily_top8
bidding_space_physical_pred_is_daily_bottom8
supply_demand_gap_daily_rank_pct
supply_demand_gap_is_daily_top8
supply_demand_gap_is_daily_bottom8
renewable_ratio_daily_rank_pct
renewable_ratio_is_daily_top8
renewable_ratio_is_daily_bottom8
net_load_x_slot_sin
net_load_x_slot_cos
bidding_space_x_slot_sin
bidding_space_x_slot_cos
bidding_physical_x_slot_sin
bidding_physical_x_slot_cos
renewable_ratio_x_slot_sin
renewable_ratio_x_slot_cos
supply_gap_x_is_peak_hour
bidding_space_x_is_peak_hour
bidding_physical_x_is_peak_hour
price_profile_slot
price_profile_dow_slot
price_profile_month_slot
price_profile_blend
price_profile_slot_minus_global
price_profile_dow_slot_minus_slot
price_profile_month_slot_minus_slot
price_profile_rank_by_slot
weather_ghi_max
weather_ghi_min
weather_t2m_max
weather_t2m_min
weather_u100_max
weather_u100_min
weather_v100_max
weather_v100_min
weather_wind100_speed_mean
weather_wind100_dir_sin
weather_wind100_dir_cos
weather_t2m_c_mean
weather_wind100_speed_capped
weather_wind100_speed_over_cap_flag
weather_wind100_speed_cap_excess
weather_ghi_capped
weather_ghi_over_cap_flag
weather_ghi_cap_excess
weather_t2m_cold_degree
weather_t2m_hot_degree
weather_t2m_extreme_flag
weather_renewable_wind_speed_weighted
weather_renewable_wind_speed_weighted_hourly_diff
weather_renewable_pv_ghi_weighted
weather_renewable_pv_ghi_weighted_hourly_diff
```

## 4. 消融实验建议映射

后续做精细化特征工程时，建议按组消融，而不是单列删除：

| 实验组 | 对应配置/代码 | 当前列数 | 建议 |
|---|---|---:|---|
| 原始边界条件 | `competition_features.raw_feature_cols` | 7 | 不删，核心输入 |
| 时间特征 | always-on | 16 | 不优先消融 |
| 供需公式特征 | `feature_engineering.bidding_space_features` | 19 | 保留；可继续比较 `old` vs `guide_alias` |
| 联络线方向扩展 | `tie_direction_features.enabled` | 0/5 | 当前关闭；需要单独实验 |
| 物理清洗特征 | `data.physical_cleaning.enabled` | 28 | 可做组消融，但不建议直接删除 |
| 日内上下文 | always-on | 56 | 参数量大，适合做组消融 |
| 日内 rank/top-bottom | always-on | 21 | 与策略强相关，优先保留 |
| 交互特征 | always-on | 11 | 可做组消融 |
| 价格 profile | always-on | 8 | 强信号，优先保留 |
| 粗区域天气 | `weather.variables/spatial_stats/lat_bounds/lon_bounds` | 12 基础/派生 | 当前最值得做 `no_base_weather` 消融 |
| 天气饱和 | `weather.saturation.enabled` | 9 | 与物理边界相关，可单独消融 |
| 天气 daily summary | `weather.include_daily_summary` | 0/36 | 当前关闭，暂不建议开启 |
| 城市负荷天气 | `weather.regional.load_city_weighted.enabled` | 0/7 | 当前关闭；历史实验显示可能引入噪声 |
| 新能源数据驱动天气 | `weather.regional.renewable_data_driven.enabled` | 4 | 当前天气涨分核心，优先保留 |

## 5. 消融实验计划

本节记录后续特征工程消融实验计划。原则：

- 以当前已知最强线上结果作为锚点，不同时改多个变量；
- 每轮只回答一个问题：某一组特征是否带来稳定增益；
- 优先提交与线上最强配置距离近、验证不差、输出不重复的实验；
- 每次跑完实验后，在本节对应小节补充实验编号、线上得分和结论。

当前推荐锚点：

```yaml
# weather_3 / experiment_024 口径
weather.enabled: true
weather.spatial_stats: [max, min]
weather.include_daily_summary: false
weather.saturation.enabled: true
weather.regional.enabled: true
weather.regional.load_city_weighted.enabled: false
weather.regional.renewable_data_driven.enabled: true
weather.regional.renewable_data_driven.candidate_lat_bounds: [37.0, 43.5]
weather.regional.renewable_data_driven.candidate_lon_bounds: [97.0, 112.0]
weather.regional.renewable_data_driven.top_k: 120
weather.regional.renewable_data_driven.min_abs_corr: 0.05
feature_engineering.bidding_space_features.legacy_supply_demand_gap_mode: old
feature_engineering.tie_direction_features.enabled: false
```

已知线上锚点分数：

```text
weather_3 / experiment_024 / output.csv: 5275
```

### 5.1 粗区域天气特征消融

目标：判断普通 `weather_ghi/t2m/u100/v100_{max,min}` 以及由其派生的
`weather_wind100_*`、`weather_t2m_c_mean` 是否是有效背景信号，还是被新能源
数据驱动天气特征覆盖后的冗余噪声。

这组实验优先级最高，因为当前 weather 系列的主要不确定性在于：

- `weather_renewable_*` 已证明有效；
- 粗区域天气极值特征仍可能引入局地噪声；
- 当前代码还没有独立的 `weather.base_spatial.enabled` 开关，需要先配置化后再实验。

#### 5.1.1 准备改造：增加粗区域天气开关

新增配置建议：

```yaml
weather:
  base_spatial:
    enabled: true
```

实现状态：

```text
已在 feature/feature-ablation-study 分支实现。
代码位置：
- src/energy_pipeline/data/weather.py
- src/energy_pipeline/data/feature_engineering.py
配置位置：
- configs/config.yaml
```

预期行为：

- `true`：保持当前行为，继续生成普通粗区域天气特征；
- `false`：不生成以下三类特征：
  - `weather_{var}_{stat}`
  - `weather_wind100_speed_mean / weather_wind100_dir_sin / weather_wind100_dir_cos`
  - `weather_t2m_c_mean`
- `weather.regional.*` 不受影响，新能源数据驱动天气仍然可用。

注意：`weather.saturation` 当前依赖代表天气值。如果关闭 `base_spatial`，需要明确：

- 要么同时关闭 `weather.saturation.enabled`；
- 要么让 saturation 只在存在粗区域天气列时生效。

#### 5.1.2 实验 W-B0：关闭粗区域天气和饱和特征

目的：只保留新能源侧数据驱动天气，验证最纯净的 `weather_3` 是否更稳。

当前分支已切换到该实验配置：

```text
base_spatial.enabled = false
saturation.enabled = false
candidate_lon_bounds = [97.0, 112.0]
strategy_experiments.enabled = false
当前模型特征数 = 170
当前 weather_* 模型特征数 = 4
```

配置差异：

```yaml
weather:
  base_spatial:
    enabled: false
  saturation:
    enabled: false
  regional:
    load_city_weighted:
      enabled: false
    renewable_data_driven:
      enabled: true
      candidate_lon_bounds: [97.0, 112.0]
      top_k: 120
      min_abs_corr: 0.05
```

删除的特征组：

```text
weather_ghi_max
weather_ghi_min
weather_t2m_max
weather_t2m_min
weather_u100_max
weather_u100_min
weather_v100_max
weather_v100_min
weather_wind100_speed_mean
weather_wind100_dir_sin
weather_wind100_dir_cos
weather_t2m_c_mean
weather_wind100_speed_capped
weather_wind100_speed_over_cap_flag
weather_wind100_speed_cap_excess
weather_ghi_capped
weather_ghi_over_cap_flag
weather_ghi_cap_excess
weather_t2m_cold_degree
weather_t2m_hot_degree
weather_t2m_extreme_flag
```

保留的天气核心特征：

```text
weather_renewable_wind_speed_weighted
weather_renewable_wind_speed_weighted_hourly_diff
weather_renewable_pv_ghi_weighted
weather_renewable_pv_ghi_weighted_hourly_diff
```

提交判断：

- 如果验证收益接近 024 且输出不重复，值得提交；
- 如果线上高于 5275，后续默认关闭粗区域天气；
- 如果线上明显低于 5275，说明粗区域天气仍提供背景信号，恢复 `base_spatial.enabled: true`。

实验记录：

```text
实验编号：030 / experiment_030_20260522_033154
配置摘要：W-B0，base_spatial=false，saturation=false，
  load_city_weighted=false，renewable_data_driven=true，
  candidate_lon_bounds=[97.0,112.0]，top_k=120，min_abs_corr=0.05。
验证 best candidate：blend_top2_equal = gbr_fast_current + extra_trees，权重 [0.5,0.5]。
验证 val_profit / trade_days / negative_profit_days：
  14393.761905 / 56 / 0。
验证 regret：2261.292394。
与 024 锚点对比：
  024 best val_profit = 14454.100693，030 低 60.338788；
  030 vs 024 output.csv: price_mae=0.048152，power_diff_rows=378，
  same_power_ratio=0.933263。
输出重复检查：不是 exact duplicate，也不是 power duplicate。
线上得分：未记录。
结论：
  只保留 weather_renewable_* 不会导致验证收益崩溃，说明新能源数据驱动天气是
  weather_3 的主信号；但相对 024 略降，且 CatBoost/ExtraTrees 单模型收益下降，
  说明粗区域 max/min 与 saturation 仍可能提供背景天气信息。
下一步：
  不应直接默认关闭 base_spatial。优先做 W-B1，恢复 base_spatial 但把
  spatial_stats 从 [max,min] 改为 [mean]，判断粗区域极值是否可替换为更稳的均值。
```

#### 5.1.3 实验 W-B1：只保留粗区域均值，不用极值

目的：判断 `max/min` 是否过于极端，是否换成 `mean` 更稳。

配置差异：

```yaml
weather:
  base_spatial:
    enabled: true
  spatial_stats: [mean]
  saturation:
    enabled: true
  regional:
    load_city_weighted:
      enabled: false
    renewable_data_driven:
      enabled: true
      candidate_lon_bounds: [97.0, 112.0]
      top_k: 120
      min_abs_corr: 0.05
```

观察重点：

- 是否降低单点局地极端噪声；
- 是否让 CatBoost/ExtraTrees/GBR 的验证排序更一致；
- 是否保持与 024 相近的交易天数和负收益天数。

提交判断：

- 只有当验证不低于 024 太多，且输出与 024 有足够差异时再提交；
- 如果 W-B0 已经明显优于 024，可以跳过 W-B1。

实验记录：

```text
实验编号：031 / experiment_031_20260522_041617
配置摘要：W-B1，base_spatial=true，spatial_stats=[mean]，
  saturation=true，load_city_weighted=false，renewable_data_driven=true，
  candidate_lon_bounds=[97.0,112.0]，top_k=120，min_abs_corr=0.05。
当前模型特征数：187。
当前 weather_* 模型特征数：21。
验证 best candidate：blend_top2_equal = gbr_fast_current + extra_trees，权重 [0.5,0.5]。
验证 val_profit / trade_days / negative_profit_days：
  14468.892946 / 56 / 0。
验证 regret：2186.161353。
与 024 锚点对比：
  024 best val_profit = 14454.100693，031 高 14.792253；
  031 vs 024 output.csv: price_mae=0.050128，power_diff_rows=316，
  same_power_ratio=0.944209。
与 030 对比：
  030 best val_profit = 14393.761905，031 高 75.131041；
  031 vs 030 output.csv: price_mae=0.031829，power_diff_rows=204，
  same_power_ratio=0.963983。
输出重复检查：不是 exact duplicate，也不是 power duplicate。
线上得分：未记录。
结论：
  W-B1 是目前 5.1 中最好的消融结果。粗区域天气不应完全删除；
  但把 [max,min] 极值替换为 [mean] 后，验证收益超过 024，且 regret 更低。
  这支持“粗区域极值有噪声，均值作为背景天气更稳”的判断。
下一步：
  建议优先提交 031/output.csv 验证线上。若线上高于 5275，可把
  spatial_stats=[mean] 升级为新的天气基线，再继续做 saturation 消融 W-S0。
  若线上低于 024，则仍以 024 的 [max,min] 为线上锚点，只把 W-B1 作为离线参考。
```

### 5.2 天气饱和特征消融

目标：判断 `weather.saturation` 生成的 9 个极端天气边界特征是否有效。

这组实验要在 5.1 的结论之后执行：

- 如果 W-B0 证明粗区域天气应关闭，则 saturation 也默认关闭；
- 如果粗区域天气仍保留，再单独消融 saturation。

#### 5.2.1 实验 W-S0：保留粗区域天气，关闭 saturation

配置差异：

```yaml
weather:
  base_spatial:
    enabled: true
  spatial_stats: [max, min]
  saturation:
    enabled: false
  regional:
    load_city_weighted:
      enabled: false
    renewable_data_driven:
      enabled: true
      candidate_lon_bounds: [97.0, 112.0]
      top_k: 120
      min_abs_corr: 0.05
```

删除的特征：

```text
weather_wind100_speed_capped
weather_wind100_speed_over_cap_flag
weather_wind100_speed_cap_excess
weather_ghi_capped
weather_ghi_over_cap_flag
weather_ghi_cap_excess
weather_t2m_cold_degree
weather_t2m_hot_degree
weather_t2m_extreme_flag
```

提交判断：

- 如果线上提升或持平，默认关闭 saturation；
- 如果下降，说明物理边界对树模型有帮助，保留。

实验记录：

```text
实验编号：032 / experiment_032_20260522_045632
配置摘要：W-S0，base_spatial=true，spatial_stats=[max,min]，saturation=false，
          load_city_weighted=false，renewable_data_driven=true，
          candidate_lon_bounds=[97.0,112.0]，top_k=120，min_abs_corr=0.05。
当前模型特征数：182。
当前 weather_* 模型特征数：16。
验证 best candidate：blend_top2_70_30 = 0.7*gbr_fast_current + 0.3*extra_trees。
验证 val_profit / trade_days / negative_profit_days：14444.619041 / 56 / 0。
验证 regret：2210.435258。
与 024 对比：024 val=14454.100693，032 低 9.481651；
             032 vs 024 output.csv price_mae=0.058730，power_diff_rows=342，
             same_power_ratio=0.939619。
与 030 对比：032 高 50.857136。
与 031 对比：032 低 24.273904。
输出重复检查：不是 exact duplicate，也不是 power duplicate。
线上得分：未记录。
结论：关闭 saturation 后验证略低于 024，但差距很小；saturation 有轻微正贡献，
      不是主信号。结合 031 online=5199，当前线上锚点仍应保持
      024 的 [max,min]+saturation=true。
下一步：不建议提交 032。恢复 024 为稳定基线；5.2 saturation 消融可结束。
        后续进入 5.3 新能源数据驱动天气细化，优先 target 级 wind/pv 拆分 top_k。
```

### 5.3 新能源数据驱动天气细化

目标：继续围绕当前最有效的 `weather_renewable_*` 做小步实验。

已有结论：

```text
top_k=80   -> 5192
top_k=100  -> 5115
top_k=120  -> 5275
top_k=160  -> 5161
min_abs_corr=0.08 -> 与 024 近似等价
lon_bounds=[97.0,114.5] -> 验证略弱，模型一致性变差
```

因此后续不再大范围搜索 `top_k`，优先做风电/光伏分目标参数。

#### 5.3.1 实验 W-R0：风电和光伏拆分 top_k

目的：风电和光伏的空间分布不同，不一定适合同一个 `top_k`。

代码已支持 target 级别覆盖。`targets[*].top_k/min_abs_corr/min_samples/lat_bounds/lon_bounds`
缺省时回退到 `weather.regional.renewable_data_driven.*` 全局配置，因此历史配置仍可复现。

```yaml
weather:
  regional:
    renewable_data_driven:
      targets:
        - name: wind
          target_col: 风电预测值
          source: wind100_speed
          output_col: weather_renewable_wind_speed_weighted
          corr_direction: positive
          top_k: 120
        - name: pv
          target_col: 光伏预测值
          source: ghi
          output_col: weather_renewable_pv_ghi_weighted
          corr_direction: positive
          top_k: 80
```

第一轮建议：

```text
W-R0:
base_spatial.enabled = true
spatial_stats = [max, min]
saturation.enabled = true
load_city_weighted.enabled = false
renewable_data_driven.enabled = true
candidate_lon_bounds = [97.0, 112.0]
global top_k = 120
wind top_k = 120
pv top_k = 80
min_abs_corr = 0.05
```

原因：光伏有效区域可能比风电更集中，过多 GHI 网格容易引入无关辐照差异。

提交判断：

- 如果验证接近 024，优先提交；
- 如果线上提升，继续围绕 `pv top_k=60/100` 小步搜索；
- 如果下降，恢复统一 `top_k=120`。

实验记录：

```text
实验编号：033 / experiment_033_20260522_053924
配置摘要：W-R0，base_spatial=true，spatial_stats=[max,min]，saturation=true，
          load_city_weighted=false，renewable_data_driven=true，
          candidate_lon_bounds=[97.0,112.0]，global top_k=120，
          wind top_k=120，pv top_k=80，min_abs_corr=0.05。
当前模型特征数：191。
当前 weather_* 模型特征数：25。
验证 best candidate：blend_top2_equal = 0.5*gbr_fast_current + 0.5*extra_trees。
验证 val_profit / trade_days / negative_profit_days：14494.443997 / 55 / 0。
验证 regret：2160.610303。
与 024 对比：024 val=14454.100693，033 高 40.343304；
             033 vs 024 output.csv price_mae=0.044408，
             power_diff_rows=314，same_power_ratio=0.944562。
与 031 对比：033 高 25.551051；
             033 vs 031 output.csv price_mae=0.030491，
             power_diff_rows=214，same_power_ratio=0.962218。
与 032 对比：033 高 49.824955；
             033 vs 032 output.csv price_mae=0.034560，
             power_diff_rows=176，same_power_ratio=0.968927。
输出重复检查：不是 exact duplicate，也不是 power duplicate。
线上得分：5119。
结论：pv top_k 从 120 收缩到 80 后，验证收益超过 024/031/032，
      但线上明显低于 024 的 5275，也低于 031 的 5199。该结果否定
      “只收缩 pv top_k=80 就能稳定提升”的假设。
提交结论：033 不应作为新锚点。
下一步：恢复统一 top_k=120，进入 W-R1 分目标 lon/lat bounds；不要继续围绕
        pv top_k=60/100 做搜索，否则容易继续追逐验证集偶然收益。
```

#### 5.3.2 实验 W-R1：风电和光伏拆分候选区域

目的：风资源和光伏资源的地理分布可能不同，不应完全共享一个候选区域。

需要先支持 target 级别 `lat_bounds/lon_bounds`，代码已有 fallback 逻辑，可直接配置。

建议第一轮：

```yaml
targets:
  - name: wind
    target_col: 风电预测值
    source: wind100_speed
    output_col: weather_renewable_wind_speed_weighted
    corr_direction: positive
    lat_bounds: [37.0, 43.5]
    lon_bounds: [97.0, 113.0]
  - name: pv
    target_col: 光伏预测值
    source: ghi
    output_col: weather_renewable_pv_ghi_weighted
    corr_direction: positive
    lat_bounds: [37.0, 42.5]
    lon_bounds: [97.0, 112.0]
```

提交判断：

- 只有当输出和 024 有明显差异且验证不差时提交；
- 如果 wind 扩展导致模型一致性下降，恢复风电 `lon_bounds: [97.0,112.0]`。

实验记录：

```text
实验编号：034 / experiment_034_20260522_062219
配置摘要：W-R1，base_spatial=true，spatial_stats=[max,min]，saturation=true，
          load_city_weighted=false，renewable_data_driven=true，
          global candidate_lon_bounds=[97.0,112.0]，global top_k=120，
          wind top_k=120，wind bounds=lat[37.0,43.5]/lon[97.0,113.0]，
          pv top_k=120，pv bounds=lat[37.0,42.5]/lon[97.0,112.0]，
          min_abs_corr=0.05。
当前模型特征数：191。
当前 weather_* 模型特征数：25。
验证 best candidate：gbr_fast_current。
验证 val_profit / trade_days / negative_profit_days：14434.136965 / 56 / 0。
验证 regret：2220.917334。
与 024 对比：024 val=14454.100693，034 低 19.963728；
             034 vs 024 output.csv price_mae=0.104411，
             power_diff_rows=516，same_power_ratio=0.908898。
与 033 对比：033 val=14494.443997，034 低 60.307031；
             034 vs 033 output.csv price_mae=0.090583，
             power_diff_rows=436，same_power_ratio=0.923023。
输出重复检查：duplicate report 显示与历史 gbr_fast_current 输出完全重复；
              本地可见 034 与 027_20260521_230255 不是完全重复。
线上得分：未记录。
结论：W-R1 未带来收益，模型选择退化为单一 gbr_fast_current，说明当前
      wind 东扩 / pv 北侧收缩的 bounds 假设不稳定。分目标 bounds 不应继续
      作为优先搜索方向。
提交结论：不建议提交 034。
下一步：恢复 024 锚点配置；5.3 新能源空间微调暂时停止，转入 5.4 只验证
        城市负荷温度天气，或进入非天气特征消融。
```

### 5.4 城市负荷天气特征复核

目标：确认 `weather_load_*` 是否确实应该长期关闭。

已有结果显示城市负荷天气没有带来稳定线上增益，因此这组优先级低于新能源天气细化。

#### 5.4.1 实验 W-L0：只开启温度负荷天气

目的：减少城市负荷天气的噪声，只验证负荷最相关的温度。

配置差异：

```yaml
weather:
  regional:
    load_city_weighted:
      enabled: true
      features: [t2m]
    renewable_data_driven:
      enabled: true
      candidate_lon_bounds: [97.0, 112.0]
      top_k: 120
      min_abs_corr: 0.05
```

新增特征：

```text
weather_load_t2m_weighted
weather_load_t2m_c_weighted
weather_load_cold_degree
weather_load_hot_degree
weather_load_extreme_flag
```

提交判断：

- 如果验证无明显优势，不提交；
- 只有在验证和输出都显示明显新信息时才提交。

实验记录：

```text
实验编号：035 / experiment_035_20260522_185919
配置摘要：W-L0，base_spatial=true，spatial_stats=[max,min]，saturation=true，
          load_city_weighted=true，load_city_weighted.features=[t2m]，
          renewable_data_driven=true，candidate_lon_bounds=[97.0,112.0]，
          top_k=120，min_abs_corr=0.05。
当前模型特征数：196。
当前 weather_* 模型特征数：30。
新增 weather_load_* 特征数：5。
验证 best candidate：blend_top2_70_30 = 0.7*extra_trees + 0.3*gbr_fast_current。
验证 val_profit / trade_days / negative_profit_days：14439.744513 / 55 / 0。
验证 regret：2215.309786。
与 024 对比：024 val=14454.100693，035 低 14.356180；
             035 vs 024 output.csv price_mae=0.054614，
             power_diff_rows=330，same_power_ratio=0.941737。
与 031 对比：031 val=14468.892946，035 低 29.148433；
             035 vs 031 output.csv price_mae=0.042786，
             power_diff_rows=302，same_power_ratio=0.946681。
与 034 对比：034 val=14434.136965，035 高 5.607548；
             035 vs 034 output.csv price_mae=0.120193，
             power_diff_rows=642，same_power_ratio=0.886653。
输出重复检查：不是 exact duplicate，也不是 power duplicate。
线上得分：未记录。
结论：只加入城市负荷温度天气后，验证仍低于 024，且输出相对 024 改动较大。
      这说明 `weather_load_t2m_*` 没有提供稳定增益，至少不应在当前特征集下
      默认开启。
提交结论：不建议提交 035。
下一步：关闭 `weather.regional.load_city_weighted.enabled`，恢复 024 锚点；
        5.4 城市负荷天气复核可暂时结束，进入 5.5 物理清洗特征消融。
```

### 5.5 物理清洗特征消融

目标：判断 28 个物理清洗衍生特征是否整体有效。

这组特征解释性强，但列数不少。它们可能帮助树模型识别异常，也可能在小样本里放大噪声。

#### 5.5.1 实验 P-C0：关闭物理清洗衍生特征

配置差异：

```yaml
data:
  physical_cleaning:
    enabled: false
```

观察重点：

- `bidding_space_physical_pred` 仍会使用退化的非负 clip 逻辑；
- 28 个显式异常标记和一致性特征不再进入模型；
- 如果线上不降，说明这组特征可能冗余。

提交判断：

- 如果验证接近 024 且输出不重复，值得提交一次；
- 如果线上下降，保留物理清洗特征。

实验记录：

```text
实验编号：036 / experiment_036_20260522_193700
配置摘要：P-C0，base_spatial=true，spatial_stats=[max,min]，saturation=true，
          load_city_weighted=false，renewable_data_driven=true，
          candidate_lon_bounds=[97.0,112.0]，top_k=120，min_abs_corr=0.05，
          data.physical_cleaning.enabled=false。
当前模型特征数：163。
当前 weather_* 模型特征数：25。
当前物理清洗衍生特征数：0，较 024 少 28 个。
验证 best candidate：blend_top2_equal = 0.5*extra_trees + 0.5*gbr_fast_current。
验证 val_profit / trade_days / negative_profit_days：14431.231927 / 56 / 0。
验证 regret：2223.822372。
与 024 对比：024 val=14454.100693，036 低 22.868765；
             036 vs 024 output.csv price_mae=0.043880，
             power_diff_rows=348，same_power_ratio=0.938559。
与 031 对比：031 val=14468.892946，036 低 37.661018；
             036 vs 031 output.csv price_mae=0.033494，
             power_diff_rows=234，same_power_ratio=0.958686。
与 035 对比：035 val=14439.744513，036 低 8.512586；
             036 vs 035 output.csv price_mae=0.045016，
             power_diff_rows=310，same_power_ratio=0.945268。
输出重复检查：不是 exact duplicate，也不是 power duplicate。
线上得分：未记录。
结论：关闭 28 个物理清洗衍生特征后，验证收益低于 024，且输出相对 024
      改动较大。这说明这组特征整体并非纯噪声，至少不能整体删除。
提交结论：不建议提交 036。
下一步：恢复 `data.physical_cleaning.enabled=true`。若后续做特征精简，不应
        以“整组删除物理清洗”为方向，而应在特征筛选机制中逐列判断冗余项。
```

#### 5.5.2 实验 P-C1：只保留风光一致性特征

目的：如果 P-C0 表明 28 个特征过重，再拆分出最可能有效的风光一致性组。

需要先增加更细粒度开关，例如：

```yaml
data:
  physical_cleaning:
    enabled: true
    include_nonnegative_flags: false
    include_solar_night_flags: false
    include_wind_solar_consistency: true
```

保留特征：

```text
风光分项合计预测值_nonneg
风光总加_分项合计_gap
风光总加_分项合计_gap_abs
风光总加_分项合计_gap_ratio
风光总加_分项不一致_flag
风光总加_reconciled_pred
```

### 5.6 日内上下文特征消融

目标：判断 56 个日内上下文特征是否过重。

这组特征数量最大，且包含 daily mean/z/range/diff。它们对日内窗口排序可能有帮助，但也可能在验证集上过拟合。

#### 5.6.1 准备改造：增加上下文特征开关

建议新增：

```yaml
feature_engineering:
  intraday_context:
    enabled: true
    include_daily_level: true
    include_diff: true
```

#### 5.6.2 实验 I-C0：关闭 diff 特征，只保留日内位置统计

配置差异：

```yaml
feature_engineering:
  intraday_context:
    enabled: true
    include_daily_level: true
    include_diff: false
```

删除：

```text
{col}_diff1
{col}_diff4
{col}_diff8
{col}_diff16
```

目的：判断一阶/多阶变化量是否过拟合。

#### 5.6.3 实验 I-C1：只保留 diff，关闭 daily mean/z/range

配置差异：

```yaml
feature_engineering:
  intraday_context:
    enabled: true
    include_daily_level: false
    include_diff: true
```

目的：判断日内相对位置和短期变化量哪个更重要。

提交判断：

- 这组实验容易改变较多列，优先看验证和输出差异；
- 如果无明显收益，不优先占用提交机会。

### 5.7 日内 rank/top-bottom 特征消融

目标：验证 rank/top-bottom 是否仍是策略收益核心特征。

这组特征与最终选择低价充电、高价放电窗口高度相关，优先级低于上下文消融，不建议先删。

#### 5.7.1 实验 I-R0：关闭 top8/bottom8，只保留 rank_pct

需要先增加开关：

```yaml
feature_engineering:
  intraday_rank:
    enabled: true
    include_rank_pct: true
    include_top_bottom_flags: false
```

目的：减少硬阈值窗口标记，保留连续排序信息。

提交判断：

- 如果线上不降，可以简化 rank 特征；
- 如果下降，说明 top/bottom 离散标记对策略窗口有帮助。

### 5.8 交互特征消融

目标：判断 11 个 slot/peak 交互是否有效。

#### 5.8.1 实验 X-I0：关闭全部交互特征

需要先增加开关：

```yaml
feature_engineering:
  interactions:
    enabled: false
```

删除：

```text
net_load_x_slot_sin
net_load_x_slot_cos
bidding_space_x_slot_sin
bidding_space_x_slot_cos
bidding_physical_x_slot_sin
bidding_physical_x_slot_cos
renewable_ratio_x_slot_sin
renewable_ratio_x_slot_cos
supply_gap_x_is_peak_hour
bidding_space_x_is_peak_hour
bidding_physical_x_is_peak_hour
```

提交判断：

- 如果验证和线上都不降，可以默认关闭以降低特征复杂度；
- 如果下降，说明模型仍依赖供需变量与时段的非线性交互。

### 5.9 价格 profile 特征消融

目标：验证历史价格画像是否仍是强信号。

这组特征通常很重要，不建议优先消融。

#### 5.9.1 实验 P-P0：关闭价格 profile

需要先增加开关：

```yaml
feature_engineering:
  price_profile:
    enabled: false
```

删除：

```text
price_profile_slot
price_profile_dow_slot
price_profile_month_slot
price_profile_blend
price_profile_slot_minus_global
price_profile_dow_slot_minus_slot
price_profile_month_slot_minus_slot
price_profile_rank_by_slot
```

提交判断：

- 一般只做离线验证，不建议优先线上提交；
- 如果验证大幅下降，后续不再动这组特征。

### 5.10 联络线和竞价空间口径实验

目标：在不破坏 024 锚点的基础上，继续验证联络线方向假设。

已有经验显示，`legacy_supply_demand_gap_mode: old` 在线上更强，因此不要轻易恢复为
`guide_alias` 作为默认配置。

#### 5.10.1 实验 T-B0：开启联络线方向扩展特征

配置差异：

```yaml
feature_engineering:
  bidding_space_features:
    legacy_supply_demand_gap_mode: old
  tie_direction_features:
    enabled: true
    include_minus_bidding_space: true
    include_tie_effect: true
    include_direction_flags: true
    include_tie_bidding_ratio: true
```

新增：

```text
bidding_space_tie_minus_pred
bidding_space_tie_effect
tie_export_flag
tie_import_flag
tie_bidding_ratio
```

提交判断：

- 如果验证强但输出和 024 差异过大，谨慎提交；
- 如果线上低于 024，继续保持默认关闭。

#### 5.10.2 实验 T-B1：恢复攻略口径 alias

配置差异：

```yaml
feature_engineering:
  bidding_space_features:
    legacy_supply_demand_gap_mode: guide_alias
  tie_direction_features:
    enabled: false
```

目的：只作为复核，不作为优先提交候选。

### 5.11 执行顺序

建议按以下顺序推进：

1. `W-B0`：关闭粗区域天气和饱和特征，只保留新能源数据驱动天气。
2. `W-B1`：如果 W-B0 不优，再测试粗区域 `mean` 替代 `max/min`。
3. `W-S0`：如果粗区域天气仍需要保留，再单独测试 saturation。
4. `W-R0`：风电/光伏拆分 `top_k`。
5. `P-C0`：物理清洗整组消融。
6. `I-C0/I-C1`：日内上下文分组消融。
7. `X-I0`：交互特征消融。
8. `T-B0`：联络线方向扩展特征复测。

每完成一个实验，在对应小节追加：

```text
实验编号：
配置摘要：
验证 best candidate：
验证 val_profit / trade_days / negative_profit_days：
输出重复检查：
线上得分：
结论：
下一步：
```
