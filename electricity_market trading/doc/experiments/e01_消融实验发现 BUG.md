下面是这轮消融实验与 BUG 排查的总结。重点放在**BUG 是如何暴露的、为什么会影响分数、应该如何修复、为什么必须修复**。

---

# 一、本轮实验主线

这轮实验最初目标是：在当前回归/收益导向 pipeline 上，加入负电价、极端值和气象数据处理，判断是否能突破已有分数。

实验大致分成四段：

```text
A：异常处理 + clip_input_features=true
B：异常处理 + clip_input_features=false
C：B 配置 + pure window rerank
D：B 配置 + residual hybrid rerank
后续：发现 NWP 相关多处 BUG，转入气象特征链路排查
```

线上结果为：

```text
A：4956.67
B：5022
D：4983.79
```

本地验证中，C 的 pure window rerank 低于 B；D 的 hybrid residual 本地略高于 B，但线上掉分。由此可以判断：

```text
1. 输入特征截尾 clip=true 明显伤害测试集泛化；
2. 当前 pure window rerank 不稳定；
3. residual hybrid 的本地小幅提升没有泛化；
4. 真正值得继续排查的是 NWP 气象链路是否根本没正确接入。
```

---

# 二、异常处理消融实验结论

## 1. A/B 实验发现：输入特征不能做分位数截尾

A 实验使用：

```yaml
clip_input_features: true
```

线上只有：

```text
4956.67
```

B 实验关闭截尾：

```yaml
clip_input_features: false
```

线上达到：

```text
5022
```

这说明测试集里存在大量训练分布外但业务上合理的风电、光伏、风光总加高值。如果用训练集 99.5% 分位数截尾，会把这些高风光信号压平。

这个现象和业务机制一致：

```text
高风光出力 → 净负荷下降 → 电价下降/负电价概率上升 → 更适合充电
```

所以这类“极端高风光”不是脏数据，而是套利机会。  
因此后续固定配置应为：

```yaml
anomaly:
  enabled: true
  clip_input_features: false
  add_indicator_features: true
  add_robust_z_features: true
```

---

# 三、窗口 rerank 消融结论

## 1. C：pure window rerank 失败

C 的本地验证：

```text
price-only: 6739.62
pure window rerank: 6582.52
```

说明 pure rerank 把部分原本正确的 price-only 窗口改错了。

原因主要是：

```text
1. window 样本虽然多，但独立天数少，容易过拟合；
2. pure rerank 完全推翻 price model 的排序，风险高；
3. 候选窗口仍来自 price top-k，无法解决候选召回不足问题。
```

结论：**C 不提交，pure window rerank 暂时放弃。**

---

## 2. D：residual hybrid 本地略好，但线上失败

D 本地验证：

```text
price-only: 6739.62
hybrid residual: 6771.34
```

看似提升约 0.47%，但线上为：

```text
4983.79
```

低于 B 的 5022。

这说明：

```text
1. residual hybrid 的本地提升幅度太小，不足以抵抗分布漂移；
2. best_threshold 仍为 0，策略依然偏激进；
3. hybrid 把部分测试集窗口从原 price-only 选择改坏了。
```

结论：**D 方向暂时不继续微调 alpha 或 window model，除非候选召回和 NWP 特征链路先修好。**

---

# 四、本轮发现的关键 BUG 与解决方案

下面是本轮最重要的部分。

---

# BUG 1：NWP 时间错位 8 小时

## 发现方式

你指出赛题说明里有一句关键话：

```text
time：第一个预报时刻（世界时）
```

这意味着 NWP 文件中的：

```text
hour=0
```

表示：

```text
UTC 00:00
```

而不是北京时间 00:00。

北京时间为 UTC+8，所以：

```text
UTC 00:00 -> 北京时间 08:00 -> slot 32
UTC 16:00 -> 北京时间次日 00:00 -> slot 0
UTC 23:45 -> 北京时间次日 07:45 -> slot 31
```

旧代码直接把 `hour=0` 映射到 `slot=0`，导致气象特征整体错位 8 小时。

你进一步用相关性验证发现：

```text
修复前：辐照特征与光伏出力相关系数约 -0.54
修复后：相关系数约 +0.82
```

这证明旧特征不是普通噪声，而是**反物理信号**。

## 为什么必须解决

光伏出力与辐照应该强正相关。如果错位 8 小时，模型会学到：

```text
辐照高时光伏低
光伏高时辐照低
```

这会直接污染价格模型和套利窗口选择。

在电价预测里，光伏高出力往往对应低价/负价风险；一旦时间错位，模型会在错误时段学习低价信号，从而选错充电窗口。

## 解决方案

修改 `nwp_feature_engineer.py`：

```text
1. 文件名日期先解释为发布日；
2. 预报 UTC 日期 = 发布日 + 1 天；
3. 每个 hour 先构造 valid_time_utc；
4. valid_time_local = valid_time_utc + 8 小时；
5. 再根据 valid_time_local 生成北京时间 date + slot；
6. 不能再直接 hour -> slot。
```

当前修复版已经明确采用“发布日 → UTC 预报日 → 北京时间交易日”的规则，并在文档注释中说明 `hour=0` 对应北京时间 08:00，而不是 slot 0。

---

# BUG 2：修复 UTC 后必须重建 parquet，否则仍然读取旧错位缓存

## 发现方式

NWP 特征是从 `.nc` 预处理成 parquet 缓存。如果只改代码但继续读旧 parquet，那么模型看到的仍然是旧的 8 小时错位特征。

## 为什么必须解决

这是缓存层面的隐性 BUG。即使源码正确，只要 parquet 没重建，实验结果仍然无效。

## 解决方案

在 `nwp_feature_engineer.py` 中加入缓存版本元数据：

```text
nwp_cache_meta.json
cache_version = utc_to_local_v2
local_utc_offset_hours = 8
```

并要求首次修复后配置：

```yaml
nwp:
  enabled: true
  force_rebuild: true
```

成功生成新 parquet 后再改回：

```yaml
nwp:
  enabled: true
  force_rebuild: false
```

当前修复版已经使用 `NWP_CACHE_VERSION = "utc_to_local_v2"` 来区分旧缓存和新缓存。

---

# BUG 3：NWP 特征在 DataFrame 里，但没有进入模型矩阵

## 发现方式

你发现 `run_profit_v3_1_hybrid_rerank_nwp_fixed.py` 中：

```text
get_model_features()
```

的逻辑是：

```text
如果 config 里配置了 nwp_slot_feature_cols，就使用配置；
否则只加入 nwp_missing_flag。
```

如果没有在 `config.yaml` 手动列出全部 54 个 NWP 特征，那么：

```text
DataFrame 里有 54 个气象特征
但 prepare_matrix() 只取 feature_cols 白名单
最终模型只看到 nwp_missing_flag
```

## 为什么必须解决

`prepare_matrix()` 只会取显式 feature list。  
所以“merge 成功”不代表“模型使用成功”。

这类 BUG 非常危险，因为日志可能显示 DataFrame 里有气象列，但模型实际训练时完全没有用到。于是实验者会误判：

```text
气象特征没用
```

但真实情况是：

```text
气象特征根本没有进入模型
```

## 解决方案

修改 `get_model_features()`：

```text
优先级 1：使用 config.competition_features.nwp_slot_feature_cols
优先级 2：如果 config 没写，则使用 nwp_builder.get_slot_feature_cols()
优先级 3：如果 builder 不可用，则从 available_columns 自动发现 NWP 列
```

并且必须把：

```python
+ nwp_slot_features
```

加入最终 `features`。

同时加入硬检查：

```text
frame_nwp_cols > 0 但 used_nwp_cols <= 1 时直接报错
```

这样可以避免再次出现“只有 nwp_missing_flag 入模”的情况。

---

# BUG 4：DataPipeline 路径下 NWP merge 从未被调用

## 发现方式

你指出 `pipeline.py → DataPipeline.__init__()` 中：

```python
self.feature_engineer = FeatureEngineer(config)
```

没有传入 `nwp_builder`。

同时在：

```python
build_validation_dataset()
build_full_train_and_test()
```

中，只调用了：

```python
self.feature_engineer.build_basic_features(...)
```

之后没有任何：

```python
merge_nwp_into_main_df(...)
```

上传的 `pipeline.py` 也确实显示，`DataPipeline` 只初始化了 `DataLoader`、`DataCleaner`、`AnomalyProcessor`、`FeatureEngineer` 和 `TimeSeriesSplitter`，没有构造 NWP builder，也没有调用 NWP merge。

## 为什么必须解决

这影响的是：

```bash
python run_pipeline.py
```

这条主入口。

前面修复独立脚本 `run_profit_v3_1_hybrid_rerank_nwp_fixed.py`，并不会自动修复模块化 `DataPipeline`。

如果走 `run_pipeline.py`，NWP 根本没有合并进主表，那么：

```text
nwp_missing_flag 可能全为 1
真正气象特征为 0 个
模型相当于多了一列常量噪声
```

这会解释为什么一些启用 NWP 的结果比 baseline 还差。

## 解决方案

修改 `pipeline.py`：

```text
1. 在 DataPipeline.__init__() 中根据 config.nwp 构建 nwp_builder；
2. 初始化 FeatureEngineer(config, nwp_builder=nwp_builder)；
3. 在 build_basic_features() 后调用 merge_nwp_into_main_df()；
4. 分别在 validation_train、validation_valid、full_train、test 阶段合并；
5. 加入 NWP 合并检查和 feature usage 检查。
```

正确链路应变为：

```text
load / clean
→ split
→ anomaly
→ build_basic_features
→ merge_nwp_into_main_df
→ fit/apply price_profile
→ get_model_features
→ prepare_matrix
```

---

# BUG 5：NWP 缺失日期填 0 造成物理不合理极端值

## 发现方式

你指出 `merge_nwp_into_main_df()` 中如果使用：

```python
merged[existing_nwp_cols] = merged[existing_nwp_cols].fillna(0.0)
```

会导致物理含义错误。

例如：

```text
wind_power_proxy = wind_speed^3
```

蒙西正常风速可能约 8 m/s，对应：

```text
8^3 = 512
```

如果缺失填 0，相当于告诉模型：

```text
这一天完全没风
```

这不是缺失，而是强烈的虚假低风信号。

## 为什么必须解决

对气象特征来说，0 往往不是中性值，而是有明确物理含义：

```text
wind_speed = 0      -> 无风
effective_ghi = 0   -> 夜间或无光照
tcc = 0             -> 无云
wind_power_proxy=0  -> 风电代理为零
```

把缺失填 0 会让模型把“没有数据”误读为“极端天气状态”。

## 解决方案

slot 级 NWP merge 中应保留 NaN：

```python
# 不要 fillna(0.0)
```

并只生成：

```python
nwp_missing_flag
```

后续由：

```python
prepare_matrix()
```

使用训练集 median 填充。

你当前最新版 `nwp_feature_engineer.py` 中，slot 级 `merge_nwp_into_main_df()` 已经把 `fillna(0.0)` 注释掉，并明确说明缺失值由下游 `prepare_matrix()` 使用训练集 median 填充。

需要注意的是，day-level NWP merge 中仍有潜在 `fillna(0.0)` 风险。只有当后续真正把 day-level NWP 特征接入 window candidate 时，才需要继续修这里。

---

# BUG 6：独立脚本缺少负电价画像特征

## 发现方式

你发现 `run_profit_v3_1_hybrid_rerank_nwp_fixed.py` 中的：

```python
fit_price_profile()
```

只有 4 个 key：

```text
global_median
slot_median
dow_slot_median
month_slot_median
```

而模块化 `feature_engineering.py` 中已经有负价画像和极端价画像。独立脚本路径下完全缺失这些特征。

## 为什么必须解决

本赛题中负电价不是异常，而是重要交易信号。

负价出现往往对应：

```text
新能源高出力
净负荷低
系统消纳压力大
适合储能充电
```

如果独立脚本没有负价画像，那么：

```text
run_pipeline.py 路径
和
run_profit_v3_1_hybrid_rerank_nwp_fixed.py 路径
```

会使用不同特征体系，导致实验不可比。

## 解决方案

在独立脚本中补齐：

```text
price_profile_negative_rate_slot
price_profile_negative_rate_dow_slot
price_profile_negative_rate_month_slot
price_profile_negative_rate_blend

price_profile_extreme_low_rate_slot
price_profile_extreme_low_rate_dow_slot
price_profile_extreme_low_rate_month_slot
price_profile_extreme_low_rate_blend

price_profile_extreme_high_rate_slot
price_profile_extreme_high_rate_dow_slot
price_profile_extreme_high_rate_month_slot
price_profile_extreme_high_rate_blend
```

并把这些列加入 `get_model_features()`。

---

# BUG 7：window rerank 候选特征没有使用 NWP

## 发现方式

你指出即使 price model 成功接入 NWP，`get_window_curve_cols()` 的 preferred 列表里也没有任何 NWP 特征。

这意味着 window candidate 中不会生成：

```text
charge_effective_ghi_mean
discharge_effective_ghi_mean
diff_effective_ghi_mean

charge_wind_speed_100m_mean
discharge_wind_speed_100m_mean
diff_wind_speed_100m_mean
```

换句话说：

```text
价格模型用了 NWP；
window rerank 没用 NWP。
```

## 为什么必须解决

window rerank 的目标是选择充放电窗口，而气象特征恰好最适合参与窗口判断：

```text
充电窗口：高风光、高 effective_ghi、低净负荷
放电窗口：低风光、高负荷、高净负荷
```

如果 window rerank 不使用 NWP，它无法判断：

```text
哪个窗口的天气条件更可能对应低价/高价
```

这会限制 E 策略和后续窗口排序模型的上限。

## 解决方案

在 `get_window_curve_cols()` 中加入物理意义强、数量克制的 NWP 曲线：

```text
wind_speed_100m
wind_power_proxy
effective_ghi
ghi_mean
tcc_mean
is_heavy_cloud
t2m_celsius
cooling_load_proxy
heating_load_proxy
```

以及 NWP 日内相对特征：

```text
wind_speed_100m_daily_z
wind_speed_100m_daily_rank_pct
effective_ghi_daily_z
effective_ghi_daily_rank_pct
```

这样候选特征自动产生 charge/discharge/diff/ratio 统计。

---

# 五、为什么这些 BUG 必须先解决，而不是继续调模型？

因为这些 BUG 都属于**数据进入模型前的结构性错误**，不是超参数问题。

如果不修：

```text
UTC 错位 → 气象特征方向反了
特征白名单缺失 → 气象特征根本没入模
DataPipeline 未 merge → run_pipeline.py 根本没用 NWP
缺失填 0 → 缺失被伪造成极端天气
负价画像缺失 → 独立脚本少关键业务特征
window rerank 不用 NWP → 窗口模型无法利用天气判断充放电区间
```

这时继续调：

```text
LightGBM 参数
CatBoost 参数
alpha
topk
threshold
```

没有意义。模型只能在错误或缺失的特征上拟合，线上表现很可能继续不稳定。

---

# 六、当前推荐的修复后验证顺序

现在应该按以下顺序验证，而不是直接提交 E：

```text
1. 替换 nwp_feature_engineer.py
   确认 UTC → 北京时间修复，并 force_rebuild parquet

2. 替换 pipeline.py
   确认 run_pipeline.py 路径下 NWP 会被 merge

3. 替换/修正 feature_engineering.py
   确认 nwp_slot_features 进入 feature_cols

4. 替换 run_profit_v3_1_hybrid_rerank_nwp_fixed.py
   确认独立脚本路径也完整支持 NWP、负价画像和 window NWP 曲线

5. 先跑 v2_price_only / output_price_only
   目标是验证修复后的 NWP 是否提升 B 的 5022 基线

6. 再考虑 v3.1 / E
   只有当 price-only 路径证明 NWP 有正贡献后，再做候选召回和 window rerank
```

运行日志必须看到：

```text
merged_nwp_cols > 0
used_nwp_cols > 1
nwp_missing_flag_ratio 不接近 1
feature_cols 明显增加
window rerank 特征数量增加
```

如果仍然看到：

```text
configured_nwp_cols=0, existing_nwp_cols=0
used_nwp_cols=1
nwp_missing_flag 全为 1
```

那说明 NWP 仍然没有真正接入。

---

# 七、最终总结

本轮最重要的结论不是某个实验分数，而是发现了：

```text
之前很多“气象数据无效/有害”的实验结论并不可靠。
```

原因是气象链路至少存在三类硬错误：

```text
1. 时间错位：NWP UTC hour 被当成北京时间 slot；
2. 入模失败：NWP 列存在但没有进入 feature_cols；
3. 主入口缺失：DataPipeline 路径没有调用 NWP merge。
```

再加上：

```text
缺失填 0
负价画像缺失
window rerank 不用 NWP
```

这些问题会让模型要么看到错误气象，要么完全看不到气象，要么看到物理错误的缺失值。

所以这些 BUG 必须先解决。只有在完成：

```text
时间正确
合并正确
入模正确
缺失处理正确
特征体系一致
```

之后，才有资格判断：

```text
NWP 是否能提升 price-only
NWP 是否能帮助 E 的多源候选召回
window rerank 是否值得继续
```


