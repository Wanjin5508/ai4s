# e15 ML 模型优化实验

## 1. 背景

本轮实验从 052 / M2-only 锚点继续推进。

052 线上得分：

```text
5456
```

052 最强结构：

```text
gbr_fast_current + xgboost_price
weights = [0.5, 0.5]
```

071 / LTSF-Linear 家族已经验证：

1. Linear / NLinear / DLinear 单模型明显弱于树模型。
2. 5%-10% 深度小权重融合只带来个位数验证收益差异。
3. 最终输出回退到 052，说明当前深度价格预测路线没有稳定增益。

073 / pure window rerank 已经验证：

```text
price-only:         14885.18 / day
window_extra_trees: 14307.62 / day，低 577.56 / day
window_gbr:         13703.98 / day，低 1181.20 / day
```

073 线上仍为 5456，是因为 final selection 正确回退到 price-only。因此，v3 / v3.1 策略层暂时停止，不继续做 hybrid residual。

本轮转向 ML 价格 backbone 优化。目标不是做大规模网格搜索，而是验证当前 052 backbone 是否还有低成本、可解释的树模型提升空间。

## 2. 重要修正

[[24_ML超参优化的必要性分析.md]] 中提到“强树模型还没开回来”，这个判断需要修正。

052 已经测试过：

```text
gbr_fast_current
gbr_strong
extra_trees
lightgbm_price
catboost_price
xgboost_price
```

052 离线排序：

| candidate | val_profit |
|---|---:|
| `blend_top2_equal` | 14885.183743 |
| `blend_top2_70_30` | 14616.740886 |
| `gbr_fast_current` | 14332.961308 |
| `xgboost_price` | 14164.669198 |
| `extra_trees` | 14123.045680 |
| `lightgbm_price` | 14031.244757 |
| `catboost_price` | 13876.817875 |
| `gbr_strong` | 13544.069469 |

因此，本轮不重复测试 LightGBM / CatBoost / ExtraTrees 的原始配置。真正还值得验证的是：

1. 未测试的 `hgb` 和 `safe_sklearn_voting`。
2. `gbr_fast_current` 的小幅容量调整。
3. `xgboost_price` 的保守化调整。

## 3. 固定基线

所有 e15 实验默认固定以下基线：

```yaml
profit_pipeline.algorithm: v2_price_only
weather.enabled: true
weather.variables: [ghi, t2m, u100, v100]
feature_selection.enabled: true
feature_selection.mode: blocklist
feature_selection.blocklist_path: configs/feature_sets/blocklist_constant_both_splits_038.yaml
feature_engineering.market_derived_features.enabled: true
feature_engineering.market_derived_features.ramp_pressure.enabled: true
feature_engineering.market_derived_features.supply_regime.enabled: false
feature_engineering.market_derived_features.weather_forecast_deviation.enabled: false
strategy_experiments.enabled: false
window_rerank.deep_window_signals.enabled: false
```

固定显式锚点：

```yaml
custom_blends:
  - name: blend_gbr_xgb_equal_052
    enabled: true
    model_names: [gbr_fast_current, xgboost_price]
    weights: [0.5, 0.5]
```

本轮默认关闭：

```text
Linear / NLinear / DLinear / N-HiTS / N-BEATS / PatchTST
v3_window_rerank
v3_1_hybrid_rerank
strategy_experiments
```

## 4. 实验计划

### 4.1 074 / ML-S0：补测 HGB 与 Safe Voting

目标：

验证当前未充分测试的 `hgb` 和 `safe_sklearn_voting` 是否能给 052 锚点提供稳定增益。

建议配置：

```yaml
profit_pipeline.algorithm: v2_price_only

models:
  gbr_fast_current:
    enabled: true
  xgboost_price:
    enabled: true
  hgb:
    enabled: true
  safe_sklearn_voting:
    enabled: true

  gbr_strong:
    enabled: false
  extra_trees:
    enabled: false
  lightgbm_price:
    enabled: false
  catboost_price:
    enabled: false
  linear_history_price:
    enabled: false
  nlinear_history_price:
    enabled: false
  dlinear_history_price:
    enabled: false
  nhits_price:
    enabled: false
  nhits_history_price:
    enabled: false
  nbeats_history_price:
    enabled: false
  patchtst_history_price:
    enabled: false
```

建议新增显式融合候选：

```yaml
custom_blends:
  - name: blend_gbr_xgb_equal_052
    enabled: true
    model_names: [gbr_fast_current, xgboost_price]
    weights: [0.5, 0.5]

  - name: blend_xgb_safe_voting_50_50
    enabled: true
    model_names: [xgboost_price, safe_sklearn_voting]
    weights: [0.5, 0.5]

  - name: blend_gbr_xgb_safe_voting_40_40_20
    enabled: true
    model_names: [gbr_fast_current, xgboost_price, safe_sklearn_voting]
    weights: [0.4, 0.4, 0.2]
```

判断标准：

1. 如果 `blend_gbr_xgb_equal_052` 仍被选中，说明 HGB / safe voting 没有增益。
2. 如果 safe voting 相关候选被选中，但验证收益只高出 052 不到 `100 元/天`，需要谨慎，优先看 duplicate check 和线上提交结果。
3. 如果 safe voting 相关候选线上超过 5456，进入 077 小合集。

### 4.2 075 / ML-G1：GBR 轻量容量调整

目标：

验证 `gbr_fast_current` 的 80 棵树是否过轻。这个实验只调整 GBR，不同时改 XGBoost。

建议配置：

```yaml
gbr_fast_current:
  enabled: true
  params:
    n_estimators: 160
    learning_rate: 0.035
    max_depth: 3
    random_state: 42

xgboost_price:
  enabled: true
```

关闭：

```text
hgb
safe_sklearn_voting
extra_trees
lightgbm_price
catboost_price
all DL models
```

判断标准：

1. 如果调参后 `gbr_fast_current` 单模型收益提升，但融合不提升，说明更强 GBR 与 XGBoost 的误差互补性下降。
2. 如果 `blend_gbr_xgb_equal_052` 或新的等权融合线上超过 5456，保留该 GBR 参数进入 077。
3. 如果线上低于 052，恢复原始 `n_estimators=80, learning_rate=0.05, max_depth=3`。

### 4.3 076 / ML-X1：XGBoost 保守化调整

目标：

降低 XGBoost 过拟合风险，测试更浅、更稳的 XGBoost 是否提升线上泛化。

建议配置：

```yaml
xgboost_price:
  enabled: true
  params:
    objective: reg:squarederror
    n_estimators: 1200
    learning_rate: 0.02
    max_depth: 3
    min_child_weight: 12
    subsample: 0.85
    colsample_bytree: 0.85
    reg_alpha: 0.05
    reg_lambda: 1.0
    random_state: 42
    n_jobs: -1
    tree_method: hist
    eval_metric: rmse
    verbosity: 0
```

保持：

```yaml
gbr_fast_current:
  n_estimators: 80
  learning_rate: 0.05
  max_depth: 3
```

判断标准：

1. 如果 XGBoost 单模型 RMSE 改善但收益不改善，说明误差均值指标不等于套利指标。
2. 如果融合候选输出明显不同但线上低于 052，说明 XGBoost 保守化破坏了日内价差排序。
3. 只有当线上超过 5456，才把该 XGBoost 参数带入 077。

### 4.4 077 / ML-B1：最佳 ML 小合集

触发条件：

074 / 075 / 076 中至少有一个候选线上不低于 052，或者线下收益显著超过 052 且输出不是重复文件。

目标：

只组合已经证明有信号的 ML 变体，不做大规模自动融合。

候选设计：

```text
052 anchor
+ 074 中最好的 safe voting / hgb 候选
+ 075 中最好的 tuned GBR
+ 076 中最好的 tuned XGBoost
```

原则：

1. 最多保留 3-4 个价格模型。
2. 使用显式 custom_blends，不重新打开动态 top3/top4。
3. 不引入 DL，不引入 window rerank。
4. 如果 077 仍不超过 5456，ML 超参路线收口。

## 5. 本轮不做的实验

暂时不做：

```text
v3_1_hybrid_rerank
深度价格预测继续调参
LightGBM / CatBoost 原始配置复测
ExtraTrees 原始配置复测
大规模 Optuna / Grid Search
全量多模型动态 topK ensemble
```

原因：

1. 073 已经证明当前 window rerank 线下显著弱于 price-only。
2. 071 已经证明 DL 价格预测信号弱，只能产生很小验证扰动。
3. 052 已经测试过 LightGBM / CatBoost / ExtraTrees 的基础版本。
4. 当前验证集容易对小收益差产生误导，大规模搜索会放大 winner's curse。

## 6. 记录模板

每次实验跑完后记录：

```text
实验编号：
实验目录：
线上得分：
是否提交：

关键配置变更：

price selection top candidates：
1.
2.
3.

best candidate：
model_names：
weights：
val_profit：
rmse：
mae：
trade_days：
negative_profit_days：

duplicate check：
closest：
power_diff_rows：
same_power_ratio：

结论：
下一步：
```

## 7. 收口标准

如果 074-076 都没有超过 5456：

1. 停止 ML 超参路线。
2. 不再继续扩大树模型容量。
3. 后续转向日级决策建模：预测“今天是否值得交易”、充电窗口时段、放电窗口时段。

如果任一实验超过 5456：

1. 将该实验作为新的 ML 锚点。
2. 只做一次 077 小合集。
3. 不在新锚点上同时叠加 DL 和 rerank，避免归因混乱。
