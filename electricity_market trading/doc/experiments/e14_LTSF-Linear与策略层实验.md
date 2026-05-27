# e14_LTSF-Linear 与策略层实验

## 1. 当前锚点

本轮实验从 052 / M2-only 锚点继续推进。

锚点配置：

- `profit_pipeline.algorithm: v2_price_only`
- `weather.variables: [ghi, t2m, u100, v100]`
- `feature_selection.enabled: true`
- `feature_selection.blocklist_path: configs/feature_sets/blocklist_constant_both_splits_038.yaml`
- `market_derived_features.ramp_pressure.enabled: true`
- `market_derived_features.supply_regime.enabled: false`
- `market_derived_features.weather_forecast_deviation.enabled: false`
- `strategy_experiments.enabled: false`

线上锚点：

- 052 得分：5456
- 最强结构：`gbr_fast_current + xgboost_price`

因此，本轮所有深度学习实验都必须回答一个问题：是否能在 052 锚点上提供稳定增益，而不是重新制造一个验证集收益很高但线上劣化的候选。

## 2. 实验原则

1. 深度模型先低通道、低容量。
   一年训练数据不足以支撑高维神经网络直接吃完整工程特征。071 只使用历史价格 A，先验证论文中最基础的 Linear / NLinear / DLinear 是否能提供独立形态信号。

2. 融合权重必须显式扫描。
   069 只测试 1% / 3% / 5% 小权重，容易让结果回退到 052。071 改为扫描 `1%, 3%, 5%, 10%, 20%, 30%, 40%, 50%`，判断深度模型是否只能做微扰，还是能承担更大权重。

3. 锚点必须显式保留。
   071 新增 `blend_gbr_xgb_equal_052`，固定为 `gbr_fast_current + xgboost_price`。不再依赖动态 `blend_top2_equal`，因为 top2 会随着单模型验证收益变化而改变组件。

4. 近似打平时不追逐最高验证收益。
   当前仍启用 `profit_tie_tolerance`。若候选只比锚点高几十元/天，应优先看 rolling stability、负收益日、模型复杂度和线上历史，而不是直接提交 raw best。

## 3. 071 / LTSF-Linear-v1

### 3.1 目标

验证 DLinear 论文中的三个低容量模型：

- `linear_history_price`
- `nlinear_history_price`
- `dlinear_history_price`

这三个模型都只使用历史价格 A，不引入天气、边界条件、rank、profile 等工程特征。

### 3.2 输入设置

共同设置：

```yaml
input_mode: target_history
seq_len_days: 3.0
points_per_day: 96
epochs: 100
batch_size: 32
loss: huber
early_stopping_patience: 15
```

DLinear 额外设置：

```yaml
moving_avg_kernel: 13
allowed_moving_avg_kernels: [9, 13, 17, 25, 33]
```

### 3.3 融合候选

071 使用自动权重扫描：

```yaml
base_model_names: [gbr_fast_current, xgboost_price]
base_weights: [0.5, 0.5]
target_weight_grid: [0.01, 0.03, 0.05, 0.10, 0.20, 0.30, 0.40, 0.50]
```

候选含义：

- `blend_top2_linear_history_auto_dl010`：95% ML 锚点 + 10% Linear
- `blend_top2_nlinear_history_auto_dl030`：70% ML 锚点 + 30% NLinear
- `blend_top2_dlinear_history_auto_dl050`：50% ML 锚点 + 50% DLinear

### 3.4 判定标准

重点查看：

- `profit_price_model_selection.csv`
- `profit_price_rolling_cv.csv`
- `output_duplicate_check.csv`
- 实验日志中的最佳 backbone、权重和 threshold

判断规则：

- 如果 `output.csv` 与 052 完全一致：说明深度模型未被选择，本轮不提交。
- 如果深度融合候选超过锚点但优势小于 tie tolerance：优先保守，除非 rolling stability 明显更好。
- 如果深度融合候选在 20% 以上权重仍稳定领先：说明深度模型可能提供独立信号，进入 072 参数扫描。
- 如果只有 1% / 3% 权重偶然领先：先不扩大深度路线，优先回到策略层。

## 4. 072 / LTSF-Linear 参数扫描

仅当 071 出现明确正信号时执行。

候选维度：

- `seq_len_days: [1.0, 2.0, 3.0, 3.5]`
- `dlinear_history_price.moving_avg_kernel: [9, 13, 17, 25, 33]`

建议拆成两步：

1. 固定 `moving_avg_kernel: 13`，扫描 `seq_len_days`。
2. 固定最优 `seq_len_days`，扫描 `moving_avg_kernel`。

不要同时全量网格搜索，否则一次实验的训练时间会被放大，而且验证集选择噪声会变大。

## 5. 073 / v3 Window Rerank

仅在完成 071 后执行，并且先不叠加深度模型。

目标：

- 验证当前 052 价格曲线是否能通过窗口收益模型进一步改进；
- 检查 OOF train candidates 是否降低了旧版 in-sample rerank 过拟合。

建议配置：

```yaml
profit_pipeline.algorithm: v3_window_rerank
models:
  gbr_fast_current: enabled
  xgboost_price: enabled
  其他价格模型: disabled
window_rerank.use_oof_train_candidates: true
```

若 v3 仍回退到 052 或线上劣化，说明当前窗口模型的排序信号不足，不应继续放大 rerank。

## 6. 074 / v3.1 Hybrid Residual

仅当 073 至少不劣于 052 时执行。

目标：

- 用 residual / hybrid 方式修正窗口收益；
- 避免直接用窗口模型覆盖强价格 backbone。

建议配置：

```yaml
profit_pipeline.algorithm: v3_1_hybrid_rerank
window_rerank.use_oof_train_candidates: true
```

判定规则：

- 若 074 比 073 更差，停止 hybrid。
- 若 074 与 052 接近但没有线上增益，保留代码，不继续调参。
- 若 074 明显超过 052，再考虑引入深度模型作为 window ranking 的附加信号。

## 7. 后续组合原则

只有在单独路线证明有效后才组合：

- 071/072 证明深度预测层融合有效；
- 或 073/074 证明策略层 rerank 有效。

如果两条路线都没有超过 052，就不做深度 + rerank 叠加。组合实验的自由度过高，容易把验证集收益误当成真实泛化能力。
