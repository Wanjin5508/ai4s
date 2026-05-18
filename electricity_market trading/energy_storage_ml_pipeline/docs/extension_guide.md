# 扩展指南：价格模型、窗口 rerank 与策略模块

## 一、价格模型扩展

价格模型负责把逐时间点特征 `X` 映射为预测实时价格 `pred_price`。它不应该关心储能策略如何执行。

### 必须实现的接口

```python
class MyModel(BasePriceModel):
    def fit(self, X: pd.DataFrame, y: pd.Series) -> "MyModel": ...
    def predict(self, X: pd.DataFrame) -> pd.Series: ...
    def save(self, path: str | Path) -> None: ...
    @classmethod
    def load(cls, path: str | Path) -> "MyModel": ...
```

### 深度学习模型接入建议

如果后续要接入 LSTM、TCN、Transformer、N-BEATS 等深度模型，不建议破坏现有 `BasePriceModel` 接口。推荐做法是：

1. 在模型内部完成 numpy/tensor 转换；
2. `fit()` 接收 pandas，内部构造成 Dataset/DataLoader；
3. `predict()` 返回 pandas Series；
4. 保存模型时同时保存：模型权重、特征列、归一化器、超参数。

这样 `ProfitPriceSelector` 和 `WindowRerankSelector` 不需要知道你使用的是 sklearn 还是 PyTorch。

## 二、window rerank 扩展

window rerank 不是直接预测每个时间点价格，而是对候选 `(tc, td)` 充放电窗口打分。

候选窗口特征由 `optimization/window_rerank.py` 生成，包括：

- 充电窗口和放电窗口的预测价格统计；
- 负荷、风光、水电、联络线等业务曲线统计；
- 候选窗口在 price-only 排序中的 rank；
- 预测收益与 best price-only 候选的差距。

### pure window rerank

训练目标：

```text
target_profit = true_discharge_window_profit - true_charge_window_cost
```

适合激进重排，但可能过拟合。

### hybrid residual rerank

训练目标：

```text
residual = target_profit - price_pred_profit
```

推理得分：

```text
hybrid_score = price_pred_profit + alpha * residual_pred
```

该方式更保守，避免窗口模型完全推翻价格模型的强排序。

## 三、策略扩展

当前策略只支持“单日一个连续充电窗口 + 一个连续放电窗口”。如果后续赛题允许更复杂策略，可以新增策略模块，例如：

- 多段充放电动态规划；
- 带 SOC 约束的线性规划/MIP；
- 强化学习策略；
- 风险约束策略，例如限制负收益交易日。

建议策略类只消费预测结果和约束参数，不直接训练价格模型。

## 四、配置命名规范

建议：

- `models`：逐点价格预测模型；
- `window_models`：候选窗口收益/残差模型；
- `profit_pipeline.algorithm`：流程版本；
- `profit_pipeline.final_mode`：主提交选择方式；
- `backtest.strategy_params`：统一储能窗口、功率和日期点数约束。

## 五、提交前检查清单

1. `outputs/submissions/output.csv` 是否存在；
2. `output.csv` 是否只有 `times, 实时价格, power` 三列；
3. `power` 是否只在合法窗口内非零；
4. `reports/final_strategy_selection.json` 是否记录了最终模式；
5. 线上提交次数有限时，优先比较 `output.csv`、`output_price_only.csv`、`output_hybrid_residual.csv`。

## 不引入气象数据的涨分模块 A-E

本版本在不增加 NWP / 天气数据的前提下，新增了 5 个收益导向优化模块。所有模块均通过 `configs/config.yaml` 控制，默认尽量保持可回退，避免破坏已有 5300 级别的线上结果。

### A. Rolling / Walk-forward Validation

配置位置：

```yaml
profit_pipeline:
  validation:
    rolling:
      enabled: false
      use_for_selection: true
      n_folds: 3
      validation_days: 14
      min_train_days: 180
      step_days: 14
      std_penalty: 0.25
      negative_day_penalty: 200.0
```

用途：避免只在最后一个验证窗口上选择模型和阈值。启用后，`ProfitPriceSelector` 会在多个历史验证窗口上重新训练和回测每个价格候选，并计算：

```text
stability_score = cv_mean_daily_profit
                - std_penalty * cv_std_daily_profit
                - negative_day_penalty * cv_mean_negative_profit_days
```

若 `use_for_selection: true`，则价格 backbone 会优先按 `stability_score` 重排。详细结果输出到：

```text
outputs/reports/profit_price_model_selection_cv_detail.csv
```

### B. 保守 Final Mode 选择

配置位置：

```yaml
profit_pipeline:
  final_selection:
    conservative_enabled: true
    min_improvement_abs: 0.0
    min_improvement_ratio: 0.015
    max_negative_day_increase: 0
```

用途：避免 `window_rerank` 或 `hybrid_residual` 只在单个验证集上小幅领先就替代 `price_only`。只有当候选方案同时满足收益提升和负收益日约束时，才会成为主提交 `output.csv`。

### C. 多路候选窗口召回

配置位置：

```yaml
window_rerank:
  candidate_recall:
    methods: [price_spread, charge_low, discharge_high, rank_combo, spread_zscore]
    topk_per_method: 40
    max_total_candidates: 100
```

旧版 v3/v3.1 只按 `price_pred_profit` 取 top-k。新版支持多路召回：

- `price_spread`：预测价差收益最大；
- `charge_low`：充电窗口预测价格最低；
- `discharge_high`：放电窗口预测价格最高；
- `rank_combo`：低充电排名与高放电排名的组合；
- `spread_zscore`：价差标准化后排序。

这样可以提升候选窗口 recall，避免真实高收益窗口因价格模型局部误差未进入候选池。

### D. Trade / No-trade Gate

配置位置：

```yaml
trade_gate:
  enabled: false
  positive_profit_floor: 0.0
  min_probability: 0.55
  model_type: extra_trees
```

启用后，系统会训练候选级二分类器：

```text
label = 1 if target_profit > positive_profit_floor else 0
```

在验证和测试阶段，只有 `gate_profit_prob >= min_probability` 的候选才允许参与每日最优窗口选择。测试候选的 gate 概率输出到：

```text
outputs/reports/window_test_gate_probabilities.csv
```

建议先在线下观察 `negative_profit_days` 是否下降，再决定是否用于正式提交。

### E. Residual Hybrid 细化

配置位置：

```yaml
window_rerank:
  residual_alpha_grid: [0.0, 0.01, 0.02, 0.03, 0.05, 0.08, 0.10, 0.12, 0.15, 0.20, 0.30, 0.50, 0.80, 1.00]
  residual_clip:
    enabled: true
    quantiles: [0.01, 0.99]
```

Residual hybrid 仍然使用：

```text
hybrid_score = price_pred_profit + alpha * residual_pred
```

但本版本加入了更细的 `alpha_grid`，并对 residual prediction 做训练残差分位数裁剪，降低窗口模型输出极端值导致的过拟合风险。
