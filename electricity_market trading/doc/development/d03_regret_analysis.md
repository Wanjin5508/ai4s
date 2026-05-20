我建议做成一个**独立分析脚本**，不塞进训练主流程。原因是 regret 归因需要真实标签，只适用于训练/验证集，不应该影响提交生成；而且你会反复拿不同实验的预测/策略文件做复盘，脚本化更灵活。

建议新增：

```text
scripts/analyze_regret.py
```

输入：

```bash
python scripts/analyze_regret.py \
  --config configs/config.yaml \
  --experiment outputs/submissions/experiment_xxx \
  --split validation
```

或直接指定文件：

```bash
python scripts/analyze_regret.py \
  --config configs/config.yaml \
  --prediction outputs/submissions/experiment_xxx/predictions/sklearn_baseline_output.csv \
  --submission outputs/submissions/experiment_xxx/output.csv \
  --output-dir outputs/submissions/experiment_xxx/reports
```

**分析逻辑**

对验证集每一天做三件事：

1. 用真实价格枚举 oracle 最优窗口：

```text
oracle_profit
oracle_charge_start
oracle_discharge_start
```

2. 从模型提交或预测价格还原模型选择窗口：

```text
model_profit_on_true_price
model_predicted_profit
model_charge_start
model_discharge_start
```

3. 计算 regret：

```text
regret = oracle_profit - max(model_profit_on_true_price, 0)
```

同时分类每天的错误类型：

```text
no_trade_correct
no_trade_missed_profit
trade_profitable_but_suboptimal
trade_loss
wrong_direction_or_bad_window
near_oracle
```

更具体一点：

- `trade_loss`：模型交易且真实收益 < 0。
- `missed_trade`：模型不交易，但 oracle 收益 > 0。
- `suboptimal_window`：模型交易且收益 > 0，但 regret 很大。
- `near_oracle`：模型收益达到 oracle 的 80% 以上。
- `low_confidence_bad_trade`：模型 predicted profit 低但仍交易亏损。
- `overconfident_bad_trade`：模型 predicted profit 高但真实亏损。

**输出报告**

写到当前 experiment 的 `reports/`：

```text
regret_daily.csv
regret_summary.json
regret_by_error_type.csv
regret_by_month.csv
regret_by_weekday.csv
```

`regret_daily.csv` 字段建议包括：

```text
date
oracle_profit
oracle_charge_start
oracle_discharge_start
model_profit
model_predicted_profit
model_charge_start
model_discharge_start
regret
regret_ratio
error_type
is_trade
is_loss_trade
charge_start_error
discharge_start_error
```

`regret_summary.json` 包括：

```text
mean_oracle_profit
mean_model_profit
mean_regret
capture_ratio
trade_days
loss_trade_days
missed_trade_days
near_oracle_days
worst_10_days
```

**为什么这样设计**

这个报告能直接指导下一步：

- 如果 `trade_loss` 多：优先做 top-percent filter / trade gate。
- 如果 `missed_trade` 多：阈值太保守。
- 如果 `suboptimal_window` 多：要做窗口分类或 day ensemble。
- 如果 `near_oracle` 多但线上低：本地验证集不可信，应改 split 或线上台账权重。
- 如果 `overconfident_bad_trade` 多：当前 confidence 指标有问题，不能用于 top-percent。

**第一版范围**

我建议第一版先支持两种输入：

1. `--prediction`：用预测价格重新生成模型窗口，适合分析 price-only。
2. `--submission`：直接分析某个 output.csv 的 power，适合分析 top-percent、ensemble、rerank。

这样后续 B/C 实验都能复用。

# regret分析原理


原理是：`trade filter` 不是在问“哪一天预测收益最大”，而是在问“哪一天最值得相信模型去交易”。

这两个问题不一样。

当前每天都会从*预测价格曲线*里找最优充放电窗口。模型会给出一个预测收益，比如 `predicted_day_profit=3000`。但如果这一天真实价格走势和预测走势错位，实际收益可能很低甚至亏损。`regret` 报告的作用，就是在验证集上把“模型当时能看到的无标签信号”和“事后真实收益损失”对应起来。

几个指标的含义是：

- `predicted_day_profit`：模型认为这一天最优窗口能赚多少钱。它偏向选“预测价差大”的天，但容易被过度自信误导。
- `top2_margin`：最优窗口比第二优窗口高多少。它衡量“窗口选择是否明确”。如果第一名和第二名很接近，说明充放电窗口对微小预测误差很敏感。
- `margin_ratio`：`top2_margin / abs(predicted_day_profit)`。它做了尺度归一化，但风险是会高估一些绝对收益很小、但相对 margin 很大的天。
- `confidence_score`：当前代码里是 `predicted_day_profit * max(margin_ratio, 0)`，相当于同时要求“预测收益够大”和“窗口选择够明确”。

对应代码在 [run_pipeline.py](/Users/wanjinli/code/ai4s/electricity_market%20trading/energy_storage_ml_pipeline/run_pipeline.py:532)，当前 `confidence_score` 是默认用于 top-percent filter 和 day ensemble 的排序指标。

regret 报告怎么帮助判断哪个更稳：

我们在验证集上把每天按某个指标从高到低排序，然后看这些高分日期的真实表现。如果一个指标是好的，那么它应该满足：

1. 排名前面的天，真实 `model_profit` 更高。
2. 排名前面的天，`capture_ratio` 更高。
3. 排名前面的天，`trade_loss` 更少。
4. 排名靠后的天，确实集中包含 `missed_trade`、`profitable_suboptimal`、`trade_loss` 或高 `regret` 日期。
5. 换一个验证窗口或者 rolling fold，排序效果仍然类似。

所以重点不是某个指标在单次验证集上让收益最高，而是它能不能稳定地区分“值得交易的天”和“应该少操作的天”。

举个判断逻辑：

如果按 `predicted_day_profit` 排序，top 70% 的天验证收益很高，但 bottom 30% 里其实也有很多 oracle 高收益日，说明它会误杀机会。

如果按 `top2_margin` 排序，亏损交易明显减少，但也过滤掉大量高收益日，说明它偏保守。

如果按 `confidence_score` 排序，top 70% 能保留大部分收益，同时显著减少低质量交易日，那它更适合作为提交阶段的 trade filter。

至于是否以后每次实验都自动执行 regret 分析：我建议“有条件自动执行”，不是每次提交都必须人工分析。

应该自动执行的情况：

- 改了价格模型。
- 改了特征。
- 改了 threshold。
- 改了 top-percent filter。
- 改了 day ensemble。
- 改了 hybrid/rerank 策略。
- 生成了验证集预测或验证集策略文件。

不需要执行的情况：

- 只有测试集 `output.csv`，没有真实标签。
- 只是重复导出同一个提交文件。
- 已经确定某个配置只是用于线上提交，不做模型选择。

更准确地说，regret 分析应该成为“验证阶段的标准报告”，但不能对测试集做，因为测试集没有真实价格。它也不应该被无限次用来调参，否则会过拟合 2025 年 12 月验证集。

当前脚本已经能做基础 regret 归因。下一步如果要专门比较 `predicted_day_profit / top2_margin / margin_ratio / confidence_score` 哪个更稳，我建议再加一个小报告：把 `strategy_daily_*.csv` 里的这些指标和 `regret_daily.csv` 合并，然后按每个指标分别做 top 60/70/80/90/100 的验证收益、regret、亏损天统计。这样就能直接决定 trade filter 用哪个排序指标。
