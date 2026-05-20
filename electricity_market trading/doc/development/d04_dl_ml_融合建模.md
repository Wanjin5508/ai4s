feature/deep-time-series-fusion

# 融合建模方案评估
> 按理说竞赛官方不会提供没有意义的气象数据，另外从物理角度去分析，气象数据对我们的预测精度是有重大意义的。因此我在思考，我们的很多重量级特征工程在目前的项目中失败，是不是因为我们的预测模型不够强？我在考虑使用机器学习和深度学习混合的模式进行价格预测。我觉得价格预测的精度越高，就越能支撑我们采用复杂的策略进行套利。换句话说，电价预测的精度决定了收益的上限。当然我们肯定不是追求极限精度，而是要稳定可控。关于预测模型的选择，我不准备采用单一的时序大模型，一方面是因为数据不够，另一方面行业主流也不是时序大模型。而是采用轻量化的时序模型+传统机器学习的融合方案。主体我想用 Informer 的时序模型，搭配 xgboost 算法。我想这样增加预测算法的复杂度后就能充分利用手头的数据。你觉得如何？我认为比赛拿高分的关键在于，避免机会性损失

# codex
》》》这里说的不对，看下面 Claude 说的

我认同你的大方向，但要修正一个关键表述：

**不是“电价预测 RMSE 越高，收益上限越高”，而是“对日内价差窗口、交易日价值、极端价差机会的排序能力越强，收益上限越高”。**

竞赛收益不奖励全时点平均预测精度，而奖励：

- 哪些天值得交易；
- 充电窗口是否选到低价段；
- 放电窗口是否选到高价段；
- 不要错过高价差日；
- 不要在低置信日乱交易。

所以你说的“避免机会性损失”是对的。012 虽然到 5059，但从 regret 角度看，主要上限还在“窗口错位”和“高价值日没吃满”。

**关于气象数据失败**
我也不认为官方气象数据没有价值。当前失败更可能来自：

1. 气象特征和价格标签的时空对齐还不够精细。
2. 聚合方式太粗，`max/min/mean` 可能把有效信号稀释或放大噪声。
3. 训练样本只有一年，复杂气象特征容易被树模型当成日期 proxy 过拟合。
4. 当前 sklearn 模型对高维稀疏气象交互的利用能力有限。
5. 验证集和测试集季节分布敏感，天气特征更容易放大验证集偏差。

所以“模型不够强”是可能原因之一，但不是唯一原因。

**Informer + XGBoost 怎么看**
我建议优先级是：

1. **先上 XGBoost**
2. **再做轻量时序模型**
3. **最后做 OOF 融合/stacking**
4. **不要一开始让 Informer 主导提交**

XGBoost 比当前 `GradientBoostingRegressor / ExtraTrees / RF` 更适合作为下一代强 tabular baseline。它对非线性交互、缺失值、列采样、正则化、噪声特征控制都更强，也更可能把气象、竞价空间、时间 profile 这些特征吃进去。

Informer 我会更谨慎。原因是：

- 数据只有约 365 天，每天 96 点，深度时序模型样本并不多。
- 测试集未来真实电价不可见，不能依赖测试期前几天真实价格递推。
- 如果 Informer 主要靠历史价格 lag，它在线上容易不可用或产生分布错位。
- 如果只用未来已知边界条件和天气做 encoder-decoder，它其实更像“深度版 tabular exogenous model”，未必比 XGBoost 稳。

所以 Informer 可以做，但我建议把它定位为：

```text
一个候选价格 backbone / residual model / 日内 shape model
```

而不是直接替代当前主流程。

**推荐方案**
下一阶段我建议这样设计：

- XGBoost 作为主力价格模型，加入现有 v2 selection。
- Informer 只预测日内价格 shape 或 residual：
  ```text
  y = price_profile + residual
  ```
  Informer 预测 residual 或 normalized intraday curve，而不是直接预测绝对价格。
- 传统 ML 预测绝对价格水平和边界条件响应。
- 最终用 OOF 融合：
  ```text
  final_pred = w1 * xgboost + w2 * gbr/extra_trees + w3 * informer
  ```
- 融合目标不要只看 RMSE，要看：
  ```text
  validation profit
  regret
  trade_days
  negative_profit_days
  high-value-day capture
  ```

**最重要的实验纪律**
你这个方向能带来提升，但必须避免“复杂模型带来虚假提升”。

具体要坚持：

- 所有融合权重用 OOF 或验证集确定。
- Informer 不能用测试期不可获得的真实价格 lag。
- 气象数据先低维进入 XGBoost，再考虑深度模型。
- 每个新模型都必须输出独立 submission，和 012 对比。
- 不要一开始开启复杂策略；先证明价格 backbone 提升，再开策略层。

我的判断：**XGBoost 很值得做，Informer 可以做但应作为辅助候选。短期最有希望超过 5059 的路线是 XGBoost + 012 特征口径 + OOF 融合，而不是直接重构成深度时序主模型。**

---

# Claude
你的方向判断有对的部分，但在具体方案选择上有几个值得商榷的地方。让我直接说。

## 你判断对的部分

"气象数据有物理意义但模型没能利用"这个诊断是合理的。问题不是气象特征本身无效，而是**树模型处理高维稀疏气象特征的方式和深度模型不同**——树模型需要特征之间的交互被显式构造出来，而气象变量之间的空间相关性（风向×风速×地形）很难手工编码成树模型可用的 tabular 特征。从这个角度看，引入能隐式学习特征交互的模型是合理的。

"避免机会性损失"是比"最大化平均收益"更稳健的目标，这一点很对。

---

## 值得商榷的部分

### Informer 的选择问题

Informer 是 2021 年提出的，专门针对**长序列预测**（预测 500-1000 步以上）的效率问题，其核心贡献是 ProbSparse Self-Attention，解决标准 Transformer 在长序列上 $O(N^2)$ 的计算瓶颈。

你的任务是预测 96 个点，这根本不是长序列问题。Informer 的稀疏注意力机制在 96 步上没有计算优势，而它的近似计算会损失一部分注意力精度。**用 Informer 预测 96 步，相当于用一把专为远距离狙击设计的步枪打 50 米内的目标**——不是不能用，但不是最合适的工具。

针对日内 96 点预测，更合适的轻量时序模型选项是：

**PatchTST**（2023）：把时间序列切成 patch（比如每个 patch = 4 个15分钟点），用标准 Transformer 编码，在中短序列预测上效果稳定，参数量小，不容易过拟合。96 步预测恰好是它的设计目标之一。

**TimesNet**（2023）：把1D时间序列变换为2D结构（行=日内周期，列=跨日趋势），用2D卷积同时捕捉日内和跨日模式。对你的电价数据来说，"每天96点"的日内周期结构正好是它最能利用的信号。

**N-BEATS / N-HiTS**：纯MLP架构，完全没有注意力机制，但在多个时序基准测试上效果不输 Transformer 系列，参数量极小，在 300 天数据量下过拟合风险最低。

**DLinear**（2023，Linear）：用一个线性层直接做预测，看起来简单，但在多个基准上击败了 Transformer 系列。它的成功说明电价序列的趋势分量和季节分量可能比非线性交互更重要。

选型原则应该是：**在 300 天训练数据的约束下，参数量越少越好，归纳偏置越符合电价的物理结构越好**。Informer 在这两点上都不占优。--> [[19_时序预测论文阅读]]

### XGBoost 的位置问题

XGBoost 和现有的 GBR/HGB/ExtraTrees 在本质上是同类模型（梯度提升树），加入 XGBoost 是在已有 5 个树模型的基础上再加第 6 个树模型。它能带来的增量信息非常有限，因为这几个模型的误差结构高度相关——它们都是 tabular 特征上的分段常数函数，在你的特征集上会学到非常相似的东西。

如果目标是混合融合，有意义的融合应该是**误差结构互补**的模型之间的融合，而不是同类模型的堆叠。树模型和时序深度模型的互补性来自：

- 树模型擅长捕捉边界条件特征的**阈值效应**（负荷超过某个值时价格跳升）
- 时序模型擅长捕捉**序列内的结构**（今天上午的价格形态预示下午走势）

这两个信息源是真正互补的，融合有理论依据。

---

## 更关键的问题：融合架构放在哪里

这是你方案里需要最先想清楚的设计决策，因为它决定了整个工程复杂度。有两种根本不同的融合方式：

**方式 A：预测层融合**

```
树模型预测价格 → 加权融合 → 最终价格预测 → 枚举策略
时序模型预测价格 ↗
```

这是最直接的做法，两个模型各自预测96点价格，然后在输出层加权平均。工程复杂度低，但融合权重需要在验证集上搜索，而验证集只有 60 天左右，搜索出来的权重不稳定。

**方式 B：决策层融合**

```
树模型预测价格 → 枚举策略 → 候选 (tc, td) → 
                                               → 投票/选择最终 (tc, td)
时序模型预测价格 → 枚举策略 → 候选 (tc, td) ↗
```

两个模型各自生成充放电建议，在策略层面投票。这个方式更稳健，因为即使两个模型的价格预测有偏差，只要**峰谷位置的判断一致**，最终策略就是对的。而当两个模型意见不一致时，可以选择不交易（保守策略），天然实现了你说的"避免机会性损失"。

方式 B 更符合你的目标，工程上也完全可以在现有框架里实现——`window_rerank.py` 的候选召回机制已经支持多个来源的候选池合并。

---

## 对整体方向的判断

你说"电价预测精度决定收益上限"，这在理论上是对的，但有一个重要的修正：**决定收益的不是全局 RMSE，而是峰谷时段的相对排序准确率**。这两者是不同的目标。

一个 RMSE 更低的模型可能因为把所有预测值压向均值（减小方差）而获得更好的 RMSE，但峰谷分辨能力反而更差。文档作者的 TCN 实验就是这个现象的直接证据。

所以如果引入时序模型，**训练目标不能是 MSE/RMSE，必须包含排序损失成分**，这与上一篇文档推荐的"方向一致性 + Top-K + Huber"损失直接对应。一个用 MSE 训练的 Informer，在收益上大概率不如一个用 Top-K 损失训练的轻量 MLP。

---

## 具体建议

如果要推进混合方案，建议按以下顺序：

**第一步（1-2天）**：先用现有树模型做一个 Top-K 后处理基线——对每日预测价格，识别预测最低的 8 点和预测最高的 8 点，用这两个窗口直接生成策略，完全跳过穷举搜索。这相当于用排序代替回归，不需要任何新模型，可以立即验证"排序比绝对值预测更重要"这个假设。

**第二步（3-5天）**：引入一个极轻量的时序模型，推荐 N-BEATS 或 DLinear，输入是过去 7 天的边界条件序列 + 气象特征，输出是未来 96 点价格。训练时用 Huber + 简单 Top-K 加权损失。不要上来就用 Informer，先验证时序模型在你的数据上是否有正向贡献。

**第三步（验证后）**：如果步骤二的时序模型在验证集收益上超过树模型 baseline，再用方式 B（决策层融合）把两者结合，用一致性投票减少错误交易日。

**暂时不做**：Informer、XGBoost（与现有模型高度重复）、复杂的特征对齐工程。

---

# codex
你的判断是对的：**Informer 不是当前最合适的第一选择。**

Informer 的核心价值在长序列场景下用 ProbSparse attention 降低注意力计算成本。你的核心预测单元其实是：

```text
1 天 = 96 个 15 分钟点
```

这不是长序列。即使看过去 7 天，也只是 `672` 点，仍然不算 Informer 最有优势的区间。更重要的是，Informer 的复杂度、调参成本、过拟合风险都高于它在当前数据规模下能带来的收益。

我也不建议“直接预测两个月价格走势”。测试集 2026-01-01 到 2026-02-28 有 5664 个点，但训练集中只有一年数据。如果把两个月作为一个超长 horizon 来预测，样本数太少，模型会非常不稳。更合理的单位仍然是：

```text
按日预测，每次输出未来一天 96 点
```

或者：

```text
按日 residual / shape 预测，再拼回价格曲线
```

**几个模型的适配性**

PatchTST：适合，但不是最低风险。

它把序列切成 patch，比如每 4 个 15 分钟点作为一个小时 patch。对 96 点日内曲线很自然：

```text
96 点 -> 24 个 patch
```

优点是参数量可控，能学局部形态和跨 patch 关系。缺点是仍然是 Transformer，样本只有 300 多个完整日时，调参不当仍会过拟合。它适合作为第二阶段模型。

TimesNet：理论上很契合，但实现风险更高。

它利用周期结构，把 1D 序列转成 2D。你的数据确实有强日内周期：

```text
行：日内 96 点
列：跨日变化
```

这个归纳偏置对电价很合理。问题是 TimesNet 的实现、输入组织、调参复杂度会比 DLinear/N-HiTS 高。它适合在已经有稳定 deep baseline 后再上。

N-BEATS / N-HiTS：我认为是最值得优先尝试的深度时序模型。

它们参数量小，不依赖注意力，对小数据更友好。N-HiTS 尤其适合多尺度预测，可以同时学习：

```text
日内局部波动
一天内价格 shape
跨日趋势变化
```

对于你现在的目标，“减少窗口错位”和“避免机会性损失”，N-HiTS 比 Informer 更务实。

DLinear：应该作为第一个 deep/time-series baseline。

原因很简单：它足够简单，能回答一个关键问题：

```text
这个任务里，时序归纳偏置到底有没有增益？
```

如果 DLinear 都没有带来互补信号，直接上 PatchTST/TimesNet 大概率也只是增加复杂度。如果 DLinear 的误差结构和树模型不同，再继续上 N-HiTS/PatchTST 才有意义。

**关于 XGBoost**
你说得对：XGBoost 和现有树模型同类，融合价值未必来自“模型家族互补”。

当前已有：

```text
GradientBoosting
ExtraTrees
RandomForest
HistGradientBoosting
safe_sklearn_voting
```

XGBoost 的价值主要是：

- 更强的正则化；
- 更好的列采样/行采样控制；
- 对高维交互和噪声特征更稳；
- 对天气特征可能比 sklearn GBDT 更能消化。

但它和现有树模型的误差结构可能高度相关。所以 XGBoost 应该先作为“更强 tabular backbone”测试，不应假设它一定适合融合。

真正有融合价值的是：

```text
树模型：边界条件、竞价空间、天气、非线性交互
轻量时序模型：日内 shape、周期结构、跨日形态
```

这才是互补。

**我建议的结论**

不要用 Informer 做第一版融合。推荐路线改成：

```text
012 强基线
+ DLinear / N-HiTS 时序 residual 模型
+ 可选 XGBoost tabular backbone
+ OOF 收益导向融合
```

优先级：

1. DLinear
2. N-HiTS
3. PatchTST
4. TimesNet
5. Informer 暂缓

**融合目标设计**
不要让时序模型直接替代价格模型。更稳的是预测 residual：

```text
price = profile_price + residual
```

树模型预测：

```text
absolute_price 或 tabular_residual
```

时序模型预测：

```text
daily_shape_residual
```

最终融合：

```text
final_pred =
  w1 * best_tree_pred
+ w2 * xgboost_pred
+ w3 * dlinear_or_nhits_pred
```

权重用 OOF 搜索，并按收益选：

```text
mean_daily_profit
regret
negative_profit_days
high-spread-day capture
charge/discharge start error
```

不是只按 RMSE。

**最关键的防泄漏点**
测试集 1-2 月没有真实电价，所以时序模型不能依赖测试期前一天真实价格递推。否则线下很好，线上不可用。

因此时序模型输入应尽量使用：

```text
目标日已知边界条件
目标日天气
时间特征
训练期学到的价格 profile
训练期历史价格上下文
```

但不能使用：

```text
2026-01-02 预测时的 2026-01-01 真实电价
```

可以使用递推预测值，但这会累积误差，建议第一版不要走递推路线。

最终结论：**你的“互补融合”方向正确，但模型选择应从 Informer 切换到 DLinear/N-HiTS 优先。XGBoost 可以加，但它更像增强 tabular baseline，不是主要互补来源。当前最有希望的路线是 012 基线 + 轻量时序 residual 模型 + OOF 收益导向融合，用它来降低机会性损失。**


# codex 两种融合的实现方案
这两个层面的融合都合理，但解决的问题不同。

**方案一：预测层融合**
流程是：

```text
树模型预测价格
时序模型预测价格
加权融合价格曲线
基于融合后的价格曲线枚举充放电窗口
导出策略
```

优点：

- 实现最简单，能复用当前 `price_selection`、threshold search、profit validation。
- 输出仍然是一条价格曲线，和现有 pipeline 最兼容。
- 可以用 OOF 验证集直接搜索融合权重。
- 适合先验证“时序模型有没有价格预测增益”。

缺点：

- 如果两个模型对价格水平预测都不准，融合后仍可能平滑掉极端价差。
- 对套利来说，价格曲线平均不一定等于窗口决策平均。
- 一个模型强烈看好的高价差窗口，可能被另一个模型的平滑预测稀释掉。

适用场景：

```text
两个模型的价格误差互补，并且融合后窗口选择更稳
```

**方案二：决策层融合**
流程是：

```text
树模型预测价格 -> 枚举最佳充放电窗口
时序模型预测价格 -> 枚举最佳充放电窗口
比较/投票/打分 -> 选择最终窗口
导出策略
```

优点：

- 更贴近比赛目标：最终比的是充放电窗口，不是价格 RMSE。
- 不会把两个模型的价格曲线简单平均，从而避免抹平极端价差信号。
- 可以处理这种情况：
  ```text
  树模型价格整体更准，但时序模型更擅长日内 shape
  ```
- 更适合降低“机会性损失”，因为它直接围绕窗口候选做选择。

缺点：

- 实现复杂一些。
- 需要定义窗口候选的置信度、投票规则、冲突处理。
- 如果验证集不够稳，决策规则容易过拟合。
- 没有真实价格时，测试阶段只能依赖模型内部置信度，不能事后知道谁对。

适用场景：

```text
模型价格预测差异较大，但各自能在不同日期选中好窗口
```

**我建议怎么实施**
不要二选一。应该通过配置文件保留两种模式，但实验顺序先做预测层融合，再做决策层融合。

原因是预测层融合是更低风险 baseline。只有当我们确认时序模型本身有互补信息后，决策层融合才值得做。

配置可以这样设计：

```yaml
fusion:
  enabled: true
  mode: price_blend  # price_blend / decision_vote

  price_blend:
    candidates:
      - name: tree_x_dlinear_70_30
        model_names: [gbr_fast_current, dlinear_price]
        weights: [0.7, 0.3]
      - name: tree_x_dlinear_profit_search
        model_names: [gbr_fast_current, dlinear_price]
        weight_grid: [0.0, 0.1, 0.2, 0.3, 0.4]

  decision_vote:
    method: confidence_select  # unanimous / majority / confidence_select / profit_weighted
    model_names:
      - gbr_fast_current
      - dlinear_price
    min_agreement_iou: 0.5
    fallback_model: gbr_fast_current
    confidence_metric: predicted_day_profit
```

**预测层实现**
新增一个 fusion candidate，不改变模型接口：

```python
final_pred = sum(weight_i * pred_i)
```

然后走现有逻辑：

```text
threshold search
profit selection
full refit
price-only strategy
```

这个可以复用当前 blend 机制，只是把时序模型也纳入 `model_names`。

**决策层实现**
每个模型先生成日级候选：

```text
date
model_name
charge_start
discharge_start
predicted_day_profit
top2_margin
margin_ratio
confidence_score
power
```

然后每天融合决策。

建议第一版不要做复杂投票，做 `confidence_select`：

```text
如果多个模型窗口高度一致：
    选择平均/主模型窗口
否则：
    选择 confidence_score 最高的模型窗口
如果最高置信度低于 threshold：
    fallback 到主模型或不交易
```

窗口一致性可以定义为：

```text
charge_iou + discharge_iou 的平均值
```

简单版本也可以用 start 差距：

```text
abs(charge_start_a - charge_start_b) <= 2
abs(discharge_start_a - discharge_start_b) <= 2
```

第一版决策规则建议：

```text
树模型和时序模型窗口接近 -> 交易，选 predicted_day_profit 更高的窗口
窗口冲突 -> 选择主树模型
时序模型只在高置信且窗口接近时参与
```

这样不会让未验证的时序模型过度接管策略。

**应该选择其中之一，还是配置切换？**
应该配置切换。

原因：

- 这两个方案会产生不同 submission，必须线上/线下对比。
- 预测层融合更稳，适合作为默认。
- 决策层融合更贴近收益，但过拟合风险更大，应该作为实验模式。
- 配置切换能保证可复现，不会污染 012 基线。

我建议默认：

```yaml
fusion:
  enabled: true
  mode: price_blend
```

实验时额外导出：

```yaml
fusion:
  export_decision_vote_variants: true
```

最终输出可以保守地保持 price_blend，decision_vote 作为候选文件提交验证。

**结论**
预测层融合是第一优先级，决策层融合是第二阶段收益策略。不要在代码里二选一，应该通过配置文件支持：

```text
price_blend
decision_vote
both_exports
```

短期建议：

1. 先实现 `price_blend`，让 DLinear/N-HiTS 进入现有 price candidate。
2. 再实现 `decision_vote`，只导出候选，不替代主输出。
3. 线上比较后决定是否把 decision fusion 提升为主策略。
