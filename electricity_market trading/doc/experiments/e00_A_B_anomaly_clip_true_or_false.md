# 消融实验
只改一个参数：
```yaml
anomaly:
  clip_input_features: false
```

其他保持不变。

也就是说，保留：

```text
异常标记特征
robust_z 特征
负电价画像
极端价格画像
同 slot 填补逻辑
```

但不再直接 clip 原始输入特征。

这样可以验证：**收益提升到底来自异常特征/负电价画像，还是来自截尾处理。**

建议命名两次实验：
```
A_anomaly_clip_true
B_anomaly_clip_false
```

比较指标：
```
val_profit
trade_days
neg_days
best_threshold
extra_trees 的 RMSE/MAE
测试集输出 power 的交易天数
```
如果 `clip_false` 的验证收益接近或更高，我会更倾向于提交 `clip_false`，因为它不会压掉测试集高风光信号。



# A_anomaly_clip_true

```bash
[2026-05-15 19:24:50] [INFO] [__main__] 注册模型...
[2026-05-15 19:24:50] [INFO] [__main__] 运行模式: v2_price_only
[2026-05-15 19:24:50] [INFO] [profit_pipeline] 构建训练/验证数据集...
[2026-05-15 19:24:50] [INFO] [DataLoader] 训练特征: (35039, 15), 标签: (34922, 2), 合并后: (34922, 16)
[2026-05-15 19:24:51] [INFO] [profit_pipeline] [NWP-CHECK] validation feature_cols=150, configured_nwp_cols=0, existing_nwp_cols=0
[2026-05-15 19:24:51] [INFO] [profit_pipeline] [NWP-CHECK] validation configured nwp cols: []
[2026-05-15 19:24:51] [INFO] [profit_pipeline] [NWP-CHECK] validation X_train=(27914, 150), X_valid=(7008, 150), train_nwp_cols=0, valid_nwp_cols=0
[2026-05-15 19:24:51] [INFO] [ProfitPriceSelector] 训练价格模型: gbr_fast_current (gradient_boosting)
[2026-05-15 19:25:27] [INFO] [ProfitPriceSelector]   -> rmse=0.589557, mae=0.402153, best_th=0.00, val_profit=6693.432949, trade_days=73, neg_days=4
[2026-05-15 19:25:27] [INFO] [ProfitPriceSelector] 训练价格模型: gbr_strong (gradient_boosting)
[2026-05-15 19:28:22] [INFO] [ProfitPriceSelector]   -> rmse=0.628851, mae=0.406738, best_th=0.00, val_profit=6523.548183, trade_days=73, neg_days=5
[2026-05-15 19:28:22] [INFO] [ProfitPriceSelector] 跳过 disabled 价格模型: hgb
[2026-05-15 19:28:22] [INFO] [ProfitPriceSelector] 训练价格模型: extra_trees (extra_trees)
[2026-05-15 19:28:37] [INFO] [ProfitPriceSelector]   -> rmse=0.598517, mae=0.400745, best_th=1375.84, val_profit=6707.668105, trade_days=68, neg_days=1
[2026-05-15 19:28:37] [INFO] [ProfitPriceSelector] 跳过 disabled 价格模型: random_forest
[2026-05-15 19:28:37] [INFO] [ProfitPriceSelector] 跳过 disabled 价格模型: safe_sklearn_voting
[2026-05-15 19:28:37] [INFO] [ProfitPriceSelector] 跳过 disabled 价格模型: lightgbm_price
[2026-05-15 19:28:37] [INFO] [ProfitPriceSelector] 跳过 disabled 价格模型: catboost_price
[2026-05-15 19:28:37] [INFO] [ProfitPriceSelector] 最佳价格 backbone: extra_trees
[2026-05-15 19:28:37] [INFO] [ProfitPriceSelector] 组成模型: ['extra_trees'], 权重: [1.0]
[2026-05-15 19:28:37] [INFO] [ProfitPriceSelector] 验证收益: 6707.668105, threshold=1375.837497, stability_score=None
[2026-05-15 19:28:37] [INFO] [profit_pipeline] 构建全量训练集和测试集...
[2026-05-15 19:28:37] [INFO] [DataLoader] 训练特征: (35039, 15), 标签: (34922, 2), 合并后: (34922, 16)
[2026-05-15 19:28:37] [INFO] [DataLoader] 测试特征: (5664, 8)
[2026-05-15 19:28:38] [INFO] [profit_pipeline] [NWP-CHECK] full feature_cols=150, configured_nwp_cols=0, existing_nwp_cols=0
[2026-05-15 19:28:38] [INFO] [profit_pipeline] [NWP-CHECK] full configured nwp cols: []
[2026-05-15 19:28:38] [INFO] [profit_pipeline] [NWP-CHECK] full X_train=(34922, 150), X_test=(5664, 150), train_nwp_cols=0, test_nwp_cols=0
[2026-05-15 19:28:38] [INFO] [profit_pipeline] 全量重训价格 backbone...
[2026-05-15 19:28:38] [INFO] [ProfitPriceSelector] 全量重训价格模型: extra_trees
[2026-05-15 19:28:55] [INFO] [profit_pipeline] v2_price_only 管线运行完成。

```



# B_anomaly_clip_false
```bash
[2026-05-15 19:41:34] [INFO] [__main__] 注册模型...
[2026-05-15 19:41:34] [INFO] [__main__] 运行模式: v2_price_only
[2026-05-15 19:41:34] [INFO] [profit_pipeline] 构建训练/验证数据集...
[2026-05-15 19:41:34] [INFO] [DataLoader] 训练特征: (35039, 15), 标签: (34922, 2), 合并后: (34922, 16)
[2026-05-15 19:41:35] [INFO] [profit_pipeline] [NWP-CHECK] validation feature_cols=150, configured_nwp_cols=0, existing_nwp_cols=0
[2026-05-15 19:41:35] [INFO] [profit_pipeline] [NWP-CHECK] validation configured nwp cols: []
[2026-05-15 19:41:35] [INFO] [profit_pipeline] [NWP-CHECK] validation X_train=(27914, 150), X_valid=(7008, 150), train_nwp_cols=0, valid_nwp_cols=0
[2026-05-15 19:41:35] [INFO] [ProfitPriceSelector] 训练价格模型: gbr_fast_current (gradient_boosting)
[2026-05-15 19:42:12] [INFO] [ProfitPriceSelector]   -> rmse=0.593196, mae=0.406947, best_th=0.00, val_profit=6739.622619, trade_days=73, neg_days=5
[2026-05-15 19:42:12] [INFO] [ProfitPriceSelector] 训练价格模型: gbr_strong (gradient_boosting)
[2026-05-15 19:45:07] [INFO] [ProfitPriceSelector]   -> rmse=0.625315, mae=0.406178, best_th=0.00, val_profit=6364.294439, trade_days=73, neg_days=4
[2026-05-15 19:45:07] [INFO] [ProfitPriceSelector] 跳过 disabled 价格模型: hgb
[2026-05-15 19:45:07] [INFO] [ProfitPriceSelector] 训练价格模型: extra_trees (extra_trees)
[2026-05-15 19:45:22] [INFO] [ProfitPriceSelector]   -> rmse=0.599740, mae=0.402511, best_th=0.00, val_profit=6557.309928, trade_days=73, neg_days=4
[2026-05-15 19:45:22] [INFO] [ProfitPriceSelector] 跳过 disabled 价格模型: random_forest
[2026-05-15 19:45:22] [INFO] [ProfitPriceSelector] 跳过 disabled 价格模型: safe_sklearn_voting
[2026-05-15 19:45:22] [INFO] [ProfitPriceSelector] 跳过 disabled 价格模型: lightgbm_price
[2026-05-15 19:45:22] [INFO] [ProfitPriceSelector] 跳过 disabled 价格模型: catboost_price
[2026-05-15 19:45:22] [INFO] [ProfitPriceSelector] 最佳价格 backbone: gbr_fast_current
[2026-05-15 19:45:22] [INFO] [ProfitPriceSelector] 组成模型: ['gbr_fast_current'], 权重: [1.0]
[2026-05-15 19:45:22] [INFO] [ProfitPriceSelector] 验证收益: 6739.622619, threshold=0.000000, stability_score=None
[2026-05-15 19:45:22] [INFO] [profit_pipeline] 构建全量训练集和测试集...
[2026-05-15 19:45:22] [INFO] [DataLoader] 训练特征: (35039, 15), 标签: (34922, 2), 合并后: (34922, 16)
[2026-05-15 19:45:22] [INFO] [DataLoader] 测试特征: (5664, 8)
[2026-05-15 19:45:23] [INFO] [profit_pipeline] [NWP-CHECK] full feature_cols=150, configured_nwp_cols=0, existing_nwp_cols=0
[2026-05-15 19:45:23] [INFO] [profit_pipeline] [NWP-CHECK] full configured nwp cols: []
[2026-05-15 19:45:23] [INFO] [profit_pipeline] [NWP-CHECK] full X_train=(34922, 150), X_test=(5664, 150), train_nwp_cols=0, test_nwp_cols=0
[2026-05-15 19:45:23] [INFO] [profit_pipeline] 全量重训价格 backbone...
[2026-05-15 19:45:23] [INFO] [ProfitPriceSelector] 全量重训价格模型: gbr_fast_current
[2026-05-15 19:46:08] [INFO] [profit_pipeline] v2_price_only 管线运行完成。
```

# 结论
这个结果非常有价值，基本验证了我们前面的判断：

```text
A 实验：4956.67
B 实验：5022
```

如果 A 是 `clip_input_features=true`，B 是 `clip_input_features=false`，那么结论很明确：

> **不要对输入边界条件特征做分位数截尾，尤其不要截尾风电、光伏、风光总加这类高值。**

之前我担心测试集里风电、光伏、风光总加有明显训练外高值，被 99.5% 上界截尾后会压掉有效的低价/负电价信号。现在 A/B 线上分数已经证明：**截尾确实伤害线上收益**。

---

## 1. 对 A/B 实验的判断

A 实验低到 `4956.67`，说明：

```text
异常标记 + robust_z + 负电价画像 本身不一定有问题；
真正拉低分数的很可能是 clip_input_features=true。
```

B 实验 `5022`，相比你之前提交的 `5015.10` 有小幅提升，说明：

```text
保留原始输入特征 + 增加负电价/极端价格画像 是有效的；
但提升幅度还不大。
```

所以接下来应该把 B 作为新的 regression baseline。

---

## 2. 当前应该保留的配置

建议固定为：

```yaml
anomaly:
  enabled: true
  clip_input_features: false
  add_indicator_features: true
  add_robust_z_features: true
  fill_within_day: true
  fill_by_slot_median: true
  fill_by_global_median: true
```

也就是说：

```text
保留：异常标记特征
保留：robust_z 特征
保留：负电价画像
保留：极端低价/高价画像
关闭：原始输入特征截尾
```

这是后续所有实验的基线。

---

## 3. 为什么 B 只提升到 5022，而没有明显突破？

原因很可能是：你当前仍然是 `v2_price_only` 路线。它本质上还是：

```text
预测 96 个点价格
→ 用预测价格找最大价差窗口
→ 生成 power
```

当前代码里 `best_price_candidate` 的验证结果已经显示，price-only 路线的 oracle regret 仍然很大：验证集 oracle 日均收益约 `9840.52`，而当前模型日均收益只有 `6739.62`，regret 约 `3100.89`。

这说明模型不是完全没信号，而是窗口选择距离 oracle 还有明显空间。

---

## 4. 下一步不要继续做 clip 类实验

clip 方向已经基本判定：

```text
clip=true 线上明显变差
clip=false 线上略好
```

所以短期不建议继续试：

```text
0.001 / 0.999 clip
0.01 / 0.99 clip
按列 clip
winsorize target
```

这些都不如直接进入窗口排序路线。

---

## 5. 下一步最值得做的实验

我建议现在进入：

```text
B 配置 + v3.1 window / residual hybrid rerank
```

也就是把目前线上较好的异常处理配置接入你之前的窗口重排路线。

优先顺序：

```text
实验 C：B 配置 + v3.1 price top-k window rerank
实验 D：B 配置 + v3.1 residual hybrid rerank
实验 E：B 配置 + 多源候选窗口召回
```

其中最值得先跑的是：

```text
B 配置 + residual hybrid rerank
```

因为 v3.1 已经有 residual hybrid 设计，并且 alpha=0 可以退化为 price-only，风险相对可控。当前 v3.1 的设计就是先用价格模型生成 top-k 候选，再训练窗口收益模型或 residual 模型对候选窗口重排。

---

## 6. 提交策略建议

如果现在手里只能留一个版本，保留：

```text
B 实验：score = 5022
```

不要再提交 A。

如果还有提交机会，下一次不要提交新的 price-only 小变体，而是提交：

```text
B 配置 + window residual hybrid
```

因为 B 已经说明：异常处理本身只能带来小幅增益，真正的突破仍然要靠“窗口选择目标对齐”。

---

## 7. 当前结论

这次 A/B 实验证明了三件事：

```text
1. 负电价/极端价格画像方向是有效的，但提升有限；
2. 对输入特征做分位数截尾会伤害线上收益；
3. 继续优化回归 pipeline 的边际收益已经很小，下一步应切换到窗口排序/窗口分类。
```

我的建议是：

> **把 B 作为新的稳定基线，然后立刻在 B 的数据处理链路上跑 v3.1 residual hybrid rerank 或全窗口排序模型。**


# C
```bash
[2026-05-15 20:07:00] [INFO] [__main__] 注册模型...
[2026-05-15 20:07:00] [INFO] [__main__] 运行模式: v3_window_rerank
[2026-05-15 20:07:00] [INFO] [profit_pipeline] 构建训练/验证数据集...
[2026-05-15 20:07:00] [INFO] [DataLoader] 训练特征: (35039, 15), 标签: (34922, 2), 合并后: (34922, 16)
[2026-05-15 20:07:01] [INFO] [profit_pipeline] [NWP-CHECK] validation feature_cols=150, configured_nwp_cols=0, existing_nwp_cols=0
[2026-05-15 20:07:01] [INFO] [profit_pipeline] [NWP-CHECK] validation configured nwp cols: []
[2026-05-15 20:07:01] [INFO] [profit_pipeline] [NWP-CHECK] validation X_train=(27914, 150), X_valid=(7008, 150), train_nwp_cols=0, valid_nwp_cols=0
[2026-05-15 20:07:01] [INFO] [ProfitPriceSelector] 训练价格模型: gbr_fast_current (gradient_boosting)
[2026-05-15 20:07:36] [INFO] [ProfitPriceSelector]   -> rmse=0.593196, mae=0.406947, best_th=0.00, val_profit=6739.622619, trade_days=73, neg_days=5
[2026-05-15 20:07:36] [INFO] [ProfitPriceSelector] 训练价格模型: gbr_strong (gradient_boosting)
[2026-05-15 20:10:27] [INFO] [ProfitPriceSelector]   -> rmse=0.625315, mae=0.406178, best_th=0.00, val_profit=6364.294439, trade_days=73, neg_days=4
[2026-05-15 20:10:27] [INFO] [ProfitPriceSelector] 训练价格模型: hgb (hist_gradient_boosting)
[2026-05-15 20:10:35] [INFO] [ProfitPriceSelector]   -> rmse=0.623659, mae=0.406404, best_th=0.00, val_profit=6449.069539, trade_days=73, neg_days=5
[2026-05-15 20:10:35] [INFO] [ProfitPriceSelector] 训练价格模型: extra_trees (extra_trees)
[2026-05-15 20:10:49] [INFO] [ProfitPriceSelector]   -> rmse=0.599740, mae=0.402511, best_th=0.00, val_profit=6557.309928, trade_days=73, neg_days=4
[2026-05-15 20:10:49] [INFO] [ProfitPriceSelector] 跳过 disabled 价格模型: random_forest
[2026-05-15 20:10:49] [INFO] [ProfitPriceSelector] 训练价格模型: safe_sklearn_voting (safe_sklearn_voting)
[2026-05-15 20:13:59] [INFO] [ProfitPriceSelector]   -> rmse=0.605950, mae=0.398390, best_th=0.00, val_profit=6433.263880, trade_days=73, neg_days=6
[2026-05-15 20:13:59] [INFO] [ProfitPriceSelector] 训练价格模型: lightgbm_price (lightgbm)
[2026-05-15 20:14:12] [INFO] [ProfitPriceSelector]   -> rmse=0.627218, mae=0.405198, best_th=0.00, val_profit=6133.737704, trade_days=73, neg_days=6
[2026-05-15 20:14:12] [INFO] [ProfitPriceSelector] 跳过 disabled 价格模型: catboost_price
[2026-05-15 20:14:12] [INFO] [ProfitPriceSelector] 最佳价格 backbone: gbr_fast_current
[2026-05-15 20:14:12] [INFO] [ProfitPriceSelector] 组成模型: ['gbr_fast_current'], 权重: [1.0]
[2026-05-15 20:14:12] [INFO] [ProfitPriceSelector] 验证收益: 6739.622619, threshold=0.000000, stability_score=None
[2026-05-15 20:14:12] [INFO] [profit_pipeline] 生成验证阶段 train/valid top-k window candidates...
[2026-05-15 20:14:27] [INFO] [WindowRerankSelector] 训练 pure window rerank 模型: window_extra_trees
[2026-05-15 20:14:55] [INFO] [WindowRerankSelector]   -> val_profit=6582.517732, best_th=0.00
[2026-05-15 20:14:55] [INFO] [WindowRerankSelector] 训练 pure window rerank 模型: window_gbr
[2026-05-15 20:19:09] [INFO] [WindowRerankSelector]   -> val_profit=6401.087804, best_th=0.00
[2026-05-15 20:19:09] [INFO] [WindowRerankSelector] 训练 pure window rerank 模型: window_lightgbm
[2026-05-15 20:19:24] [INFO] [WindowRerankSelector]   -> val_profit=6516.721547, best_th=0.00
[2026-05-15 20:19:24] [INFO] [WindowRerankSelector] 训练 pure window rerank 模型: window_catboost
[2026-05-15 20:19:34] [INFO] [WindowRerankSelector]   -> val_profit=6147.521891, best_th=0.00
[2026-05-15 20:19:34] [INFO] [WindowRerankSelector] 最终提交模式: window_rerank, 验证收益=6582.517732
[2026-05-15 20:19:34] [INFO] [profit_pipeline] 构建全量训练集和测试集...
[2026-05-15 20:19:34] [INFO] [DataLoader] 训练特征: (35039, 15), 标签: (34922, 2), 合并后: (34922, 16)
[2026-05-15 20:19:34] [INFO] [DataLoader] 测试特征: (5664, 8)
[2026-05-15 20:19:35] [INFO] [profit_pipeline] [NWP-CHECK] full feature_cols=150, configured_nwp_cols=0, existing_nwp_cols=0
[2026-05-15 20:19:35] [INFO] [profit_pipeline] [NWP-CHECK] full configured nwp cols: []
[2026-05-15 20:19:35] [INFO] [profit_pipeline] [NWP-CHECK] full X_train=(34922, 150), X_test=(5664, 150), train_nwp_cols=0, test_nwp_cols=0
[2026-05-15 20:19:35] [INFO] [profit_pipeline] 全量重训价格 backbone...
[2026-05-15 20:19:35] [INFO] [ProfitPriceSelector] 全量重训价格模型: gbr_fast_current
[2026-05-15 20:20:19] [INFO] [profit_pipeline] 生成全量训练集与测试集 top-k window candidates...
[2026-05-15 20:20:36] [INFO] [profit_pipeline] 全量重训 pure window rerank: window_extra_trees
[2026-05-15 20:21:11] [INFO] [profit_pipeline] 收益导向管线运行完成。最终提交: outputs/submissions/output.csv
```


实验 C 的结论很明确：**pure window rerank 不如当前 B 的 price-only 基线，不建议提交 C 的 `output.csv`。**

---

## 1. 关键结果对比

你的 B 实验，即当前较好的 price-only baseline：

```text
B / v2_price_only
best_model = gbr_fast_current
val_profit = 6739.622619
threshold = 0
```

实验 C：

```text
v3_window_rerank
price backbone = gbr_fast_current
price-only val_profit = 6739.622619
best window_rerank = window_extra_trees
window_rerank val_profit = 6582.517732
threshold = 0
```

也就是说：

```text
pure window rerank 比 price-only 低了：
6739.622619 - 6582.517732 = 157.104887
```

约下降：

```text
2.33%
```

所以实验 C 没有带来提升。

---

# 2. 这说明什么？

说明当前 pure window rerank 模型没有学到比 price backbone 更好的窗口排序规则。

你现在的流程是：

```text
价格模型 gbr_fast_current
→ 生成 top-k window candidates
→ pure window model 直接预测窗口真实收益
→ 按 window_pred_profit 重新选窗口
```

但结果显示：

```text
price-only 直接按预测价差选窗口：6739.62
window_extra_trees 重排后：6582.52
```

这意味着 pure window rerank 在验证集上**把一部分原本正确的 price-only 选择改错了**。

---

# 3. 为什么 pure window rerank 会变差？

主要有三个可能原因。

## 原因一：窗口样本看起来很多，但有效独立样本不多

虽然窗口候选数量很多，但本质上只有几百天。很多窗口样本高度相关，pure rerank 模型容易在窗口特征上过拟合。

尤其是窗口模型直接预测：

```text
target_profit
```

这个绝对收益受当天整体价格水平影响很大。它不一定能稳定学习“同一天内哪个窗口更好”。

---

## 原因二：pure rerank 完全推翻 price model 排序，风险较高

pure window rerank 是：

```text
final_score = window_model_pred_profit
```

它没有保留 price model 原来的强排序。  
如果 window 模型略微过拟合，就可能把原本 price-only 选中的高质量窗口换成差窗口。

这正是为什么 D 实验要做 residual hybrid：

```text
hybrid_score = price_pred_profit + alpha * residual_pred
```

D 不是让窗口模型完全接管排序，而是让它只修正 price model 的残差。这个通常比 C 稳。

---

## 原因三：候选集仍然来自 price top-k，C 不能解决候选召回问题

C 只是在已有候选里重排。它无法解决：

```text
真实最优窗口不在 price top-k 里面
```

的问题。

所以 C 的能力上限受限于 price top-k candidate recall。  
如果候选集本身不够好，pure rerank 也无法选到真正最优窗口。

---

# 4. 多开价格模型在 C 中有没有帮助？

从这次日志看，**帮助不明显**。

你开了：

```text
gbr_fast_current
gbr_strong
hgb
extra_trees
safe_sklearn_voting
lightgbm_price
```

但最佳 price backbone 仍然是：

```text
gbr_fast_current
val_profit = 6739.622619
```

其他模型均低于它：

```text
extra_trees        6557.31
hgb                6449.07
safe_sklearn       6433.26
gbr_strong         6364.29
lightgbm_price     6133.74
```

所以对实验 C 来说，多开模型没有改变 backbone，最终仍然沿用了 B 的 gbr_fast_current。

---

# 5. 实验 C 是否值得提交？

不建议提交。

理由很简单：

```text
B 的验证收益：6739.62
C 的验证收益：6582.52
```

C 明显低于 B。  
除非你想用一次线上提交验证“本地验证是否误判”，否则不值得消耗提交次数。

如果你要保存实验结论，可以记录为：

```text
C：B anomaly 配置 + v3_window_rerank + 多模型池
结果：pure window rerank 低于 price-only，暂不采用
```

---

# 6. 下一步应该跑 D

实验 D 更值得跑，因为它比 C 保守：

```yaml
profit_pipeline:
  algorithm: v3_1_hybrid_rerank
  final_mode: hybrid_residual
```

并保持：

```yaml
anomaly:
  clip_input_features: false
```

D 的目标不是让 window model 完全替代 price model，而是：

```text
price_pred_profit 保留主排序
residual model 只负责小幅校正
```

你应该重点看 D 里：

```text
alpha 是否很小
hybrid val_profit 是否 >= 6739.62
negative_profit_days 是否低于 C
```

如果 D 的最佳 `alpha=0`，说明 residual 模型没有帮助，会退回 price-only。  
如果 D 的 `alpha=0.03 / 0.05 / 0.10` 并且收益高于 6739，那才值得提交。

---

# 7. D 的模型池建议

D 继续用这套模型池即可：

```text
gbr_fast_current
gbr_strong
hgb
extra_trees
safe_sklearn_voting
lightgbm_price
```

暂时不需要加 RandomForest。  
CatBoost 如果训练很快可以开；如果慢，先不必。

但有一点：如果 LightGBM 一直明显低于其他模型，可以暂时关掉 `lightgbm_price`，节省时间。它这次只有 `6133.74`，表现不理想。

---

# 8. D 之后再考虑 E

目前 C 的结果说明：

```text
单纯重排 top-k 候选，没有提升。
```

如果 D 也不提升，就说明问题很可能不在 reranker，而在：

```text
候选召回不足
```

那时再做 E：

```text
多源候选召回 + hybrid rerank
```

E 的重点不是换模型，而是扩充候选来源：

```text
price_spread
charge_low
discharge_high
net_load_low_charge
net_load_high_discharge
renewable_high_charge
price_profile_low_charge
price_profile_high_discharge
```

---

## 最终建议

当前实验序列应该这样走：

```text
B：price-only，线上 5022，保留为当前最优基线
C：pure window rerank，本地低于 B，不提交
D：residual hybrid rerank，下一步优先跑
E：多源候选召回，等 D 结果后再决定
```

一句话判断：

> 实验 C 证明 pure window rerank 当前不可靠；下一步不要提交 C，直接跑 D，看 residual hybrid 能否在不破坏 price-only 排序的前提下带来小幅提升。

# D
D 的线上结果低于 B：

```text
B：5022
D：4983.79
差值：-38.21
```

这说明一个很重要的结论：

> **本地验证中 residual hybrid 的 +0.47% 提升没有泛化到测试集；当前不要再提交 D 类 hybrid 小修正版本。**

## 我的判断

D 本地只比 B 高：

```text
6771.34 - 6739.62 = +31.72
```

提升太小，而且 `best_threshold=0`、`trade_days=73`，说明它本质上仍然是“每天交易”的激进策略。线上掉到 `4983.79`，说明 residual rerank 把一部分测试集窗口从原本还可以的 price-only 选择改坏了。

所以现在结论是：

```text
B：当前最优稳定基线，保留
C：pure window rerank，本地和逻辑上都不行，放弃
D：residual hybrid，本地小幅提升但线上下降，放弃
```

## 下一步不要继续调 D

不建议继续做：

```text
alpha 更小
换 window_gbr 参数
换 window_extra_trees
只开某个 window model
```

因为 D 的问题不是 alpha 没调好，而是当前 top-k rerank 框架对测试集泛化不稳定。你现在已经用一次线上提交验证了这一点。

## 下一步应该转向 E，但要谨慎定义 E

E 不能只是：

```yaml
window_rerank:
  topk_candidates: 120
```

如果候选仍然主要来自价格预测 top-k，只是把 top-k 从 60 扩到 120，可能仍然解决不了本质问题。

E 应该改成**多源候选召回**，目标是让候选集不完全依赖价格预测曲线。

候选来源建议至少包括：

```text
1. price_spread
   按预测价格价差选窗口

2. charge_low
   只按预测充电窗口价格低选充电窗口，再组合较高放电窗口

3. discharge_high
   只按预测放电窗口价格高选放电窗口，再组合较低充电窗口

4. net_load_low_charge + net_load_high_discharge
   低净负荷时充电，高净负荷时放电

5. renewable_high_charge
   风光强、新能源比例高时优先充电

6. price_profile_low_charge + price_profile_high_discharge
   按历史 slot 价格画像选择低价/高价窗口
```

但注意：**E 的最终提交不要直接用 rerank/hybrid 自动输出**。先做诊断：

```text
candidate_recall@K
candidate_best_possible_profit
candidate_regret
```

如果多源候选集的 `candidate_best_possible_profit` 没有明显高于当前 price top-k 候选，那 E 也不会有突破。

## 现在最稳的行动建议

如果你今天还有提交次数，我建议不要再提交 C/D。保留 B 作为当前最优线上版本。

下一步开发目标是：

```text
E0：只做多源候选召回诊断，不急着提交
E1：多源候选 + price-only fallback
E2：多源候选 + very conservative hybrid，且必须支持自动回退到 B
```

最终策略应该是：

```text
如果 E 的本地验证收益没有显著高于 B，比如至少 +150 到 +200，并且 negative_profit_days 不增加，
就不要提交。
```

因为 D 已经证明：本地 +31 这种微弱提升没有提交价值。
