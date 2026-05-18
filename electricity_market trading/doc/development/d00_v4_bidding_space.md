# v4.1 市场逻辑特征模块
可以。v4.1 只做**市场逻辑特征 / 竞价空间特征**，不碰 NWP，不改候选窗口生成逻辑，不重写主 pipeline。当前项目本来就是配置驱动、模块拆分、预测与决策解耦的结构，这一阶段应该顺着这个架构扩展，而不是复制一份 v3.1 巨型脚本。

v4.1 的代码结构如下：

```text
v4.1_market_logic_features
目标：
    在现有 pipeline 中加入“竞价空间 / 新能源比例 / 火电需求压力”等市场逻辑特征，
    然后用一个轻量实验脚本复用 v3.1 的收益导向评估方式，对比旧特征和新特征是否提升收益。

核心原则：
    1. 不改 DataLoader
    2. 不改 TimeSeriesSplitter
    3. 不改现有 price-only 策略
    4. 不引入 NWP
    5. 不直接替换 v3.1
    6. 先通过实验脚本验证，再决定是否接入正式 run_pipeline.py


energy_storage_ml_pipeline/
├── run_profit_v4_1_market_logic.py
│   ├── 职责：
│   │   ├── v4.1 实验入口
│   │   ├── 沿用 v3.1 的终端输出风格
│   │   ├── 跑 price model 收益导向选模
│   │   ├── 跑 price-only 阈值搜索
│   │   ├── 可选跑 window rerank / hybrid residual 对照
│   │   ├── 导出 v4.1 专属报告
│   │   └── 导出 output_v4_1_market_logic.csv
│   │
│   ├── 注意：
│   │   ├── 这是实验编排脚本
│   │   ├── 不在这里写核心特征公式
│   │   └── 核心特征公式放入 src/energy_pipeline/features/market_logic.py
│
├── src/
│   └── energy_pipeline/
│       ├── features/
│       │   ├── __init__.py
│       │   │
│       │   └── market_logic.py
│       │       ├── 职责：
│       │       │   ├── 封装 v4.1 市场逻辑特征
│       │       │   ├── 避免 feature_engineering.py 继续膨胀
│       │       │   ├── 统一维护竞价空间公式
│       │       │   ├── 统一维护特征列名
│       │       │   └── 输出特征诊断摘要
│       │       │
│       │       ├── 主要函数：
│       │       │   ├── add_market_logic_features(df) -> pd.DataFrame
│       │       │   │   ├── bidding_space
│       │       │   │   ├── bidding_space_ratio
│       │       │   │   ├── zero_marginal_supply
│       │       │   │   ├── zero_marginal_ratio
│       │       │   │   ├── thermal_need_ratio
│       │       │   │   ├── renewable_surplus_score
│       │       │   │   ├── renewable_surplus_ratio
│       │       │   │   ├── tie_pressure_ratio
│       │       │   │   └── wind_pv_consistency_gap_v4
│       │       │   │
│       │       │   ├── get_market_logic_feature_cols() -> list[str]
│       │       │   │   └── 返回进入模型矩阵的 v4.1 特征列
│       │       │   │
│       │       │   ├── get_market_logic_context_cols() -> list[str]
│       │       │   │   └── 返回需要做日内 mean / z / rank / diff 的核心市场变量
│       │       │   │
│       │       │   ├── validate_market_logic_inputs(df) -> None
│       │       │   │   └── 检查必要预测列是否存在
│       │       │   │
│       │       │   └── summarize_market_logic_features(df) -> pd.DataFrame
│       │       │       └── 输出均值、缺失率、分位数、极值，用于报告
│       │       │
│       │       └── 特征公式：
│       │           ├── bidding_space =
│       │           │       系统负荷预测值
│       │           │     - 风光总加预测值
│       │           │     - 水电预测值
│       │           │     + 联络线预测值
│       │           │     - 非市场化机组预测值
│       │           │
│       │           ├── zero_marginal_supply =
│       │           │       风光总加预测值
│       │           │     + 水电预测值
│       │           │     + 非市场化机组预测值
│       │           │
│       │           ├── zero_marginal_ratio =
│       │           │       zero_marginal_supply / 系统负荷预测值
│       │           │
│       │           ├── thermal_need_ratio =
│       │           │       bidding_space / 系统负荷预测值
│       │           │
│       │           └── renewable_surplus_score =
│       │                   zero_marginal_supply - 系统负荷预测值
│       │
│       ├── data/
│       │   ├── feature_engineering.py
│       │   │   ├── 修改点 1：
│       │   │   │   build_basic_features()
│       │   │   │       原流程：
│       │   │   │           add_time_features
│       │   │   │           add_power_system_features
│       │   │   │           add_intraday_context_features
│       │   │   │           add_intraday_rank_features
│       │   │   │           add_interaction_features
│       │   │   │
│       │   │   │       v4.1 后：
│       │   │   │           add_time_features
│       │   │   │           add_power_system_features
│       │   │   │           add_market_logic_features
│       │   │   │           add_intraday_context_features
│       │   │   │           add_intraday_rank_features
│       │   │   │           add_interaction_features
│       │   │   │
│       │   │   ├── 修改点 2：
│       │   │   │   add_intraday_context_features()
│       │   │   │       新增对以下变量做日内统计：
│       │   │   │           bidding_space
│       │   │   │           bidding_space_ratio
│       │   │   │           zero_marginal_ratio
│       │   │   │           thermal_need_ratio
│       │   │   │           renewable_surplus_score
│       │   │   │
│       │   │   ├── 修改点 3：
│       │   │   │   add_intraday_rank_features()
│       │   │   │       新增：
│       │   │   │           bidding_space_daily_rank_pct
│       │   │   │           bidding_space_is_daily_top8
│       │   │   │           bidding_space_is_daily_bottom8
│       │   │   │           thermal_need_ratio_daily_rank_pct
│       │   │   │           zero_marginal_ratio_daily_rank_pct
│       │   │   │
│       │   │   ├── 修改点 4：
│       │   │   │   add_interaction_features()
│       │   │   │       新增：
│       │   │   │           bidding_space_x_slot_sin
│       │   │   │           bidding_space_x_slot_cos
│       │   │   │           thermal_need_x_is_peak_hour
│       │   │   │           zero_marginal_x_slot_sin
│       │   │   │           renewable_surplus_x_is_peak_hour
│       │   │   │
│       │   │   └── 修改点 5：
│       │   │       get_model_features()
│       │   │           将 v4.1 市场逻辑特征显式加入特征白名单
│       │   │           继续保留 forbidden_keywords = ["实际值"] 安全检查
│       │   │
│       │   ├── pipeline.py
│       │   │   └── v4.1 暂不修改主流程
│       │   │       原因：
│       │   │           当前 DataPipeline 已经负责：
│       │   │               load_training_data
│       │   │               clean
│       │   │               build_basic_features
│       │   │               split_by_complete_days
│       │   │               fit/apply price_profile
│       │   │               prepare_matrix
│       │   │           v4.1 特征只要进入 FeatureEngineer，就会自然进入验证集和测试集
│       │   │
│       │   ├── loader.py
│       │   │   └── 不修改
│       │   │
│       │   ├── cleaner.py
│       │   │   └── v4.1 暂不修改
│       │   │
│       │   └── splitter.py
│       │       └── 不修改
│       │           原因：
│       │               当前已经按完整日期切分，适合收益回测和窗口策略
│       │
│       ├── optimization/
│       │   ├── threshold_search.py
│       │   │   └── v4.1 暂不修改核心策略
│       │   │       仍然使用预测价格搜索连续充电 / 放电窗口
│       │   │
│       │   ├── strategy.py
│       │   │   └── v4.1 暂不新增 MarketLogicHybridStrategy
│       │   │       该部分留到 v4.3
│       │   │
│       │   └── candidate_generator.py
│       │       └── v4.1 不创建
│       │           留到 v4.3
│       │
│       ├── reporting/
│       │   └── exporter.py
│       │       ├── 可选小改：
│       │       │   新增 export_dataframe(df, filename)
│       │       │
│       │       └── 如果为了最小改动，也可以不改 exporter，
│       │           v4.1 脚本直接保存 report csv
│       │
│       └── utils/
│           └── logging.py
│               └── 不修改
│
├── configs/
│   └── config.yaml
│       ├── 新增配置段：
│       │
│       │   feature_flags:
│       │     use_market_logic_features: true
│       │     use_market_logic_context_features: true
│       │     use_market_logic_rank_features: true
│       │     use_market_logic_interactions: true
│       │
│       │   experiment:
│       │     name: v4_1_market_logic
│       │     compare_with_baseline_features: true
│       │
│       └── 注意：
│           如果当前 config.yaml 不方便加字段，
│           v4.1 可以先在 FeatureEngineer 中用 getattr 默认开启，
│           保证旧配置也能运行。
│
└── outputs/
    ├── predictions/
    │   ├── sklearn_baseline_output_v4_1.csv
    │   └── valid_predictions_v4_1_market_logic.csv
    │
    ├── submissions/
    │   ├── output_v4_1_market_logic.csv
    │   └── output_v4_1_price_only.csv
    │
    └── reports/
        ├── profit_v4_1_price_model_selection.csv
        ├── profit_v4_1_threshold_search.csv
        ├── profit_v4_1_feature_summary.csv
        ├── profit_v4_1_feature_ablation.csv
        └── profit_v4_1_compare_vs_v3_1.csv


v4.1 终端日志格式：

==========================================================================================
Profit-Oriented Pipeline v4.1: market logic features + price-only profit validation
==========================================================================================

[data] train features: (...), labels: (...), merged: (...)
[data] test features: (...)

[features] 构建基础特征...
[features-v4.1] market logic features: enabled
[features-v4.1] bidding_space formula: load - wind_solar - hydro + tie - non_market
[features-v4.1] 新增市场逻辑特征数量: XX
[features-v4.1] market feature missing check: passed
[features-v4.1] bidding_space range: min=..., p50=..., max=...
[features-v4.1] zero_marginal_ratio range: min=..., p50=..., max=...

[features] price model 特征数量: XXX
[features] 安全检查通过：显式特征，不包含实际值列。

[split] train: (...), val: (...)

[price-model] 候选模型: [...]
[price-train] gbr_fast_current ...
  -> rmse=..., mae=..., best_th=..., val_profit=..., trade_days=..., neg_days=...
[price-train] hgb ...
  -> rmse=..., mae=..., best_th=..., val_profit=..., trade_days=..., neg_days=...
[price-train] safe_sklearn_voting ...
  -> rmse=..., mae=..., best_th=..., val_profit=..., trade_days=..., neg_days=...

========== v4.1 价格模型收益导向评估 ==========
name                  kind      rmse       mae       best_th     val_profit    trade_days    neg_days    regret
...
==============================================

[select-price] 最佳价格候选: ...
[select-price] 类型: ..., 组成: ..., 权重: ...
[select-price] 验证收益: ..., threshold=...

[ablation] 对比 baseline feature set vs market logic feature set
========== v4.1 feature ablation ==========
feature_set             best_model              val_profit      trade_days      neg_days      delta_vs_baseline
baseline                ...                     ...             ...             ...           0.000000
market_logic            ...                     ...             ...             ...           ...
===========================================

[full] 构建全量训练集和测试集特征...
[full-price-train] ...
[export] 价格预测文件: outputs/predictions/sklearn_baseline_output_v4_1.csv
[export] price-only 提交文件: outputs/submissions/output_v4_1_price_only.csv
[export] v4.1 主提交文件: outputs/submissions/output_v4_1_market_logic.csv
[export] v4.1 报告目录: outputs/reports/

[done] v4.1 market logic experiment finished.
```

这一阶段的设计重点是：**只让“竞价空间公式”和市场逻辑特征进入现有 FeatureEngineer，不提前修改策略层。** 当前 `FeatureEngineer` 正好承担安全特征、时间特征、供需特征、日内上下文特征和模型矩阵构造职责，所以 v4.1 放在这里最自然。

`DataPipeline` 暂时不需要重构，因为它已经会在验证阶段完成清洗、特征构造、完整日期切分、价格画像拟合、矩阵填充，并且避免验证集价格画像泄漏。 完整日期切分也继续保留，因为套利策略必须按整天 96 个点回测，不能把同一天拆到训练和验证两侧。

日志格式会沿用 v3.1 的风格：分阶段 `[features]`、`[price-train]`、`[select-price]`、`[export]`，并保留 `rmse / mae / best_th / val_profit / trade_days / neg_days` 这些关键字段；v3.1 里 window 和 hybrid 阶段也是用这种方式输出收益、交易天数和亏损天数，所以 v4.1 会保持一致。


# v4.2 NWP





# v4.3 候选窗口策略






