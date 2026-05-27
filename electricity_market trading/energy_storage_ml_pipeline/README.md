# Energy Storage ML Pipeline

这是一个面向电力市场储能竞赛的收益导向机器学习项目。项目目标不是单纯压低电价预测 RMSE，而是围绕最终提交文件 `times,实时价格,power`，稳定选择更有收益的价格预测模型和充放电窗口策略。

当前主线是：

```text
官方边界条件 + 可配置气象特征
-> 完整日清洗和特征工程
-> 多模型价格预测
-> 按验证集日收益选择 price backbone / blend
-> 固定 8 点充电 + 8 点放电窗口策略
-> submission 实验归档和重复检查
```

## 1. 当前状态

当前最稳定的线上锚点是 `experiment_024 / weather_3`：

```text
线上得分: 5275
algorithm: v2_price_only
weather.enabled: true
weather.spatial_stats: [max, min]
weather.saturation.enabled: true
weather.regional.renewable_data_driven.enabled: true
weather.regional.load_city_weighted.enabled: false
renewable_data_driven.top_k: 120
renewable_data_driven.min_abs_corr: 0.05
```

当前 `configs/config.yaml` 可能处在消融实验状态。例如现在是 5.4 W-L0，用于验证城市负荷温度天气，不代表已经确认的新最佳配置。复现实验时必须以对应 `outputs/submissions/experiment_*/config.yaml` 为准。

已知实验结论：

| 方向                   | 结论                                         |
| -------------------- | ------------------------------------------ |
| 无天气强基线               | `experiment_012` 线上 5059，是无天气参考线           |
| weather_3            | `experiment_024` 线上 5275，是当前天气特征锚点         |
| 粗区域 `[mean]`         | `experiment_031` 线上 5199，验证较高但线上不如 024     |
| 关闭 saturation        | `experiment_032` 验证略低，不建议替代 024            |
| pv `top_k=80`        | `experiment_033` 验证最高但线上 5119，说明验证集对空间微调敏感 |
| wind/pv 分 bounds     | `experiment_034` 验证低于 024，不建议提交            |
| 城市负荷温度天气             | `experiment_035` 验证低于 024，不建议提交            |
| DLinear 小权重融合        | 已验证为负增益，不作为当前优先方向                          |
| window/hybrid rerank | 有过拟合风险，当前主线优先保持 `v2_price_only`            |

详细特征和消融记录见 [docs/feature_inventory.md](docs/feature_inventory.md)。

## 2. 快速开始

进入项目目录：

```bash
cd "electricity_market trading/energy_storage_ml_pipeline"
```

创建环境：

```bash
conda create -n energy_storage python=3.11 -y
conda activate energy_storage
pip install -r requirements.txt
```

运行主流程：

```bash
python run_pipeline.py
```

生成的主提交文件在：

```text
outputs/submissions/output.csv
```

每次运行还会自动创建实验归档目录：

```text
outputs/submissions/experiment_XXX_YYYYmmdd_HHMMSS/
├── config.yaml
├── experiment_log.md
├── output.csv
├── predictions/
└── reports/
```

提交前优先使用归档目录里的 `output.csv`，而不是只看根目录下会被覆盖的 `outputs/submissions/output.csv`。

## 3. 数据路径

默认路径由 `configs/config.yaml` 控制：

```yaml
paths:
  train_features_path: data/raw/train/mengxi_boundary_anon_filtered.csv
  train_labels_path: data/raw/train/mengxi_node_price_selected.csv
  test_features_path: data/raw/test/test_in_feature_ori.csv
  submission_dir: outputs/submissions
```

气象 nc 文件默认路径：

```yaml
weather:
  nc_dir: data/external/all_nc
```

官方 nc 文件格式目前按以下结构读取：

```text
data(time, lead_time, channel, lat, lon)
channel: ['ghi', 'sp', 't2m', 'tcc', 'tp', 'u100', 'v100']
time: UTC 起报时间
lead_time: 0-23 小时
```

代码会优先使用 nc 自带的 `channel` 坐标；`channel_names` 只在坐标缺失或不可解析时作为 fallback。

## 4. 推荐运行配置

当前主流程推荐使用 `v2_price_only`：

```yaml
profit_pipeline:
  algorithm: v2_price_only
  final_mode: auto
```

支持的 `algorithm`：

| algorithm            | 说明                                |
| -------------------- | --------------------------------- |
| `legacy_rmse`        | baseline 旧管线，按 RMSE/MAE 选择价格模型    |
| `v2_price_only`      | 当前主线，按*验证集策略收益*选择价格模型或 blend      |
| `v3_window_rerank`   | 训练窗口收益模型做 rerank，容易过拟合            |
| `v3_1_hybrid_rerank` | residual hybrid rerank，当前不是优先提交路线 |

验证集当前采用 1-2 月目标月份验证，以贴近测试集月份：

```yaml
split:
  validation_strategy: target_months
  target_months: [1, 2]
  target_month_train_policy: exclude_target_months
```

正式提交前可以临时开启 rolling validation 做稳定性观察，但当前不建议让 rolling 直接覆盖主选择指标：

```yaml
profit_pipeline:
  validation:
    rolling:
      enabled: false
      use_for_selection: false
```

## 5. 项目结构

```text
energy_storage_ml_pipeline/
├── configs/
│   └── config.yaml
├── data/
├── docs/
│   ├── extension_guide.md
│   └── feature_inventory.md
├── outputs/
├── run_pipeline.py
├── requirements.txt
└── src/energy_pipeline/
    ├── config.py
    ├── data/
    │   ├── loader.py
    │   ├── cleaner.py
    │   ├── feature_engineering.py
    │   ├── splitter.py
    │   ├── weather.py
    │   └── pipeline.py
    ├── models/
    │   ├── base.py
    │   ├── registry.py
    │   ├── sklearn_models.py
    │   └── torch_sequence_models.py
    ├── optimization/
    │   ├── strategy.py
    │   ├── threshold_search.py
    │   ├── window_rerank.py
    │   └── battery.py
    ├── reporting/
    │   └── exporter.py
    ├── training/
    │   ├── evaluator.py
    │   ├── profit_selection.py
    │   └── trainer.py
    └── utils/
        ├── config_utils.py
        └── logging.py
```

核心模块：

| 模块 | 职责 |
|---|---|
| `data/loader.py` | 读取训练、测试、标签，合并 `times` |
| `data/cleaner.py` | 排序、去重、缺失填充、完整日过滤 |
| `data/weather.py` | 读取 nc 气象，生成粗区域、城市负荷、新能源区域天气 |
| `data/feature_engineering.py` | 构造竞价空间、供需、日内、rank、profile、天气等模型特征 |
| `training/profit_selection.py` | 按日收益而不是 RMSE 选择价格模型和 blend |
| `optimization/strategy.py` | 根据预测电价生成每日充放电窗口 |
| `reporting/exporter.py` | 导出 submission、实验日志、配置快照和重复检查报告 |

## 6. 主流程

```mermaid
flowchart TD
    A[configs/config.yaml] --> B[run_pipeline.py]
    B --> C[DataPipeline]
    C --> C1[DataLoader]
    C --> C2[DataCleaner]
    C --> C3[WeatherFeatureBuilder]
    C --> C4[FeatureEngineer]
    C --> C5[TimeSeriesSplitter]
    B --> D[ProfitPriceSelector]
    D --> D1[训练 enabled 价格模型]
    D --> D2[验证集枚举充放电窗口]
    D --> D3[按 mean_daily_profit 选择 single / blend]
    D --> E[全量重训最佳 backbone]
    E --> F[FixedWindowDailySpreadStrategy]
    F --> G[output.csv]
    G --> H[实验归档和 duplicate check]
```

重要原则：

- 模型选择以 `mean_daily_profit` 为主，不以单点 RMSE 为主。
- 训练集中的非完整日期会被过滤，避免污染日内 profile 和 daily rank。
- 气象区域权重只用训练折拟合，再复用到验证和测试，避免验证分布泄漏。
- 每次运行都保存配置快照，后续复现实验必须读取当次 `experiment_*/config.yaml`。

## 7. 特征工程

### 7.1 竞价空间

攻略公式对应：

```text
bidding_space_pred =
系统负荷预测值
- 风光总加预测值
- 水电预测值
+ 联络线预测值
- 非市场化机组预测值
```

当前仍保留 `legacy_supply_demand_gap_mode`，因为线上历史高分与旧联络线符号假设有关：

```yaml
feature_engineering:
  bidding_space_features:
    legacy_supply_demand_gap_mode: old  # guide_alias / old
```

不要在不了解实验编号的情况下随意切换该字段。004 证明把历史特征强行改成攻略口径会显著掉分。

### 7.2 物理清洗

配置：

```yaml
data:
  complete_day_filter:
    enabled: true
  physical_cleaning:
    enabled: true
```

处理内容包括：

- 完整日过滤，训练日必须为 96 个点；
- 光伏夜间负值、日间负值标记；
- 风光总加与风电、光伏分项一致性特征；
- 非负边界条件派生特征；
- 保留原始列，不直接覆盖官方输入。

### 7.3 气象特征

气象特征由几个层次组成：

| 层次 | 配置 | 说明 |
|---|---|---|
| 粗区域天气 | `weather.base_spatial.enabled` | 在蒙西粗 bounds 上聚合 `ghi/t2m/u100/v100` |
| 极端边界天气 | `weather.saturation.enabled` | 风速、GHI、温度饱和和极端标记 |
| 新能源数据驱动天气 | `weather.regional.renewable_data_driven.enabled` | 用训练期官方风光预测与 nc 网格相关性选择区域权重 |
| 城市负荷天气 | `weather.regional.load_city_weighted.enabled` | 用代表城市高斯核加权温度、风速或光照 |

当前已验证最有效的是新能源数据驱动天气。城市负荷温度天气 W-L0 验证低于 024，暂不建议默认开启。

### 7.4 特征清单

完整配置到特征列的映射见：

```text
docs/feature_inventory.md
```

当你新增或删除特征开关时，需要同步更新该文档，否则实验结果很难复盘。

## 8. 模型

模型通过 `ModelRegistry` 注册，通过 `configs/config.yaml` 控制是否启用。

已支持：

| class_key | 实现 | 说明 |
|---|---|---|
| `gradient_boosting` | sklearn GBR | 当前强基线之一 |
| `hist_gradient_boosting` | sklearn HGB | 快速树模型 |
| `extra_trees` | sklearn ExtraTrees | 当前强基线之一 |
| `random_forest` | sklearn RF | 备选 |
| `safe_sklearn_voting` | sklearn voting | 保守融合 |
| `lightgbm` | LightGBM | 可选依赖 |
| `catboost` | CatBoost | 天气锚点 024 的重要候选之一 |
| `xgboost` | XGBoost | 可选依赖 |
| `dlinear` | PyTorch | 已验证小权重融合不稳定 |
| `nhits` | PyTorch | 轻量时序模型，仍可作为实验候选 |

所有价格模型都必须遵守同一个接口：

```python
fit(X: pd.DataFrame, y: pd.Series) -> BasePriceModel
predict(X: pd.DataFrame) -> pd.Series
save(path: str | Path) -> None
load(path: str | Path) -> BasePriceModel
```

新增模型流程：

1. 在 `src/energy_pipeline/models/` 下实现 `BasePriceModel`。
2. 在 `src/energy_pipeline/models/registry.py` 注册 `class_key`。
3. 在 `configs/config.yaml` 的 `models` 中新增配置。
4. 保持 `predict()` 返回与 `X.index` 对齐的 `pd.Series`。

更详细的扩展说明见 [docs/extension_guide.md](docs/extension_guide.md)。

## 9. 输出和提交选择

主提交格式：

```text
times,实时价格,power
```

含义：

- `times`: 测试集时间戳；
- `实时价格`: 模型预测电价；
- `power`: 策略功率，负数为充电，正数为放电。

重点报告：

```text
outputs/submissions/experiment_*/reports/profit_price_model_selection.csv
outputs/submissions/experiment_*/reports/best_price_candidate.json
outputs/submissions/experiment_*/reports/submission_duplicate_check_output.csv
outputs/submissions/experiment_*/experiment_log.md
```

提交判断建议：

1. 先看 `best_price_candidate.json`，确认 best candidate、验证收益、trade days、negative days。
2. 再看 `submission_duplicate_check_output.csv`，避免重复提交 exact duplicate 或 power duplicate。
3. 如果验证收益只小幅高于 024，但输出和历史高分差异很大，要谨慎提交。
4. 如果验证收益明显低于 024，通常不提交。
5. 当前线上经验显示，验证收益高不一定泛化，尤其是天气空间权重和策略过滤类实验。

## 10. 策略实验开关

`strategy_experiments` 默认关闭，避免一次运行导出过多候选：

```yaml
strategy_experiments:
  enabled: false
```

它可以额外导出：

- 多 backbone price-only 策略；
- top-percent 高置信交易日过滤；
- day-level ensemble。

这部分适合做提交候选扩展，不建议在天气特征消融时同时开启，否则很难判断分数变化来自特征还是策略。

## 11. Regret 分析

项目包含 regret 归因脚本，用于分析验证集上策略相对 oracle 的损失来源。它的用途是辅助决定后续 trade filter 或排序指标，而不是每次训练都必须自动运行。

推荐使用场景：

- 某次实验验证收益高但线上低，需要判断是价格排序错、候选 margin 小，还是低置信交易日过多；
- 比较 `predicted_day_profit`、`top2_margin`、`margin_ratio`、`confidence_score` 哪个更适合作为日级过滤指标；
- 分析某个 backbone 的亏损日是否集中在特定天气、负荷或新能源区间。

## 12. 环境说明

`requirements.txt` 包含传统机器学习、气象和 PyTorch 依赖：

```text
numpy
pandas
scikit-learn
pyyaml
joblib
colorlog>=6.8.2
torch==2.8.0
lightgbm
catboost
xgboost
xarray
netCDF4
```

macOS Apple Silicon：

```bash
pip install torch==2.8.0
```

CPU 环境：

```bash
pip install torch==2.8.0
```

CUDA 服务器如果要指定 wheel，应按服务器 CUDA/驱动版本选择 PyTorch 官方 index-url。例如：

```bash
pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
```

本项目不需要 `torchvision` 和 `torchaudio`，除非后续新增相关模块。

macOS 上如果 LightGBM 报 `libomp.dylib` 缺失，需要安装 OpenMP 运行库，例如：

```bash
brew install libomp
```

或使用 conda-forge 安装包含运行库的 LightGBM。

## 13. 维护原则

- 不新增平行的 `run_xxx.py` 实验脚本，优先通过 `configs/config.yaml` 控制实验。
- 新模型进入 `src/energy_pipeline/models/`，新策略进入 `src/energy_pipeline/optimization/`。
- `run_pipeline.py` 只做流程编排，不承载算法细节。
- 每个新特征必须有配置开关，保证旧实验配置可复现。
- 每轮重要实验要记录到 `docs/feature_inventory.md` 或外部实验台账。
- 不要只按验证收益做决策，必须结合线上历史、输出重复检查和策略差异。
