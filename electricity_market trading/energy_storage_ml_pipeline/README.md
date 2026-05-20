# Energy Storage Profit-Oriented ML Pipeline

这是一个面向“储能电站收益优化竞赛”的可插拔机器学习项目骨架。重构目标是把前期临时实验脚本 `v2`、`v3`、`v3.1` 统一纳入现有数据管线，避免后续版本越多、脚本越多、算法难以管理的问题。

## 1. 本次重构解决的问题

前期脚本的实验逻辑大致如下：

| 版本 | 核心能力 | 当前整合位置 |
|---|---|---|
| v2 | 不按 RMSE 选模型，而是按验证集套利收益选择价格模型/融合模型 | `training/profit_selection.py` |
| v3 | 用价格模型生成每日 top-k 合法充放电窗口，再训练 `window_profit_model` 直接 rerank | `optimization/window_rerank.py` |
| v3.1 | 在 v3 基础上增加 `residual hybrid rerank`，用残差模型保守校正 price-only 排序 | `optimization/window_rerank.py` |

主入口仍然是：

```bash
python run_pipeline.py
```

## 环境重建

建议本地电脑和云服务器都从同一份 `requirements.txt` 重建环境，保证传统机器学习模型和 PyTorch 时序模型的依赖一致。

```bash
conda create -n energy_storage python=3.11 -y
conda activate energy_storage
pip install -r requirements.txt
```

当前深度学习价格模型只依赖 PyTorch 本体，`requirements.txt` 固定为：

```text
torch==2.8.0
```

如果云服务器需要使用指定 CUDA wheel，先安装与 CUDA 匹配的 PyTorch wheel，再安装项目依赖：

```bash
# macOS / CPU 环境
pip install torch==2.8.0
pip install -r requirements.txt

# CUDA 12.8 服务器示例
pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt

# CUDA 12.9 服务器示例
pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu129
pip install -r requirements.txt

# CUDA 12.6 服务器示例
pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
```

说明：

- macOS Apple Silicon 本地使用 `torch==2.8.0` 即可，MPS 是否可用由 `torch.backends.mps.is_available()` 判断；
- CPU 环境同样使用 `torch==2.8.0`；
- CUDA 服务器如果需要指定 CUDA wheel，优先按 PyTorch 官方安装页选择与驱动匹配的 index-url，再安装 `torch==2.8.0`；
- 当前项目不需要 `torchvision` 和 `torchaudio`，除非后续新增视觉或音频相关模块；如果确实需要完整 PyTorch 套件，2.8.0 对应版本是 `torchvision==0.23.0`、`torchaudio==2.8.0`。

运行模式由 `configs/config.yaml` 控制：

```yaml
profit_pipeline:
  algorithm: v3_1_hybrid_rerank
  final_mode: auto
```

支持的 `algorithm`：

```text
legacy_rmse             # 保留原始管线行为：按 RMSE/MAE 选模型，再做 price-only 策略
v2_price_only           # 收益导向选择价格模型/融合模型，只导出 price-only
v3_window_rerank        # 在 v2 backbone 上增加 pure window rerank
v3_1_hybrid_rerank      # 在 v3 基础上增加 residual hybrid rerank，并自动选择主提交
```

## 2. 项目结构

```text
energy_storage_ml_pipeline_refactor/
├── configs/
│   └── config.yaml
├── run_pipeline.py
├── requirements.txt
├── docs/
│   └── extension_guide.md
└── src/
    └── energy_pipeline/
        ├── config.py
        ├── data/
        │   ├── loader.py
        │   ├── cleaner.py
        │   ├── feature_engineering.py
        │   ├── splitter.py
        │   └── pipeline.py
        ├── models/
        │   ├── base.py
        │   ├── registry.py
        │   └── sklearn_models.py
        ├── training/
        │   ├── trainer.py
        │   ├── evaluator.py
        │   └── profit_selection.py
        ├── optimization/
        │   ├── threshold_search.py
        │   ├── strategy.py
        │   ├── window_rerank.py
        │   ├── battery.py
        │   └── backtester.py
        ├── reporting/
        │   └── exporter.py
        └── utils/
            ├── config_utils.py
            └── logging.py
```

## 3. 架构说明

```mermaid
flowchart TD
    A[configs/config.yaml] --> B[run_pipeline.py]

    B --> C[DataPipeline]
    C --> C1[DataLoader]
    C --> C2[DataCleaner]
    C --> C3[FeatureEngineer]
    C --> C4[TimeSeriesSplitter]

    B --> D{algorithm}
    D -->|legacy_rmse| E[Trainer + Evaluator]
    D -->|v2/v3/v3.1| F[ProfitPriceSelector]

    F --> F1[训练 enabled 价格模型]
    F --> F2[验证集阈值搜索]
    F --> F3[按 mean_daily_profit 选 backbone]
    F --> F4[可选 top-k 模型融合]

    F --> G{是否启用 window rerank}
    G -->|v2_price_only| H[FixedWindowDailySpreadStrategy]
    G -->|v3/v3.1| I[WindowRerankSelector]

    I --> I1[生成每日 top-k 合法窗口候选]
    I --> I2[pure window_profit_model]
    I --> I3[hybrid residual model]
    I --> I4[验证集选择 final_mode]

    H --> J[output.csv]
    I4 --> J[output.csv]
```

## 4. 输出文件

典型输出如下：

```text
outputs/
├── predictions/
│   └── sklearn_baseline_output.csv
├── submissions/
│   ├── output.csv                    # 主提交文件
│   ├── output_price_only.csv          # price-only 对照
│   ├── output_window_rerank.csv       # pure window rerank 对照
│   └── output_hybrid_residual.csv     # hybrid residual 对照
├── reports/
│   ├── profit_price_model_selection.csv
│   ├── best_price_candidate.json
│   ├── profit_window_rerank_selection.csv
│   ├── profit_hybrid_residual_selection.csv
│   └── final_strategy_selection.json
└── models/
    └── *.joblib
```

`output.csv` 始终保持竞赛提交格式：

```text
times,实时价格,power
```

其中：

- `times` 来自测试集时间戳；
- `实时价格` 是模型预测价格；
- `power` 是策略生成的充放电功率，负数表示充电，正数表示放电。

## 5. 如何新增价格预测算法

新增价格模型只需要三步。

### 5.1 新增模型类

在 `src/energy_pipeline/models/` 下新增模型文件，继承 `BasePriceModel`：

```python
class MyDeepPriceModel(BasePriceModel):
    def fit(self, X: pd.DataFrame, y: pd.Series) -> "MyDeepPriceModel":
        ...
        return self

    def predict(self, X: pd.DataFrame) -> pd.Series:
        ...
        return pd.Series(pred, index=X.index, name="y_pred")

    def save(self, path: str | Path) -> None:
        ...

    @classmethod
    def load(cls, path: str | Path) -> "MyDeepPriceModel":
        ...
```

### 5.2 注册模型

在 `models/registry.py` 中注册：

```python
ModelRegistry.register("my_deep_model", MyDeepPriceModel)
```

### 5.3 修改配置

在 `configs/config.yaml` 的 `models` 中新增：

```yaml
models:
  - name: my_deep_price_v1
    class_key: my_deep_model
    enabled: true
    params:
      hidden_dim: 128
      epochs: 50
```

此后 `ProfitPriceSelector` 会自动把它纳入 v2/v3/v3.1 的收益导向候选，不需要修改 `run_pipeline.py`。

## 6. 如何新增 window rerank 算法

如果你的新算法用于“候选窗口收益预测”而不是逐点价格预测，把它注册成普通 `BasePriceModel` 兼容模型即可，然后放入 `window_models`：

```yaml
window_models:
  - name: my_window_model
    class_key: my_deep_model
    enabled: true
    params:
      hidden_dim: 64
      epochs: 20
```

`WindowRerankSelector` 会自动用候选窗口特征训练它。训练目标可能是：

- pure rerank：`target_profit`
- hybrid residual：`target_profit - price_pred_profit`

## 7. 预测层接口规范

所有价格模型必须遵守：

```python
fit(X: pd.DataFrame, y: pd.Series) -> BasePriceModel
predict(X: pd.DataFrame) -> pd.Series
save(path: str | Path) -> None
load(path: str | Path) -> BasePriceModel
```

重要约束：

1. `predict()` 必须返回与 `X.index` 对齐的 `pd.Series`。
2. 模型内部可以是 sklearn、LightGBM、CatBoost、PyTorch、TensorFlow 或其他算法，但外部接口不能变。
3. 模型不能读取目标列或任何包含 `forbidden_keywords` 的泄漏特征。
4. 深度学习模型建议在 `params` 中显式声明随机种子、epoch、batch size、early stopping 等参数，确保实验可复现。

## 8. 策略层接口规范

当前主要策略是 `FixedWindowDailySpreadStrategy`：

```python
generate_actions(prediction_frame: pd.DataFrame) -> pd.DataFrame
```

输入至少包含：

```text
times, pred_price
```

输出至少包含：

```text
times, 实时价格, power
```

后续如果要加入更复杂的运筹优化策略，例如 MIP/DP/强化学习调度器，建议新增策略类而不是修改价格模型。

## 9. 推荐实验流程

1. 先运行 `v2_price_only`，确认收益导向选模是否优于 RMSE 选模。
2. 再运行 `v3_window_rerank`，检查 pure rerank 是否稳定提升。
3. 最后运行 `v3_1_hybrid_rerank`，重点观察：
   - `profit_price_model_selection.csv`
   - `profit_window_rerank_selection.csv`
   - `profit_hybrid_residual_selection.csv`
   - `final_strategy_selection.json`
4. 如果验证收益提升但线上下降，优先降低 `topk_candidates` 或缩小 `residual_alpha_grid`，避免 window 模型过拟合。

## 10. 维护原则

- 不再新增 `run_profit_v4_xxx.py` 这类平行脚本。
- 新价格模型进入 `models/`，新窗口模型进入 `window_models` 配置。
- 新策略进入 `optimization/`，不要写在主入口里。
- `run_pipeline.py` 只负责流程编排，不承载算法细节。
- 每次提交前保留 reports 文件，便于复盘为什么某个 output.csv 被选为主提交。

## 不引入天气数据的收益优化增强版

当前版本新增了 A-E 五类收益导向增强模块，全部由 `configs/config.yaml` 控制：

1. **Rolling / Walk-forward Validation**：跨多个历史验证窗口选择更稳定的价格 backbone。
2. **保守 Final Mode 选择**：避免 rerank/hybrid 小幅领先就替代 price-only。
3. **多路候选窗口召回**：除预测价差 top-k 外，增加低充电价、高放电价、rank 组合、spread z-score 等候选来源。
4. **Trade / No-trade Gate**：训练候选盈利概率分类器，过滤高风险候选窗口。
5. **Residual Hybrid 细化**：更细 alpha 搜索，并支持残差预测分位数裁剪。

推荐使用顺序：

```text
先保持 trade_gate.enabled=false，运行多路候选召回 + conservative final selection；
如果线下 negative_profit_days 偏高，再打开 trade_gate；
正式提交前可打开 rolling.enabled=true 做稳定性重排。
```

核心报告文件：

```text
outputs/reports/profit_price_model_selection.csv
outputs/reports/profit_price_model_selection_cv_detail.csv
outputs/reports/profit_window_rerank_selection.csv
outputs/reports/profit_hybrid_residual_selection.csv
outputs/reports/final_strategy_selection.json
outputs/reports/window_test_gate_probabilities.csv
```
