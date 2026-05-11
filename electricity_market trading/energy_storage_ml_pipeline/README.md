# Energy Storage ML Pipeline

这是一个面向“储能电站收益优化竞赛”的工业级机器学习项目骨架。它将数据处理、特征工程、模型训练、模型评估和储能收益回测拆成独立模块，并通过配置文件控制模型开关、参数和回测策略。

## 设计目标

1. **配置驱动**：尽量避免命令行传参。主要实验参数集中在 `configs/config.yaml`。
2. **模型可插拔**：通过 `ModelRegistry` 注册模型，通过配置中的 `enabled` 控制是否参与训练和评估。
3. **预测与决策解耦**：预测模块只负责价格/标签预测；回测模块负责基于预测结果生成储能充放电动作并计算收益。
4. **方便扩展**：新增算法时只需要新增一个模型类，并在注册表中注册。
5. **面向团队协作**：每个模块职责单一，便于多人并行开发、代码审查和单元测试。

## 项目结构

```text
energy_storage_ml_pipeline/
├── configs/
│   └── config.yaml
├── data/
│   ├── raw/
│   ├── processed/
│   └── external/
├── outputs/
│   ├── models/
│   ├── predictions/
│   ├── reports/
│   └── backtests/
├── run_pipeline.py
├── requirements.txt
├── src/
│   └── energy_pipeline/
│       ├── config.py
│       ├── data/
│       │   ├── loader.py
│       │   ├── cleaner.py
│       │   ├── feature_engineering.py
│       │   ├── splitter.py
│       │   └── pipeline.py
│       ├── models/
│       │   ├── base.py
│       │   ├── registry.py
│       │   └── sklearn_models.py
│       ├── training/
│       │   ├── trainer.py
│       │   └── evaluator.py
│       ├── optimization/
│       │   ├── battery.py
│       │   ├── strategy.py
│       │   └── backtester.py
│       ├── reporting/
│       │   └── exporter.py
│       └── utils/
│           └── logging.py
└── tests/
    └── test_registry.py
```

## 架构图

```mermaid
flowchart TD
    A[config.yaml] --> B[run_pipeline.py]

    B --> C[DataPipeline]
    C --> C1[DataLoader]
    C --> C2[DataCleaner]
    C --> C3[FeatureEngineer]
    C --> C4[TimeSeriesSplitter]

    C4 --> D[Trainer]
    D --> E[ModelRegistry / ModelFactory]

    E --> M1[BaselineMeanModel]
    E --> M2[RandomForestModel]
    E --> M3[HistGradientBoostingModel]
    E --> M4[自定义模型插件]

    D --> F[Evaluator]
    F --> G[PredictionExporter]

    F --> H[Backtester]
    H --> I[BatterySpec]
    H --> J[DispatchStrategy]
    J --> J1[DailySpreadStrategy]
    J --> J2[自定义策略插件]

    H --> K[Backtest Report]
```

## 快速开始

```bash
cd energy_storage_ml_pipeline
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python run_pipeline.py
```

默认配置使用示例数据生成逻辑。数据发生变动时需要修改 `configs/config.yaml` 中的数据路径和字段名。

## 新增模型的方法

1. 在 `src/energy_pipeline/models/` 下新建模型文件。
2. 继承 `BasePriceModel`。
3. 实现 `fit()`、`predict()`、`save()`、`load()`。
4. 在 `registry.py` 或项目启动时调用：

```python
ModelRegistry.register("my_model", MyModel)
```

5. 在 `configs/config.yaml` 中加入：

```yaml
models:
  - name: my_experiment_name
    class_key: my_model
    enabled: true
    params:
      your_param: 123
```

## 新增回测策略的方法

1. 在 `optimization/strategy.py` 中新增策略类，或新建文件。
2. 继承 `DispatchStrategy`。
3. 实现 `generate_actions()`。
4. 在 `Backtester` 中替换策略实例，或扩展策略注册表。

## 注意

该项目骨架刻意避免过早绑定某一个具体竞赛数据格式。真实接入时通常需要优先修改：

- `configs/config.yaml`
- `DataLoader.load_training_data()`
- `FeatureEngineer.transform()`
- `DailySpreadStrategy.generate_actions()`
