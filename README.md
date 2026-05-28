# Energy Storage Arbitrage Optimization

[中文](#中文) | [English](#english)

---

## 中文

### 项目简介

这是一个面向电力现货市场的储能电站收益优化项目，源自算法竞赛场景。项目目标不是单纯预测电价，而是在给定未来边界条件、气象预报和市场特征的情况下，生成未来多日每 15 分钟一次的储能充放电策略，从而最大化日内价差套利收益。

项目围绕真实提交约束设计：每天只能选择连续充电窗口和连续放电窗口，最终输出符合比赛要求的 `times, 实时价格, power` 三列表格。相比只优化 RMSE 的传统价格预测流程，本项目把验证集储能套利收益作为模型选择核心指标。

### 技术亮点

- **收益导向建模**：用验证集日均套利收益选择价格模型和融合模型，而不是只依赖 RMSE / MAE。
- **电力市场特征工程**：构造净负荷、竞价空间、供需缺口、可再生能源比例、日内爬坡压力、峰段交互等特征。
- **气象数据融合**：读取官方 NWP `.nc` 文件，提取光照、温度、百米风等变量，并构建新能源区域加权天气特征。
- **时序验证设计**：使用目标月份验证集模拟测试集季节分布，避免随机切分导致的时间泄漏。
- **策略层优化**：根据预测电价搜索合法充放电窗口，将点预测转化为可执行储能策略。
- **可复现实验流程**：配置、源码、训练入口、推理入口和输出校验均封装在 `code/` 目录中。

### 项目结构

```text
.
├── README.md
├── code/
│   ├── README.md
│   ├── main.py
│   ├── train.py
│   ├── run.sh
│   ├── run_pipeline.py
│   ├── requirements.txt
│   ├── configs/
│   ├── src/
│   ├── data/
│   └── output/
└── electricity_market trading/
    └── energy_storage_ml_pipeline/
```

`code/` 是整理后的提交目录；`electricity_market trading/energy_storage_ml_pipeline/` 保留了实验开发过程中的完整管线、历史实验和分析材料。

### 快速运行

进入提交目录并安装依赖：

```bash
cd code
pip install -r requirements.txt
```

将官方数据放入：

```text
code/data/train/
code/data/test/
code/data/all_nc/
```

运行完整训练和推理：

```bash
python main.py
```

最终结果保存到：

```text
code/output/output.csv
```

### 方法概览

主流程使用 `v2_price_only` 方案：

1. 读取训练特征、训练标签、测试特征和气象 `.nc` 文件。
2. 清洗时间序列，过滤不完整日期，构造电力市场和气象特征。
3. 训练多个价格预测模型，包括 Gradient Boosting、Extra Trees、LightGBM、CatBoost 和 XGBoost。
4. 在验证集上以储能策略收益选择最优价格模型或融合模型。
5. 使用全量训练数据重训最优模型。
6. 对测试集预测实时电价，并搜索每日合法充放电窗口。
7. 导出符合比赛格式的 `output.csv`。

### 我的收获

这个项目覆盖了从数据清洗、特征工程、模型训练、收益导向验证到可复现提交的完整机器学习工程流程。它也让我更深入地理解了电力现货市场中的价格预测、储能套利、气象数据融合和时序验证问题。

---

## English

### Overview

This project focuses on profit-oriented energy storage arbitrage optimization in a day-ahead / real-time electricity market setting. It was developed for an algorithm competition where the task is not only to forecast electricity prices, but also to convert those forecasts into executable battery charge and discharge decisions.

Given future boundary forecasts, weather forecasts, and market-side features, the system generates a 15-minute battery power schedule for multiple future days. The final submission follows the required schema: `times, 实时价格, power`.

Instead of selecting models only by point-forecast metrics such as RMSE, the pipeline selects price backbones by validation-set arbitrage profit.

### Highlights

- **Profit-oriented model selection**: selects price models and blends by daily arbitrage profit rather than RMSE / MAE alone.
- **Power-market feature engineering**: builds net load, bidding space, supply-demand gap, renewable ratio, intraday ramp pressure, and peak-period interactions.
- **Weather data integration**: reads official NWP `.nc` files and extracts irradiance, temperature, 100m wind, and region-weighted renewable weather signals.
- **Time-aware validation**: uses target-month validation to better match the seasonal structure of the test period.
- **Strategy optimization**: searches legal continuous charge and discharge windows from predicted prices.
- **Reproducible submission workflow**: code, configs, training entrypoint, inference entrypoint, and output validation are packaged under `code/`.

### Repository Structure

```text
.
├── README.md
├── code/
│   ├── README.md
│   ├── main.py
│   ├── train.py
│   ├── run.sh
│   ├── run_pipeline.py
│   ├── requirements.txt
│   ├── configs/
│   ├── src/
│   ├── data/
│   └── output/
└── electricity_market trading/
    └── energy_storage_ml_pipeline/
```

`code/` is the cleaned submission package. `electricity_market trading/energy_storage_ml_pipeline/` keeps the full experimental pipeline, historical experiments, and analysis notes.

### Quick Start

Install dependencies:

```bash
cd code
pip install -r requirements.txt
```

Place the official data under:

```text
code/data/train/
code/data/test/
code/data/all_nc/
```

Run the full train-and-inference pipeline:

```bash
python main.py
```

The final prediction file will be written to:

```text
code/output/output.csv
```

### Method Summary

The default pipeline uses the `v2_price_only` strategy:

1. Load training features, labels, test features, and weather `.nc` files.
2. Clean the time series, filter incomplete days, and build market/weather features.
3. Train multiple price models, including Gradient Boosting, Extra Trees, LightGBM, CatBoost, and XGBoost.
4. Select the best price model or blend by storage arbitrage profit on the validation fold.
5. Refit the selected backbone on the full training set.
6. Predict test-period prices and search valid daily charge/discharge windows.
7. Export `output.csv` in the required competition format.

### What I Learned

This project gave me hands-on experience with an end-to-end ML engineering workflow: data cleaning, feature engineering, time-series validation, model selection, profit-based evaluation, and reproducible submission packaging. It also deepened my understanding of electricity market price dynamics, storage arbitrage, and weather-informed renewable forecasting.
