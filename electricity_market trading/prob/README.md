# Prob Project

独立于 `energy_storage_ml_pipeline` 的轻量复现项目。

目标：
- 参考 `prob/新项目要求.md` 中整理的知乎 5606 分技术路线；
- 先实现一个可直接跑通的独立方案；
- 推荐在 `conda` 环境 `energy_storage` 下运行；
- 该环境可直接读取 NWP parquet，并启用 `sklearn` / `lightgbm` 等强模型候选。

核心路线：
- 原始预测边界条件 + 时间周期 + 净负荷/新能源结构特征；
- 对外生预测变量做 `lag96` / `rolling96`；
- 不对测试期递归使用真实价格 `A_lag`；
- 用收益而不是 RMSE 选模型；
- 用滚动折回测得到更保守的交易阈值。

## 运行

```bash
cd "electricity_market trading/prob"
conda run -n energy_storage python run_prob.py
```

输出：
- `outputs/submissions/output.csv`
- `outputs/reports/model_selection.csv`
- `outputs/reports/rolling_thresholds.csv`
- `outputs/reports/final_selection.json`
