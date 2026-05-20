# 日志1：不考虑 nwp 数据
![[Pasted image 20260516001443.png]]
```bash
❯ python run_profit_v3_1_hybrid_rerank_nwp_fixed.py
==========================================================================================
Profit-Oriented Pipeline v3.1: price top-k + residual hybrid window rerank
==========================================================================================
[data] train features: (35039, 15), labels: (34922, 2), merged: (34922, 16)
[data] test features: (5664, 8)
[NWP-CHECK] nwp.enabled=false，跳过 NWP 特征
[features] 构建基础特征...
[NWP-FEATURE-CHECK] validation: frame_nwp_cols=2, used_nwp_cols=2, used_nwp_missing_flag=0
[NWP-FEATURE-CHECK] validation: used_nwp_cols_sample=['wind_ratio_in_renewable', 'wind_pv_consistency_gap']
[features] price model 特征数量: 115
[features] 安全检查通过：显式特征，不包含实际值列。
[split] train: (27914, 115), val: (7008, 115)
[price-model] 候选模型: ['gbr_fast_current', 'gbr_strong', 'hgb', 'extra_trees', 'random_forest', 'safe_sklearn_voting', 'lightgbm_price', 'lightgbm_price_deep', 'catboost_price']
[price-train] gbr_fast_current ...
  -> rmse=0.593912, mae=0.407629, best_th=0.00, val_profit=6739.622619, trade_days=73, neg_days=5
[price-train] gbr_strong ...
  -> rmse=0.623981, mae=0.405047, best_th=0.00, val_profit=6329.533485, trade_days=73, neg_days=5
[price-train] hgb ...
  -> rmse=0.622772, mae=0.405346, best_th=0.00, val_profit=6457.656340, trade_days=73, neg_days=4
[price-train] extra_trees ...
  -> rmse=0.593890, mae=0.399611, best_th=0.00, val_profit=6504.040203, trade_days=73, neg_days=5
[price-train] random_forest ...
  -> rmse=0.641595, mae=0.435713, best_th=0.00, val_profit=6401.175401, trade_days=73, neg_days=5
[price-train] safe_sklearn_voting ...
  -> rmse=0.603133, mae=0.396772, best_th=0.00, val_profit=6502.631034, trade_days=73, neg_days=6
[price-train] lightgbm_price ...
  -> rmse=0.620277, mae=0.400116, best_th=0.00, val_profit=5951.046519, trade_days=73, neg_days=6
[price-train] lightgbm_price_deep ...
  -> rmse=0.627363, mae=0.410606, best_th=0.00, val_profit=6185.489222, trade_days=73, neg_days=4
[price-train] catboost_price ...
  -> rmse=0.619804, mae=0.399969, best_th=0.00, val_profit=6552.254744, trade_days=73, neg_days=5

========== v3 价格模型收益导向评估 ==========
                      name   kind     rmse      mae  best_th  val_profit  trade_days  neg_days      regret
          gbr_fast_current single 0.593912 0.407629      0.0 6739.622619          73         5 3100.894650
          blend_top3_equal  blend 0.590315 0.394486      0.0 6724.243654          73         4 3116.273615
blend_top3_profit_weighted  blend 0.590284 0.394564      0.0 6724.243654          73         4 3116.273615
          blend_top2_70_30  blend 0.595489 0.400853      0.0 6637.075124          73         5 3203.442145
            catboost_price single 0.619804 0.399969      0.0 6552.254744          73         5 3288.262524
          blend_top2_equal  blend 0.599545 0.398361      0.0 6549.364760          73         5 3291.152508
               extra_trees single 0.593890 0.399611      0.0 6504.040203          73         5 3336.477065
       safe_sklearn_voting single 0.603133 0.396772      0.0 6502.631034          73         6 3337.886234
                       hgb single 0.622772 0.405346      0.0 6457.656340          73         4 3382.860929
             random_forest single 0.641595 0.435713      0.0 6401.175401          73         5 3439.341868
                gbr_strong single 0.623981 0.405047      0.0 6329.533485          73         5 3510.983783
       lightgbm_price_deep single 0.627363 0.410606      0.0 6185.489222          73         4 3655.028046
            lightgbm_price single 0.620277 0.400116      0.0 5951.046519          73         6 3889.470750
==========================================

[select-price] 最佳价格候选: gbr_fast_current
[select-price] 类型: single, 组成: ['gbr_fast_current'], 权重: [1.0]
[select-price] 验证收益: 6739.622619, threshold=0.000000
[window] 生成 train top-120 候选...
[window] 生成 val top-120 候选...
[window] train candidates: (34440, 374), val candidates: (8760, 374)
[window] rerank 特征数量: 372
[window-model] 候选模型: ['window_extra_trees', 'window_gbr', 'window_lightgbm', 'window_catboost']
[window-train] window_extra_trees ...
  -> best_th=0.00, val_profit=6544.724548, trade_days=73, neg_days=2
[window-train] window_gbr ...
  -> best_th=0.00, val_profit=6086.169241, trade_days=73, neg_days=4
[window-train] window_lightgbm ...
  -> best_th=0.00, val_profit=6241.141656, trade_days=73, neg_days=4
[window-train] window_catboost ...
  -> best_th=0.00, val_profit=6043.508922, trade_days=73, neg_days=4

========== v3 window rerank 评估 ==========
              name  best_th  val_profit  trade_days  neg_days  delta_vs_price_only
window_extra_trees      0.0 6544.724548          73         2          -194.898071
   window_lightgbm      0.0 6241.141656          73         4          -498.480962
        window_gbr      0.0 6086.169241          73         4          -653.453377
   window_catboost      0.0 6043.508922          73         4          -696.113696
=========================================

[hybrid] 训练 residual hybrid rerank 模型...
[hybrid-train] window_extra_trees residual ...
[hybrid-train] window_gbr residual ...
[hybrid-train] window_lightgbm residual ...
[hybrid-train] window_catboost residual ...

========== v3.1 hybrid residual rerank 评估 ==========
                                         name  window_model_name  alpha  best_threshold  mean_daily_profit  total_profit  trade_days  negative_profit_days  total_days  delta_vs_price_only
   hybrid_residual_window_lightgbm_alpha_0.03    window_lightgbm   0.03             0.0        6752.152390 492907.124493          73                     5          73            12.529772
   hybrid_residual_window_lightgbm_alpha_0.05    window_lightgbm   0.05             0.0        6748.296144 492625.618510          73                     5          73             8.673525
        hybrid_residual_window_gbr_alpha_0.03         window_gbr   0.03             0.0        6746.885101 492522.612376          73                     5          73             7.262483
hybrid_residual_window_extra_trees_alpha_0.03 window_extra_trees   0.03             0.0        6746.051148 492461.733836          73                     5          73             6.428530
hybrid_residual_window_extra_trees_alpha_0.00 window_extra_trees   0.00             0.0        6739.622619 491992.451152          73                     5          73             0.000000
        hybrid_residual_window_gbr_alpha_0.00         window_gbr   0.00             0.0        6739.622619 491992.451152          73                     5          73             0.000000
   hybrid_residual_window_lightgbm_alpha_0.00    window_lightgbm   0.00             0.0        6739.622619 491992.451152          73                     5          73             0.000000
   hybrid_residual_window_catboost_alpha_0.00    window_catboost   0.00             0.0        6739.622619 491992.451152          73                     5          73             0.000000
   hybrid_residual_window_lightgbm_alpha_0.15    window_lightgbm   0.15             0.0        6738.926946 491941.667073          73                     4          73            -0.695672
   hybrid_residual_window_lightgbm_alpha_0.20    window_lightgbm   0.20             0.0        6709.453023 489790.070704          73                     4          73           -30.169595
        hybrid_residual_window_gbr_alpha_0.05         window_gbr   0.05             0.0        6705.967471 489535.625385          73                     5          73           -33.655147
        hybrid_residual_window_gbr_alpha_0.15         window_gbr   0.15             0.0        6701.862599 489235.969732          73                     3          73           -37.760019
hybrid_residual_window_extra_trees_alpha_0.05 window_extra_trees   0.05             0.0        6697.852950 488943.265355          73                     5          73           -41.769668
hybrid_residual_window_extra_trees_alpha_0.08 window_extra_trees   0.08             0.0        6694.785246 488719.322932          73                     5          73           -44.837373
   hybrid_residual_window_catboost_alpha_0.03    window_catboost   0.03             0.0        6676.156978 487359.459359          73                     5          73           -63.465641
   hybrid_residual_window_catboost_alpha_0.05    window_catboost   0.05             0.0        6675.205925 487290.032499          73                     5          73           -64.416694
   hybrid_residual_window_lightgbm_alpha_0.08    window_lightgbm   0.08             0.0        6667.199003 486705.527252          73                     5          73           -72.423615
   hybrid_residual_window_lightgbm_alpha_0.30    window_lightgbm   0.30             0.0        6667.044816 486694.271594          73                     5          73           -72.577802
hybrid_residual_window_extra_trees_alpha_0.15 window_extra_trees   0.15             0.0        6656.015689 485889.145265          73                     5          73           -83.606930
   hybrid_residual_window_lightgbm_alpha_0.10    window_lightgbm   0.10             0.0        6645.583175 485127.571781          73                     5          73           -94.039443
===================================================

[select-window] 最佳 pure rerank 模型: window_extra_trees
[select-window] pure rerank 验证收益: 6544.724548, threshold=0.000000
[select-window] pure rerank 与 price-only 差值: -194.898071
[select-hybrid] 最佳 hybrid: hybrid_residual_window_lightgbm_alpha_0.03
[select-hybrid] hybrid 验证收益: 6752.152390, threshold=0.000000
[select-hybrid] hybrid 与 price-only 差值: 12.529772
[select-final] 主提交使用: hybrid_residual
[full] 构建全量训练集和测试集特征...
[NWP-FEATURE-CHECK] full_train: frame_nwp_cols=2, used_nwp_cols=2, used_nwp_missing_flag=0
[NWP-FEATURE-CHECK] full_train: used_nwp_cols_sample=['wind_ratio_in_renewable', 'wind_pv_consistency_gap']
[NWP-FEATURE-CHECK] test: frame_nwp_cols=2, used_nwp_cols=2, used_nwp_missing_flag=0
[NWP-FEATURE-CHECK] test: used_nwp_cols_sample=['wind_ratio_in_renewable', 'wind_pv_consistency_gap']
[full-price-train] gbr_fast_current ...
[export] 价格预测文件: outputs/predictions/sklearn_baseline_output.csv
[export] price-only 对照提交: outputs/submissions/output_price_only.csv
[full-window] 生成 full train top-120 候选...
[full-window] 生成 test top-120 候选...
[full-window-train] window_extra_trees ...
[export] window-rerank 对照提交: outputs/submissions/output_window_rerank.csv
[full-hybrid-train] window_lightgbm residual ...
[export] hybrid-residual 对照提交: outputs/submissions/output_hybrid_residual.csv
[export] 主提交文件: outputs/submissions/output.csv
==========================================================================================
v3.1 运行完成。
主提交: outputs/submissions/output.csv
price-only 对照: outputs/submissions/output_price_only.csv
window-rerank 对照: outputs/submissions/output_window_rerank.csv
hybrid-residual 对照: outputs/submissions/output_hybrid_residual.csv
建议：优先提交 output.csv；如果 output.csv 不是 hybrid_residual，可把 output_hybrid_residual.csv 作为额外实验。
==========================================================================================

``` 


# 日志 2：考虑 nwp
![[Pasted image 20260516003222.png]]

```bash
❯ python run_profit_v3_1_hybrid_rerank_nwp_fixed.py
==========================================================================================
Profit-Oriented Pipeline v3.1: price top-k + residual hybrid window rerank
==========================================================================================
[data] train features: (35039, 15), labels: (34922, 2), merged: (34922, 16)
[data] test features: (5664, 8)
[NWP-CHECK] NWP builder 已启用，slot 特征列数: 54
[features] 构建基础特征...
[NWP-CHECK] validation_all_train: nwp_cols=54
[NWP-CHECK] validation_all_train: all_missing_ratio=0.0036
[NWP-CHECK] validation_all_train: any_missing_ratio=0.0036
[NWP-CHECK] validation_all_train: nwp_missing_flag_ratio=0.0036
[NWP-CHECK] validation_all_train: date_range=2025-01-01 ~ 2025-12-31
[NWP-FEATURE-CHECK] validation: frame_nwp_cols=54, used_nwp_cols=12, used_nwp_missing_flag=1
[NWP-FEATURE-CHECK] validation: used_nwp_cols_sample=['wind_speed_100m', 'wind_power_proxy', 'wind_dir_sin', 'wind_dir_cos', 'effective_ghi', 'ghi_diff4', 'effective_ghi_diff4', 'tcc_mean', 'is_heavy_cloud', 't2m_celsius', 'cooling_load_proxy', 'heating_load_proxy']
[features] price model 特征数量: 128
[features] 安全检查通过：显式特征，不包含实际值列。
[split] train: (27914, 128), val: (7008, 128)
[price-model] 候选模型: ['gbr_fast_current', 'gbr_strong', 'hgb', 'extra_trees', 'random_forest', 'safe_sklearn_voting', 'lightgbm_price', 'lightgbm_price_deep', 'catboost_price']
[price-train] gbr_fast_current ...
  -> rmse=0.576693, mae=0.395992, best_th=0.00, val_profit=6609.502043, trade_days=73, neg_days=5
[price-train] gbr_strong ...
  -> rmse=0.624045, mae=0.407372, best_th=0.00, val_profit=6033.528075, trade_days=73, neg_days=6
[price-train] hgb ...
  -> rmse=0.622741, mae=0.401219, best_th=891.23, val_profit=6213.596685, trade_days=72, neg_days=8
[price-train] extra_trees ...
  -> rmse=0.591312, mae=0.399473, best_th=0.00, val_profit=6547.048075, trade_days=73, neg_days=6
[price-train] random_forest ...
  -> rmse=0.620608, mae=0.424913, best_th=0.00, val_profit=6461.094869, trade_days=73, neg_days=4
[price-train] safe_sklearn_voting ...
  -> rmse=0.601908, mae=0.395756, best_th=0.00, val_profit=6330.029821, trade_days=73, neg_days=6
[price-train] lightgbm_price ...
  -> rmse=0.618816, mae=0.397304, best_th=0.00, val_profit=6146.863654, trade_days=73, neg_days=5
[price-train] lightgbm_price_deep ...
  -> rmse=0.611984, mae=0.399543, best_th=0.00, val_profit=6141.155027, trade_days=73, neg_days=3
[price-train] catboost_price ...
  -> rmse=0.616499, mae=0.406042, best_th=0.00, val_profit=6866.181333, trade_days=73, neg_days=5

========== v3 价格模型收益导向评估 ==========
                      name   kind     rmse      mae    best_th  val_profit  trade_days  neg_days      regret
            catboost_price single 0.616499 0.406042   0.000000 6866.181333          73         5 2974.335936
          blend_top2_70_30  blend 0.598589 0.397854   0.000000 6857.917985          73         5 2982.599284
          blend_top2_equal  blend 0.589387 0.394904   0.000000 6841.803777          73         4 2998.713492
          blend_top3_equal  blend 0.582155 0.391968   0.000000 6762.386962          73         5 3078.130306
blend_top3_profit_weighted  blend 0.582472 0.392020   0.000000 6762.034572          73         5 3078.482697
          gbr_fast_current single 0.576693 0.395992   0.000000 6609.502043          73         5 3231.015225
               extra_trees single 0.591312 0.399473   0.000000 6547.048075          73         6 3293.469193
             random_forest single 0.620608 0.424913   0.000000 6461.094869          73         4 3379.422399
       safe_sklearn_voting single 0.601908 0.395756   0.000000 6330.029821          73         6 3510.487447
                       hgb single 0.622741 0.401219 891.225669 6213.596685          72         8 3626.920584
            lightgbm_price single 0.618816 0.397304   0.000000 6146.863654          73         5 3693.653614
       lightgbm_price_deep single 0.611984 0.399543   0.000000 6141.155027          73         3 3699.362241
                gbr_strong single 0.624045 0.407372   0.000000 6033.528075          73         6 3806.989194
==========================================

[select-price] 最佳价格候选: catboost_price
[select-price] 类型: single, 组成: ['catboost_price'], 权重: [1.0]
[select-price] 验证收益: 6866.181333, threshold=0.000000
[window] 生成 train top-120 候选...
[window] 生成 val top-120 候选...
[window] train candidates: (34440, 569), val candidates: (8760, 569)
[window] rerank 特征数量: 567
[window-model] 候选模型: ['window_extra_trees', 'window_gbr', 'window_lightgbm', 'window_catboost']
[window-train] window_extra_trees ...
  -> best_th=2597.19, val_profit=6495.140627, trade_days=71, neg_days=3
[window-train] window_gbr ...
  -> best_th=0.00, val_profit=6513.271905, trade_days=73, neg_days=5
[window-train] window_lightgbm ...
  -> best_th=0.00, val_profit=6233.532580, trade_days=73, neg_days=6
[window-train] window_catboost ...
  -> best_th=0.00, val_profit=6392.423605, trade_days=73, neg_days=4

========== v3 window rerank 评估 ==========
              name     best_th  val_profit  trade_days  neg_days  delta_vs_price_only
        window_gbr    0.000000 6513.271905          73         5          -352.909427
window_extra_trees 2597.186681 6495.140627          71         3          -371.040706
   window_catboost    0.000000 6392.423605          73         4          -473.757728
   window_lightgbm    0.000000 6233.532580          73         6          -632.648753
=========================================

[hybrid] 训练 residual hybrid rerank 模型...
[hybrid-train] window_extra_trees residual ...
[hybrid-train] window_gbr residual ...
[hybrid-train] window_lightgbm residual ...
[hybrid-train] window_catboost residual ...

========== v3.1 hybrid residual rerank 评估 ==========
                                         name  window_model_name  alpha  best_threshold  mean_daily_profit  total_profit  trade_days  negative_profit_days  total_days  delta_vs_price_only
hybrid_residual_window_extra_trees_alpha_0.00 window_extra_trees   0.00             0.0        6866.181333 501231.237275          73                     5          73         1.818989e-12
        hybrid_residual_window_gbr_alpha_0.00         window_gbr   0.00             0.0        6866.181333 501231.237275          73                     5          73         1.818989e-12
   hybrid_residual_window_lightgbm_alpha_0.00    window_lightgbm   0.00             0.0        6866.181333 501231.237275          73                     5          73         1.818989e-12
   hybrid_residual_window_catboost_alpha_0.00    window_catboost   0.00             0.0        6866.181333 501231.237275          73                     5          73         1.818989e-12
hybrid_residual_window_extra_trees_alpha_0.03 window_extra_trees   0.03             0.0        6845.957633 499754.907226          73                     5          73        -2.022370e+01
hybrid_residual_window_extra_trees_alpha_0.05 window_extra_trees   0.05             0.0        6845.957633 499754.907226          73                     5          73        -2.022370e+01
   hybrid_residual_window_catboost_alpha_0.03    window_catboost   0.03             0.0        6845.117754 499693.596021          73                     5          73        -2.106358e+01
   hybrid_residual_window_catboost_alpha_0.05    window_catboost   0.05             0.0        6838.945650 499243.032469          73                     5          73        -2.723568e+01
   hybrid_residual_window_catboost_alpha_0.15    window_catboost   0.15             0.0        6831.156848 498674.449937          73                     4          73        -3.502448e+01
hybrid_residual_window_extra_trees_alpha_0.08 window_extra_trees   0.08             0.0        6831.129001 498672.417047          73                     5          73        -3.505233e+01
hybrid_residual_window_extra_trees_alpha_0.10 window_extra_trees   0.10             0.0        6831.129001 498672.417047          73                     5          73        -3.505233e+01
   hybrid_residual_window_lightgbm_alpha_0.08    window_lightgbm   0.08             0.0        6823.206015 498094.039103          73                     5          73        -4.297532e+01
hybrid_residual_window_extra_trees_alpha_0.15 window_extra_trees   0.15             0.0        6819.798123 497845.262970          73                     5          73        -4.638321e+01
   hybrid_residual_window_lightgbm_alpha_0.10    window_lightgbm   0.10             0.0        6819.714623 497839.167480          73                     5          73        -4.646671e+01
   hybrid_residual_window_catboost_alpha_0.20    window_catboost   0.20             0.0        6808.932029 497052.038116          73                     4          73        -5.724930e+01
hybrid_residual_window_extra_trees_alpha_0.20 window_extra_trees   0.20             0.0        6806.823963 496898.149281          73                     5          73        -5.935737e+01
   hybrid_residual_window_lightgbm_alpha_0.03    window_lightgbm   0.03             0.0        6806.592421 496881.246706          73                     5          73        -5.958891e+01
        hybrid_residual_window_gbr_alpha_0.20         window_gbr   0.20             0.0        6802.362648 496572.473270          73                     5          73        -6.381869e+01
   hybrid_residual_window_lightgbm_alpha_0.05    window_lightgbm   0.05             0.0        6800.260465 496419.013919          73                     5          73        -6.592087e+01
   hybrid_residual_window_catboost_alpha_0.08    window_catboost   0.08             0.0        6799.825359 496387.251202          73                     5          73        -6.635597e+01
===================================================

[select-window] 最佳 pure rerank 模型: window_gbr
[select-window] pure rerank 验证收益: 6513.271905, threshold=0.000000
[select-window] pure rerank 与 price-only 差值: -352.909427
[select-hybrid] 最佳 hybrid: hybrid_residual_window_extra_trees_alpha_0.00
[select-hybrid] hybrid 验证收益: 6866.181333, threshold=0.000000
[select-hybrid] hybrid 与 price-only 差值: 0.000000
[select-final] 主提交使用: hybrid_residual
[full] 构建全量训练集和测试集特征...
[NWP-CHECK] full_train: nwp_cols=54
[NWP-CHECK] full_train: all_missing_ratio=0.0036
[NWP-CHECK] full_train: any_missing_ratio=0.0036
[NWP-CHECK] full_train: nwp_missing_flag_ratio=0.0036
[NWP-CHECK] full_train: date_range=2025-01-01 ~ 2025-12-31
[NWP-CHECK] test: nwp_cols=54
[NWP-CHECK] test: all_missing_ratio=0.0000
[NWP-CHECK] test: any_missing_ratio=0.0000
[NWP-CHECK] test: nwp_missing_flag_ratio=0.0000
[NWP-CHECK] test: date_range=2026-01-01 ~ 2026-02-28
[NWP-FEATURE-CHECK] full_train: frame_nwp_cols=54, used_nwp_cols=12, used_nwp_missing_flag=1
[NWP-FEATURE-CHECK] full_train: used_nwp_cols_sample=['wind_speed_100m', 'wind_power_proxy', 'wind_dir_sin', 'wind_dir_cos', 'effective_ghi', 'ghi_diff4', 'effective_ghi_diff4', 'tcc_mean', 'is_heavy_cloud', 't2m_celsius', 'cooling_load_proxy', 'heating_load_proxy']
[NWP-FEATURE-CHECK] test: frame_nwp_cols=54, used_nwp_cols=12, used_nwp_missing_flag=1
[NWP-FEATURE-CHECK] test: used_nwp_cols_sample=['wind_speed_100m', 'wind_power_proxy', 'wind_dir_sin', 'wind_dir_cos', 'effective_ghi', 'ghi_diff4', 'effective_ghi_diff4', 'tcc_mean', 'is_heavy_cloud', 't2m_celsius', 'cooling_load_proxy', 'heating_load_proxy']
[full-price-train] catboost_price ...
[export] 价格预测文件: outputs/predictions/sklearn_baseline_output.csv
[export] price-only 对照提交: outputs/submissions/output_price_only.csv
[full-window] 生成 full train top-120 候选...
[full-window] 生成 test top-120 候选...
[full-window-train] window_gbr ...
[export] window-rerank 对照提交: outputs/submissions/output_window_rerank.csv
[full-hybrid-train] window_extra_trees residual ...
[export] hybrid-residual 对照提交: outputs/submissions/output_hybrid_residual.csv
[export] 主提交文件: outputs/submissions/output.csv
==========================================================================================
v3.1 运行完成。
主提交: outputs/submissions/output.csv
price-only 对照: outputs/submissions/output_price_only.csv
window-rerank 对照: outputs/submissions/output_window_rerank.csv
hybrid-residual 对照: outputs/submissions/output_hybrid_residual.csv
建议：优先提交 output.csv；如果 output.csv 不是 hybrid_residual，可把 output_hybrid_residual.csv 作为额外实验。
```


# 引入气象数据后结果反而更差
这个结果并不意外，但需要定位到底是哪个环节出了问题。先系统性地排查原因，再给出针对性的解决方案。

## 先做诊断：气象特征是真的有害，还是引入了其他变化

在加入气象特征之前，需要确认一件事：**两次实验是否除了 `weather.enabled` 之外完全一致？** 包括验证集切分、模型参数、随机种子。如果是，才能把性能下降归因于气象特征本身。

---

## 可能的原因分类

### 原因 1：特征数量膨胀导致树模型退化（最可能）

看你的配置：

```yaml
variables: [ghi, sp, t2m, tcc, tp, u100, v100]
spatial_stats: [mean, std, min, max]
include_daily_summary: true
saturation:
  enabled: true
```

每个气象变量有 4 个空间统计量（mean/std/min/max），7 个变量 × 4 = 28 个基础气象特征。加上 `include_daily_summary=true`，每个基础特征再生成 `_daily_mean`、`_daily_z`、`_daily_range_pos` 3 个，28 × 3 = 84 个。再加饱和特征（wind_capped/ghi_capped/temp_degree 等约 9 个），**气象特征总计约 120 个以上**。

你原有的特征体系（时间、供需、context、rank、profile）大约是 80-100 个特征。气象特征一旦加入，特征数量翻倍，而训练样本量（约 300 天 × 96 点 ≈ 28800 行）没有变化。

对于树模型，特征数量翻倍本身不是问题（树模型有特征选择能力），**但有一个具体的负面效应**：`colsample` 或 `max_features` 是按特征总数的比例抽样的。原先 `max_features=0.85` 在 100 个特征时每次分裂看 85 个，现在在 220 个特征时看 187 个，噪声特征被选中的绝对次数上升，对分裂质量有轻微但可测量的负面影响。

### 原因 2：气象数据的时区/日期对齐出了问题

你的配置注释写得很清楚：

```yaml
# 20250101.nc 表示 2025-01-01 发布、预测 2025-01-02。
forecast_date_offset_days: 1
timezone_offset_hours: 8
```

`weather.py` 的 `_build_weather_frame_for_times` 里，文件日期的计算是：

```python
file_dates = pd.date_range(
    pd.Timestamp(min(dates)) - pd.Timedelta(days=forecast_offset),
    pd.Timestamp(max(dates)) - pd.Timedelta(days=forecast_offset),
    ...
)
```

即对于目标日期 `2025-01-02`，会去读 `20250101.nc`，这是正确的。但**合并时对齐的粒度是小时**（`weather_hour_tmp = floor("h")`），而边界条件是15分钟分辨率。同一小时内4个点共享同一组气象特征，这本身没问题。

**潜在风险**：如果 nc 文件的 `time` 坐标解析失败（`_valid_beijing_hours` 的 `try/except` 会静默回退到文件名日期推算），`base_time` 会是 None，此时用的是 `target_date + hour` 而非 UTC 转北京时间。如果 nc 里的 `time` 坐标是 UTC 但解析路径走错，可能产生 **8小时偏移**，导致气象特征和电价数据在时间上错位。

错位的气象特征不是 0 信息，而是**负信息**——它实际上把"明天白天的天气"对应到了"今天夜间的电价"，模型可能学到反向的虚假相关。

### 原因 3：空间范围太大引入噪声

```yaml
lat_bounds: [37.0, 43.5]
lon_bounds: [97.0, 112.0]
```

这个范围的跨度是 6.5° 纬度 × 15° 经度，约 700km × 1300km，相当于整个华北加内蒙古西部的面积。蒙西的核心电网区域实际只是其中一部分。在这么大的范围内做空间均值，会把与蒙西节点电价无关的区域气象信号混入，稀释真正有用的局部气象信号。

`spatial_stats` 里有 `std`，这会捕捉到空间异质性，但这个"空间异质性"并不等于"对目标节点有影响的气象信号"。

### 原因 4：验证集的季节导致气象特征反而有害

你的主验证集是 2025 年 1-2 月（`target_months: [1, 2]`），冬季。冬季蒙西的电价驱动因素主要是**供暖负荷和火电出力**，气象对新能源发电的影响（风速影响风电、GHI 影响光伏）在冬季相对较弱，光照时间短，光伏贡献少。如果模型在 1-2 月的数据上多了大量气象特征，却这些特征在冬季与电价的相关性本身就低，反而会引入噪声方差。

这意味着气象特征对 3-9 月的预测可能有正向贡献，但测试集恰好也是 1-2 月，所以**即使气象特征在整体上有用，在目标月份上也可能无效**。

---

## 快速验证：确认哪个原因是主因

```python
# 在跑完实验后，检查以下几点

# 1. 确认气象特征merge后的缺失率
weather_cols = [c for c in df.columns if c.startswith('weather_')]
print(df[weather_cols].isna().mean().sort_values(ascending=False).head(20))
# 如果缺失率 > 20%，说明大量日期的 nc 文件没找到或合并失败

# 2. 检查对齐是否正确：找一个已知的晴天，看 ghi 特征是否在白天高、夜间低
sample = df[df['times'].dt.date == some_date][['times', 'weather_ghi_mean']]
print(sample)
# 如果夜间 ghi 反而高，说明有时区对齐问题

# 3. 比较加入气象前后的特征重要性（用 HGB 的 feature_importances_）
# 如果气象特征的重要性集体很低，说明它们对模型没有贡献但引入了噪声方差
```

---

## 解决方案

**方案 1（最优先）：验证时区对齐是否正确**

在 `weather.py` 的 `_load_one_nc` 里加一个简单断言，打印第一个文件的前几行对应关系：

```python
# 临时调试：在 _build_weather_frame_for_times 末尾加
sample = weather[weather['weather_hour_tmp'].dt.date == weather['weather_hour_tmp'].dt.date.iloc[0]]
logger.info("气象特征样本（应白天ghi高、夜间低）:\n%s",
            sample[['weather_hour_tmp', 'weather_ghi_mean']].to_string())
```

如果发现 ghi 在夜间时段（0-5点北京时间）有值且偏高，说明时区偏移了 8 小时，需要检查 `_valid_beijing_hours` 的回退路径。

**方案 2：收紧空间范围，先用小范围实验**

蒙西核心区域大致在：

```yaml
lat_bounds: [39.0, 42.0]
lon_bounds: [106.0, 112.0]
```

先用这个更小的范围重跑，如果性能恢复，说明空间噪声是主因，之后可以逐步扩大范围做消融实验。

**方案 3：减少气象特征数量，做特征筛选**

有两个快速做法：

第一，关闭 `include_daily_summary` 和 `saturation`，只保留最核心的逐小时气象特征：

```yaml
weather:
  spatial_stats: [mean]          # 先只用均值，去掉std/min/max
  include_daily_summary: false   # 关掉日汇总，减少特征数量
  saturation:
    enabled: false               # 先关掉，验证基础气象是否有用
```

第二，训练完后看特征重要性，只保留重要性排名前 10-15 位的气象特征，其余设为不使用。

**方案 4：对气象特征做单独的贡献验证（消融实验）**

这是最稳健的诊断方式。在验证集上，只改变 `weather.enabled`，保持其他一切不变，分别跑：

- `weather.enabled: false` → 基准分
- 只加 `weather_wind100_speed_mean`（最相关，影响风电）
- 只加 `weather_ghi_mean`（影响光伏）
- 只加 `weather_t2m_c_mean`（影响负荷）
- 全部气象特征

如果单个气象变量能带来正向贡献，而全部特征反而有害，说明是特征数量膨胀或多重共线性的问题，而不是气象特征本质上无效。
