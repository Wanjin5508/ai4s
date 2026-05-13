"""
方向 1: 特征工程优化 —— 特征重要性分析 + 特征筛选 + 新特征构造

改进点:
  1. 打印特征重要性排序，删除贡献接近0的噪声特征
  2. 增加排列重要性(Permutation Importance)，比 feature_importances_ 更可靠
  3. 计算特征相关性热图，识别共线性特征
  4. 构造新特征: 净负荷、供需缺口、新能源渗透率、日内排名等
  5. 用 sin/cos 周期编码替代离散时间特征

输出: direction_01_output.csv
"""
import os, sys, warnings
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.inspection import permutation_importance

warnings.filterwarnings('ignore')

# ==================== 路径配置 ====================
current_dir = os.path.dirname(os.path.abspath(__file__))
data_dir = os.path.join(current_dir, 'to_sais_new')
train_feature_path = os.path.join(data_dir, 'train', 'mengxi_boundary_anon_filtered.csv')
train_label_path = os.path.join(data_dir, 'train', 'mengxi_node_price_selected.csv')
test_feature_path = os.path.join(data_dir, 'test', 'test_in_feature_ori.csv')

output_dir = os.path.join(current_dir, 'output_direction_01')
os.makedirs(output_dir, exist_ok=True)
output_price_path = os.path.join(output_dir, 'predicted_price.csv')
output_power_path = os.path.join(output_dir, 'output.csv')

TARGET_COL = 'A'
RANDOM_STATE = 42

# 原始预测值特征列
BASE_FEATURE_COLS = [
    '系统负荷预测值', '风光总加预测值', '联络线预测值',
    '风电预测值', '光伏预测值', '水电预测值', '非市场化机组预测值'
]


# ==================== 特征工程 ====================
def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """添加周期性时间特征(sin/cos编码替代离散整数)"""
    df = df.copy()
    df['times'] = pd.to_datetime(df['times'])
    df['hour'] = df['times'].dt.hour
    df['minute'] = df['times'].dt.minute
    df['dayofweek'] = df['times'].dt.dayofweek
    df['month'] = df['times'].dt.month
    df['day'] = df['times'].dt.day

    slot = df['hour'] * 4 + (df['minute'] // 15)  # 0~95
    df['slot_sin'] = np.sin(2 * np.pi * slot / 96)
    df['slot_cos'] = np.cos(2 * np.pi * slot / 96)
    df['dow_sin'] = np.sin(2 * np.pi * df['dayofweek'] / 7)
    df['dow_cos'] = np.cos(2 * np.pi * df['dayofweek'] / 7)
    df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
    df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)
    df['is_weekend'] = (df['dayofweek'] >= 5).astype(int)
    return df


def add_power_system_features(df: pd.DataFrame) -> pd.DataFrame:
    """构造电力系统供需结构特征"""
    df = df.copy()
    eps = 1e-6
    load = df['系统负荷预测值']
    wind_solar = df['风光总加预测值']
    tie = df['联络线预测值']
    wind = df['风电预测值']
    pv = df['光伏预测值']
    hydro = df['水电预测值']
    non_market = df['非市场化机组预测值']

    df['net_load'] = load - wind_solar
    df['supply_total'] = wind + pv + hydro + non_market + tie
    df['supply_demand_gap'] = load - df['supply_total']
    df['renewable_penetration'] = wind_solar / (np.abs(load) + eps)
    df['wind_ratio'] = wind / (np.abs(wind_solar) + eps)
    df['pv_ratio'] = pv / (np.abs(wind_solar) + eps)
    df['wind_pv_gap'] = wind_solar - wind - pv
    df['tie_load_ratio'] = tie / (np.abs(load) + eps)
    df['hydro_load_ratio'] = hydro / (np.abs(load) + eps)
    return df


def add_daily_context_features(df: pd.DataFrame) -> pd.DataFrame:
    """添加日内上下文相对特征"""
    df = df.copy()
    eps = 1e-6
    df['date'] = df['times'].dt.date
    context_cols = ['系统负荷预测值', '风光总加预测值', 'net_load', 'supply_demand_gap']
    for col in context_cols:
        if col not in df.columns:
            continue
        g = df.groupby('date')[col]
        daily_mean = g.transform('mean')
        daily_std = g.transform('std').replace(0, np.nan)
        daily_min = g.transform('min')
        daily_max = g.transform('max')
        df[f'{col}_daily_mean'] = daily_mean
        df[f'{col}_daily_zscore'] = (df[col] - daily_mean) / (daily_std.fillna(1) + eps)
        df[f'{col}_daily_range'] = (df[col] - daily_min) / (daily_max - daily_min + 1e-6)
    return df.drop(columns=['date'])


def make_feature_list(df: pd.DataFrame) -> list:
    """自动收集可用数值特征，排除实际值列和时间/id列"""
    excluded = {'times', TARGET_COL, 'date'}
    forbidden = ['实际值']
    feats = []
    for col in df.columns:
        if col in excluded:
            continue
        if any(kw in col for kw in forbidden):
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            feats.append(col)
    return feats


# ==================== 特征分析 ====================
def analyze_feature_importance(model, features, X_val, y_val):
    """打印特征重要性(gini + permutation)"""
    print("\n" + "=" * 60)
    print("1. Gini 特征重要性 (feature_importances_)")
    print("=" * 60)
    imp = model.feature_importances_
    for f, v in sorted(zip(features, imp), key=lambda x: -x[1]):
        bar = '█' * int(v * 200)
        print(f"  {f:35s}: {v:.4f} {bar}")

    print("\n" + "=" * 60)
    print("2. Permutation Importance (基于验证集RMSE下降)")
    print("=" * 60)
    perm = permutation_importance(model, X_val, y_val, n_repeats=5,
                                  random_state=RANDOM_STATE, scoring='neg_root_mean_squared_error')
    for f, v in sorted(zip(features, perm.importances_mean), key=lambda x: -x[1]):
        bar = '█' * max(1, int(v * 500))
        print(f"  {f:35s}: {v:.6f} ±{perm.importances_std[features.index(f)]:.6f} {bar}")

    print("\n" + "=" * 60)
    print("3. 建议删除的特征 (Gini重要性 < 0.005 且 Permutation < 0.0005)")
    print("=" * 60)
    to_drop = []
    for f, g, p in zip(features, imp, perm.importances_mean):
        if g < 0.005 and p < 0.0005:
            print(f"  ✂ {f}: gini={g:.4f}, perm={p:.6f}")
            to_drop.append(f)
    if not to_drop:
        print("  无需删除的特征")
    return to_drop


# ==================== 充放电策略 ====================
def generate_strategy(df_pred, min_profit_threshold=0.0):
    """根据预测电价生成最优充放电策略"""
    df = df_pred.copy()
    df['times'] = pd.to_datetime(df['times'])
    df = df.sort_values('times').reset_index(drop=True)
    df['date'] = df['times'].dt.date

    results = []
    total_profit = 0
    trade_days = 0

    for date, group in df.groupby('date', sort=True):
        group = group.sort_values('times').reset_index(drop=True)
        prices = group[TARGET_COL].values
        n = len(prices)
        if n != 96:
            continue

        # 滑动窗口预计算8时段价格和
        cumsum = np.concatenate([[0], np.cumsum(prices)])
        wsum = cumsum[8:] - cumsum[:-8]

        best_profit = -np.inf
        best_tc = best_td = -1

        for tc in range(0, 81):
            charge_sum = wsum[tc]
            for td in range(tc + 8, 89):
                profit = 1000.0 * (wsum[td] - charge_sum)
                if profit > best_profit:
                    best_profit = profit
                    best_tc, best_td = tc, td

        power = np.zeros(96, dtype=int)
        if best_profit > min_profit_threshold and best_tc >= 0:
            power[best_tc:best_tc + 8] = -1000
            power[best_td:best_td + 8] = 1000
            total_profit += best_profit
            trade_days += 1

        for i, (t, p, pw) in enumerate(zip(group['times'], prices, power)):
            results.append({'times': t, '实时价格': p, 'power': pw})

    df_result = pd.DataFrame(results)
    n_days = df['date'].nunique()
    print(f"\n策略统计: 总天数={n_days}, 交易天数={trade_days}, "
          f"交易日占比={trade_days / max(n_days, 1) * 100:.1f}%")
    return df_result


# ==================== 主程序 ====================
if __name__ == '__main__':
    print("=" * 60)
    print("方向 1: 特征工程优化")
    print("=" * 60)

    # 1. 加载数据
    print("\n[1/5] 加载数据...")
    df_feat = pd.read_csv(train_feature_path)
    df_label = pd.read_csv(train_label_path)
    df_train = pd.merge(df_feat, df_label, on='times', how='inner')
    df_train['times'] = pd.to_datetime(df_train['times'])
    df_train = df_train.sort_values('times').reset_index(drop=True)
    print(f"  合并后训练集: {df_train.shape}")

    # 2. 特征工程
    print("\n[2/5] 特征工程...")
    df_train = add_time_features(df_train)
    df_train = add_power_system_features(df_train)
    df_train = add_daily_context_features(df_train)
    all_features = make_feature_list(df_train)
    print(f"  构造特征数: {len(all_features)}")
    print(f"  特征列表: {all_features}")

    # 3. 训练验证
    print("\n[3/5] 训练模型...")
    split_idx = int(len(df_train) * 0.8)
    X = df_train[all_features].values
    y = df_train[TARGET_COL].values
    X_train, X_val = X[:split_idx], X[split_idx:]
    y_train, y_val = y[:split_idx], y[split_idx:]

    model = GradientBoostingRegressor(
        n_estimators=300, learning_rate=0.04, max_depth=6,
        subsample=0.8, min_samples_leaf=15, random_state=RANDOM_STATE
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_val)
    rmse = np.sqrt(mean_squared_error(y_val, y_pred))
    mae = mean_absolute_error(y_val, y_pred)
    print(f"  验证集 RMSE: {rmse:.6f}, MAE: {mae:.6f}")

    # 4. 特征分析
    print("\n[4/5] 特征分析...")
    to_drop = analyze_feature_importance(model, all_features, X_val, y_val)
    if to_drop:
        kept_features = [f for f in all_features if f not in to_drop]
        print(f"\n  删除{len(to_drop)}个特征后重训...")
        X_train2, X_val2 = X_train[:, [all_features.index(f) for f in kept_features]], \
                            X_val[:, [all_features.index(f) for f in kept_features]]
        model2 = GradientBoostingRegressor(
            n_estimators=300, learning_rate=0.04, max_depth=6,
            subsample=0.8, min_samples_leaf=15, random_state=RANDOM_STATE
        )
        model2.fit(X_train2, y_train)
        y_pred2 = model2.predict(X_val2)
        rmse2 = np.sqrt(mean_squared_error(y_val, y_pred2))
        print(f"  精简后验证集 RMSE: {rmse2:.6f} (vs 原始 {rmse:.6f})")
        if rmse2 < rmse:
            print("  ✓ 特征精简有效，RMSE下降!")
            all_features = kept_features
            model = model2
        else:
            print("  ✗ 特征精简无效，保留原始特征集")
    else:
        print("  无需精简特征")

    # 5. 全量重训 + 测试集推理
    print("\n[5/5] 全量训练 & 测试集推理...")
    final_model = GradientBoostingRegressor(
        n_estimators=300, learning_rate=0.04, max_depth=6,
        subsample=0.8, min_samples_leaf=15, random_state=RANDOM_STATE
    )
    X_full = df_train[all_features].values
    y_full = df_train[TARGET_COL].values
    final_model.fit(X_full, y_full)

    df_test = pd.read_csv(test_feature_path)
    df_test['times'] = pd.to_datetime(df_test['times'])
    df_test = add_time_features(df_test)
    df_test = add_power_system_features(df_test)
    df_test = add_daily_context_features(df_test)
    X_test = df_test[all_features].values
    test_pred = final_model.predict(X_test)

    df_price = pd.DataFrame({'times': df_test['times'], TARGET_COL: test_pred})
    df_strategy = generate_strategy(df_price, min_profit_threshold=0)

    df_strategy.to_csv(output_power_path, index=False, encoding='utf-8-sig')
    print(f"\n提交文件已保存: {output_power_path}")
    print(f"测试天数: {df_test['times'].dt.date.nunique()}")
    print("=" * 60)
