"""
方向 2: 历史电价滞后特征 —— 利用电价时序自相关性

改进点:
  1. price_lag_96:  1天前同一时刻电价 (96个时段)
  2. price_lag_192: 2天前同一时刻电价 (192个时段)
  3. price_lag_672: 1周前同一时刻电价 (672个时段)
  4. rolling_mean_96: 过去1天电价均值
  5. rolling_std_96:  过去1天电价标准差
  6. rolling_min_96 / rolling_max_96: 过去1天电价极值

测试集处理: 逐日预测 + 用前一天预测值构造后一天滞后特征(递归预测)

输出: direction_02_output.csv
"""
import os, sys, warnings
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error

warnings.filterwarnings('ignore')

# ==================== 路径配置 ====================
current_dir = os.path.dirname(os.path.abspath(__file__))
data_dir = os.path.join(current_dir, 'to_sais_new')
train_feature_path = os.path.join(data_dir, 'train', 'mengxi_boundary_anon_filtered.csv')
train_label_path = os.path.join(data_dir, 'train', 'mengxi_node_price_selected.csv')
test_feature_path = os.path.join(data_dir, 'test', 'test_in_feature_ori.csv')

output_dir = os.path.join(current_dir, 'output_direction_02')
os.makedirs(output_dir, exist_ok=True)
output_power_path = os.path.join(output_dir, 'output.csv')

TARGET_COL = 'A'
RANDOM_STATE = 42

BASE_FEATURE_COLS = [
    '系统负荷预测值', '风光总加预测值', '联络线预测值',
    '风电预测值', '光伏预测值', '水电预测值', '非市场化机组预测值'
]

# 滞后特征配置
LAG_CONFIGS = [
    (96, '1天前'),
    (192, '2天前'),
    (672, '1周前'),
]


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df['times'] = pd.to_datetime(df['times'])
    df['hour'] = df['times'].dt.hour
    df['minute'] = df['times'].dt.minute
    df['dayofweek'] = df['times'].dt.dayofweek
    df['month'] = df['times'].dt.month
    slot = df['hour'] * 4 + (df['minute'] // 15)
    df['slot_sin'] = np.sin(2 * np.pi * slot / 96)
    df['slot_cos'] = np.cos(2 * np.pi * slot / 96)
    df['dow_sin'] = np.sin(2 * np.pi * df['dayofweek'] / 7)
    df['dow_cos'] = np.cos(2 * np.pi * df['dayofweek'] / 7)
    df['is_weekend'] = (df['dayofweek'] >= 5).astype(int)
    return df


def add_power_system_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    eps = 1e-6
    load = df['系统负荷预测值']
    ws = df['风光总加预测值']
    df['net_load'] = load - ws
    df['supply_total'] = df['风电预测值'] + df['光伏预测值'] + df['水电预测值'] + \
                          df['非市场化机组预测值'] + df['联络线预测值']
    df['supply_demand_gap'] = load - df['supply_total']
    df['renewable_ratio'] = ws / (np.abs(load) + eps)
    return df


def make_feature_list(df: pd.DataFrame) -> list:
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


def add_lag_features(df: pd.DataFrame, price_col: str) -> pd.DataFrame:
    """给DataFrame添加滞后价格特征和滚动统计特征"""
    df = df.copy()
    df = df.sort_values('times').reset_index(drop=True)

    for lag, desc in LAG_CONFIGS:
        df[f'price_lag_{lag}'] = df[price_col].shift(lag)
        if desc:
            pass  # description already in variable name

    # 滚动统计(过去1天=96个点)
    roll = df[price_col].rolling(window=96, min_periods=1)
    df['rolling_mean_96'] = roll.mean()
    df['rolling_std_96'] = roll.std().fillna(0)
    df['rolling_min_96'] = roll.min()
    df['rolling_max_96'] = roll.max()

    return df


def build_train_features(df_all: pd.DataFrame) -> tuple:
    """
    为训练集构造带滞后特征的完整数据。
    由于有大量滞后，前672行(约1周)会缺失，直接丢弃。
    """
    df = df_all.copy()

    # 基础特征
    df = add_time_features(df)
    df = add_power_system_features(df)

    # 滞后特征: 基于真实电价
    df = add_lag_features(df, TARGET_COL)

    # 丢弃因滞后产生的NaN行
    min_valid_idx = max(c[0] for c in LAG_CONFIGS)
    df = df.iloc[min_valid_idx:].reset_index(drop=True)
    print(f"  滞后特征后有效样本: {len(df)} (丢弃前{min_valid_idx}行)")

    all_features = make_feature_list(df)
    print(f"  特征总数: {len(all_features)}")
    return df, all_features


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
        if len(prices) != 96:
            continue

        cumsum = np.concatenate([[0], np.cumsum(prices)])
        wsum = cumsum[8:] - cumsum[:-8]

        best_profit = -np.inf
        best_tc = best_td = -1
        for tc in range(0, 81):
            charge_sum = wsum[tc]
            for td in range(tc + 8, 89):
                profit = 1000.0 * (wsum[td] - charge_sum)
                if profit > best_profit:
                    best_profit, best_tc, best_td = profit, tc, td

        power = np.zeros(96, dtype=int)
        if best_profit > min_profit_threshold and best_tc >= 0:
            power[best_tc:best_tc + 8] = -1000
            power[best_td:best_td + 8] = 1000
            total_profit += best_profit
            trade_days += 1

        for i, (t, p, pw) in enumerate(zip(group['times'], prices, power)):
            results.append({'times': t, '实时价格': p, 'power': pw})

    n_days = df['date'].nunique()
    print(f"\n策略统计: 总天数={n_days}, 交易天数={trade_days}, "
          f"交易日占比={trade_days / max(n_days, 1) * 100:.1f}%")
    return pd.DataFrame(results)


# ==================== 主程序 ====================
if __name__ == '__main__':
    print("=" * 60)
    print("方向 2: 历史电价滞后特征")
    print("=" * 60)

    # 1. 加载数据
    print("\n[1/5] 加载数据...")
    df_feat = pd.read_csv(train_feature_path)
    df_label = pd.read_csv(train_label_path)
    df_train = pd.merge(df_feat, df_label, on='times', how='inner')
    df_train['times'] = pd.to_datetime(df_train['times'])
    df_train = df_train.sort_values('times').reset_index(drop=True)
    print(f"  原始训练集: {df_train.shape}")

    # 2. 构造训练特征(含滞后)
    print("\n[2/5] 构造训练特征(含滞后)...")
    df_train_featurized, all_features = build_train_features(df_train)

    # 3. 训练验证
    print("\n[3/5] 训练模型...")
    split_idx = int(len(df_train_featurized) * 0.8)
    X = df_train_featurized[all_features].values
    y = df_train_featurized[TARGET_COL].values

    X_train, X_val = X[:split_idx], X[split_idx:]
    y_train, y_val = y[:split_idx], y[split_idx:]

    model = GradientBoostingRegressor(
        n_estimators=300, learning_rate=0.04, max_depth=6,
        subsample=0.8, min_samples_leaf=15, random_state=RANDOM_STATE
    )
    model.fit(X_train, y_train)

    y_pred_val = model.predict(X_val)
    rmse = np.sqrt(mean_squared_error(y_val, y_pred_val))
    mae = mean_absolute_error(y_val, y_pred_val)
    print(f"  验证集 RMSE: {rmse:.6f}, MAE: {mae:.6f}")

    # 4. 全量重训
    print("\n[4/5] 全量重训模型...")
    final_model = GradientBoostingRegressor(
        n_estimators=300, learning_rate=0.04, max_depth=6,
        subsample=0.8, min_samples_leaf=15, random_state=RANDOM_STATE
    )
    final_model.fit(X, y)

    # 5. 测试集: 逐日递归预测
    print("\n[5/5] 测试集逐日递归预测...")
    df_test = pd.read_csv(test_feature_path)
    df_test['times'] = pd.to_datetime(df_test['times'])
    df_test = df_test.sort_values('times').reset_index(drop=True)

    # 把训练最后几天的真实价格作为测试的"历史"种子
    # 取训练数据最后2周的真实价格作为递归预测的起点
    seed_prices = df_train[[TARGET_COL]].values[-672 * 2:].flatten()  # 最多2周

    test_dates = sorted(df_test['times'].dt.date.unique())
    all_test_preds = []

    # 历史价格缓冲: 从训练集末尾开始，逐步用预测值替代
    price_history = list(seed_prices)

    for day_date in test_dates:
        day_mask = df_test['times'].dt.date == day_date
        day_df = df_test[day_mask].copy()

        if len(day_df) != 96:
            continue

        # 为这一天构造特征
        day_df = add_time_features(day_df)
        day_df = add_power_system_features(day_df)

        # 从price_history构造lag特征
        n_hist = len(price_history)
        for i, (idx, row) in enumerate(day_df.iterrows()):
            global_pos = n_hist + i
            for lag, _ in LAG_CONFIGS:
                if global_pos >= lag:
                    day_df.at[idx, f'price_lag_{lag}'] = price_history[global_pos - lag]
                else:
                    day_df.at[idx, f'price_lag_{lag}'] = np.nan

            # 滚动统计(用过去96个点)
            start = max(0, global_pos - 96)
            window = price_history[start:global_pos]
            if window:
                day_df.at[idx, 'rolling_mean_96'] = np.mean(window)
                day_df.at[idx, 'rolling_std_96'] = np.std(window) if len(window) > 1 else 0
                day_df.at[idx, 'rolling_min_96'] = np.min(window)
                day_df.at[idx, 'rolling_max_96'] = np.max(window)
            else:
                for col in ['rolling_mean_96', 'rolling_std_96', 'rolling_min_96', 'rolling_max_96']:
                    day_df.at[idx, col] = 0

        # 填充缺失的特征值(第一天可能缺少远距离滞后)
        for col in all_features:
            if col not in day_df.columns:
                day_df[col] = 0
        day_df = day_df.fillna(0)

        # 预测
        day_X = day_df[all_features].values
        day_pred = final_model.predict(day_X)

        # 保存预测结果
        for t, p in zip(day_df['times'], day_pred):
            all_test_preds.append({'times': t, TARGET_COL: p})

        # 更新历史价格缓冲: 用预测值追加
        price_history.extend(day_pred.tolist())

    df_price = pd.DataFrame(all_test_preds)
    print(f"  预测完成，共 {len(df_price)} 个时刻")

    # 生成策略
    df_strategy = generate_strategy(df_price, min_profit_threshold=0)
    df_strategy.to_csv(output_power_path, index=False, encoding='utf-8-sig')

    print(f"\n提交文件已保存: {output_power_path}")
    print("=" * 60)
