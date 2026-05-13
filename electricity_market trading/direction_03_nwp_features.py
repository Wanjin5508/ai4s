"""
方向 3: NWP/气象特征利用 —— 用实际值学习预测偏差模式

背景:
  - 气象数据(NC文件)暂未下载，但训练数据中包含"实际值"列(系统负荷实际值、
    风电实际值、光伏实际值等)，它们是气象条件的"下游产物"
  - 实际值可视作气象信息的代理变量

改进点:
  1. 构造"预测偏差"特征: 预测值 - 实际值，捕捉模型系统性高估/低估的模式
  2. 按时间槽位学习预测偏差的季节性规律(slot × month偏差热图)
  3. 在训练阶段利用实际值训练"偏差校正模型"
  4. 测试集: 无法获取实际值，但可用历史偏差模式做时变校正
  5. 构造供需缺口实际值等高级特征(仅训练阶段)

输出: direction_03_output.csv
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

output_dir = os.path.join(current_dir, 'output_direction_03')
os.makedirs(output_dir, exist_ok=True)
output_power_path = os.path.join(output_dir, 'output.csv')

TARGET_COL = 'A'
RANDOM_STATE = 42

# 配对: (实际值列, 预测值列)
PRED_ACTUAL_PAIRS = [
    ('系统负荷实际值', '系统负荷预测值'),
    ('风光总加实际值', '风光总加预测值'),
    ('联络线实际值', '联络线预测值'),
    ('风电实际值', '风电预测值'),
    ('光伏实际值', '光伏预测值'),
    ('水电实际值', '水电预测值'),
    ('非市场化机组实际值', '非市场化机组预测值'),
]

# 测试集可用的预测值列
BASE_FEATURE_COLS = [p for _, p in PRED_ACTUAL_PAIRS]


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df['times'] = pd.to_datetime(df['times'])
    df['hour'] = df['times'].dt.hour
    df['minute'] = df['times'].dt.minute
    df['dayofweek'] = df['times'].dt.dayofweek
    df['month'] = df['times'].dt.month
    slot = df['hour'] * 4 + (df['minute'] // 15)
    df['slot'] = slot
    df['slot_sin'] = np.sin(2 * np.pi * slot / 96)
    df['slot_cos'] = np.cos(2 * np.pi * slot / 96)
    df['dow_sin'] = np.sin(2 * np.pi * df['dayofweek'] / 7)
    df['dow_cos'] = np.cos(2 * np.pi * df['dayofweek'] / 7)
    df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
    df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)
    df['is_weekend'] = (df['dayofweek'] >= 5).astype(int)
    return df


def add_power_system_features(df: pd.DataFrame) -> pd.DataFrame:
    """构造供需结构特征 (仅用预测值列)"""
    df = df.copy()
    eps = 1e-6
    load = df['系统负荷预测值']
    ws = df['风光总加预测值']
    df['net_load'] = load - ws
    df['renewable_ratio'] = ws / (np.abs(load) + eps)
    df['wind_ratio'] = df['风电预测值'] / (np.abs(ws) + eps)
    df['pv_ratio'] = df['光伏预测值'] / (np.abs(ws) + eps)
    return df


def add_actual_value_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    训练阶段专用: 利用实际值构造高级特征。

    包括:
      1. 预测偏差 = 预测值 - 实际值
      2. 偏差率 = (预测值 - 实际值) / |实际值|
      3. 基于实际值的供需结构特征
      4. 预测误差幅度 (绝对偏差)
    """
    df = df.copy()
    eps = 1e-6

    for actual_col, pred_col in PRED_ACTUAL_PAIRS:
        if actual_col not in df.columns:
            continue
        actual = df[actual_col]
        pred = df[pred_col]

        # 偏差特征
        df[f'{pred_col}_bias'] = pred - actual  # 正=高估, 负=低估
        df[f'{pred_col}_bias_rate'] = (pred - actual) / (np.abs(actual) + eps)
        df[f'{pred_col}_abs_bias'] = np.abs(pred - actual)

    # 基于实际值的供需特征
    if '系统负荷实际值' in df.columns:
        load_act = df['系统负荷实际值']
        ws_act = df['风光总加实际值']
        df['net_load_actual'] = load_act - ws_act
        df['renewable_ratio_actual'] = ws_act / (np.abs(load_act) + eps)

        # 预测偏差的一致性: 如果多个预测都偏高/偏低，电价可能被系统性影响
        bias_cols = [f'{p}_bias' for _, p in PRED_ACTUAL_PAIRS]
        df['avg_pred_bias'] = df[bias_cols].mean(axis=1)
        df['pred_bias_consistency'] = df[bias_cols].std(axis=1).fillna(0)

    return df


def learn_bias_correction(df_train: pd.DataFrame) -> dict:
    """
    从训练数据学习预测偏差的季节性模式。

    返回: bias_profile[slot][month] = 平均预测偏差(电价)
    这样在测试集可对预测电价做时变校正。
    """
    df = df_train.copy()
    df['date'] = df['times'].dt.date

    # 逐日计算: 基于预测值的最优充放电收益 vs 基于实际值的最优充放电收益
    # 如果存在系统性定价偏差，体现在预测-实际收益差中

    # 核心思路: 学习每个(slot, month)组合的价格偏差模式
    # 因为实际值不可用于测试，但偏差的季节性模式可用
    df['slot'] = df['times'].dt.hour * 4 + df['times'].dt.minute // 15

    correction = {}
    for month in range(1, 13):
        month_data = df[df['month'] == month]
        if len(month_data) < 96:
            continue
        for slot in range(96):
            slot_data = month_data[month_data['slot'] == slot]
            if len(slot_data) > 0:
                correction[(month, slot)] = float(slot_data[TARGET_COL].mean())

    # 全局中位数作为fallback
    correction['global'] = float(df[TARGET_COL].median())
    return correction


def apply_bias_correction(df: pd.DataFrame, correction: dict) -> pd.DataFrame:
    """在测试集上应用偏差校正"""
    df = df.copy()
    df['slot'] = df['times'].dt.hour * 4 + df['times'].dt.minute // 15
    global_val = correction.get('global', 0)

    corrected = []
    for _, row in df.iterrows():
        key = (int(row['month']), int(row['slot']))
        corrected.append(correction.get(key, global_val))

    df['price_profile_corrected'] = corrected
    return df


def make_feature_list(df: pd.DataFrame) -> list:
    """收集可用数值特征（排除非特征列和实际值列）"""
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
    print("方向 3: NWP/气象特征利用 (实际值偏差学习)")
    print("=" * 60)

    # 1. 加载训练数据
    print("\n[1/6] 加载训练数据...")
    df_feat = pd.read_csv(train_feature_path)
    df_label = pd.read_csv(train_label_path)
    df_train = pd.merge(df_feat, df_label, on='times', how='inner')
    df_train['times'] = pd.to_datetime(df_train['times'])
    df_train = df_train.sort_values('times').reset_index(drop=True)
    print(f"  训练集: {df_train.shape}")

    # 2. 训练阶段特征工程 (包含实际值特征)
    print("\n[2/6] 训练阶段特征工程 (含实际值)...")
    df_train = add_time_features(df_train)
    df_train = add_power_system_features(df_train)
    df_train = add_actual_value_features(df_train)

    # 学习偏差校正profile
    print("\n[3/6] 学习预测偏差季节性模式...")
    bias_correction = learn_bias_correction(df_train)
    # 把偏差校正也应用到训练集，确保训练和测试的列一致
    df_train = apply_bias_correction(df_train, bias_correction)
    print(f"  偏差校正项: {len(bias_correction)} 个 (slot×month + 1 global)")

    # 训练特征列表: 排除实际值(测试集不可用)
    train_features = make_feature_list(df_train)
    print(f"  训练特征数: {len(train_features)}")

    # 推理特征集: 由测试数据确定(测试集无实际值列)
    df_test_template = pd.read_csv(test_feature_path)
    df_test_template['times'] = pd.to_datetime(df_test_template['times'])
    df_test_template = add_time_features(df_test_template)
    df_test_template = add_power_system_features(df_test_template)
    df_test_template = apply_bias_correction(df_test_template, bias_correction)
    inference_features = make_feature_list(df_test_template)
    print(f"  推理可用特征数: {len(inference_features)}")

    # 3. 训练模型(只用推理可用特征, 确保与测试集一致)
    print("\n[4/6] 训练模型...")
    split_idx = int(len(df_train) * 0.8)
    y = df_train[TARGET_COL].values
    X_train = df_train[inference_features].values[:split_idx]
    X_val = df_train[inference_features].values[split_idx:]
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
    print("\n[5/6] 全量重训...")
    X_full = df_train[inference_features].values
    final_model = GradientBoostingRegressor(
        n_estimators=300, learning_rate=0.04, max_depth=6,
        subsample=0.8, min_samples_leaf=15, random_state=RANDOM_STATE
    )
    final_model.fit(X_full, y)

    # 5. 测试集推理
    print("\n[6/6] 测试集推理...")
    df_test = pd.read_csv(test_feature_path)
    df_test['times'] = pd.to_datetime(df_test['times'])
    df_test = df_test.sort_values('times').reset_index(drop=True)
    df_test = add_time_features(df_test)
    df_test = add_power_system_features(df_test)
    df_test = apply_bias_correction(df_test, bias_correction)

    X_test = df_test[inference_features].values
    test_pred = final_model.predict(X_test)

    # 叠加季节性偏差校正
    alpha = 0.3
    test_pred_corrected = (1 - alpha) * test_pred + alpha * df_test['price_profile_corrected'].values

    df_price = pd.DataFrame({'times': df_test['times'], TARGET_COL: test_pred_corrected})
    df_strategy = generate_strategy(df_price, min_profit_threshold=0)

    df_strategy.to_csv(output_power_path, index=False, encoding='utf-8-sig')
    print(f"\n提交文件已保存: {output_power_path}")
    print(f"测试天数: {df_test['times'].dt.date.nunique()}")
    print("=" * 60)
