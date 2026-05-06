"""
Sklearn 安全优化版基线：边界条件预测电价 + 收益导向储能策略

设计原则：
1. 保持纯 sklearn，不依赖 LightGBM/XGBoost；
2. 严格只使用测试集可获得的“预测值”边界条件，不使用任何“实际值”列；
3. 不再自动收集所有数值列，避免把训练集中的实际值列误加入特征；
4. 输出方式仿照官方 sklearn_baseline.py：
   - output/sklearn_baseline_output.csv: times, A
   - output/output.csv: times, 实时价格, power
5. 验证集阶段搜索 min_predicted_profit 阈值，使策略更贴近最终收益指标。
"""

import os
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingRegressor, HistGradientBoostingRegressor, ExtraTreesRegressor, VotingRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error


# ==================== 路径配置：与 baseline 保持一致 ====================
current_dir = os.path.dirname(os.path.abspath(__file__))
data_dir = os.path.join(current_dir, "data")

train_feature_path = os.path.join(data_dir, "train", "mengxi_boundary_anon_filtered.csv")
train_label_path = os.path.join(data_dir, "train", "mengxi_node_price_selected.csv")
test_feature_path = os.path.join(data_dir, "test", "test_in_feature_ori.csv")

output_dir = os.path.join(current_dir, "output")
os.makedirs(output_dir, exist_ok=True)
output_price_path = os.path.join(output_dir, "sklearn_baseline_output.csv")
output_power_path = os.path.join(output_dir, "output.csv")

# 只使用测试集也会提供的预测值列。不要使用任何“实际值”列。
feature_cols = [
    "系统负荷预测值",
    "风光总加预测值",
    "联络线预测值",
    "风电预测值",
    "光伏预测值",
    "水电预测值",
    "非市场化机组预测值",
]
target_col = "A"
RANDOM_STATE = 42


# ==================== 特征工程 ====================
def add_time_features(df):
    """增加基础时间特征。"""
    df = df.copy()
    df["times"] = pd.to_datetime(df["times"])

    df["hour"] = df["times"].dt.hour
    df["minute"] = df["times"].dt.minute
    df["dayofweek"] = df["times"].dt.dayofweek
    df["month"] = df["times"].dt.month
    df["day"] = df["times"].dt.day
    df["is_weekend"] = (df["dayofweek"] >= 5).astype(int)

    # 15分钟分辨率下，一天 96 个点
    df["slot"] = df["hour"] * 4 + df["minute"] // 15

    # 周期编码
    df["slot_sin"] = np.sin(2 * np.pi * df["slot"] / 96)
    df["slot_cos"] = np.cos(2 * np.pi * df["slot"] / 96)
    df["dow_sin"] = np.sin(2 * np.pi * df["dayofweek"] / 7)
    df["dow_cos"] = np.cos(2 * np.pi * df["dayofweek"] / 7)
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)
    return df


def add_power_system_features(df):
    """基于边界条件预测值构造供需结构特征。"""
    df = df.copy()
    eps = 1e-6

    load = df["系统负荷预测值"]
    wind_solar = df["风光总加预测值"]
    tie = df["联络线预测值"]
    wind = df["风电预测值"]
    pv = df["光伏预测值"]
    hydro = df["水电预测值"]
    non_market = df["非市场化机组预测值"]

    df["net_load_pred"] = load - wind_solar
    df["supply_pred"] = wind + pv + hydro + non_market + tie
    df["supply_demand_gap"] = load - df["supply_pred"]

    df["renewable_ratio"] = wind_solar / (np.abs(load) + eps)
    df["wind_ratio_in_renewable"] = wind / (np.abs(wind_solar) + eps)
    df["pv_ratio_in_renewable"] = pv / (np.abs(wind_solar) + eps)

    df["tie_load_ratio"] = tie / (np.abs(load) + eps)
    df["hydro_load_ratio"] = hydro / (np.abs(load) + eps)
    df["non_market_load_ratio"] = non_market / (np.abs(load) + eps)

    # 风光总加预测值与风电+光伏预测值之间的偏差
    df["wind_pv_consistency_gap"] = wind_solar - wind - pv
    return df


def add_intraday_context_features(df):
    """
    增加日内相对特征。
    这些特征只使用 D+1 的边界条件预测曲线，不使用真实价格或实际值。
    """
    df = df.copy()
    df["date_tmp"] = df["times"].dt.date

    context_cols = [
        "系统负荷预测值",
        "风光总加预测值",
        "风电预测值",
        "光伏预测值",
        "net_load_pred",
        "supply_demand_gap",
    ]

    for col in context_cols:
        daily_mean = df.groupby("date_tmp")[col].transform("mean")
        daily_std = df.groupby("date_tmp")[col].transform("std").replace(0, np.nan)
        daily_min = df.groupby("date_tmp")[col].transform("min")
        daily_max = df.groupby("date_tmp")[col].transform("max")

        df[f"{col}_daily_mean"] = daily_mean
        df[f"{col}_daily_z"] = (df[col] - daily_mean) / (daily_std + 1e-6)
        df[f"{col}_daily_range_pos"] = (df[col] - daily_min) / (daily_max - daily_min + 1e-6)
        df[f"{col}_diff1"] = df.groupby("date_tmp")[col].diff(1).fillna(0)
        df[f"{col}_diff4"] = df.groupby("date_tmp")[col].diff(4).fillna(0)

    df = df.drop(columns=["date_tmp"])
    return df


def fit_price_profile(df, target_col=target_col):
    """用训练集拟合历史价格画像。验证阶段只能用训练子集拟合，避免泄漏。"""
    return {
        "global_median": float(df[target_col].median()),
        "slot_median": df.groupby("slot")[target_col].median().to_dict(),
        "dow_slot_median": df.groupby(["dayofweek", "slot"])[target_col].median().to_dict(),
        "month_slot_median": df.groupby(["month", "slot"])[target_col].median().to_dict(),
    }


def apply_price_profile(df, profile):
    """把历史价格画像映射为可用于测试集的特征。"""
    df = df.copy()
    global_median = profile["global_median"]

    df["price_profile_slot"] = df["slot"].map(profile["slot_median"]).fillna(global_median)
    df["price_profile_dow_slot"] = [
        profile["dow_slot_median"].get((dow, slot), global_median)
        for dow, slot in zip(df["dayofweek"], df["slot"])
    ]
    df["price_profile_month_slot"] = [
        profile["month_slot_median"].get((month, slot), global_median)
        for month, slot in zip(df["month"], df["slot"])
    ]
    df["price_profile_blend"] = (
        0.40 * df["price_profile_slot"]
        + 0.35 * df["price_profile_dow_slot"]
        + 0.25 * df["price_profile_month_slot"]
    )
    return df


def build_features(df):
    """统一训练集/测试集的基础特征工程。"""
    df = add_time_features(df)
    df = add_power_system_features(df)
    df = add_intraday_context_features(df)
    return df


def get_model_features():
    """
    显式列出模型特征。
    这是本修正版的关键：不要自动收集所有数值列，否则训练集中的“实际值”会被误加入。
    """
    time_features = [
        "hour", "minute", "dayofweek", "month", "day", "is_weekend", "slot",
        "slot_sin", "slot_cos", "dow_sin", "dow_cos", "month_sin", "month_cos",
    ]

    system_features = [
        "net_load_pred",
        "supply_pred",
        "supply_demand_gap",
        "renewable_ratio",
        "wind_ratio_in_renewable",
        "pv_ratio_in_renewable",
        "tie_load_ratio",
        "hydro_load_ratio",
        "non_market_load_ratio",
        "wind_pv_consistency_gap",
    ]

    context_base_cols = [
        "系统负荷预测值",
        "风光总加预测值",
        "风电预测值",
        "光伏预测值",
        "net_load_pred",
        "supply_demand_gap",
    ]
    context_features = []
    for col in context_base_cols:
        context_features.extend([
            f"{col}_daily_mean",
            f"{col}_daily_z",
            f"{col}_daily_range_pos",
            f"{col}_diff1",
            f"{col}_diff4",
        ])

    profile_features = [
        "price_profile_slot",
        "price_profile_dow_slot",
        "price_profile_month_slot",
        "price_profile_blend",
    ]

    features = feature_cols + time_features + system_features + context_features + profile_features

    # 双保险：任何包含“实际值”的列都不允许出现
    bad_features = [c for c in features if "实际值" in c]
    if bad_features:
        raise ValueError(f"模型特征中不允许包含实际值列: {bad_features}")

    return features


def prepare_matrix(df, features, fill_values=None):
    """根据显式特征列表生成模型矩阵。"""
    missing = [c for c in features if c not in df.columns]
    if missing:
        raise KeyError(f"当前数据缺少以下模型特征列: {missing}")

    X = df[features].replace([np.inf, -np.inf], np.nan)
    if fill_values is None:
        fill_values = X.median(numeric_only=True).fillna(0)
    X = X.fillna(fill_values)
    return X.values, fill_values


# ==================== 模型、切分和验证 ====================
def split_by_complete_days(df, val_ratio=0.2):
    """按完整日期切分，避免把同一天切成训练/验证两部分。"""
    df = df.copy().sort_values("times").reset_index(drop=True)
    df["date_tmp"] = df["times"].dt.date
    dates = np.array(sorted(df["date_tmp"].unique()))

    n_val_days = max(1, int(round(len(dates) * val_ratio)))
    train_dates = set(dates[:-n_val_days])
    val_dates = set(dates[-n_val_days:])

    train_df = df[df["date_tmp"].isin(train_dates)].drop(columns=["date_tmp"]).reset_index(drop=True)
    val_df = df[df["date_tmp"].isin(val_dates)].drop(columns=["date_tmp"]).reset_index(drop=True)
    return train_df, val_df


def build_model(use_ensemble=True):
    """纯 sklearn 模型。"""
    hgb = HistGradientBoostingRegressor(
        loss="squared_error",
        learning_rate=0.035,
        max_iter=700,
        max_leaf_nodes=31,
        l2_regularization=0.03,
        early_stopping=True,
        validation_fraction=0.12,
        n_iter_no_change=50,
        random_state=RANDOM_STATE,
    )

    if not use_ensemble:
        return hgb

    gbr = GradientBoostingRegressor(
        loss="squared_error",
        n_estimators=350,
        learning_rate=0.035,
        max_depth=4,
        min_samples_leaf=20,
        subsample=0.85,
        random_state=RANDOM_STATE,
    )

    etr = ExtraTreesRegressor(
        n_estimators=350,
        max_depth=None,
        min_samples_leaf=3,
        max_features=0.85,
        bootstrap=False,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    return VotingRegressor(
        estimators=[("hgb", hgb), ("gbr", gbr), ("etr", etr)],
        weights=[0.45, 0.25, 0.30],
        n_jobs=None,
    )


# ==================== 策略生成：导出方式仿照 baseline ====================
def optimize_one_day_strategy(prices, min_predicted_profit=0.0):
    """给定一天 96 个预测价格，求最优充放电窗口。"""
    prices = np.asarray(prices, dtype=float)
    power = np.zeros(96, dtype=int)

    if len(prices) != 96:
        return power, 0.0, -1, -1

    cumsum = np.concatenate([[0.0], np.cumsum(prices)])
    window_sum = cumsum[8:] - cumsum[:-8]

    best_profit = -np.inf
    best_tc = -1
    best_td = -1

    for tc in range(0, 81):
        charge_sum = window_sum[tc]
        for td in range(tc + 8, 89):
            discharge_sum = window_sum[td]
            profit = 1000.0 * (discharge_sum - charge_sum)
            if profit > best_profit:
                best_profit = profit
                best_tc = tc
                best_td = td

    if best_profit > min_predicted_profit:
        power[best_tc:best_tc + 8] = -1000
        power[best_td:best_td + 8] = 1000
        return power, float(best_profit), int(best_tc), int(best_td)

    return power, 0.0, -1, -1


def generate_strategy(price_csv, save_path, min_predicted_profit=0.0):
    """
    根据预测实时价格确定充放电策略。
    输入文件：times, A
    输出文件：times, 实时价格, power
    该导出格式与官方 sklearn_baseline.py 保持一致。
    """
    df = pd.read_csv(price_csv)
    df["times"] = pd.to_datetime(df["times"])
    df = df.sort_values("times").reset_index(drop=True)
    df["date"] = df["times"].dt.date

    results = []
    total_pred_profit = 0.0
    trade_days = 0

    for date, group in df.groupby("date", sort=True):
        prices = group[target_col].values
        times = group["times"].values

        n = len(prices)
        if n != 96:
            print(f"警告: {date} 的数据点数量为 {n}, 预期为 96，跳过该日")
            continue

        power, pred_profit, best_tc, best_td = optimize_one_day_strategy(
            prices,
            min_predicted_profit=min_predicted_profit,
        )

        if best_tc >= 0:
            total_pred_profit += pred_profit
            trade_days += 1
            print(f"日期: {date}, 充电开始: {best_tc:2d}, 放电开始: {best_td:2d}, 预期收益: {pred_profit:10.2f}")
        else:
            print(f"日期: {date}, 无交易（预测收益未超过阈值 {min_predicted_profit:.2f}）")

        for t, pwr, price in zip(times, power, prices):
            results.append({
                "times": t,
                "实时价格": price,
                "power": pwr,
            })

    df_result = pd.DataFrame(results)
    df_result.to_csv(save_path, index=False)

    n_days = len(df.groupby("date"))
    avg_profit = total_pred_profit / n_days if n_days > 0 else 0.0

    print(f"\n充放电策略已保存: {save_path}")
    print(f"总天数: {n_days}")
    print(f"交易天数: {trade_days}")
    print(f"预测总收益: {total_pred_profit:.2f}")
    print(f"预测平均日收益: {avg_profit:.2f}")

    return df_result


def make_strategy_df_for_backtest(times, pred_price, min_predicted_profit=0.0):
    """验证集回测用，不写文件。"""
    tmp = pd.DataFrame({"times": pd.to_datetime(times), target_col: pred_price})
    tmp = tmp.sort_values("times").reset_index(drop=True)
    tmp["date"] = tmp["times"].dt.date

    outputs = []
    for date, group in tmp.groupby("date", sort=True):
        if len(group) != 96:
            continue
        power, _, _, _ = optimize_one_day_strategy(
            group[target_col].values,
            min_predicted_profit=min_predicted_profit,
        )
        day_out = pd.DataFrame({
            "times": group["times"].values,
            "power": power,
        })
        outputs.append(day_out)

    if not outputs:
        return pd.DataFrame(columns=["times", "power"])
    return pd.concat(outputs, axis=0).reset_index(drop=True)


def build_threshold_grid(val_times, val_pred):
    """根据验证集每一天的最大预测收益生成阈值候选。"""
    tmp = pd.DataFrame({"times": pd.to_datetime(val_times), target_col: val_pred})
    tmp["date"] = tmp["times"].dt.date

    best_profits = []
    for _, group in tmp.groupby("date", sort=True):
        if len(group) != 96:
            continue
        _, best_profit, _, _ = optimize_one_day_strategy(group[target_col].values, min_predicted_profit=-np.inf)
        best_profits.append(best_profit)

    if len(best_profits) == 0:
        return np.array([0.0])

    best_profits = np.array(best_profits)
    max_profit = max(1.0, float(np.nanmax(best_profits)))
    grid = np.unique(np.concatenate([
        np.array([0.0]),
        np.linspace(0.0, 0.9 * max_profit, 25),
        np.nanpercentile(best_profits, [20, 40, 50, 60, 70, 80, 90]),
    ]))
    return np.sort(np.maximum(grid[np.isfinite(grid)], 0.0))


def backtest_thresholds(val_part, val_pred, threshold_grid):
    """在验证集真实价格上回测不同阈值。"""
    val_truth = val_part[["times", target_col]].copy()
    val_truth["times"] = pd.to_datetime(val_truth["times"])

    records = []
    for th in threshold_grid:
        strategy = make_strategy_df_for_backtest(val_part["times"].values, val_pred, min_predicted_profit=float(th))
        merged = pd.merge(strategy, val_truth, on="times", how="inner")

        if len(merged) == 0:
            records.append({"threshold": float(th), "mean_daily_profit": 0.0, "trade_days": 0, "total_days": 0})
            continue

        merged["date"] = merged["times"].dt.date
        merged["profit"] = merged[target_col] * merged["power"]
        daily_profit = merged.groupby("date")["profit"].sum()
        trade_days = int(merged.groupby("date")["power"].apply(lambda s: np.any(s != 0)).sum())

        records.append({
            "threshold": float(th),
            "mean_daily_profit": float(daily_profit.mean()),
            "trade_days": trade_days,
            "total_days": int(merged["date"].nunique()),
        })

    return pd.DataFrame(records).sort_values("mean_daily_profit", ascending=False).reset_index(drop=True)


# ==================== 主程序 ====================
def main():
    for path in [train_feature_path, train_label_path, test_feature_path]:
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"找不到数据文件: {path}\n"
                "请确认数据目录结构为 data/train 和 data/test。"
            )

    print("=" * 60)
    print("开始运行 Sklearn 安全优化版模型...")
    print("=" * 60)

    # ==================== 1. 数据准备 ====================
    print("\n[1/6] 加载并合并训练数据...")
    df_feat = pd.read_csv(train_feature_path)
    df_label = pd.read_csv(train_label_path)
    df_train_raw = pd.merge(df_feat, df_label, on="times", how="inner")
    df_train_raw["times"] = pd.to_datetime(df_train_raw["times"])
    df_train_raw = df_train_raw.sort_values("times").reset_index(drop=True)
    print(f"  训练特征: {df_feat.shape}, 标签: {df_label.shape}, 合并后: {df_train_raw.shape}")

    # ==================== 2. 特征工程 ====================
    print("\n[2/6] 构建基础特征...")
    df_train_base = build_features(df_train_raw)
    train_part, val_part = split_by_complete_days(df_train_base, val_ratio=0.2)

    # 历史价格画像：验证阶段只能用 train_part 拟合
    profile_for_val = fit_price_profile(train_part, target_col)
    train_part = apply_price_profile(train_part, profile_for_val)
    val_part = apply_price_profile(val_part, profile_for_val)

    all_features = get_model_features()
    print(f"  训练区间样本数: {train_part.shape}, 验证区间样本数: {val_part.shape}")
    print(f"  特征数量: {len(all_features)}")
    print("  特征安全检查: 不包含任何'实际值'列")

    X_train, fill_values = prepare_matrix(train_part, all_features)
    y_train = train_part[target_col].values
    X_val, _ = prepare_matrix(val_part, all_features, fill_values=fill_values)
    y_val = val_part[target_col].values

    # ==================== 3. 模型训练 ====================
    print("\n[3/6] 训练验证模型...")
    model = build_model(use_ensemble=True)
    model.fit(X_train, y_train)
    y_val_pred = model.predict(X_val)

    rmse = np.sqrt(mean_squared_error(y_val, y_val_pred))
    mae = mean_absolute_error(y_val, y_val_pred)
    print(f"  验证集 RMSE: {rmse:.6f}, MAE: {mae:.6f}")

    # ==================== 4. 收益阈值搜索 ====================
    print("\n[4/6] 用验证集真实价格搜索收益阈值...")
    threshold_grid = build_threshold_grid(val_part["times"].values, y_val_pred)
    threshold_result = backtest_thresholds(val_part, y_val_pred, threshold_grid)
    best_threshold = float(threshold_result.iloc[0]["threshold"])
    print("  阈值搜索 Top 10:")
    print(threshold_result.head(10).to_string(index=False))
    print(f"  选择阈值 min_predicted_profit = {best_threshold:.2f}")

    # ==================== 5. 全量重训 ====================
    print("\n[5/6] 用全量训练数据重训最终模型...")
    df_train_full = build_features(df_train_raw)
    profile_full = fit_price_profile(df_train_full, target_col)
    df_train_full = apply_price_profile(df_train_full, profile_full)

    # 不重新自动收集特征，仍然使用显式 all_features
    X_full, full_fill_values = prepare_matrix(df_train_full, all_features)
    y_full = df_train_full[target_col].values

    final_model = clone(model)
    final_model.fit(X_full, y_full)

    # ==================== 6. 测试集推理 + baseline式导出 ====================
    print("\n[6/6] 测试集推理并生成提交策略...")
    df_test = pd.read_csv(test_feature_path)
    df_test["times"] = pd.to_datetime(df_test["times"])
    df_test = df_test.sort_values("times").reset_index(drop=True)
    df_test_full = build_features(df_test)
    df_test_full = apply_price_profile(df_test_full, profile_full)

    X_test, _ = prepare_matrix(df_test_full, all_features, fill_values=full_fill_values)
    y_test_pred = final_model.predict(X_test)

    # 仿照 baseline：先导出 times + A
    df_out = pd.DataFrame({"times": df_test_full["times"], target_col: y_test_pred})
    df_out.to_csv(output_price_path, index=False)
    print(f"  推理结果已保存: {output_price_path}")
    print(f"  预测天数: {len(df_out) // 96} 天")

    # 仿照 baseline：再根据价格文件生成 output.csv
    generate_strategy(output_price_path, output_power_path, min_predicted_profit=best_threshold)

    print("\n" + "=" * 60)
    print("安全优化版运行完成！")
    print(f"提交文件: {output_power_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()
