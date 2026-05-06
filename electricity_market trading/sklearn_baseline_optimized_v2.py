"""
Sklearn 优化版基线：收益导向的电价预测 + 储能策略生成

相对原 sklearn_baseline.py 的主要改动：
1. 保持纯 sklearn，不依赖 LightGBM/XGBoost；
2. 增加供需结构特征、周期时间特征、日内相对特征、历史价格画像特征；
3. 按“完整天”划分训练/验证集，避免验证集被切到半天；
4. 验证集不只看 RMSE/MAE，而是直接回测储能收益；
5. 通过验证集搜索 min_predicted_profit 阈值，降低预测误差导致的错误交易；
6. 最后用全量训练数据重训模型，再对测试集生成 output.csv。
"""

import os
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import (
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    ExtraTreesRegressor,
    VotingRegressor,
)
from sklearn.metrics import mean_absolute_error, mean_squared_error


# ==================== 路径配置 ====================
current_dir = os.path.dirname(os.path.abspath(__file__))
data_dir = os.path.join(current_dir, "data")

train_feature_path = os.path.join(data_dir, "train", "mengxi_boundary_anon_filtered.csv")
train_label_path = os.path.join(data_dir, "train", "mengxi_node_price_selected.csv")
test_feature_path = os.path.join(data_dir, "test", "test_in_feature_ori.csv")

output_dir = os.path.join(current_dir, "output")
os.makedirs(output_dir, exist_ok=True)
output_price_path = os.path.join(output_dir, "sklearn_optimized_price.csv")
output_power_path = os.path.join(output_dir, "output.csv")

# 与测试集对齐：只使用预测值列，不使用测试集中缺失的实际值列
BASE_FEATURE_COLS = [
    "系统负荷预测值",
    "风光总加预测值",
    "联络线预测值",
    "风电预测值",
    "光伏预测值",
    "水电预测值",
    "非市场化机组预测值",
]
TARGET_COL = "A"
RANDOM_STATE = 42


# ==================== 特征工程 ====================
def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """增加基础时间特征和周期编码。"""
    df = df.copy()
    df["times"] = pd.to_datetime(df["times"])

    df["hour"] = df["times"].dt.hour
    df["minute"] = df["times"].dt.minute
    df["dayofweek"] = df["times"].dt.dayofweek
    df["month"] = df["times"].dt.month
    df["day"] = df["times"].dt.day
    df["is_weekend"] = (df["dayofweek"] >= 5).astype(int)

    # 15分钟分辨率下的日内槽位：0~95
    df["slot"] = df["hour"] * 4 + (df["minute"] // 15)

    # 周期编码比 hour/month 这类离散整数更平滑
    df["slot_sin"] = np.sin(2 * np.pi * df["slot"] / 96)
    df["slot_cos"] = np.cos(2 * np.pi * df["slot"] / 96)
    df["dow_sin"] = np.sin(2 * np.pi * df["dayofweek"] / 7)
    df["dow_cos"] = np.cos(2 * np.pi * df["dayofweek"] / 7)
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)

    return df


def add_power_system_features(df: pd.DataFrame) -> pd.DataFrame:
    """增加电力系统供需结构特征。"""
    df = df.copy()

    eps = 1e-6
    load = df["系统负荷预测值"]
    wind_solar = df["风光总加预测值"]
    tie = df["联络线预测值"]
    wind = df["风电预测值"]
    pv = df["光伏预测值"]
    hydro = df["水电预测值"]
    non_market = df["非市场化机组预测值"]

    # 净负荷：电价通常对“负荷 - 新能源”更敏感
    df["net_load_pred"] = load - wind_solar

    # 简化供给侧合计。联络线正负方向可能有业务含义差异，先作为线性供给项纳入。
    df["supply_pred"] = wind + pv + hydro + non_market + tie
    df["supply_demand_gap"] = load - df["supply_pred"]

    # 新能源渗透率与结构
    df["renewable_ratio"] = wind_solar / (np.abs(load) + eps)
    df["wind_ratio_in_renewable"] = wind / (np.abs(wind_solar) + eps)
    df["pv_ratio_in_renewable"] = pv / (np.abs(wind_solar) + eps)

    # 各类资源相对负荷规模
    df["tie_load_ratio"] = tie / (np.abs(load) + eps)
    df["hydro_load_ratio"] = hydro / (np.abs(load) + eps)
    df["non_market_load_ratio"] = non_market / (np.abs(load) + eps)

    # 风光总加与风电+光伏之间的一致性偏差
    df["wind_pv_consistency_gap"] = wind_solar - wind - pv

    return df


def add_intraday_context_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    增加日内上下文特征。
    注意：这里使用的是 D+1 已知的边界条件预测曲线，不使用未来真实价格，因此适合日前策略。
    """
    df = df.copy()
    df["date"] = df["times"].dt.date

    context_cols = [
        "系统负荷预测值",
        "风光总加预测值",
        "风电预测值",
        "光伏预测值",
        "net_load_pred",
        "supply_demand_gap",
    ]

    for col in context_cols:
        daily_mean = df.groupby("date")[col].transform("mean")
        daily_std = df.groupby("date")[col].transform("std").replace(0, np.nan)
        daily_min = df.groupby("date")[col].transform("min")
        daily_max = df.groupby("date")[col].transform("max")

        df[f"{col}_daily_mean"] = daily_mean
        df[f"{col}_daily_z"] = (df[col] - daily_mean) / (daily_std + 1e-6)
        df[f"{col}_daily_range_pos"] = (df[col] - daily_min) / (daily_max - daily_min + 1e-6)

        # 日内 ramp：预测曲线的变化速度
        df[f"{col}_diff1"] = df.groupby("date")[col].diff().fillna(0)
        df[f"{col}_diff4"] = df.groupby("date")[col].diff(4).fillna(0)

    return df.drop(columns=["date"])


def fit_price_profile(df: pd.DataFrame, target_col: str = TARGET_COL) -> dict:
    """
    从训练集拟合历史价格画像。
    这是 target encoding 类型特征，所以验证阶段只能用训练子集拟合，避免泄漏。
    """
    df = df.copy()
    profile = {
        "global_median": float(df[target_col].median()),
        "slot_median": df.groupby("slot")[target_col].median().to_dict(),
        "dow_slot_median": df.groupby(["dayofweek", "slot"])[target_col].median().to_dict(),
        "month_slot_median": df.groupby(["month", "slot"])[target_col].median().to_dict(),
    }
    return profile


def apply_price_profile(df: pd.DataFrame, profile: dict) -> pd.DataFrame:
    """把历史价格画像映射到训练/验证/测试样本。"""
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


def build_base_features(df: pd.DataFrame) -> pd.DataFrame:
    """不包含 target encoding 的基础特征工程。"""
    df = add_time_features(df)
    df = add_power_system_features(df)
    df = add_intraday_context_features(df)
    return df


def make_feature_list(df: pd.DataFrame, target_col: str = TARGET_COL) -> list:
    """
    自动收集可用于建模的数值特征列。

    关键约束：测试集不提供边界条件的“实际值”列，
    因此训练阶段也必须排除所有实际值列，否则最终推理会 KeyError，
    同时也会形成不符合日前预测场景的信息泄漏。
    """
    excluded = {"times", target_col}
    forbidden_keywords = ["实际值"]

    feature_list = []

    for col in df.columns:
        if col in excluded:
            continue

        if any(keyword in col for keyword in forbidden_keywords):
            continue

        if pd.api.types.is_numeric_dtype(df[col]):
            feature_list.append(col)

    return feature_list


def prepare_matrix(df: pd.DataFrame, features: list, fill_values: pd.Series = None):
    """生成模型矩阵，并处理 inf/nan。"""
    X = df[features].replace([np.inf, -np.inf], np.nan)
    if fill_values is None:
        fill_values = X.median(numeric_only=True).fillna(0)
    X = X.fillna(fill_values)
    return X.values, fill_values


# ==================== 模型与验证 ====================
def split_by_complete_days(df: pd.DataFrame, val_ratio: float = 0.2):
    """按完整日期切分训练集和验证集，避免把同一天切碎。"""
    df = df.copy().sort_values("times").reset_index(drop=True)
    df["date"] = df["times"].dt.date
    dates = np.array(sorted(df["date"].unique()))

    n_val_days = max(1, int(round(len(dates) * val_ratio)))
    train_dates = set(dates[:-n_val_days])
    val_dates = set(dates[-n_val_days:])

    train_df = df[df["date"].isin(train_dates)].drop(columns=["date"]).reset_index(drop=True)
    val_df = df[df["date"].isin(val_dates)].drop(columns=["date"]).reset_index(drop=True)
    return train_df, val_df


def build_model(use_ensemble: bool = True):
    """构建纯 sklearn 模型。默认使用轻量 Voting 集成。"""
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


# ==================== 收益导向策略 ====================
def optimize_one_day_strategy(
    prices: np.ndarray,
    min_predicted_profit: float = 0.0,
):
    """给定一天 96 个预测价格，求满足约束的最优充放电策略。"""
    prices = np.asarray(prices, dtype=float)
    n = len(prices)
    power = np.zeros(n, dtype=int)

    if n != 96:
        return power, 0.0, -1, -1

    # 长度为 8 的窗口价格和
    cumsum = np.concatenate([[0.0], np.cumsum(prices)])
    window_sum = cumsum[8:] - cumsum[:-8]

    best_profit = -np.inf
    best_tc = -1
    best_td = -1

    for tc in range(0, 81):
        charge_sum = window_sum[tc]
        for td in range(tc + 8, 89):
            discharge_sum = window_sum[td]
            pred_profit = 1000.0 * (discharge_sum - charge_sum)

            if pred_profit > best_profit:
                best_profit = pred_profit
                best_tc = tc
                best_td = td

    if best_profit > min_predicted_profit:
        power[best_tc: best_tc + 8] = -1000
        power[best_td: best_td + 8] = 1000
    else:
        best_profit = 0.0
        best_tc = -1
        best_td = -1

    return power, float(best_profit), int(best_tc), int(best_td)


def make_strategy_from_prediction_df(
    df_pred: pd.DataFrame,
    price_col: str = "pred_price",
    min_predicted_profit: float = 0.0,
    verbose: bool = False,
) -> pd.DataFrame:
    """根据预测价格 DataFrame 生成策略 DataFrame。"""
    df = df_pred.copy()
    df["times"] = pd.to_datetime(df["times"])
    df = df.sort_values("times").reset_index(drop=True)
    df["date"] = df["times"].dt.date

    results = []
    pred_profit_records = []

    for date, group in df.groupby("date", sort=True):
        group = group.sort_values("times").reset_index(drop=True)
        prices = group[price_col].to_numpy(dtype=float)

        if len(group) != 96:
            print(f"警告: {date} 的数据点数量为 {len(group)}，不是 96，跳过该日。")
            continue

        power, pred_profit, tc, td = optimize_one_day_strategy(
            prices,
            min_predicted_profit=min_predicted_profit,
        )

        if verbose:
            if tc >= 0:
                print(f"日期: {date}, 充电开始: {tc:2d}, 放电开始: {td:2d}, 预测收益: {pred_profit:10.2f}")
            else:
                print(f"日期: {date}, 无交易")

        pred_profit_records.append(pred_profit)

        day_out = pd.DataFrame({
            "times": group["times"].values,
            "实时价格": prices,
            "power": power,
        })
        results.append(day_out)

    if not results:
        return pd.DataFrame(columns=["times", "实时价格", "power"])

    return pd.concat(results, axis=0).reset_index(drop=True)


def backtest_strategy(
    val_df: pd.DataFrame,
    pred_price: np.ndarray,
    threshold_grid: np.ndarray,
    target_col: str = TARGET_COL,
) -> pd.DataFrame:
    """在验证集上按真实价格回测不同交易阈值的平均日收益。"""
    tmp = val_df[["times", target_col]].copy()
    tmp["pred_price"] = pred_price
    tmp["times"] = pd.to_datetime(tmp["times"])

    records = []
    for threshold in threshold_grid:
        strategy = make_strategy_from_prediction_df(
            tmp[["times", "pred_price"]],
            price_col="pred_price",
            min_predicted_profit=float(threshold),
            verbose=False,
        )

        merged = pd.merge(strategy[["times", "power"]], tmp[["times", target_col]], on="times", how="inner")
        merged["date"] = merged["times"].dt.date
        merged["profit"] = merged[target_col] * merged["power"]

        if len(merged) == 0:
            mean_daily_profit = 0.0
            trade_days = 0
            total_days = 0
        else:
            daily_profit = merged.groupby("date")["profit"].sum()
            mean_daily_profit = float(daily_profit.mean())
            trade_days = int(merged.groupby("date")["power"].apply(lambda s: np.any(s != 0)).sum())
            total_days = int(merged["date"].nunique())

        records.append({
            "threshold": float(threshold),
            "mean_daily_profit": mean_daily_profit,
            "trade_days": trade_days,
            "total_days": total_days,
        })

    result = pd.DataFrame(records).sort_values("mean_daily_profit", ascending=False).reset_index(drop=True)
    return result


def build_threshold_grid(val_pred: np.ndarray) -> np.ndarray:
    """根据验证集预测价格自动生成候选交易阈值。"""
    tmp = pd.DataFrame({
        "times": pd.date_range("2024-01-01", periods=len(val_pred), freq="15min"),
        "pred_price": val_pred,
    })

    best_profits = []
    tmp["date"] = tmp["times"].dt.date
    for _, group in tmp.groupby("date"):
        if len(group) != 96:
            continue
        _, best_profit, _, _ = optimize_one_day_strategy(group["pred_price"].values, min_predicted_profit=-np.inf)
        best_profits.append(best_profit)

    if len(best_profits) == 0:
        return np.array([0.0])

    best_profits = np.array(best_profits)
    max_profit = max(1.0, float(np.nanmax(best_profits)))

    grid = np.unique(np.concatenate([
        np.array([0.0]),
        np.linspace(0, max_profit * 0.9, 25),
        np.nanpercentile(best_profits, [25, 40, 50, 60, 70, 80, 90]),
    ]))
    grid = grid[np.isfinite(grid)]
    grid = np.maximum(grid, 0.0)
    return np.sort(grid)


# ==================== 主程序 ====================
def main():
    for path in [train_feature_path, train_label_path, test_feature_path]:
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"找不到数据文件: {path}\n"
                "请确认 data/train 和 data/test 目录结构与 baseline 保持一致。"
            )

    print("=" * 70)
    print("开始运行 Sklearn 优化版：预测模型 + 收益阈值回测 + 策略生成")
    print("=" * 70)

    print("\n[1/6] 加载并合并训练数据...")
    df_feat = pd.read_csv(train_feature_path)
    df_label = pd.read_csv(train_label_path)
    df_train_raw = pd.merge(df_feat, df_label, on="times", how="inner")
    df_train_raw["times"] = pd.to_datetime(df_train_raw["times"])
    df_train_raw = df_train_raw.sort_values("times").reset_index(drop=True)
    print(f"  训练特征: {df_feat.shape}, 标签: {df_label.shape}, 合并后: {df_train_raw.shape}")

    print("\n[2/6] 构建基础特征...")
    df_train_base = build_base_features(df_train_raw)
    train_part, val_part = split_by_complete_days(df_train_base, val_ratio=0.2)
    print(f"  训练区间样本数: {train_part.shape}, 验证区间样本数: {val_part.shape}")

    # 验证阶段：历史价格画像只能用 train_part 拟合，避免 target leakage
    profile_for_val = fit_price_profile(train_part, TARGET_COL)
    train_part = apply_price_profile(train_part, profile_for_val)
    val_part = apply_price_profile(val_part, profile_for_val)

    features = make_feature_list(train_part, TARGET_COL)
    print(f"  特征数量: {len(features)}")

    X_train, fill_values = prepare_matrix(train_part, features)
    y_train = train_part[TARGET_COL].values
    X_val, _ = prepare_matrix(val_part, features, fill_values=fill_values)
    y_val = val_part[TARGET_COL].values

    print("\n[3/6] 训练验证模型...")
    model = build_model(use_ensemble=True)
    model.fit(X_train, y_train)
    y_val_pred = model.predict(X_val)

    rmse = np.sqrt(mean_squared_error(y_val, y_val_pred))
    mae = mean_absolute_error(y_val, y_val_pred)
    print(f"  验证集 RMSE: {rmse:.6f}, MAE: {mae:.6f}")

    print("\n[4/6] 用验证集真实价格搜索收益阈值...")
    threshold_grid = build_threshold_grid(y_val_pred)
    threshold_result = backtest_strategy(val_part, y_val_pred, threshold_grid, TARGET_COL)
    best_threshold = float(threshold_result.iloc[0]["threshold"])
    print("  阈值搜索 Top 10:")
    print(threshold_result.head(10).to_string(index=False))
    print(f"  选择阈值 min_predicted_profit = {best_threshold:.2f}")

    print("\n[5/6] 用全量训练数据重训最终模型...")
    df_train_full = build_base_features(df_train_raw)
    profile_full = fit_price_profile(df_train_full, TARGET_COL)
    df_train_full = apply_price_profile(df_train_full, profile_full)

    final_features = make_feature_list(df_train_full, TARGET_COL)
    X_full, full_fill_values = prepare_matrix(df_train_full, final_features)
    y_full = df_train_full[TARGET_COL].values

    final_model = clone(model)
    final_model.fit(X_full, y_full)

    print("\n[6/6] 测试集推理并生成提交策略...")
    df_test = pd.read_csv(test_feature_path)
    df_test["times"] = pd.to_datetime(df_test["times"])
    df_test = df_test.sort_values("times").reset_index(drop=True)
    df_test_base = build_base_features(df_test)
    df_test_full = apply_price_profile(df_test_base, profile_full)

    # 如果训练和测试列有轻微差异，只取最终训练特征列
    X_test, _ = prepare_matrix(df_test_full, final_features, fill_values=full_fill_values)
    test_pred = final_model.predict(X_test)

    df_price_out = pd.DataFrame({
        "times": df_test_full["times"].values,
        TARGET_COL: test_pred,
    })
    df_price_out.to_csv(output_price_path, index=False, encoding="utf-8-sig")
    print(f"  预测价格已保存: {output_price_path}, shape={df_price_out.shape}")

    df_strategy = make_strategy_from_prediction_df(
        df_pred=pd.DataFrame({"times": df_test_full["times"].values, "pred_price": test_pred}),
        price_col="pred_price",
        min_predicted_profit=best_threshold,
        verbose=True,
    )
    df_strategy.to_csv(output_power_path, index=False, encoding="utf-8-sig")

    n_days = df_strategy["times"].dt.date.nunique() if len(df_strategy) else 0
    trade_days = int(df_strategy.groupby(df_strategy["times"].dt.date)["power"].apply(lambda s: np.any(s != 0)).sum()) if len(df_strategy) else 0

    print("\n" + "=" * 70)
    print("优化版运行完成")
    print(f"提交文件: {output_power_path}")
    print(f"测试天数: {n_days}, 交易天数: {trade_days}")
    print("=" * 70)


if __name__ == "__main__":
    main()
