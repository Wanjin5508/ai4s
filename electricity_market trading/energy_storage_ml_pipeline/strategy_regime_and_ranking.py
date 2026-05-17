"""
strategy_regime_and_ranking.py
================================
两个可直接插入现有管线的策略改进模块：

改进A：市场状态（Regime）感知策略
  - 用日内供需特征判断当天价格形态（双峰/单晚峰/平坦）
  - 在对应形态的小搜索空间内找最优窗口
  - 减少预测误差对窗口选择的干扰

改进B：价格排名策略（最鲁棒）
  - 不用预测的绝对价格，用预测的「日内相对排名」
  - 充电窗口 = 预测排名最低的时段
  - 放电窗口 = 预测排名最高的时段
  - 对绝对价格的系统性偏差完全免疫

改进C：置信度过滤（稳健性保护）
  - 用历史同类天的收益分布估计当天收益的置信区间
  - 只在"期望收益足够高"且"亏损概率足够低"时交易
  
接入方式：
  替换 optimize_one_day_strategy() 的调用处，
  传入相同的输入，得到相同格式的 power 数组输出。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import Optional


POINTS_PER_DAY  = 96
WINDOW_SIZE     = 8
POWER_ABS       = 1000


# ════════════════════════════════════════════════════════════════
# 基础工具
# ════════════════════════════════════════════════════════════════

def window_sums(prices: np.ndarray, window: int = WINDOW_SIZE) -> np.ndarray:
    """返回所有合法起点的连续 window 个点之和。shape=(96,)"""
    cs = np.concatenate([[0.0], np.cumsum(prices)])
    return cs[window:] - cs[:-window]   # shape = (96 - window + 1,) = (89,)


def make_power_array(tc: int, td: int,
                     window: int = WINDOW_SIZE,
                     power: int = POWER_ABS) -> np.ndarray:
    arr = np.zeros(POINTS_PER_DAY, dtype=int)
    arr[tc: tc + window] = -power
    arr[td: td + window] =  power
    return arr


def best_pair_in_candidates(
    ws_pred: np.ndarray,
    charge_slots: list[int],
    discharge_slots: list[int],
) -> tuple[int, int, float]:
    """
    在给定的充电/放电候选起点集合内，用预测 window_sums 找最优(tc,td)。
    返回 (tc, td, pred_profit)。
    """
    best_profit = -np.inf
    best_tc, best_td = -1, -1
    for tc in charge_slots:
        if tc > 80:
            continue
        for td in discharge_slots:
            if td < tc + WINDOW_SIZE or td > 88:
                continue
            profit = POWER_ABS * (ws_pred[td] - ws_pred[tc])
            if profit > best_profit:
                best_profit = profit
                best_tc, best_td = tc, td
    return best_tc, best_td, best_profit


# ════════════════════════════════════════════════════════════════
# 改进A：市场状态感知策略
# ════════════════════════════════════════════════════════════════

@dataclass
class DayRegime:
    name: str
    charge_slots:    list[int]   # 合法充电起点候选
    discharge_slots: list[int]   # 合法放电起点候选
    description: str


# 蒙西电力市场四种典型日内形态
REGIME_DOUBLE_PEAK = DayRegime(
    name="double_peak",
    charge_slots    = list(range(0, 25)) + list(range(40, 57)),
    discharge_slots = list(range(32, 44)) + list(range(68, 81)),
    description     = "双峰日：夜间+午间为谷，早峰+晚峰为高",
)

REGIME_EVENING_ONLY = DayRegime(
    name="evening_only",
    charge_slots    = list(range(0, 57)),
    discharge_slots = list(range(68, 81)),
    description     = "单晚峰日：只有晚高峰，充电可选夜间或午间",
)

REGIME_MORNING_ONLY = DayRegime(
    name="morning_only",
    charge_slots    = list(range(0, 25)),
    discharge_slots = list(range(32, 44)),
    description     = "单早峰日：只有早高峰，夜间充→早峰放",
)

REGIME_FLAT = DayRegime(
    name="flat",
    charge_slots    = list(range(0, 81)),
    discharge_slots = list(range(WINDOW_SIZE, 89)),
    description     = "平坦日：无明显峰谷，全范围搜索（不确定性高）",
)

ALL_REGIMES = [
    REGIME_DOUBLE_PEAK,
    REGIME_EVENING_ONLY,
    REGIME_MORNING_ONLY,
    REGIME_FLAT,
]


def classify_regime(
    pred_prices: np.ndarray,
    boundary_features: Optional[dict] = None,
) -> DayRegime:
    """
    根据预测价格的日内分布特征判断当天的市场状态。

    Parameters
    ----------
    pred_prices : np.ndarray, shape (96,)
        预测的 96 个 slot 电价。
    boundary_features : dict, optional
        包含供需边界条件特征，例如：
        {"wind_ratio": 0.4, "pv_ratio": 0.3, "net_load": 15000}
        若提供，可以改善对极端天气日的识别。

    Returns
    -------
    DayRegime
    """
    p = np.asarray(pred_prices, dtype=float)

    # 分时段均价（用滑动均值平滑减少噪声）
    smooth = np.convolve(p, np.ones(8)/8, mode='same')

    night_mean   = smooth[0:24].mean()    # 00:00~06:00
    morning_mean = smooth[28:44].mean()   # 07:00~11:00  早峰
    noon_mean    = smooth[44:64].mean()   # 11:00~16:00  午间（光伏峰）
    evening_mean = smooth[68:84].mean()   # 17:00~21:00  晚峰

    # 用各时段相对差异判断形态
    morning_premium = (morning_mean - night_mean) / (abs(night_mean) + 1e-3)
    evening_premium = (evening_mean - noon_mean)  / (abs(noon_mean)  + 1e-3)
    noon_valley     = (night_mean - noon_mean)    / (abs(night_mean) + 1e-3)

    # 如果有供需特征，可以进一步修正
    # 高风速 + 高光伏 → 更倾向于 double_peak
    # 阴天 + 低风速 → 更倾向于 flat 或 evening_only
    confidence_boost = 0.0
    if boundary_features:
        wind_ratio = boundary_features.get("wind_ratio", 0.3)
        pv_ratio   = boundary_features.get("pv_ratio",   0.2)
        confidence_boost = wind_ratio * 0.1 + pv_ratio * 0.05

    THRESHOLD = 0.05 + confidence_boost

    has_morning_peak = morning_premium > THRESHOLD
    has_evening_peak = evening_premium > THRESHOLD
    has_noon_valley  = noon_valley     > THRESHOLD

    if has_morning_peak and has_evening_peak:
        return REGIME_DOUBLE_PEAK
    elif has_evening_peak and not has_morning_peak:
        return REGIME_EVENING_ONLY
    elif has_morning_peak and not has_evening_peak:
        return REGIME_MORNING_ONLY
    else:
        return REGIME_FLAT


def optimize_regime_aware(
    pred_prices: np.ndarray,
    min_pred_profit: float = 0.0,
    boundary_features: Optional[dict] = None,
) -> tuple[np.ndarray, float, int, int]:
    """
    市场状态感知的最优窗口选择。
    接口与 optimize_one_day_strategy() 完全相同。

    Parameters
    ----------
    pred_prices : np.ndarray, shape (96,)
    min_pred_profit : float
        低于此预测收益则不交易。
    boundary_features : dict, optional
        供需特征，用于辅助 Regime 判断。

    Returns
    -------
    power : np.ndarray, shape (96,)
    pred_profit : float
    tc : int  （-1 表示不交易）
    td : int
    """
    pred_prices = np.asarray(pred_prices, dtype=float)
    zero = np.zeros(POINTS_PER_DAY, dtype=int)

    if len(pred_prices) != POINTS_PER_DAY:
        return zero, 0.0, -1, -1

    regime = classify_regime(pred_prices, boundary_features)
    ws_pred = window_sums(pred_prices)

    tc, td, pred_profit = best_pair_in_candidates(
        ws_pred,
        regime.charge_slots,
        regime.discharge_slots,
    )

    # 如果在 regime 限制的搜索空间内找不到正收益，尝试全范围兜底
    if pred_profit <= min_pred_profit or tc < 0:
        # 全范围搜索
        tc_full, td_full, profit_full = best_pair_in_candidates(
            ws_pred,
            list(range(0, 81)),
            list(range(WINDOW_SIZE, 89)),
        )
        if profit_full > min_pred_profit and tc_full >= 0:
            return make_power_array(tc_full, td_full), profit_full, tc_full, td_full
        return zero, 0.0, -1, -1

    return make_power_array(tc, td), pred_profit, tc, td


# ════════════════════════════════════════════════════════════════
# 改进B：价格排名策略（最鲁棒）
# ════════════════════════════════════════════════════════════════

def optimize_ranking_based(
    pred_prices: np.ndarray,
    min_pred_profit: float = 0.0,
    charge_percentile: float = 0.25,
    discharge_percentile: float = 0.75,
    fallback_to_full: bool = True,
) -> tuple[np.ndarray, float, int, int]:
    """
    基于日内排名的窗口选择策略。

    核心思路：
        不依赖预测的绝对价格，只依赖「哪个时段比其他时段便宜/贵」。
        这是一个分位数排序问题，比绝对值预测容易得多，
        且对系统性偏差（如模型总体高估或低估）完全免疫。

    Parameters
    ----------
    pred_prices : np.ndarray, shape (96,)
    min_pred_profit : float
    charge_percentile : float
        充电窗口的价格分位数上限（默认0.25：在最低25%价格段充电）。
    discharge_percentile : float
        放电窗口的价格分位数下限（默认0.75：在最高25%价格段放电）。
    fallback_to_full : bool
        如果分位数约束下找不到合法(tc,td)，是否回退到全范围搜索。
    """
    pred = np.asarray(pred_prices, dtype=float)
    zero = np.zeros(POINTS_PER_DAY, dtype=int)

    if len(pred) != POINTS_PER_DAY:
        return zero, 0.0, -1, -1

    ws = window_sums(pred)

    # 用窗口均值的分位数确定充放电候选区间
    all_window_means = ws / WINDOW_SIZE  # shape (89,)

    low_thresh  = np.quantile(all_window_means, charge_percentile)
    high_thresh = np.quantile(all_window_means, discharge_percentile)

    # 充电候选：窗口均值在低分位以下
    charge_slots = [tc for tc in range(0, 81)
                    if all_window_means[tc] <= low_thresh]

    # 放电候选：窗口均值在高分位以上
    discharge_slots = [td for td in range(WINDOW_SIZE, 89)
                       if all_window_means[td] >= high_thresh]

    if charge_slots and discharge_slots:
        tc, td, pred_profit = best_pair_in_candidates(ws, charge_slots, discharge_slots)
        if pred_profit > min_pred_profit and tc >= 0:
            return make_power_array(tc, td), pred_profit, tc, td

    # 回退：全范围搜索
    if fallback_to_full:
        tc, td, pred_profit = best_pair_in_candidates(
            ws, list(range(0, 81)), list(range(WINDOW_SIZE, 89))
        )
        if pred_profit > min_pred_profit and tc >= 0:
            return make_power_array(tc, td), pred_profit, tc, td

    return zero, 0.0, -1, -1


# ════════════════════════════════════════════════════════════════
# 改进C：置信度过滤
# ════════════════════════════════════════════════════════════════

class ConfidenceFilter:
    """
    基于历史同类天收益分布的置信度过滤器。

    使用方式：
        1. 在训练集上 fit，学习各类天的收益分布；
        2. 推理时调用 should_trade()，判断今天是否应该交易；
        3. 只在 should_trade()==True 时执行套利操作。

    核心假设：
        同样的「天气类型 × 月份」组合，历史上的收益分布
        可以预测未来类似天的收益水平。
    """

    def __init__(
        self,
        min_expected_profit: float = 2000.0,
        max_loss_probability: float = 0.20,
        min_samples_for_decision: int = 5,
    ):
        self.min_expected_profit    = min_expected_profit
        self.max_loss_probability   = max_loss_probability
        self.min_samples            = min_samples_for_decision
        self.profit_by_key: dict[str, list[float]] = {}

    def _get_key(self, month: int, regime_name: str) -> str:
        return f"{month:02d}_{regime_name}"

    def fit(
        self,
        dates: list,
        pred_prices_list: list[np.ndarray],
        true_profits: list[float],
        months: list[int],
        boundary_features_list: Optional[list[dict]] = None,
    ) -> "ConfidenceFilter":
        """
        在训练集上记录每类天的真实收益。

        Parameters
        ----------
        dates : list of date
        pred_prices_list : list of np.ndarray shape (96,)
        true_profits : list of float  每天的实际套利收益
        months : list of int
        boundary_features_list : optional
        """
        for i, (pred, profit, month) in enumerate(
            zip(pred_prices_list, true_profits, months)
        ):
            bf = boundary_features_list[i] if boundary_features_list else None
            regime = classify_regime(pred, bf)
            key = self._get_key(month, regime.name)
            self.profit_by_key.setdefault(key, []).append(float(profit))

        return self

    def should_trade(
        self,
        pred_prices: np.ndarray,
        month: int,
        boundary_features: Optional[dict] = None,
    ) -> tuple[bool, float, float]:
        """
        判断今天是否应该交易。

        Returns
        -------
        should : bool
        expected_profit : float  历史同类天的期望收益
        loss_prob : float        历史同类天亏损的概率
        """
        regime = classify_regime(pred_prices, boundary_features)
        key    = self._get_key(month, regime.name)
        profits = self.profit_by_key.get(key, [])

        if len(profits) < self.min_samples:
            # 数据不足，默认交易（保守地信任模型）
            return True, float("nan"), float("nan")

        arr = np.array(profits)
        expected = float(arr.mean())
        loss_prob = float((arr < 0).mean())

        should = (
            expected >= self.min_expected_profit
            and loss_prob <= self.max_loss_probability
        )
        return should, expected, loss_prob


# ════════════════════════════════════════════════════════════════
# 组合策略：Regime + Ranking + Confidence
# ════════════════════════════════════════════════════════════════

def optimize_combined(
    pred_prices: np.ndarray,
    month: int,
    min_pred_profit: float = 0.0,
    confidence_filter: Optional[ConfidenceFilter] = None,
    boundary_features: Optional[dict] = None,
    use_ranking: bool = True,
) -> tuple[np.ndarray, float, int, int]:
    """
    组合策略入口，替换现有管线中的 optimize_one_day_strategy()。

    决策流程：
      1. 置信度过滤（若提供 confidence_filter）
         → 低置信度天：不交易
      2. Regime 感知（缩小搜索空间）
      3. Ranking 策略（用排名确定充放电区间）
         → 兜底：全范围搜索

    接口与 optimize_one_day_strategy() 完全相同，可直接替换。
    """
    pred = np.asarray(pred_prices, dtype=float)
    zero = np.zeros(POINTS_PER_DAY, dtype=int)

    if len(pred) != POINTS_PER_DAY:
        return zero, 0.0, -1, -1

    # Step 1：置信度过滤
    if confidence_filter is not None:
        should, exp_profit, loss_prob = confidence_filter.should_trade(
            pred, month, boundary_features
        )
        if not should:
            return zero, 0.0, -1, -1

    # Step 2：Regime 分类
    regime = classify_regime(pred, boundary_features)

    # Step 3：选窗口
    ws = window_sums(pred)

    if use_ranking:
        # 在 Regime 候选集内，用排名确定精确的充放电槽
        regime_slots = set(regime.charge_slots) | set(regime.discharge_slots)
        regime_window_means = {
            s: ws[s] / WINDOW_SIZE
            for s in regime_slots
            if s <= 88
        }
        if regime_window_means:
            values = list(regime_window_means.values())
            low_thresh  = np.quantile(values, 0.3)
            high_thresh = np.quantile(values, 0.7)
            charge_in_regime    = [s for s in regime.charge_slots
                                   if s <= 80 and regime_window_means.get(s, 999) <= low_thresh]
            discharge_in_regime = [s for s in regime.discharge_slots
                                   if s >= WINDOW_SIZE and s <= 88
                                   and regime_window_means.get(s, -999) >= high_thresh]
            if not charge_in_regime:
                charge_in_regime = regime.charge_slots
            if not discharge_in_regime:
                discharge_in_regime = regime.discharge_slots
        else:
            charge_in_regime    = regime.charge_slots
            discharge_in_regime = regime.discharge_slots
    else:
        charge_in_regime    = regime.charge_slots
        discharge_in_regime = regime.discharge_slots

    # 在最终候选集内找最优
    tc, td, pred_profit = best_pair_in_candidates(
        ws, charge_in_regime, discharge_in_regime
    )

    # 兜底：若 regime 内没有合法对，退到全范围
    if tc < 0 or pred_profit <= min_pred_profit:
        tc, td, pred_profit = best_pair_in_candidates(
            ws, list(range(0, 81)), list(range(WINDOW_SIZE, 89))
        )

    if pred_profit <= min_pred_profit or tc < 0:
        return zero, 0.0, -1, -1

    return make_power_array(tc, td), pred_profit, tc, td


# ════════════════════════════════════════════════════════════════
# 与现有 run_profit_v3_1 脚本的接入方式
# ════════════════════════════════════════════════════════════════

INTEGRATION_NOTE = """
在 run_profit_v3_1_hybrid_rerank_nwp_fixed.py 中，
找到所有调用 optimize_one_day_strategy() 的地方，替换为：

  # 旧代码：
  power, _, _, _ = optimize_one_day_strategy(
      g["pred"].values,
      min_predicted_profit=float(th),
      ...
  )
  
  # 新代码（改进A+B+C 组合）：
  from strategy_regime_and_ranking import optimize_combined
  
  boundary_feat = {
      "wind_ratio":  g["renewable_ratio"].mean() if "renewable_ratio" in g else 0.3,
      "pv_ratio":    g["光伏预测值"].mean() / (g["系统负荷预测值"].mean() + 1e-6)
                     if "光伏预测值" in g else 0.2,
  }
  month = pd.to_datetime(g[datetime_col].iloc[0]).month
  
  power, _, _, _ = optimize_combined(
      g["pred"].values,
      month=month,
      min_pred_profit=float(th),
      confidence_filter=confidence_filter,  # 训练集拟合后的 filter，可以为 None
      boundary_features=boundary_feat,
      use_ranking=True,
  )

对于 make_submission_from_pred() 和 backtest_thresholds() 里的调用，
同样替换即可。接口完全向后兼容。
"""


# ════════════════════════════════════════════════════════════════
# 自测
# ════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    np.random.seed(42)

    # 生成典型双峰日价格
    t = np.arange(96)
    true_p = (300
              + 150 * np.exp(-((t - 36)**2) / (2 * 8**2))
              + 200 * np.exp(-((t - 76)**2) / (2 * 10**2))
              - 100 * np.exp(-((t - 4)**2)  / (2 * 8**2))
              - 80  * np.exp(-((t - 52)**2) / (2 * 10**2))
              + np.random.normal(0, 20, 96))

    pred_p = true_p + np.random.normal(0, 45, 96)

    print("=" * 55)
    print("策略自测（双峰日）")
    print("=" * 55)

    # Oracle
    ws_t = window_sums(true_p)
    oracle = max(POWER_ABS * (ws_t[td] - ws_t[tc])
                 for tc in range(0, 81)
                 for td in range(tc + WINDOW_SIZE, 89))
    print(f"Oracle 上界：{oracle:.0f}")

    # 当前策略
    ws_p = window_sums(pred_p)
    best_p = -np.inf
    btc, btd = -1, -1
    for tc in range(0, 81):
        for td in range(tc + WINDOW_SIZE, 89):
            p = POWER_ABS * (ws_p[td] - ws_p[tc])
            if p > best_p:
                best_p, btc, btd = p, tc, td
    actual_current = POWER_ABS * (ws_t[btd] - ws_t[btc]) if btc >= 0 else 0
    print(f"当前策略（全搜索）：{actual_current:.0f}  (tc={btc}, td={btd})")

    # 改进A：Regime 感知
    regime = classify_regime(pred_p)
    print(f"\n识别到的市场状态：{regime.name}（{regime.description}）")
    print(f"  充电候选数：{len(regime.charge_slots)}")
    print(f"  放电候选数：{len(regime.discharge_slots)}")
    print(f"  搜索空间缩小：{3321} → "
          f"{len(regime.charge_slots)*len(regime.discharge_slots)} 对")

    _, _, tc_r, td_r = optimize_regime_aware(pred_p, min_pred_profit=0)
    if tc_r >= 0:
        actual_regime = POWER_ABS * (ws_t[td_r] - ws_t[tc_r])
        print(f"Regime 策略实际收益：{actual_regime:.0f}  (tc={tc_r}, td={td_r})")

    # 改进B：Ranking
    _, _, tc_k, td_k = optimize_ranking_based(pred_p, min_pred_profit=0)
    if tc_k >= 0:
        actual_rank = POWER_ABS * (ws_t[td_k] - ws_t[tc_k])
        print(f"Ranking 策略实际收益：{actual_rank:.0f}  (tc={tc_k}, td={td_k})")

    # 改进C 组合
    _, _, tc_c, td_c = optimize_combined(pred_p, month=3, min_pred_profit=0,
                                          confidence_filter=None, use_ranking=True)
    if tc_c >= 0:
        actual_comb = POWER_ABS * (ws_t[td_c] - ws_t[tc_c])
        print(f"组合策略实际收益：{actual_comb:.0f}  (tc={tc_c}, td={td_c})")

    print(f"\nOracle={oracle:.0f}")

    # 置信度过滤器示例
    print("\n" + "=" * 55)
    print("ConfidenceFilter 示例用法")
    print("=" * 55)
    cf = ConfidenceFilter(min_expected_profit=1000, max_loss_probability=0.30)
    # 模拟历史记录（实际应该在训练集上 fit）
    for day in range(60):
        fake_pred = true_p + np.random.normal(0, 30, 96)
        fake_profit = float(np.random.normal(5000, 2000))
        cf.fit([None], [fake_pred], [fake_profit], [3])
    should, exp, loss_p = cf.should_trade(pred_p, month=3)
    print(f"今天是否应该交易：{should}")
    print(f"历史同类天期望收益：{exp:.0f}")
    print(f"历史同类天亏损概率：{loss_p:.1%}")
