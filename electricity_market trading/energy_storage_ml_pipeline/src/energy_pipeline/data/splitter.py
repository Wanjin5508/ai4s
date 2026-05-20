"""
时间序列切分模块。

职责：
- 按完整日期切分训练集和验证集；
- 避免把同一天的 96 个点拆到训练集和验证集两侧；
- 可选生成 rolling / walk-forward 验证折，用于收益导向模型选择的稳定性评估；
- 保存训练、验证、特征列、填充值和价格画像等信息。

注意：
- 完整日过滤必须发生在 DataPipeline 的特征工程之前；
- 本模块只负责按日期切分，不应承担清洗残缺日期的主要职责；
- 如果残缺日期先进入 daily z/rank 或 price_profile，再在这里切掉，污染已经发生。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd

from ..utils.config_utils import get_config


@dataclass
class DatasetBundle:
    train_frame: pd.DataFrame
    valid_frame: pd.DataFrame
    X_train: pd.DataFrame
    y_train: pd.Series
    X_valid: pd.DataFrame
    y_valid: pd.Series
    valid_meta: pd.DataFrame
    feature_cols: list[str]
    target_col: str
    datetime_col: str
    fill_values: pd.Series
    price_profile: dict
    fold_name: str = "single_holdout"


class TimeSeriesSplitter:
    def __init__(self, config):
        self.config = config

    def split_frames_by_complete_days(
        self,
        df: pd.DataFrame,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """构建主验证集。

        默认兼容旧行为：最后 validation_ratio 的日期作为验证集。

        当 split.validation_strategy=target_months 时，使用指定月份作为验证集。
        例如 target_months=[12] 表示用 2025 年 12 月做主验证集；
        target_months=[1, 2] 表示用 2025 年 1-2 月做季节匹配验证集。
        """
        strategy = str(get_config(self.config, "split.validation_strategy", "tail_ratio"))
        if strategy == "tail_ratio":
            return self._split_by_tail_ratio(df)
        if strategy == "target_months":
            return self._split_by_target_months(df)
        raise ValueError(f"未知 split.validation_strategy: {strategy}")

    def _split_by_tail_ratio(
        self,
        df: pd.DataFrame,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """保留原始单折切分：最后 validation_ratio 的日期作为验证集。"""
        datetime_col = self.config.data.datetime_col
        val_ratio = float(self.config.split.validation_ratio)

        output = df.copy().sort_values(datetime_col).reset_index(drop=True)
        output["date_tmp"] = pd.to_datetime(output[datetime_col]).dt.date

        dates = np.array(sorted(output["date_tmp"].unique()))

        if len(dates) < 2:
            raise ValueError("完整日期数量不足，无法切分训练集和验证集。")

        n_val_days = max(1, int(round(len(dates) * val_ratio)))

        if n_val_days >= len(dates):
            n_val_days = 1

        train_dates = set(dates[:-n_val_days])
        valid_dates = set(dates[-n_val_days:])

        return self._slice_by_dates(output, train_dates, valid_dates)

    def _split_by_target_months(
        self,
        df: pd.DataFrame,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """按目标月份构建季节匹配验证集。

        该模式不是严格 walk-forward；它用于模型/阈值选择时对齐测试集月份分布。
        最终提交仍会用全量训练集重训，因此主验证集更应该回答：
        “这个模型在 1-2 月这种季节结构下能否赚钱？”
        """
        datetime_col = self.config.data.datetime_col
        output = df.copy().sort_values(datetime_col).reset_index(drop=True)
        output["date_tmp"] = pd.to_datetime(output[datetime_col]).dt.date
        output["month_tmp"] = pd.to_datetime(output[datetime_col]).dt.month

        target_months = list(get_config(self.config, "split.target_months", [1, 2]))
        target_months = {int(m) for m in target_months}
        if not target_months:
            raise ValueError("split.target_months 不能为空。")

        valid_mask = output["month_tmp"].isin(target_months)

        if bool(get_config(self.config, "split.validation_complete_days_only", True)):
            points_per_day = int(get_config(self.config, "backtest.strategy_params.points_per_day", 96))
            day_counts = output.groupby("date_tmp").size()
            complete_days = set(day_counts[day_counts == points_per_day].index)
            valid_mask = valid_mask & output["date_tmp"].isin(complete_days)

        valid_dates = set(output.loc[valid_mask, "date_tmp"].unique())
        train_policy = str(get_config(self.config, "split.target_month_train_policy", "exclude_target_months"))
        if train_policy == "exclude_target_months":
            train_mask = ~output["month_tmp"].isin(target_months)
        elif train_policy == "exclude_validation_days":
            train_mask = ~output["date_tmp"].isin(valid_dates)
        else:
            raise ValueError(f"未知 split.target_month_train_policy: {train_policy}")
        train_dates = set(output.loc[train_mask, "date_tmp"].unique())

        min_train_days = int(get_config(self.config, "split.min_train_days", 180))
        if len(valid_dates) == 0:
            raise ValueError(f"target_months={sorted(target_months)} 没有生成验证日期。")
        if len(train_dates) < min_train_days:
            raise ValueError(
                f"target_months 切分后训练日期不足: {len(train_dates)} < {min_train_days}。"
            )

        sliced = self._slice_by_dates(output, train_dates, valid_dates)
        return tuple(part.drop(columns=["month_tmp"], errors="ignore") for part in sliced)

    def split_frames_by_rolling_windows(
        self,
        df: pd.DataFrame,
        n_folds: int | None = None,
        validation_days: int | None = None,
        min_train_days: int | None = None,
        step_days: int | None = None,
    ) -> list[tuple[str, pd.DataFrame, pd.DataFrame]]:
        """生成 walk-forward 验证折。

        每一折都满足 train 日期严格早于 valid 日期，避免时间穿越。
        返回值中的 fold_name 会被写入报告，便于后续复盘线上/线下稳定性。

        参数默认读取：
        - profit_pipeline.validation.rolling.n_folds
        - profit_pipeline.validation.rolling.validation_days
        - profit_pipeline.validation.rolling.min_train_days
        - profit_pipeline.validation.rolling.step_days
        """
        datetime_col = self.config.data.datetime_col
        output = df.copy().sort_values(datetime_col).reset_index(drop=True)
        output["date_tmp"] = pd.to_datetime(output[datetime_col]).dt.date
        dates = np.array(sorted(output["date_tmp"].unique()))
        total_days = len(dates)
        if total_days < 3:
            raise ValueError("完整日期数量不足，无法构造 rolling validation。")

        if validation_days is None:
            validation_days = int(get_config(self.config, "profit_pipeline.validation.rolling.validation_days", 14))
        if n_folds is None:
            n_folds = int(get_config(self.config, "profit_pipeline.validation.rolling.n_folds", 3))
        if min_train_days is None:
            min_train_days = int(get_config(self.config, "profit_pipeline.validation.rolling.min_train_days", max(1, total_days // 2)))
        if step_days is None:
            step_days = int(get_config(self.config, "profit_pipeline.validation.rolling.step_days", validation_days))

        validation_days = max(1, int(validation_days))
        n_folds = max(1, int(n_folds))
        min_train_days = max(1, int(min_train_days))
        step_days = max(1, int(step_days))

        folds: list[tuple[str, pd.DataFrame, pd.DataFrame]] = []
        # 从最近的验证窗口往前倒推，最后再按时间顺序返回。
        for i in range(n_folds):
            valid_end = total_days - i * step_days
            valid_start = valid_end - validation_days
            if valid_start <= min_train_days or valid_end > total_days:
                continue
            train_dates = set(dates[:valid_start])
            valid_dates = set(dates[valid_start:valid_end])
            train_df, valid_df = self._slice_by_dates(output, train_dates, valid_dates)
            if len(train_df) > 0 and len(valid_df) > 0:
                fold_name = f"rolling_{len(folds)+1:02d}_train_until_{dates[valid_start-1]}_valid_{dates[valid_start]}_{dates[valid_end-1]}"
                folds.append((fold_name, train_df, valid_df))

        folds.reverse()
        if not folds:
            raise ValueError(
                "rolling validation 配置无法生成有效折。请降低 n_folds/validation_days/min_train_days。"
            )
        return folds

    @staticmethod
    def _slice_by_dates(
        output_with_date_tmp: pd.DataFrame,
        train_dates: Iterable,
        valid_dates: Iterable,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        train_dates = set(train_dates)
        valid_dates = set(valid_dates)
        train_df = (
            output_with_date_tmp[output_with_date_tmp["date_tmp"].isin(train_dates)]
            .drop(columns=["date_tmp"])
            .reset_index(drop=True)
        )
        valid_df = (
            output_with_date_tmp[output_with_date_tmp["date_tmp"].isin(valid_dates)]
            .drop(columns=["date_tmp"])
            .reset_index(drop=True)
        )
        return train_df, valid_df
