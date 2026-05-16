"""
不处理目标电价 A；
对输入特征做缺失标记；
按日内 ffill/bfill，再按同 slot 历史中位数填补；
对输入特征做分位数截尾；
生成异常标记特征；
导出异常数据报告。
"""

# src/energy_pipeline/data/anomaly.py

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def _getattr(obj: Any, name: str, default: Any = None) -> Any:
    return getattr(obj, name, default) if obj is not None else default


class AnomalyProcessor:
    """
    输入特征异常处理器。

    设计原则：
    1. 不修改目标电价 A；
    2. 负电价不视为异常，不删除、不截断；
    3. 只对测试期也能获得的输入特征做缺失填补、异常标记和稳健截尾；
    4. 验证阶段只能在 train_part 上 fit，再 transform valid_part，避免验证集分布泄漏。
    """

    def __init__(self, config):
        self.config = config
        self.datetime_col = config.data.datetime_col
        self.target_col = config.data.target_col

        self.anomaly_cfg = _getattr(config, "anomaly", None)
        self.enabled = bool(_getattr(self.anomaly_cfg, "enabled", False))

        self.points_per_day = int(_getattr(self.anomaly_cfg, "points_per_day", 96))
        self.lower_quantile = float(_getattr(self.anomaly_cfg, "lower_quantile", 0.005))
        self.upper_quantile = float(_getattr(self.anomaly_cfg, "upper_quantile", 0.995))
        self.clip_input_features = bool(_getattr(self.anomaly_cfg, "clip_input_features", True))

        self.add_indicator_features = bool(
            _getattr(self.anomaly_cfg, "add_indicator_features", True)
        )
        self.add_robust_z_features = bool(
            _getattr(self.anomaly_cfg, "add_robust_z_features", True)
        )

        self.fill_within_day = bool(_getattr(self.anomaly_cfg, "fill_within_day", True))
        self.fill_by_slot_median = bool(_getattr(self.anomaly_cfg, "fill_by_slot_median", True))
        self.fill_by_global_median = bool(_getattr(self.anomaly_cfg, "fill_by_global_median", True))

        self.feature_cols_: list[str] = []
        self.global_medians_: dict[str, float] = {}
        self.global_iqrs_: dict[str, float] = {}
        self.slot_medians_: dict[str, dict[int, float]] = {}
        self.bounds_: dict[str, tuple[float, float]] = {}

    def _configured_feature_cols(self, df: pd.DataFrame) -> list[str]:
        configured_cols = list(
            _getattr(self.config.competition_features, "raw_feature_cols", [])
        )

        # 只处理原始边界条件特征，不处理目标列。
        cols = [
            col
            for col in configured_cols
            if col in df.columns and col != self.target_col
        ]
        return cols

    def _add_time_helpers(self, df: pd.DataFrame) -> pd.DataFrame:
        output = df.copy()
        output[self.datetime_col] = pd.to_datetime(output[self.datetime_col])
        output["__date_tmp__"] = output[self.datetime_col].dt.date
        output["__slot_tmp__"] = (
            output[self.datetime_col].dt.hour * 4
            + output[self.datetime_col].dt.minute // 15
        )
        return output

    def fit(self, df: pd.DataFrame) -> "AnomalyProcessor":
        if not self.enabled:
            return self

        tmp = self._add_time_helpers(df)
        self.feature_cols_ = self._configured_feature_cols(tmp)

        if not self.feature_cols_:
            raise ValueError(
                "AnomalyProcessor 没有找到可处理的输入特征。"
                "请检查 config.competition_features.raw_feature_cols。"
            )

        for col in self.feature_cols_:
            x = pd.to_numeric(tmp[col], errors="coerce").replace([np.inf, -np.inf], np.nan)

            median = x.median()
            if not np.isfinite(median):
                median = 0.0

            q25 = x.quantile(0.25)
            q75 = x.quantile(0.75)
            iqr = q75 - q25
            if not np.isfinite(iqr) or abs(iqr) < 1e-12:
                iqr = 1.0

            lo = x.quantile(self.lower_quantile)
            hi = x.quantile(self.upper_quantile)

            if not np.isfinite(lo):
                lo = median
            if not np.isfinite(hi):
                hi = median
            if lo > hi:
                lo, hi = hi, lo
            if abs(hi - lo) < 1e-12:
                lo = median - 1.0
                hi = median + 1.0

            slot_median = (
                pd.DataFrame(
                    {
                        "__slot_tmp__": tmp["__slot_tmp__"],
                        col: x,
                    }
                )
                .groupby("__slot_tmp__")[col]
                .median()
                .to_dict()
            )

            self.global_medians_[col] = float(median)
            self.global_iqrs_[col] = float(iqr)
            self.bounds_[col] = (float(lo), float(hi))
            self.slot_medians_[col] = {
                int(k): float(v)
                for k, v in slot_median.items()
                if np.isfinite(v)
            }

        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        if not self.enabled:
            return df.copy()

        if not self.feature_cols_:
            raise RuntimeError("AnomalyProcessor 尚未 fit，不能 transform。")

        output = self._add_time_helpers(df)
        date_col = "__date_tmp__"
        slot_col = "__slot_tmp__"

        for col in self.feature_cols_:
            if col not in output.columns:
                raise KeyError(f"待处理数据缺少异常处理特征列: {col}")

            output[col] = (
                pd.to_numeric(output[col], errors="coerce")
                .replace([np.inf, -np.inf], np.nan)
            )

            if self.add_indicator_features:
                output[f"{col}_was_missing"] = output[col].isna().astype(int)

            if self.fill_within_day:
                output[col] = output.groupby(date_col)[col].transform(
                    lambda s: s.ffill().bfill()
                )

            if self.fill_by_slot_median:
                slot_fill = output[slot_col].map(self.slot_medians_.get(col, {}))
                output[col] = output[col].fillna(slot_fill)

            if self.fill_by_global_median:
                output[col] = output[col].fillna(self.global_medians_.get(col, 0.0))

            lo, hi = self.bounds_[col]

            if self.add_indicator_features:
                output[f"{col}_is_low_outlier"] = (output[col] < lo).astype(int)
                output[f"{col}_is_high_outlier"] = (output[col] > hi).astype(int)
                output[f"{col}_is_outlier"] = (
                    (output[f"{col}_is_low_outlier"] == 1)
                    | (output[f"{col}_is_high_outlier"] == 1)
                ).astype(int)

            if self.add_robust_z_features:
                median = self.global_medians_.get(col, 0.0)
                iqr = self.global_iqrs_.get(col, 1.0)
                output[f"{col}_robust_z"] = (output[col] - median) / (iqr + 1e-6)

            if self.clip_input_features:
                output[col] = output[col].clip(lower=lo, upper=hi)

        output = output.drop(columns=[date_col, slot_col])
        return output.reset_index(drop=True)

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        self.fit(df)
        return self.transform(df)

    def export_reports(
        self,
        df: pd.DataFrame,
        stage: str,
        report_dir: str | Path,
    ) -> None:
        """
        导出异常诊断报告。

        stage 示例：
        - validation_train_raw
        - validation_valid_raw
        - full_train_raw
        - test_raw
        """
        if not self.enabled:
            return

        report_dir = Path(report_dir)
        report_dir.mkdir(parents=True, exist_ok=True)

        df_tmp = self._add_time_helpers(df)

        self._export_feature_quality_report(
            df_tmp,
            stage=stage,
            report_dir=report_dir,
        )
        self._export_time_integrity_report(
            df_tmp,
            stage=stage,
            report_dir=report_dir,
        )

        if self.target_col in df_tmp.columns:
            self._export_target_price_report(
                df_tmp,
                stage=stage,
                report_dir=report_dir,
            )

    def _export_feature_quality_report(
        self,
        df: pd.DataFrame,
        stage: str,
        report_dir: Path,
    ) -> None:
        rows = []

        for col in self.feature_cols_:
            if col not in df.columns:
                continue

            x = pd.to_numeric(df[col], errors="coerce").replace([np.inf, -np.inf], np.nan)
            lo, hi = self.bounds_.get(col, (np.nan, np.nan))

            rows.append(
                {
                    "stage": stage,
                    "column": col,
                    "n": int(len(x)),
                    "missing_count": int(x.isna().sum()),
                    "missing_rate": float(x.isna().mean()),
                    "inf_count": int(np.isinf(pd.to_numeric(df[col], errors="coerce")).sum()),
                    "min": float(x.min()) if x.notna().any() else np.nan,
                    "p001": float(x.quantile(0.001)) if x.notna().any() else np.nan,
                    "p01": float(x.quantile(0.01)) if x.notna().any() else np.nan,
                    "p05": float(x.quantile(0.05)) if x.notna().any() else np.nan,
                    "median": float(x.median()) if x.notna().any() else np.nan,
                    "p95": float(x.quantile(0.95)) if x.notna().any() else np.nan,
                    "p99": float(x.quantile(0.99)) if x.notna().any() else np.nan,
                    "p999": float(x.quantile(0.999)) if x.notna().any() else np.nan,
                    "max": float(x.max()) if x.notna().any() else np.nan,
                    "fit_lower_bound": float(lo) if np.isfinite(lo) else np.nan,
                    "fit_upper_bound": float(hi) if np.isfinite(hi) else np.nan,
                    "below_fit_lower_count": int((x < lo).sum()) if np.isfinite(lo) else 0,
                    "above_fit_upper_count": int((x > hi).sum()) if np.isfinite(hi) else 0,
                }
            )

        pd.DataFrame(rows).to_csv(
            report_dir / f"anomaly_feature_quality_{stage}.csv",
            index=False,
            encoding="utf-8-sig",
        )

    def _export_time_integrity_report(
        self,
        df: pd.DataFrame,
        stage: str,
        report_dir: Path,
    ) -> None:
        rows = []

        for date, group in df.groupby("__date_tmp__", sort=True):
            n_points = len(group)
            n_unique_times = group[self.datetime_col].nunique()
            duplicated_times = n_points - n_unique_times
            slots = set(group["__slot_tmp__"].astype(int).tolist())
            expected_slots = set(range(self.points_per_day))
            missing_slots = sorted(expected_slots - slots)

            rows.append(
                {
                    "stage": stage,
                    "date": date,
                    "n_points": int(n_points),
                    "n_unique_times": int(n_unique_times),
                    "duplicated_times": int(duplicated_times),
                    "is_complete_day": int(n_points == self.points_per_day),
                    "missing_slot_count": int(len(missing_slots)),
                    "missing_slots": " ".join(map(str, missing_slots)),
                }
            )

        pd.DataFrame(rows).to_csv(
            report_dir / f"anomaly_time_integrity_{stage}.csv",
            index=False,
            encoding="utf-8-sig",
        )

    def _export_target_price_report(
        self,
        df: pd.DataFrame,
        stage: str,
        report_dir: Path,
    ) -> None:
        price = pd.to_numeric(df[self.target_col], errors="coerce")
        tmp = df.copy()
        tmp["__price__"] = price
        tmp["__is_negative_price__"] = (tmp["__price__"] < 0).astype(int)

        daily = (
            tmp.groupby("__date_tmp__")
            .agg(
                n_points=("__price__", "size"),
                negative_price_count=("__is_negative_price__", "sum"),
                min_price=("__price__", "min"),
                mean_price=("__price__", "mean"),
                median_price=("__price__", "median"),
                max_price=("__price__", "max"),
            )
            .reset_index()
            .rename(columns={"__date_tmp__": "date"})
        )
        daily["negative_price_rate"] = (
            daily["negative_price_count"] / daily["n_points"].clip(lower=1)
        )

        daily.to_csv(
            report_dir / f"anomaly_target_price_daily_{stage}.csv",
            index=False,
            encoding="utf-8-sig",
        )

        slot = (
            tmp.groupby("__slot_tmp__")
            .agg(
                n_points=("__price__", "size"),
                negative_price_count=("__is_negative_price__", "sum"),
                median_price=("__price__", "median"),
                mean_price=("__price__", "mean"),
                min_price=("__price__", "min"),
                max_price=("__price__", "max"),
            )
            .reset_index()
            .rename(columns={"__slot_tmp__": "slot"})
        )
        slot["negative_price_rate"] = (
            slot["negative_price_count"] / slot["n_points"].clip(lower=1)
        )

        slot.to_csv(
            report_dir / f"anomaly_target_price_slot_{stage}.csv",
            index=False,
            encoding="utf-8-sig",
        )


