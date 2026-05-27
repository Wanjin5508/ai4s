"""
数据管线编排模块。

职责：
- 串联 DataLoader、DataCleaner、FeatureEngineer 和 TimeSeriesSplitter；
- 构建训练/验证 DatasetBundle；
- 构建 rolling validation 数据集，用于收益导向模型选择的稳定性评估；
- 构建全量训练集和测试集推理所需的数据；
- 在特征工程前过滤训练集不完整日期；
- 保证价格画像不泄漏验证集标签；
- 保证验证集和测试集复用训练集 fill_values。
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from ..utils.config_utils import get_config
from .cleaner import DataCleaner
from .feature_engineering import FeatureEngineer
from .loader import DataLoader
from .splitter import DatasetBundle, TimeSeriesSplitter
from .weather import WeatherFeatureBuilder


@dataclass
class FullTrainTestBundle:
    train_frame: pd.DataFrame
    test_frame: pd.DataFrame
    X_train: pd.DataFrame
    y_train: pd.Series
    X_test: pd.DataFrame
    feature_cols: list[str]
    fill_values: pd.Series
    price_profile: dict


class DataPipeline:
    def __init__(self, config):
        self.config = config
        self.loader = DataLoader(config)
        self.cleaner = DataCleaner(config)
        self.weather = WeatherFeatureBuilder(config)
        self.feature_engineer = FeatureEngineer(config)
        self.splitter = TimeSeriesSplitter(config)

    def build_validation_dataset(self) -> DatasetBundle:
        raw_train = self.loader.load_training_data()
        clean_train = self.cleaner.clean(raw_train, require_target=True)
        clean_train = self.filter_complete_days(clean_train, dataset_name="train", policy="drop")
        train_raw, valid_raw = self.splitter.split_frames_by_complete_days(clean_train)
        train_part, valid_part = self._add_weather_and_basic_features(train_raw, valid_raw)
        return self._make_dataset_bundle(train_part, valid_part, fold_name="single_holdout")

    def build_rolling_validation_datasets(self) -> list[DatasetBundle]:
        """构建 rolling / walk-forward 验证折。

        这些折主要用于：
        - 价格候选收益的稳定性重排；
        - 检查某个 rerank/gate 是否只是在单折验证集上过拟合；
        - 生成可复盘的 CV 报告。

        注意：每一折都会独立 fit price_profile，并只使用该折 train_part 的真实价格，
        因此不会泄漏对应 valid_part 的标签。
        """
        raw_train = self.loader.load_training_data()
        clean_train = self.cleaner.clean(raw_train, require_target=True)
        clean_train = self.filter_complete_days(clean_train, dataset_name="train", policy="drop")
        folds = self.splitter.split_frames_by_rolling_windows(clean_train)
        bundles: list[DatasetBundle] = []
        for fold_name, train_raw, valid_raw in folds:
            train_part, valid_part = self._add_weather_and_basic_features(train_raw, valid_raw)
            bundles.append(self._make_dataset_bundle(train_part, valid_part, fold_name=fold_name))
        return bundles

    def filter_complete_days(
        self,
        df: pd.DataFrame,
        dataset_name: str,
        policy: str | None = None,
    ) -> pd.DataFrame:
        """在特征工程前处理非完整日期。

        为什么必须前置：
        本项目大量特征是按“日”计算的，包括 daily mean、daily z、daily rank、
        top/bottom8 标记，以及历史价格 profile。如果某天只有 1、79 或 95 个点：
        - daily mean/std 会基于残缺曲线，不能代表真实日内结构；
        - daily rank/top8 会把缺失日错误地压缩排序，窗口候选学习到的高低点位置
          会偏移；
        - price_profile 按 slot 聚合时会把缺点日期的局部样本当成完整日期使用，
          对只有一年数据的小样本场景尤其容易污染月份/slot 画像；
        - 策略回测会跳过非 96 点日期，但逐点价格模型若已经吃过这些行，
          训练目标和最终策略收益口径就不一致。

        因此训练集默认 drop 非完整日期；测试集默认 error，因为提交文件必须覆盖
        每个测试日 96 个点，静默跳过会直接造成 output.csv 行数或日期错位。
        """
        if not bool(get_config(self.config, "data.complete_day_filter.enabled", True)):
            return df

        datetime_col = self.config.data.datetime_col
        points_per_day = int(get_config(self.config, "data.complete_day_filter.points_per_day", 96))
        if policy is None:
            key = "test_policy" if dataset_name == "test" else "train_policy"
            policy = str(get_config(self.config, f"data.complete_day_filter.{key}", "drop"))

        output = df.copy()
        output[datetime_col] = pd.to_datetime(output[datetime_col])
        output["date_tmp"] = output[datetime_col].dt.date
        day_counts = output.groupby("date_tmp").size()
        incomplete = day_counts[day_counts != points_per_day]

        if len(incomplete) == 0:
            return output.drop(columns=["date_tmp"])

        detail = {str(k): int(v) for k, v in incomplete.items()}
        if policy == "drop":
            keep_dates = set(day_counts[day_counts == points_per_day].index)
            before_rows = len(output)
            output = output[output["date_tmp"].isin(keep_dates)].drop(columns=["date_tmp"]).reset_index(drop=True)
            self.loader.logger.info(
                "%s 非完整日期已过滤: days=%s, rows_removed=%s, detail=%s",
                dataset_name,
                len(incomplete),
                before_rows - len(output),
                detail,
            )
            return output
        if policy == "error":
            raise ValueError(f"{dataset_name} 存在非完整日期，无法安全生成特征/提交: {detail}")
        if policy == "keep":
            self.loader.logger.warning("%s 存在非完整日期但按配置保留: %s", dataset_name, detail)
            return output.drop(columns=["date_tmp"])
        raise ValueError(f"未知 complete_day_filter policy: {policy}")

    def _make_dataset_bundle(
        self,
        train_part: pd.DataFrame,
        valid_part: pd.DataFrame,
        fold_name: str,
    ) -> DatasetBundle:
        # M1/M2/M3 这类电力市场派生特征可能包含由训练分布拟合的阈值。
        # 必须在每个验证折内只用 train_part 拟合，再应用到 valid_part，避免验证集
        # 自身的供需分位数参与特征构造，造成隐性分布泄漏。
        market_profile = self.feature_engineer.fit_market_derived_features(train_part)
        train_part = self.feature_engineer.apply_market_derived_features(train_part, market_profile)
        valid_part = self.feature_engineer.apply_market_derived_features(valid_part, market_profile)

        # ! 关键：验证阶段只能使用 train_part 拟合价格画像，不能使用 valid_part 的真实 A。
        profile_for_valid = self.feature_engineer.fit_price_profile(train_part)
        train_part = self.feature_engineer.apply_price_profile(train_part, profile_for_valid)
        valid_part = self.feature_engineer.apply_price_profile(valid_part, profile_for_valid)

        feature_cols = self.feature_engineer.get_model_features()

        X_train, fill_values = self.feature_engineer.prepare_matrix(train_part, feature_cols, fill_values=None)
        X_valid, _ = self.feature_engineer.prepare_matrix(valid_part, feature_cols, fill_values=fill_values)

        target_col = self.config.data.target_col
        datetime_col = self.config.data.datetime_col
        y_train = train_part[target_col]
        y_valid = valid_part[target_col]
        valid_meta = valid_part[[datetime_col, target_col]].copy()

        return DatasetBundle(
            train_frame=train_part,
            valid_frame=valid_part,
            X_train=X_train,
            y_train=y_train,
            X_valid=X_valid,
            y_valid=y_valid,
            valid_meta=valid_meta,
            feature_cols=feature_cols,
            target_col=target_col,
            datetime_col=datetime_col,
            fill_values=fill_values,
            price_profile=profile_for_valid,
            fold_name=fold_name,
        )

    def _add_weather_and_basic_features(
        self,
        train_part: pd.DataFrame,
        valid_part: pd.DataFrame,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """先用训练折拟合天气区域权重，再分别生成训练/验证特征。

        区域加权天气中的新能源权重由官方风/光预测与 nc 网格天气的相关性得到。
        这一步虽然不使用价格标签，但如果在完整训练表上先拟合再切验证集，
        验证月份自身的风光分布会参与空间权重选择，收益评估会偏乐观。
        """
        self.weather.reset_region_state()
        self.weather.fit_region_weights(train_part)
        train_weather = self.weather.add_weather_features(train_part)
        valid_weather = self.weather.add_weather_features(valid_part)
        train_features = self.feature_engineer.build_basic_features(train_weather)
        valid_features = self.feature_engineer.build_basic_features(valid_weather)
        return train_features, valid_features

    def build_full_train_and_test(self) -> FullTrainTestBundle:
        raw_train = self.loader.load_training_data()
        clean_train = self.cleaner.clean(raw_train, require_target=True)
        clean_train = self.filter_complete_days(clean_train, dataset_name="train", policy="drop")
        self.weather.reset_region_state()
        self.weather.fit_region_weights(clean_train)
        clean_train = self.weather.add_weather_features(clean_train)
        train_full = self.feature_engineer.build_basic_features(clean_train)

        market_profile = self.feature_engineer.fit_market_derived_features(train_full)
        train_full = self.feature_engineer.apply_market_derived_features(train_full, market_profile)

        # 全量重训阶段：可以使用所有训练集拟合价格画像。
        profile_full = self.feature_engineer.fit_price_profile(train_full)
        train_full = self.feature_engineer.apply_price_profile(train_full, profile_full)

        raw_test = self.loader.load_test_data()
        clean_test = self.cleaner.clean(raw_test, require_target=False)
        clean_test = self.filter_complete_days(clean_test, dataset_name="test", policy="error")
        clean_test = self.weather.add_weather_features(clean_test)
        test_full = self.feature_engineer.build_basic_features(clean_test)
        test_full = self.feature_engineer.apply_market_derived_features(test_full, market_profile)
        test_full = self.feature_engineer.apply_price_profile(test_full, profile_full)

        feature_cols = self.feature_engineer.get_model_features()
        X_train, fill_values = self.feature_engineer.prepare_matrix(train_full, feature_cols, fill_values=None)
        X_test, _ = self.feature_engineer.prepare_matrix(test_full, feature_cols, fill_values=fill_values)

        target_col = self.config.data.target_col
        y_train = train_full[target_col]

        return FullTrainTestBundle(
            train_frame=train_full,
            test_frame=test_full,
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            feature_cols=feature_cols,
            fill_values=fill_values,
            price_profile=profile_full,
        )
