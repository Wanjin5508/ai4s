"""Dataset assembly pipeline for validation folds, full training data, test data, and weather features."""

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
        """build_rolling_validation_datasets helper."""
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
        """filter_complete_days helper."""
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
        # Market-derived features such as M1/M2/M3 may contain thresholds fitted
        # from the training distribution. Fit them on train_part only in each
        # validation fold, then apply to valid_part to avoid distribution leakage.
        market_profile = self.feature_engineer.fit_market_derived_features(train_part)
        train_part = self.feature_engineer.apply_market_derived_features(train_part, market_profile)
        valid_part = self.feature_engineer.apply_market_derived_features(valid_part, market_profile)

        # Important: validation price profiles must use train_part only, not valid_part labels.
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
        """_add_weather_and_basic_features helper."""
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

        # Full refit stage: all training data can be used for price profiles.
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
