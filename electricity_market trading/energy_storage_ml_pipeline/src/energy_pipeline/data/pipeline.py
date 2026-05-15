"""
数据管线编排模块。

职责：
- 串联 DataLoader、DataCleaner、FeatureEngineer 和 TimeSeriesSplitter；
- 构建训练/验证 DatasetBundle；
- 构建 rolling validation 数据集，用于收益导向模型选择的稳定性评估；
- 构建全量训练集和测试集推理所需的数据；
- 保证价格画像不泄漏验证集标签；
- 保证验证集和测试集复用训练集 fill_values。
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from .cleaner import DataCleaner
from .feature_engineering import FeatureEngineer
from .nwp_feature_engineer import (
    build_or_load_nwp_features,
    merge_nwp_into_main_df,
)
from .loader import DataLoader
from .splitter import DatasetBundle, TimeSeriesSplitter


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
        
        # ── NWP parquet 特征初始化 ─────────────────────────────
        self.nwp_builder = None
        nwp_cfg = getattr(config, "nwp", None)
        nwp_enabled = bool(getattr(nwp_cfg, "enabled", False)) if nwp_cfg is not None else False

        if nwp_enabled:
            self.nwp_builder = build_or_load_nwp_features(
                nwp_dir=getattr(nwp_cfg, "dir"),
                parquet_dir=getattr(nwp_cfg, "parquet_dir", "data/processed/nwp"),
                force_rebuild=bool(getattr(nwp_cfg, "force_rebuild", False)),
                nc_date_format=getattr(nwp_cfg, "nc_date_format", "%Y%m%d"),
            )
        # ─────────────────────────────────────────────────────

        self.feature_engineer = FeatureEngineer(
            config,
            nwp_builder=self.nwp_builder,
        )
        self.splitter = TimeSeriesSplitter(config)

    def build_validation_dataset(self) -> DatasetBundle:
        raw_train = self.loader.load_training_data()
        clean_train = self.cleaner.clean(raw_train, require_target=True)
        
        base_train = self.feature_engineer.build_basic_features(clean_train)
        base_train = self._append_nwp_slot_features(base_train, name="Validation_all_train")
        
        train_part, valid_part = self.splitter.split_frames_by_complete_days(base_train)
        return self._make_dataset_bundle(train_part, valid_part, fold_name="single_holdout")

    def build_rolling_validation_datasets(self) -> list[DatasetBundle]:
        """构建 rolling / walk-forward 验证折。

        注意：
        - rolling validation 也必须和 single holdout 使用同一套特征；
        - 如果 nwp.enabled=true，这里也必须先合并 NWP，否则 prepare_matrix 会缺列。
        """
        raw_train = self.loader.load_training_data()
        clean_train = self.cleaner.clean(raw_train, require_target=True)

        base_train = self.feature_engineer.build_basic_features(clean_train)

        # 关键修复：rolling validation 也要合并 NWP
        base_train = self._append_nwp_slot_features(
            base_train,
            name="rolling_all_train",
        )

        folds = self.splitter.split_frames_by_rolling_windows(base_train)

        return [
            self._make_dataset_bundle(
                train_part,
                valid_part,
                fold_name=fold_name,
            )
            for fold_name, train_part, valid_part in folds
        ]

    def _make_dataset_bundle(
        self,
        train_part: pd.DataFrame,
        valid_part: pd.DataFrame,
        fold_name: str,
    ) -> DatasetBundle:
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

    def build_full_train_and_test(self) -> FullTrainTestBundle:
        raw_train = self.loader.load_training_data()
        clean_train = self.cleaner.clean(raw_train, require_target=True)
        train_full = self.feature_engineer.build_basic_features(clean_train)
        train_full = self._append_nwp_slot_features(train_full, name="full_train")

        # 全量重训阶段：可以使用所有训练集拟合价格画像。
        profile_full = self.feature_engineer.fit_price_profile(train_full)
        train_full = self.feature_engineer.apply_price_profile(train_full, profile_full)

        raw_test = self.loader.load_test_data()
        clean_test = self.cleaner.clean(raw_test, require_target=False)
        test_full = self.feature_engineer.build_basic_features(clean_test)
        test_full = self._append_nwp_slot_features(test_full, name="test")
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
        
    def _append_nwp_slot_features(
        self,
        df: pd.DataFrame,
        name: str = "frame",
    ) -> pd.DataFrame:
        """
        将 slot 级 NWP 特征合并到主特征表。

        要求：
        - 主表已有 slot 列；
        - 主表已有 datetime_col；
        - NWP parquet 中按 date + slot 对齐。
        """
        if self.nwp_builder is None:
            print(f"[NWP-CHECK] {name}: nwp_builder=None，跳过 NWP 合并")
            return df

        datetime_col = self.config.data.datetime_col

        output = df.copy()
        output["date"] = pd.to_datetime(output[datetime_col]).dt.date

        output = merge_nwp_into_main_df(
            main_df=output,
            nwp_builder=self.nwp_builder,
            date_col="date",
            slot_col="slot",
        )

        nwp_cols = self.nwp_builder.get_slot_feature_cols()
        existing = [c for c in nwp_cols if c in output.columns]

        print(f"[NWP-CHECK] {name}: rows={len(output)}, nwp_cols={len(existing)}")

        if existing:
            print(
                f"[NWP-CHECK] {name}: all_missing_ratio="
                f"{output[existing].isna().all(axis=1).mean():.4f}"
            )
            print(
                f"[NWP-CHECK] {name}: any_missing_ratio="
                f"{output[existing].isna().any(axis=1).mean():.4f}"
            )
            print(
                f"[NWP-CHECK] {name}: date_range="
                f"{output['date'].min()} ~ {output['date'].max()}"
            )

        if "nwp_missing_flag" in output.columns:
            print(
                f"[NWP-CHECK] {name}: nwp_missing_flag_mean="
                f"{output['nwp_missing_flag'].mean():.4f}"
            )

        return output
