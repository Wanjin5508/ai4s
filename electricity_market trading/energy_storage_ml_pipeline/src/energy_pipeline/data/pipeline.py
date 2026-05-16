"""
数据管线编排模块。

职责：
- 串联 DataLoader、DataCleaner、AnomalyProcessor、FeatureEngineer、NWPFeatureBuilder 和 TimeSeriesSplitter；
- 构建训练/验证 DatasetBundle；
- 构建 rolling validation 数据集，用于收益导向模型选择的稳定性评估；
- 构建全量训练集和测试集推理所需的数据；
- 在启用 nwp.enabled=true 时，将修正 UTC→北京时间后的 NWP slot 特征显式合并到主特征表；
- 保证价格画像不泄漏验证集标签；
- 保证验证集和测试集复用训练集 fill_values。

关键修复：
- 旧版 DataPipeline 只实例化 FeatureEngineer(config)，没有构建 nwp_builder，也没有调用 merge_nwp_into_main_df()；
  因此走 run_pipeline.py 入口时，NWP 特征不会进入主特征表。
- 本版在 build_basic_features() 之后、fit_price_profile() 之前合并 NWP slot 特征，
  并把 nwp_builder 传给 FeatureEngineer，使 get_model_features() 能把 NWP 特征加入模型白名单。
"""

# src/energy_pipeline/data/pipeline.py

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd

from .anomaly import AnomalyProcessor
from .cleaner import DataCleaner
from .feature_engineering import FeatureEngineer
from .loader import DataLoader
from .splitter import DatasetBundle, TimeSeriesSplitter
from ..utils.logging import get_logger

try:
    from .nwp_feature_engineer import build_or_load_nwp_features, merge_nwp_into_main_df
except ImportError:  # 允许在 nwp.enabled=false 时没有该模块；真正启用时会在运行时报错。
    build_or_load_nwp_features = None
    merge_nwp_into_main_df = None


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


def _cfg_get(obj: Any, name: str, default: Any = None) -> Any:
    """兼容 SimpleNamespace / dict 两种配置对象。"""
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


class DataPipeline:
    def __init__(self, config):
        self.config = config
        self.logger = get_logger(self.__class__.__name__)

        self.loader = DataLoader(config)
        self.cleaner = DataCleaner(config)
        self.anomaly_processor = AnomalyProcessor(config)
        self.nwp_builder = self._build_nwp_builder_if_enabled()

        # FeatureEngineer 的新版构造函数支持 nwp_builder；旧版不支持时做兼容降级。
        try:
            self.feature_engineer = FeatureEngineer(config, nwp_builder=self.nwp_builder)
        except TypeError:
            self.feature_engineer = FeatureEngineer(config)
            if self.nwp_builder is not None:
                setattr(self.feature_engineer, "nwp_builder", self.nwp_builder)

        self.splitter = TimeSeriesSplitter(config)

    def _report_dir(self):
        return self.config.paths.report_dir

    def _build_nwp_builder_if_enabled(self):
        """
        按 config.nwp 构建或读取 NWP parquet 缓存。

        注意：
        - 这里仅负责得到 builder；真正合并发生在 build_basic_features() 之后。
        - 若前面修复了 UTC→北京时间映射，第一次必须配置 force_rebuild=true，
          否则会继续读取旧的错位 parquet。
        """
        nwp_cfg = _cfg_get(self.config, "nwp", None)
        nwp_enabled = bool(_cfg_get(nwp_cfg, "enabled", False))

        if not nwp_enabled:
            self.logger.info("[NWP-CHECK] nwp.enabled=false，DataPipeline 跳过 NWP")
            return None

        if build_or_load_nwp_features is None:
            raise ImportError(
                "nwp.enabled=true，但无法导入 nwp_feature_engineer。"
                "请确认 src/energy_pipeline/data/nwp_feature_engineer.py 存在。"
            )

        builder = build_or_load_nwp_features(
            nwp_dir=_cfg_get(nwp_cfg, "dir", "data/external/all_nc"),
            parquet_dir=_cfg_get(nwp_cfg, "parquet_dir", "data/processed/nwp"),
            force_rebuild=bool(_cfg_get(nwp_cfg, "force_rebuild", False)),
            nc_date_format=_cfg_get(nwp_cfg, "nc_date_format", "%Y%m%d"),
        )

        slot_cols = builder.get_slot_feature_cols()
        if not slot_cols:
            raise RuntimeError(
                "NWP builder 已启用，但 get_slot_feature_cols() 为空。"
                "请检查 nc/parquet 是否成功生成。"
            )

        self.logger.info("[NWP-CHECK] DataPipeline NWP builder 已启用，slot 特征列数=%d", len(slot_cols))
        return builder

    def _merge_nwp_slot_features(self, df: pd.DataFrame, stage: str) -> pd.DataFrame:
        """
        将 NWP slot 特征合并到主特征表。

        合并时机：
        - 必须在 build_basic_features() 之后，因为需要 slot 列；
        - 必须在 prepare_matrix() 之前，否则 NWP 列不会进入模型矩阵；
        - 推荐在 fit_price_profile() 之前完成，保证 train/valid/test 的特征空间一致。
        """
        if self.nwp_builder is None:
            return df

        if merge_nwp_into_main_df is None:
            raise ImportError("无法导入 merge_nwp_into_main_df，不能合并 NWP 特征。")

        datetime_col = self.config.data.datetime_col
        if "slot" not in df.columns:
            raise KeyError(f"{stage}: NWP 合并前缺少 slot 列，请确认已调用 build_basic_features()。")

        out = df.copy()
        out[datetime_col] = pd.to_datetime(out[datetime_col])
        out["date"] = out[datetime_col].dt.date

        out = merge_nwp_into_main_df(
            main_df=out,
            nwp_builder=self.nwp_builder,
            date_col="date",
            slot_col="slot",
        )

        nwp_cols = self.nwp_builder.get_slot_feature_cols()
        existing_nwp_cols = [c for c in nwp_cols if c in out.columns]

        if "nwp_missing_flag" not in out.columns:
            if existing_nwp_cols:
                out["nwp_missing_flag"] = out[existing_nwp_cols].isna().all(axis=1).astype(int)
            else:
                out["nwp_missing_flag"] = 1

        if not existing_nwp_cols:
            raise RuntimeError(
                f"{stage}: nwp.enabled=true，但合并后没有任何 NWP 特征列出现在主表中。"
                "请检查 parquet 日期范围、date/slot 对齐和 merge_nwp_into_main_df()。"
            )

        all_missing_ratio = float(out[existing_nwp_cols].isna().all(axis=1).mean())
        any_missing_ratio = float(out[existing_nwp_cols].isna().any(axis=1).mean())
        missing_flag_ratio = float(out["nwp_missing_flag"].mean())

        self.logger.info(
            "[NWP-CHECK] %s: merged_nwp_cols=%d, all_missing_ratio=%.4f, any_missing_ratio=%.4f, nwp_missing_flag_ratio=%.4f, date_range=%s~%s",
            stage,
            len(existing_nwp_cols),
            all_missing_ratio,
            any_missing_ratio,
            missing_flag_ratio,
            out["date"].min(),
            out["date"].max(),
        )

        # 如果全部样本 NWP 缺失，说明日期映射/缓存/merge 仍有硬错误，直接中断。
        if all_missing_ratio >= 0.999:
            raise RuntimeError(
                f"{stage}: NWP 特征合并后几乎全缺失，nwp_missing_flag 近似常量 1。"
                "这通常表示 UTC→本地日期映射、parquet 日期范围或 join key 仍然错误。"
            )

        return out

    def _log_feature_usage(self, frame: pd.DataFrame, feature_cols: list[str], stage: str) -> None:
        """检查 DataFrame 中的 NWP 列是否真正进入模型白名单。"""
        if self.nwp_builder is None:
            return

        nwp_cols = set(self.nwp_builder.get_slot_feature_cols()) | {"nwp_missing_flag"}
        frame_nwp_cols = [c for c in frame.columns if c in nwp_cols]
        used_nwp_cols = [c for c in feature_cols if c in nwp_cols]

        self.logger.info(
            "[NWP-FEATURE-CHECK] %s: frame_nwp_cols=%d, used_nwp_cols=%d",
            stage,
            len(frame_nwp_cols),
            len(used_nwp_cols),
        )
        self.logger.info("[NWP-FEATURE-CHECK] %s: used_nwp_cols_sample=%s", stage, used_nwp_cols[:20])

        if frame_nwp_cols and len(used_nwp_cols) <= 1:
            raise RuntimeError(
                f"{stage}: NWP 特征已在 DataFrame 中，但没有真正进入 feature_cols。"
                f"frame_nwp_cols={len(frame_nwp_cols)}, used_nwp_cols={len(used_nwp_cols)}。"
                "请检查 FeatureEngineer.get_model_features() 是否追加了 nwp_slot_features。"
            )

    def build_validation_dataset(self) -> DatasetBundle:
        raw_train = self.loader.load_training_data()
        clean_train = self.cleaner.clean(raw_train, require_target=True)

        # 先按完整日期切分，再在 train_part 上 fit 异常处理器，避免验证集泄漏。
        train_raw, valid_raw = self.splitter.split_frames_by_complete_days(clean_train)
        return self._build_dataset_bundle_from_frames(
            train_raw=train_raw,
            valid_raw=valid_raw,
            stage_prefix="validation",
        )

    def build_rolling_validation_datasets(self) -> list[DatasetBundle]:
        raw_train = self.loader.load_training_data()
        clean_train = self.cleaner.clean(raw_train, require_target=True)
        folds = self.splitter.split_frames_by_rolling_windows(clean_train)

        bundles: list[DatasetBundle] = []
        for fold_name, train_raw, valid_raw in folds:
            bundle = self._build_dataset_bundle_from_frames(
                train_raw=train_raw,
                valid_raw=valid_raw,
                stage_prefix=fold_name,
            )
            bundle.fold_name = fold_name
            bundles.append(bundle)
        return bundles

    def _build_dataset_bundle_from_frames(
        self,
        train_raw: pd.DataFrame,
        valid_raw: pd.DataFrame,
        stage_prefix: str,
    ) -> DatasetBundle:
        train_raw = train_raw.copy()
        valid_raw = valid_raw.copy()

        if self.anomaly_processor.enabled:
            self.anomaly_processor.fit(train_raw)

            self.anomaly_processor.export_reports(
                train_raw,
                stage=f"{stage_prefix}_train_raw",
                report_dir=self._report_dir(),
            )
            self.anomaly_processor.export_reports(
                valid_raw,
                stage=f"{stage_prefix}_valid_raw",
                report_dir=self._report_dir(),
            )

            train_raw = self.anomaly_processor.transform(train_raw)
            valid_raw = self.anomaly_processor.transform(valid_raw)

        train_part = self.feature_engineer.build_basic_features(train_raw)
        valid_part = self.feature_engineer.build_basic_features(valid_raw)

        # NWP 必须在 build_basic_features() 之后合并，因为 merge key 需要 slot。
        train_part = self._merge_nwp_slot_features(train_part, stage=f"{stage_prefix}_train")
        valid_part = self._merge_nwp_slot_features(valid_part, stage=f"{stage_prefix}_valid")

        # 关键：验证阶段只能使用 train_part 拟合价格画像，不能使用 valid_part 的真实 A。
        profile_for_valid = self.feature_engineer.fit_price_profile(train_part)
        train_part = self.feature_engineer.apply_price_profile(train_part, profile_for_valid)
        valid_part = self.feature_engineer.apply_price_profile(valid_part, profile_for_valid)

        feature_cols = self.feature_engineer.get_model_features()
        self._log_feature_usage(train_part, feature_cols, stage=stage_prefix)

        X_train, fill_values = self.feature_engineer.prepare_matrix(
            train_part,
            feature_cols,
            fill_values=None,
        )

        X_valid, _ = self.feature_engineer.prepare_matrix(
            valid_part,
            feature_cols,
            fill_values=fill_values,
        )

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
            fold_name=stage_prefix,
        )

    def build_full_train_and_test(self) -> FullTrainTestBundle:
        raw_train = self.loader.load_training_data()
        clean_train = self.cleaner.clean(raw_train, require_target=True)

        raw_test = self.loader.load_test_data()
        clean_test = self.cleaner.clean(raw_test, require_target=False)

        if self.anomaly_processor.enabled:
            # 全量重训阶段：可以用全部训练输入特征 fit 异常处理器。
            self.anomaly_processor.fit(clean_train)

            self.anomaly_processor.export_reports(
                clean_train,
                stage="full_train_raw",
                report_dir=self._report_dir(),
            )
            self.anomaly_processor.export_reports(
                clean_test,
                stage="test_raw",
                report_dir=self._report_dir(),
            )

            clean_train = self.anomaly_processor.transform(clean_train)
            clean_test = self.anomaly_processor.transform(clean_test)

        train_full = self.feature_engineer.build_basic_features(clean_train)
        test_full = self.feature_engineer.build_basic_features(clean_test)

        # NWP 必须在 build_basic_features() 之后合并，因为 merge key 需要 slot。
        train_full = self._merge_nwp_slot_features(train_full, stage="full_train")
        test_full = self._merge_nwp_slot_features(test_full, stage="test")

        # 全量重训阶段：可以使用所有训练集拟合价格画像。
        profile_full = self.feature_engineer.fit_price_profile(train_full)
        train_full = self.feature_engineer.apply_price_profile(train_full, profile_full)
        test_full = self.feature_engineer.apply_price_profile(test_full, profile_full)

        feature_cols = self.feature_engineer.get_model_features()
        self._log_feature_usage(train_full, feature_cols, stage="full")

        X_train, fill_values = self.feature_engineer.prepare_matrix(
            train_full,
            feature_cols,
            fill_values=None,
        )

        X_test, _ = self.feature_engineer.prepare_matrix(
            test_full,
            feature_cols,
            fill_values=fill_values,
        )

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
