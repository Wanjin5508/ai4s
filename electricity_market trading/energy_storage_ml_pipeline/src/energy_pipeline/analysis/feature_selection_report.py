"""Static feature quality and redundancy reports.

These reports are intentionally lightweight: they do not train models and do
not change feature selection.  Their job is to identify obvious candidates for
later allowlist/blocklist/top-k experiments under a reproducible config.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from ..data.feature_catalog import feature_group, feature_priority
from ..utils.config_utils import get_config


@dataclass
class FeatureSelectionReports:
    quality: pd.DataFrame
    correlations: pd.DataFrame
    group_summary: pd.DataFrame


def build_feature_selection_reports(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_valid: pd.DataFrame | None,
    y_valid: pd.Series | None,
    config: Any,
) -> FeatureSelectionReports:
    """Build feature quality, redundancy and group summary reports."""
    max_missing_ratio = float(get_config(config, "feature_selection.report.max_missing_ratio", 0.2))
    near_zero_variance_threshold = float(
        get_config(config, "feature_selection.report.near_zero_variance_threshold", 1.0e-8)
    )
    correlation_threshold = float(get_config(config, "feature_selection.report.correlation_threshold", 0.98))
    psi_bins = int(get_config(config, "feature_selection.report.psi_bins", 10))

    quality = _build_quality_report(
        X_train=X_train,
        y_train=y_train,
        X_valid=X_valid,
        y_valid=y_valid,
        max_missing_ratio=max_missing_ratio,
        near_zero_variance_threshold=near_zero_variance_threshold,
        psi_bins=psi_bins,
    )
    correlations = _build_correlation_report(X_train=X_train, threshold=correlation_threshold)
    group_summary = _build_group_summary(quality)
    return FeatureSelectionReports(quality=quality, correlations=correlations, group_summary=group_summary)


def _build_quality_report(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_valid: pd.DataFrame | None,
    y_valid: pd.Series | None,
    max_missing_ratio: float,
    near_zero_variance_threshold: float,
    psi_bins: int,
) -> pd.DataFrame:
    rows = []
    y_train_numeric = pd.to_numeric(y_train, errors="coerce")
    y_valid_numeric = pd.to_numeric(y_valid, errors="coerce") if y_valid is not None else None

    for feature in X_train.columns:
        train_col = pd.to_numeric(X_train[feature], errors="coerce").replace([np.inf, -np.inf], np.nan)
        valid_col = (
            pd.to_numeric(X_valid[feature], errors="coerce").replace([np.inf, -np.inf], np.nan)
            if X_valid is not None and feature in X_valid
            else None
        )
        train_missing = float(train_col.isna().mean())
        valid_missing = float(valid_col.isna().mean()) if valid_col is not None else np.nan
        train_nunique = int(train_col.nunique(dropna=True))
        train_std = float(train_col.std(skipna=True)) if len(train_col) else np.nan
        train_var = float(train_col.var(skipna=True)) if len(train_col) else np.nan
        valid_std = float(valid_col.std(skipna=True)) if valid_col is not None and len(valid_col) else np.nan

        corr_train = _safe_corr(train_col, y_train_numeric, method="pearson")
        corr_train_spearman = _safe_corr(train_col, y_train_numeric, method="spearman")
        corr_valid = _safe_corr(valid_col, y_valid_numeric, method="pearson") if valid_col is not None and y_valid_numeric is not None else np.nan

        train_mean = float(train_col.mean(skipna=True)) if len(train_col) else np.nan
        valid_mean = float(valid_col.mean(skipna=True)) if valid_col is not None and len(valid_col) else np.nan
        standardized_mean_diff = _standardized_mean_diff(train_col, valid_col)
        psi = _psi(train_col, valid_col, bins=psi_bins) if valid_col is not None else np.nan

        near_zero_variance = bool(np.isfinite(train_var) and train_var <= near_zero_variance_threshold)
        high_missing = bool(train_missing > max_missing_ratio or (np.isfinite(valid_missing) and valid_missing > max_missing_ratio))
        constant = train_nunique <= 1

        rows.append(
            {
                "feature": feature,
                "group": feature_group(feature),
                "priority": feature_priority(feature),
                "train_missing_ratio": train_missing,
                "valid_missing_ratio": valid_missing,
                "train_nunique": train_nunique,
                "train_mean": train_mean,
                "valid_mean": valid_mean,
                "train_std": train_std,
                "valid_std": valid_std,
                "train_variance": train_var,
                "near_zero_variance": near_zero_variance,
                "constant": bool(constant),
                "high_missing": high_missing,
                "pearson_corr_target_train": corr_train,
                "spearman_corr_target_train": corr_train_spearman,
                "pearson_corr_target_valid": corr_valid,
                "abs_pearson_corr_target_train": abs(corr_train) if np.isfinite(corr_train) else np.nan,
                "standardized_mean_diff_train_valid": standardized_mean_diff,
                "psi_train_valid": psi,
                "static_drop_candidate": bool(constant or near_zero_variance or high_missing),
            }
        )

    report = pd.DataFrame(rows)
    if len(report) == 0:
        return report
    return report.sort_values(
        by=["static_drop_candidate", "priority", "abs_pearson_corr_target_train", "feature"],
        ascending=[False, True, False, True],
    ).reset_index(drop=True)


def _build_correlation_report(X_train: pd.DataFrame, threshold: float) -> pd.DataFrame:
    numeric = X_train.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    if numeric.shape[1] <= 1:
        return pd.DataFrame()
    corr = numeric.corr(method="pearson")
    records = []
    columns = list(corr.columns)
    for i, feature_a in enumerate(columns):
        for j in range(i + 1, len(columns)):
            feature_b = columns[j]
            value = corr.iat[i, j]
            if not np.isfinite(value) or abs(value) < threshold:
                continue
            keep, drop = _choose_representative(feature_a, feature_b)
            records.append(
                {
                    "feature_a": feature_a,
                    "feature_b": feature_b,
                    "corr": float(value),
                    "abs_corr": float(abs(value)),
                    "feature_a_group": feature_group(feature_a),
                    "feature_b_group": feature_group(feature_b),
                    "recommended_keep": keep,
                    "recommended_drop_candidate": drop,
                }
            )
    if not records:
        return pd.DataFrame(
            columns=[
                "feature_a",
                "feature_b",
                "corr",
                "abs_corr",
                "feature_a_group",
                "feature_b_group",
                "recommended_keep",
                "recommended_drop_candidate",
            ]
        )
    return pd.DataFrame(records).sort_values(by=["abs_corr", "recommended_drop_candidate"], ascending=[False, True]).reset_index(drop=True)


def _build_group_summary(quality: pd.DataFrame) -> pd.DataFrame:
    if len(quality) == 0:
        return pd.DataFrame()
    grouped = quality.groupby("group", dropna=False)
    summary = grouped.agg(
        feature_count=("feature", "count"),
        static_drop_candidates=("static_drop_candidate", "sum"),
        mean_abs_corr_target=("abs_pearson_corr_target_train", "mean"),
        max_abs_corr_target=("abs_pearson_corr_target_train", "max"),
        mean_train_missing_ratio=("train_missing_ratio", "mean"),
        mean_psi_train_valid=("psi_train_valid", "mean"),
    ).reset_index()
    return summary.sort_values(by=["feature_count", "group"], ascending=[False, True]).reset_index(drop=True)


def _safe_corr(a: pd.Series | None, b: pd.Series | None, method: str) -> float:
    if a is None or b is None:
        return np.nan
    frame = pd.concat([a, b], axis=1).dropna()
    if len(frame) < 3:
        return np.nan
    if frame.iloc[:, 0].nunique() <= 1 or frame.iloc[:, 1].nunique() <= 1:
        return np.nan
    if method == "spearman":
        # Avoid scipy dependency: Spearman is Pearson correlation on ranks.
        left = frame.iloc[:, 0].rank(method="average")
        right = frame.iloc[:, 1].rank(method="average")
        return float(left.corr(right, method="pearson"))
    return float(frame.iloc[:, 0].corr(frame.iloc[:, 1], method=method))


def _standardized_mean_diff(train_col: pd.Series, valid_col: pd.Series | None) -> float:
    if valid_col is None:
        return np.nan
    train = train_col.dropna()
    valid = valid_col.dropna()
    if len(train) == 0 or len(valid) == 0:
        return np.nan
    denom = np.sqrt((float(train.var()) + float(valid.var())) / 2.0)
    if not np.isfinite(denom) or denom <= 1e-12:
        return 0.0
    return float((float(valid.mean()) - float(train.mean())) / denom)


def _psi(train_col: pd.Series, valid_col: pd.Series, bins: int) -> float:
    train = train_col.dropna().astype(float)
    valid = valid_col.dropna().astype(float)
    if len(train) == 0 or len(valid) == 0 or train.nunique() <= 1:
        return np.nan
    quantiles = np.linspace(0, 1, max(2, bins) + 1)
    edges = np.unique(np.nanquantile(train, quantiles))
    if len(edges) <= 2:
        return np.nan
    edges[0] = -np.inf
    edges[-1] = np.inf
    train_counts = pd.cut(train, bins=edges, include_lowest=True).value_counts(sort=False).astype(float)
    valid_counts = pd.cut(valid, bins=edges, include_lowest=True).value_counts(sort=False).astype(float)
    train_pct = (train_counts + 1e-6) / (float(train_counts.sum()) + 1e-6 * len(train_counts))
    valid_pct = (valid_counts + 1e-6) / (float(valid_counts.sum()) + 1e-6 * len(valid_counts))
    return float(np.sum((valid_pct - train_pct) * np.log(valid_pct / train_pct)))


def _choose_representative(feature_a: str, feature_b: str) -> tuple[str, str]:
    priority_a = feature_priority(feature_a)
    priority_b = feature_priority(feature_b)
    if priority_a < priority_b:
        return feature_a, feature_b
    if priority_b < priority_a:
        return feature_b, feature_a
    return (feature_a, feature_b) if feature_a <= feature_b else (feature_b, feature_a)
