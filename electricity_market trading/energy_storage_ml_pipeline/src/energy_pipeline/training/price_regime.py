"""Point-level price regime probability features for strategy selection.

This module intentionally does not expose true price labels to test-time
features.  It uses true prices only inside the training split to define manual
low/high/negative/spike regimes, then trains lightweight tabular models to
predict those regimes from already-available market/weather features.

For training candidates, probabilities can be generated out-of-fold so the
window selector sees the same noisy, out-of-sample style signals it will see on
validation/test.  The resulting columns are point-level probabilities such as
``price_regime_low_prob``; ``window_rerank.build_candidate_dataset`` then turns
them into charge/discharge window statistics.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from ..models.registry import ModelRegistry
from ..utils.config_utils import get_config, namespace_to_dict
from ..utils.logging import get_logger


@dataclass
class PriceRegimeFeatureResult:
    """Augmented frames and diagnostics produced by ``PriceRegimeFeatureBuilder``."""

    train_frame: pd.DataFrame
    eval_frame: pd.DataFrame
    report: dict[str, Any]


class PriceRegimeFeatureBuilder:
    """Build price regime probabilities for strategy-layer features.

    Labels are defined from true price only on the training side:
    - low: price <= train low quantile or configured absolute threshold;
    - negative: price < configured negative threshold, usually 0;
    - high: price >= train high quantile or configured absolute threshold;
    - spike: within-day absolute price change above a train quantile.
    - daily_low: price is in the low quantile within that day;
    - daily_high: price is in the high quantile within that day.

    The true labels are never attached to validation/test frames.  Only
    predicted probabilities are appended to all frames.
    """

    def __init__(self, config: Any):
        self.config = config
        self.logger = get_logger(self.__class__.__name__)

    def enabled(self) -> bool:
        return bool(get_config(self.config, "window_decision.price_regime_features.enabled", False))

    def add_validation_features(self, dataset) -> PriceRegimeFeatureResult:
        """Fit on validation train split and add probabilities to train/valid frames."""
        return self._add_features(
            train_frame=dataset.train_frame,
            train_X=dataset.X_train,
            train_y=dataset.y_train,
            eval_frame=dataset.valid_frame,
            eval_X=dataset.X_valid,
            eval_y=dataset.y_valid,
            eval_name="valid",
        )

    def add_full_features(self, full_bundle) -> PriceRegimeFeatureResult:
        """Fit on full train split and add probabilities to full train/test frames."""
        return self._add_features(
            train_frame=full_bundle.train_frame,
            train_X=full_bundle.X_train,
            train_y=full_bundle.y_train,
            eval_frame=full_bundle.test_frame,
            eval_X=full_bundle.X_test,
            eval_y=None,
            eval_name="test",
        )

    def _add_features(
        self,
        train_frame: pd.DataFrame,
        train_X: pd.DataFrame,
        train_y: pd.Series,
        eval_frame: pd.DataFrame,
        eval_X: pd.DataFrame,
        eval_y: pd.Series | None,
        eval_name: str,
    ) -> PriceRegimeFeatureResult:
        if not self.enabled():
            return PriceRegimeFeatureResult(
                train_frame=train_frame.copy(),
                eval_frame=eval_frame.copy(),
                report={"enabled": False, "eval_name": eval_name},
            )

        thresholds = self._fit_thresholds(train_frame, train_y)
        train_labels = self._make_labels(train_frame, train_y, thresholds)
        if bool(get_config(self.config, "window_decision.price_regime_features.use_oof_train_probabilities", True)):
            train_prob = self._predict_oof_probabilities(train_frame, train_X, train_labels)
        else:
            train_prob = self._fit_predict_probabilities(train_X, train_labels, train_X)
        eval_prob = self._fit_predict_probabilities(train_X, train_labels, eval_X)

        train_output = self._append_probability_columns(train_frame, train_prob)
        eval_output = self._append_probability_columns(eval_frame, eval_prob)

        report = {
            "enabled": True,
            "eval_name": eval_name,
            "thresholds": thresholds,
            "labels": self._labels(),
            "train_rows": int(len(train_frame)),
            "eval_rows": int(len(eval_frame)),
            "train_label_rates": {col: float(train_labels[col].mean()) for col in train_labels.columns},
            "train_probability_means": {col: float(train_prob[col].mean()) for col in train_prob.columns},
            "eval_probability_means": {col: float(eval_prob[col].mean()) for col in eval_prob.columns},
        }
        if eval_y is not None:
            eval_labels = self._make_labels(eval_frame, eval_y, thresholds)
            report["eval_label_rates"] = {col: float(eval_labels[col].mean()) for col in eval_labels.columns}

        self.logger.info(
            "已生成价格区间概率特征: eval=%s, cols=%s, thresholds=%s",
            eval_name,
            list(train_prob.columns),
            thresholds,
        )
        return PriceRegimeFeatureResult(train_frame=train_output, eval_frame=eval_output, report=report)

    def _fit_thresholds(self, frame: pd.DataFrame, y: pd.Series) -> dict[str, float]:
        prices = pd.Series(np.asarray(y, dtype=float))
        low_abs = get_config(self.config, "window_decision.price_regime_features.low_price_threshold", None)
        high_abs = get_config(self.config, "window_decision.price_regime_features.high_price_threshold", None)
        low_q = float(get_config(self.config, "window_decision.price_regime_features.low_quantile", 0.15))
        high_q = float(get_config(self.config, "window_decision.price_regime_features.high_quantile", 0.85))
        negative_threshold = float(get_config(self.config, "window_decision.price_regime_features.negative_threshold", 0.0))

        spike_abs = get_config(self.config, "window_decision.price_regime_features.spike_abs_diff_threshold", None)
        spike_q = float(get_config(self.config, "window_decision.price_regime_features.spike_diff_quantile", 0.95))
        abs_diff = self._within_day_abs_diff(frame, prices)

        return {
            "low_price_threshold": float(low_abs) if low_abs is not None else float(prices.quantile(low_q)),
            "high_price_threshold": float(high_abs) if high_abs is not None else float(prices.quantile(high_q)),
            "negative_threshold": negative_threshold,
            "spike_abs_diff_threshold": float(spike_abs) if spike_abs is not None else float(abs_diff.quantile(spike_q)),
        }

    def _make_labels(
        self,
        frame: pd.DataFrame,
        y: pd.Series,
        thresholds: dict[str, float],
    ) -> pd.DataFrame:
        prices = pd.Series(np.asarray(y, dtype=float))
        abs_diff = self._within_day_abs_diff(frame, prices)
        labels: dict[str, np.ndarray] = {}
        for name in self._labels():
            if name == "low":
                labels[self._label_col(name)] = (prices <= thresholds["low_price_threshold"]).astype(int).to_numpy()
            elif name == "negative":
                labels[self._label_col(name)] = (prices < thresholds["negative_threshold"]).astype(int).to_numpy()
            elif name == "high":
                labels[self._label_col(name)] = (prices >= thresholds["high_price_threshold"]).astype(int).to_numpy()
            elif name == "spike":
                labels[self._label_col(name)] = (abs_diff >= thresholds["spike_abs_diff_threshold"]).astype(int).to_numpy()
            elif name == "daily_low":
                labels[self._label_col(name)] = self._daily_quantile_label(
                    frame=frame,
                    prices=prices,
                    quantile=float(get_config(
                        self.config,
                        "window_decision.price_regime_features.daily_low_quantile",
                        0.20,
                    )),
                    side="low",
                )
            elif name == "daily_high":
                labels[self._label_col(name)] = self._daily_quantile_label(
                    frame=frame,
                    prices=prices,
                    quantile=float(get_config(
                        self.config,
                        "window_decision.price_regime_features.daily_high_quantile",
                        0.80,
                    )),
                    side="high",
                )
            else:
                raise ValueError(f"未知 price regime label: {name}")
        return pd.DataFrame(labels, index=np.arange(len(prices)))

    def _daily_quantile_label(
        self,
        frame: pd.DataFrame,
        prices: pd.Series,
        quantile: float,
        side: str,
    ) -> np.ndarray:
        """Label relative low/high intervals inside each complete day.

        LOW-A used global thresholds and collapsed low price into roughly
        zero/negative price.  Storage arbitrage, however, searches daily charge
        and discharge windows.  LOW-B therefore marks the bottom/top portion
        inside every day, making the auxiliary task align with the submission
        strategy's within-day ranking problem.
        """
        datetime_col = self.config.data.datetime_col
        helper = pd.DataFrame(
            {
                "dt": pd.to_datetime(frame[datetime_col]).to_numpy(),
                "price": np.asarray(prices, dtype=float),
            }
        )
        helper["date"] = helper["dt"].dt.date
        labels = np.zeros(len(helper), dtype=int)
        for _, group in helper.groupby("date", sort=False):
            idx = group.index.to_numpy()
            if len(idx) == 0:
                continue
            q = float(group["price"].quantile(float(quantile)))
            if side == "low":
                labels[idx] = (group["price"].to_numpy(dtype=float) <= q).astype(int)
            elif side == "high":
                labels[idx] = (group["price"].to_numpy(dtype=float) >= q).astype(int)
            else:
                raise ValueError(f"未知 daily quantile side: {side}")
        return labels

    def _within_day_abs_diff(self, frame: pd.DataFrame, prices: pd.Series) -> pd.Series:
        datetime_col = self.config.data.datetime_col
        helper = pd.DataFrame(
            {
                "dt": pd.to_datetime(frame[datetime_col]).to_numpy(),
                "price": np.asarray(prices, dtype=float),
            }
        )
        helper["date"] = helper["dt"].dt.date
        return helper.groupby("date", sort=False)["price"].diff().abs().fillna(0.0)

    def _predict_oof_probabilities(
        self,
        train_frame: pd.DataFrame,
        train_X: pd.DataFrame,
        train_labels: pd.DataFrame,
    ) -> pd.DataFrame:
        n_rows = len(train_X)
        dates = pd.to_datetime(train_frame[self.config.data.datetime_col]).dt.date
        unique_dates = np.array(sorted(dates.unique()))
        n_folds = int(get_config(self.config, "window_decision.price_regime_features.oof_folds", 5))
        n_folds = max(2, min(n_folds, len(unique_dates)))
        fold_dates = [arr for arr in np.array_split(unique_dates, n_folds) if len(arr) > 0]
        all_idx = np.arange(n_rows)
        output = pd.DataFrame(index=np.arange(n_rows))

        for label_col in train_labels.columns:
            pred = np.full(n_rows, np.nan, dtype=float)
            y = train_labels[label_col].astype(float)
            for fold_idx, valid_dates in enumerate(fold_dates, start=1):
                valid_mask = dates.isin(set(valid_dates)).to_numpy()
                train_idx = all_idx[~valid_mask]
                valid_idx = all_idx[valid_mask]
                if len(train_idx) == 0 or len(valid_idx) == 0:
                    continue
                pred[valid_idx] = self._fit_one_label_predict(
                    train_X.iloc[train_idx],
                    y.iloc[train_idx],
                    train_X.iloc[valid_idx],
                    model_name=f"price_regime_{label_col}_oof_{fold_idx}",
                )
            missing = int(np.isnan(pred).sum())
            if missing > 0:
                raise RuntimeError(f"{label_col} OOF 价格区间概率缺失 {missing} 行。")
            output[self._prob_col_from_label(label_col)] = np.clip(pred, 0.0, 1.0)
        return output

    def _fit_predict_probabilities(
        self,
        train_X: pd.DataFrame,
        train_labels: pd.DataFrame,
        eval_X: pd.DataFrame,
    ) -> pd.DataFrame:
        output = pd.DataFrame(index=np.arange(len(eval_X)))
        for label_col in train_labels.columns:
            pred = self._fit_one_label_predict(
                train_X,
                train_labels[label_col].astype(float),
                eval_X,
                model_name=f"price_regime_{label_col}_full",
            )
            output[self._prob_col_from_label(label_col)] = np.clip(pred, 0.0, 1.0)
        return output

    def _fit_one_label_predict(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_eval: pd.DataFrame,
        model_name: str,
    ) -> np.ndarray:
        if y_train.nunique(dropna=False) <= 1:
            return np.full(len(X_eval), float(y_train.iloc[0]), dtype=float)

        model_cfg = namespace_to_dict(get_config(self.config, "window_decision.price_regime_features.model", {})) or {}
        class_key = str(model_cfg.get("class_key", "extra_trees"))
        params = namespace_to_dict(model_cfg.get("params", {})) or {}
        model = ModelRegistry.create(class_key, model_name, params=params)
        model.fit(X_train, y_train)
        return np.asarray(model.predict(X_eval), dtype=float)

    def _append_probability_columns(self, frame: pd.DataFrame, prob: pd.DataFrame) -> pd.DataFrame:
        if len(frame) != len(prob):
            raise ValueError(f"价格区间概率行数不匹配: frame={len(frame)}, prob={len(prob)}")
        output = frame.copy().reset_index(drop=True)
        for col in prob.columns:
            output[col] = prob[col].to_numpy(dtype=float)
        return output

    def _labels(self) -> list[str]:
        return [str(v) for v in list(get_config(
            self.config,
            "window_decision.price_regime_features.labels",
            ["low", "negative", "high", "spike"],
        ))]

    @staticmethod
    def _label_col(name: str) -> str:
        return f"{name}_label"

    @staticmethod
    def _prob_col_from_label(label_col: str) -> str:
        if not label_col.endswith("_label"):
            raise ValueError(f"价格区间标签列名必须以 _label 结尾: {label_col}")
        name = label_col[: -len("_label")]
        return f"price_regime_{name}_prob"
