"""Daily decision model aligned with storage arbitrage profit.

The price models in this project predict 96 point prices and are usually
trained with pointwise losses such as RMSE/Huber.  The competition target is
different: a submission only receives value from choosing profitable charge /
discharge windows and from avoiding days where the model is not confident.

This module therefore keeps the proven price backbone unchanged and adds a
small day-level decision model on top of it.  The first supported mode is
``trade_gate``:

1. Build oracle day labels from true training prices:
   ``trade = oracle_profit > floor`` and coarse charge/discharge periods.
2. Build compact daily features from boundary forecasts, weather summaries and
   price-backbone diagnostics.
3. Train a tiny multi-head MLP with classification losses instead of price
   Huber loss.
4. Search a validation threshold on ``p_trade`` and zero out low-confidence
   test days only when validation profit justifies it.

When ``daily_decision.enabled`` is false, no code in this module is called.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from ..optimization.threshold_search import optimize_one_day_strategy
from ..utils.config_utils import get_config, namespace_to_dict
from ..utils.logging import get_logger


def _require_torch():
    try:
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
    except Exception as exc:  # pragma: no cover - optional dependency
        raise ImportError(
            "启用了 daily_decision 深度日级决策模型，但当前环境未安装 torch。"
        ) from exc
    return torch, nn, F


@dataclass
class DailyDecisionResult:
    """Result bundle exported by ``DailyDecisionGate``."""

    selected_threshold: float | None
    best_threshold: float
    applied_to_main: bool
    base_valid_mean_daily_profit: float
    best_valid_mean_daily_profit: float
    candidate_submission: pd.DataFrame
    final_submission: pd.DataFrame
    train_labels: pd.DataFrame
    valid_predictions: pd.DataFrame
    test_predictions: pd.DataFrame
    threshold_report: pd.DataFrame
    summary: dict[str, Any]


class _DailyDecisionMLP:
    """Small PyTorch multi-head MLP for day-level decisions.

    The model is intentionally tiny.  The available supervised samples are
    complete days rather than 15-minute rows, so increasing capacity is more
    likely to fit validation-month noise than to improve online arbitrage.
    """

    def __init__(self, params: dict[str, Any], loss_weights: dict[str, float]):
        self.params = params
        self.loss_weights = loss_weights
        self.feature_cols_: list[str] = []
        self.fill_values_: pd.Series | None = None
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None
        self.profit_mean_: float = 0.0
        self.profit_std_: float = 1.0
        self.model_ = None

    def fit(self, X: pd.DataFrame, labels: pd.DataFrame) -> "_DailyDecisionMLP":
        torch, nn, F = _require_torch()
        self._set_seed()

        self.feature_cols_ = list(X.columns)
        X_numeric = X.apply(pd.to_numeric, errors="coerce")
        self.fill_values_ = X_numeric.median(axis=0).fillna(0.0)
        X_filled = X_numeric.fillna(self.fill_values_)
        values = X_filled.to_numpy(dtype=np.float32)
        self.mean_ = values.mean(axis=0)
        self.std_ = values.std(axis=0)
        self.std_ = np.where(self.std_ < 1e-6, 1.0, self.std_)
        X_scaled = (values - self.mean_) / self.std_

        y_trade = labels["label_trade"].to_numpy(dtype=np.float32)
        y_charge = labels["label_charge_period"].to_numpy(dtype=np.int64)
        y_discharge = labels["label_discharge_period"].to_numpy(dtype=np.int64)
        profit_target_col = "label_profit_target" if "label_profit_target" in labels.columns else "oracle_profit"
        y_profit = labels[profit_target_col].to_numpy(dtype=np.float32)
        self.profit_mean_ = float(np.mean(y_profit))
        self.profit_std_ = float(np.std(y_profit))
        if self.profit_std_ < 1e-6:
            self.profit_std_ = 1.0
        y_profit_scaled = (y_profit - self.profit_mean_) / self.profit_std_

        device = self._resolve_device(torch)
        self.model_ = self._build_network(nn, input_dim=X_scaled.shape[1])
        self.model_.to(device)

        X_tensor = torch.as_tensor(X_scaled, dtype=torch.float32)
        y_trade_tensor = torch.as_tensor(y_trade, dtype=torch.float32)
        y_charge_tensor = torch.as_tensor(y_charge, dtype=torch.long)
        y_discharge_tensor = torch.as_tensor(y_discharge, dtype=torch.long)
        y_profit_tensor = torch.as_tensor(y_profit_scaled, dtype=torch.float32)

        train_idx, valid_idx = self._train_valid_indices(len(X_scaled))
        pos = float(y_trade[train_idx].sum()) if len(train_idx) else float(y_trade.sum())
        neg = float(len(train_idx) - pos) if len(train_idx) else float(len(y_trade) - y_trade.sum())
        pos_weight_value = neg / pos if pos > 0 and neg > 0 else 1.0
        bce_loss = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight_value, dtype=torch.float32, device=device))

        optimizer = torch.optim.AdamW(
            self.model_.parameters(),
            lr=float(self.params.get("lr", 1e-3)),
            weight_decay=float(self.params.get("weight_decay", 1e-4)),
        )

        batch_size = int(self.params.get("batch_size", 32))
        epochs = int(self.params.get("epochs", 200))
        patience = int(self.params.get("early_stopping_patience", 20))
        rng = np.random.default_rng(int(self.params.get("random_state", 42)))

        best_loss = np.inf
        best_state = None
        stale = 0

        for _ in range(epochs):
            self.model_.train()
            shuffled = rng.permutation(train_idx)
            for start in range(0, len(shuffled), batch_size):
                batch_idx = shuffled[start : start + batch_size]
                loss = self._batch_loss(
                    torch=torch,
                    F=F,
                    bce_loss=bce_loss,
                    indices=batch_idx,
                    tensors=(X_tensor, y_trade_tensor, y_charge_tensor, y_discharge_tensor, y_profit_tensor),
                    device=device,
                )
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    self.model_.parameters(),
                    max_norm=float(self.params.get("grad_clip", 1.0)),
                )
                optimizer.step()

            valid_loss = float(
                self._batch_loss(
                    torch=torch,
                    F=F,
                    bce_loss=bce_loss,
                    indices=valid_idx,
                    tensors=(X_tensor, y_trade_tensor, y_charge_tensor, y_discharge_tensor, y_profit_tensor),
                    device=device,
                ).detach().cpu()
            )
            if valid_loss < best_loss - 1e-6:
                best_loss = valid_loss
                best_state = {k: v.detach().cpu().clone() for k, v in self.model_.state_dict().items()}
                stale = 0
            else:
                stale += 1
                if stale >= patience:
                    break

        if best_state is not None:
            self.model_.load_state_dict(best_state)
        self.model_.to(device)
        return self

    def predict(self, X: pd.DataFrame) -> pd.DataFrame:
        if self.model_ is None or self.fill_values_ is None or self.mean_ is None or self.std_ is None:
            raise RuntimeError("DailyDecisionMLP 尚未训练。")
        torch, _, F = _require_torch()
        missing = [col for col in self.feature_cols_ if col not in X.columns]
        if missing:
            raise KeyError(f"daily_decision predict 缺少训练时特征列: {missing}")

        X_numeric = X[self.feature_cols_].apply(pd.to_numeric, errors="coerce")
        X_filled = X_numeric.fillna(self.fill_values_)
        values = X_filled.to_numpy(dtype=np.float32)
        X_scaled = (values - self.mean_) / self.std_

        device = self._resolve_device(torch)
        self.model_.to(device)
        self.model_.eval()
        batch_size = int(self.params.get("predict_batch_size", self.params.get("batch_size", 32)))
        rows = []

        with torch.no_grad():
            tensor = torch.as_tensor(X_scaled, dtype=torch.float32)
            for start in range(0, len(tensor), batch_size):
                xb = tensor[start : start + batch_size].to(device)
                trade_logit, charge_logit, discharge_logit, profit_scaled = self.model_(xb)
                p_trade = torch.sigmoid(trade_logit).detach().cpu().numpy()
                p_charge = F.softmax(charge_logit, dim=1).detach().cpu().numpy()
                p_discharge = F.softmax(discharge_logit, dim=1).detach().cpu().numpy()
                profit_pred = (
                    profit_scaled.detach().cpu().numpy() * float(self.profit_std_)
                    + float(self.profit_mean_)
                )
                for i in range(len(p_trade)):
                    rows.append(
                        {
                            "p_trade": float(p_trade[i]),
                            "p_charge_early": float(p_charge[i, 0]),
                            "p_charge_mid": float(p_charge[i, 1]),
                            "p_charge_late": float(p_charge[i, 2]),
                            "p_discharge_early": float(p_discharge[i, 0]),
                            "p_discharge_mid": float(p_discharge[i, 1]),
                            "p_discharge_late": float(p_discharge[i, 2]),
                            "pred_oracle_profit": float(profit_pred[i]),
                            "pred_charge_period": int(np.argmax(p_charge[i])),
                            "pred_discharge_period": int(np.argmax(p_discharge[i])),
                        }
                    )

        return pd.DataFrame(rows, index=X.index)

    def _batch_loss(self, torch, F, bce_loss, indices: np.ndarray, tensors, device):
        X_tensor, y_trade, y_charge, y_discharge, y_profit = tensors
        if len(indices) == 0:
            indices = np.arange(len(X_tensor))
        idx = torch.as_tensor(indices, dtype=torch.long)
        xb = X_tensor[idx].to(device)
        trade_target = y_trade[idx].to(device)
        charge_target = y_charge[idx].to(device)
        discharge_target = y_discharge[idx].to(device)
        profit_target = y_profit[idx].to(device)

        trade_logit, charge_logit, discharge_logit, profit_pred = self.model_(xb)
        loss_trade = bce_loss(trade_logit, trade_target)
        loss_charge = F.cross_entropy(charge_logit, charge_target)
        loss_discharge = F.cross_entropy(discharge_logit, discharge_target)
        loss_profit = F.smooth_l1_loss(profit_pred, profit_target)
        return (
            float(self.loss_weights.get("trade", 0.50)) * loss_trade
            + float(self.loss_weights.get("charge_period", 0.25)) * loss_charge
            + float(self.loss_weights.get("discharge_period", 0.25)) * loss_discharge
            + float(self.loss_weights.get("profit_aux", 0.10)) * loss_profit
        )

    def _build_network(self, nn, input_dim: int):
        hidden_sizes = [int(v) for v in list(self.params.get("hidden_sizes", [32, 16]))]
        dropout = float(self.params.get("dropout", 0.10))

        class DailyDecisionNet(nn.Module):
            def __init__(self):
                super().__init__()
                layers = []
                last_dim = input_dim
                for hidden in hidden_sizes:
                    layers.append(nn.Linear(last_dim, hidden))
                    layers.append(nn.ReLU())
                    if dropout > 0:
                        layers.append(nn.Dropout(dropout))
                    last_dim = hidden
                self.encoder = nn.Sequential(*layers)
                self.trade_head = nn.Linear(last_dim, 1)
                self.charge_head = nn.Linear(last_dim, 3)
                self.discharge_head = nn.Linear(last_dim, 3)
                self.profit_head = nn.Linear(last_dim, 1)

            def forward(self, x):
                h = self.encoder(x)
                return (
                    self.trade_head(h).squeeze(-1),
                    self.charge_head(h),
                    self.discharge_head(h),
                    self.profit_head(h).squeeze(-1),
                )

        return DailyDecisionNet()

    def _train_valid_indices(self, n_rows: int) -> tuple[np.ndarray, np.ndarray]:
        if n_rows <= 3:
            idx = np.arange(n_rows)
            return idx, idx
        val_fraction = float(self.params.get("validation_fraction", 0.15))
        n_val = max(1, int(round(n_rows * val_fraction)))
        n_val = min(n_val, max(1, n_rows // 3))
        train_idx = np.arange(0, n_rows - n_val)
        valid_idx = np.arange(n_rows - n_val, n_rows)
        return train_idx, valid_idx

    def _resolve_device(self, torch):
        device = str(self.params.get("device", "cpu")).lower()
        if device == "auto":
            if torch.cuda.is_available():
                return torch.device("cuda")
            if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                return torch.device("mps")
            return torch.device("cpu")
        return torch.device(device)

    def _set_seed(self) -> None:
        seed = int(self.params.get("random_state", 42))
        np.random.seed(seed)
        try:
            torch, _, _ = _require_torch()
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)
        except ImportError:
            return


class DailyDecisionGate:
    """Train, validate and apply the e16 day-level trade gate."""

    def __init__(self, config: Any):
        self.config = config
        self.logger = get_logger(self.__class__.__name__)

    def fit_select_apply(
        self,
        dataset,
        train_price_pred: np.ndarray,
        valid_price_pred: np.ndarray,
        full_bundle,
        full_train_price_pred: np.ndarray,
        test_price_pred: np.ndarray,
        price_threshold: float,
        price_only_submission: pd.DataFrame,
    ) -> DailyDecisionResult:
        """Fit daily decision model and apply the selected trade gate.

        Validation uses ``dataset.train_frame`` to fit and ``dataset.valid_frame``
        to choose the probability threshold.  The final test gate is refit on
        all complete training days and then applied to the already generated
        price-only submission.
        """
        self._validate_mode()
        train_daily = self._build_daily_supervised_frame(
            dataset.train_frame,
            train_price_pred,
            require_target=True,
            price_threshold=price_threshold,
        )
        valid_daily = self._build_daily_supervised_frame(
            dataset.valid_frame,
            valid_price_pred,
            require_target=True,
            price_threshold=price_threshold,
        )

        model = self._fit_model(train_daily)
        valid_pred = self._attach_predictions(valid_daily, model.predict(valid_daily.features))
        threshold_report = self._search_trade_threshold(
            valid_daily=valid_daily,
            valid_predictions=valid_pred,
            valid_frame=dataset.valid_frame,
            valid_price_pred=valid_price_pred,
            price_threshold=price_threshold,
        )

        best_row = threshold_report.iloc[0]
        base_row = threshold_report[threshold_report["threshold"].isna()].iloc[0]
        best_threshold = float(best_row["threshold"])
        base_profit = float(base_row["mean_daily_profit"])
        best_profit = float(best_row["mean_daily_profit"])
        min_gain = float(get_config(self.config, "daily_decision.selection.min_validation_gain", 0.0))
        max_drop_ratio = float(get_config(self.config, "daily_decision.selection.max_trade_day_drop_ratio", 1.0))
        base_trade_days = max(1, int(base_row["trade_days"]))
        trade_day_drop_ratio = max(0.0, (base_trade_days - int(best_row["trade_days"])) / base_trade_days)
        applied_to_main = (best_profit >= base_profit + min_gain) and (trade_day_drop_ratio <= max_drop_ratio)
        selected_threshold = best_threshold if applied_to_main else None

        self.logger.info(
            "daily_decision 验证: base=%.6f, best=%.6f, th=%.3f, applied=%s",
            base_profit,
            best_profit,
            best_threshold,
            applied_to_main,
        )

        full_daily = self._build_daily_supervised_frame(
            full_bundle.train_frame,
            full_train_price_pred,
            require_target=True,
            price_threshold=price_threshold,
        )
        test_daily = self._build_daily_supervised_frame(
            full_bundle.test_frame,
            test_price_pred,
            require_target=False,
            price_threshold=price_threshold,
        )
        final_model = self._fit_model(full_daily)
        test_pred = self._attach_predictions(test_daily, final_model.predict(test_daily.features))

        candidate_submission = self._apply_gate_to_submission(
            submission=price_only_submission,
            daily_predictions=test_pred,
            threshold=best_threshold,
        )
        final_submission = (
            self._apply_gate_to_submission(
                submission=price_only_submission,
                daily_predictions=test_pred,
                threshold=float(selected_threshold),
            )
            if applied_to_main and selected_threshold is not None
            else price_only_submission.copy()
        )

        summary = {
            "mode": str(get_config(self.config, "daily_decision.mode", "trade_gate")),
            "base_backbone": str(get_config(self.config, "daily_decision.base_backbone", "")),
            "base_valid_mean_daily_profit": base_profit,
            "best_valid_mean_daily_profit": best_profit,
            "best_threshold": best_threshold,
            "selected_threshold": selected_threshold,
            "applied_to_main": bool(applied_to_main),
            "min_validation_gain": min_gain,
            "trade_day_drop_ratio": trade_day_drop_ratio,
            "train_days": int(len(train_daily.labels)),
            "valid_days": int(len(valid_pred)),
            "test_days": int(len(test_pred)),
            "train_trade_positive_rate": float(train_daily.labels["label_trade"].mean()),
            "label_target": str(get_config(self.config, "daily_decision.label.target", "oracle_profit")),
            "train_trade_profit_floor": float(train_daily.labels["trade_profit_floor"].iloc[0])
            if len(train_daily.labels) and "trade_profit_floor" in train_daily.labels.columns
            else None,
        }

        return DailyDecisionResult(
            selected_threshold=selected_threshold,
            best_threshold=best_threshold,
            applied_to_main=bool(applied_to_main),
            base_valid_mean_daily_profit=base_profit,
            best_valid_mean_daily_profit=best_profit,
            candidate_submission=candidate_submission,
            final_submission=final_submission,
            train_labels=train_daily.labels.copy(),
            valid_predictions=valid_pred,
            test_predictions=test_pred,
            threshold_report=threshold_report,
            summary=summary,
        )

    def _validate_mode(self) -> None:
        mode = str(get_config(self.config, "daily_decision.mode", "trade_gate"))
        if mode != "trade_gate":
            raise NotImplementedError(
                "daily_decision 当前仅实现 e16 第一阶段 trade_gate；"
                f"配置 mode={mode} 需要后续 DL-D2/DL-D3 代码。"
            )

    def _fit_model(self, daily) -> _DailyDecisionMLP:
        model_params = namespace_to_dict(get_config(self.config, "daily_decision.model", {})) or {}
        loss_weights = namespace_to_dict(get_config(self.config, "daily_decision.loss_weights", {})) or {}
        model = _DailyDecisionMLP(params=model_params, loss_weights=loss_weights)
        model.fit(daily.features, daily.labels)
        return model

    def _build_daily_supervised_frame(
        self,
        frame: pd.DataFrame,
        price_pred: np.ndarray,
        require_target: bool,
        price_threshold: float,
    ):
        datetime_col = self.config.data.datetime_col
        target_col = self.config.data.target_col
        points_per_day = int(get_config(self.config, "backtest.strategy_params.points_per_day", 96))
        if len(frame) != len(price_pred):
            raise ValueError(f"daily_decision price_pred 长度不匹配: frame={len(frame)}, pred={len(price_pred)}")

        df = frame.copy()
        df[datetime_col] = pd.to_datetime(df[datetime_col])
        df = df.sort_values(datetime_col).reset_index(drop=True)
        df["date"] = df[datetime_col].dt.date
        df["__pred_price__"] = np.asarray(price_pred, dtype=float)

        feature_records = []
        label_records = []
        meta_records = []

        for date, group in df.groupby("date", sort=True):
            if len(group) != points_per_day:
                continue
            feature_records.append(self._daily_feature_record(date, group))
            meta_records.append({"date": date})
            if require_target:
                if target_col not in group.columns:
                    raise KeyError(f"daily_decision 构造标签需要真实价格列: {target_col}")
                label_records.append(
                    self._daily_label_record(
                        date=date,
                        true_prices=group[target_col].to_numpy(dtype=float),
                        pred_prices=group["__pred_price__"].to_numpy(dtype=float),
                        price_threshold=float(price_threshold),
                    )
                )

        features = pd.DataFrame(feature_records)
        labels = pd.DataFrame(label_records) if require_target else pd.DataFrame({"date": features["date"]})
        if len(features) == 0:
            raise ValueError("daily_decision 没有构造出任何完整日特征。")
        features = features.sort_values("date").reset_index(drop=True)
        labels = labels.sort_values("date").reset_index(drop=True)
        if require_target:
            labels = self._apply_trade_label_floor(labels)
        meta = pd.DataFrame(meta_records).sort_values("date").reset_index(drop=True)

        feature_matrix = features.drop(columns=["date"])
        return _DailyFrame(features=feature_matrix, labels=labels, meta=meta, feature_records=features)

    def _daily_feature_record(self, date, group: pd.DataFrame) -> dict[str, float | int | object]:
        record: dict[str, float | int | object] = {"date": date}
        self._add_price_diagnostics(record, group["__pred_price__"].to_numpy(dtype=float))

        if bool(get_config(self.config, "daily_decision.features.include_boundary_daily_stats", True)):
            for col in self._boundary_feature_cols(group):
                self._add_stats(record, group[col], f"day_{col}", self._boundary_stats())

        if bool(get_config(self.config, "daily_decision.features.include_weather_daily_stats", True)):
            for col in self._weather_feature_cols(group):
                self._add_stats(record, group[col], f"day_{col}", self._weather_stats())

        if bool(get_config(self.config, "daily_decision.features.include_calendar", True)):
            ts = pd.Timestamp(group[self.config.data.datetime_col].iloc[0])
            record["month"] = int(ts.month)
            record["dayofweek"] = int(ts.dayofweek)
            record["is_weekend"] = int(ts.dayofweek >= 5)

        return record

    def _daily_label_record(
        self,
        date,
        true_prices: np.ndarray,
        pred_prices: np.ndarray,
        price_threshold: float,
    ) -> dict[str, float | int | object]:
        strategy_cfg = self._strategy_params()
        _, oracle_profit, oracle_tc, oracle_td = optimize_one_day_strategy(
            true_prices,
            points_per_day=int(strategy_cfg["points_per_day"]),
            charge_window_size=int(strategy_cfg["charge_window_size"]),
            discharge_window_size=int(strategy_cfg["discharge_window_size"]),
            power_abs=int(strategy_cfg["power_abs"]),
            min_predicted_profit=-np.inf,
        )
        model_power, model_predicted_profit, model_tc, model_td = optimize_one_day_strategy(
            pred_prices,
            points_per_day=int(strategy_cfg["points_per_day"]),
            charge_window_size=int(strategy_cfg["charge_window_size"]),
            discharge_window_size=int(strategy_cfg["discharge_window_size"]),
            power_abs=int(strategy_cfg["power_abs"]),
            min_predicted_profit=float(price_threshold),
        )
        model_actual_profit = float(np.sum(np.asarray(true_prices, dtype=float) * model_power))
        floor = self._trade_profit_floor(float(oracle_profit))
        return {
            "date": date,
            "oracle_profit": float(oracle_profit),
            "oracle_charge_start": int(oracle_tc),
            "oracle_discharge_start": int(oracle_td),
            "model_predicted_profit": float(model_predicted_profit),
            "model_actual_profit": model_actual_profit,
            "model_regret": float(oracle_profit) - model_actual_profit,
            "model_charge_start": int(model_tc),
            "model_discharge_start": int(model_td),
            "model_traded": int(np.any(model_power != 0)),
            "label_trade": int(float(oracle_profit) > floor),
            "label_charge_period": self._period_index(int(oracle_tc)),
            "label_discharge_period": self._period_index(int(oracle_td)),
            "trade_profit_floor": float(floor),
        }

    def _trade_profit_floor(self, oracle_profit: float) -> float:
        return float(get_config(self.config, "daily_decision.label.trade_profit_floor", 500.0))

    def _apply_trade_label_floor(self, labels: pd.DataFrame) -> pd.DataFrame:
        """Apply absolute or quantile profit floor to daily trade labels.

        The first e16 experiment uses an absolute floor by default.  Quantile
        mode is still implemented because the YAML already exposes it and it is
        useful when oracle profits have a different scale in future folds.
        """
        output = labels.copy()
        target_col = str(get_config(self.config, "daily_decision.label.target", "oracle_profit"))
        if target_col not in output.columns:
            raise KeyError(
                f"daily_decision.label.target={target_col} 不存在。"
                "可选: oracle_profit / model_actual_profit / model_predicted_profit / model_regret。"
            )
        if bool(get_config(self.config, "daily_decision.label.use_profit_quantile", False)):
            quantile = float(get_config(self.config, "daily_decision.label.trade_profit_quantile", 0.30))
            quantile = max(0.0, min(1.0, quantile))
            floor = float(output[target_col].quantile(quantile))
        else:
            floor = float(get_config(self.config, "daily_decision.label.trade_profit_floor", 500.0))
        output["trade_profit_floor"] = floor
        output["label_target"] = target_col
        output["label_profit_target"] = output[target_col].astype(float)
        output["label_trade"] = (output[target_col].astype(float) > floor).astype(int)
        return output

    def _period_index(self, start: int) -> int:
        if start < 0:
            return 0
        bins = list(get_config(self.config, "daily_decision.label.period_bins", [0, 32, 64, 96]))
        if len(bins) < 4:
            bins = [0, 32, 64, 96]
        for i in range(len(bins) - 1):
            if int(bins[i]) <= start < int(bins[i + 1]):
                return int(min(i, 2))
        return 2

    def _add_price_diagnostics(self, record: dict[str, float | int | object], prices: np.ndarray) -> None:
        window_df = self._enumerate_window_profits(prices)
        if len(window_df) == 0:
            record.update(
                {
                    "predicted_day_profit": 0.0,
                    "second_best_profit": 0.0,
                    "top2_margin": 0.0,
                    "margin_ratio": 0.0,
                    "confidence_score": 0.0,
                    "best_charge_start": -1,
                    "best_discharge_start": -1,
                    "best_charge_period": 0,
                    "best_discharge_period": 0,
                }
            )
        else:
            best = window_df.iloc[0]
            second = float(window_df.iloc[1]["predicted_profit"]) if len(window_df) > 1 else 0.0
            best_profit = float(best["predicted_profit"])
            margin = best_profit - second
            margin_ratio = margin / (abs(best_profit) + 1e-6)
            tc = int(best["tc"])
            td = int(best["td"])
            record.update(
                {
                    "predicted_day_profit": best_profit,
                    "second_best_profit": second,
                    "top2_margin": margin,
                    "margin_ratio": margin_ratio,
                    "confidence_score": best_profit * max(margin_ratio, 0.0),
                    "best_charge_start": tc,
                    "best_discharge_start": td,
                    "best_charge_period": self._period_index(tc),
                    "best_discharge_period": self._period_index(td),
                }
            )
        record["pred_price_mean"] = float(np.mean(prices))
        record["pred_price_std"] = float(np.std(prices))
        record["pred_price_min"] = float(np.min(prices))
        record["pred_price_max"] = float(np.max(prices))
        record["pred_price_range"] = float(np.max(prices) - np.min(prices))

    def _enumerate_window_profits(self, prices: np.ndarray) -> pd.DataFrame:
        strategy_cfg = self._strategy_params()
        points_per_day = int(strategy_cfg["points_per_day"])
        charge_window_size = int(strategy_cfg["charge_window_size"])
        discharge_window_size = int(strategy_cfg["discharge_window_size"])
        power_abs = int(strategy_cfg["power_abs"])
        prices = np.asarray(prices, dtype=float)
        if len(prices) != points_per_day:
            return pd.DataFrame(columns=["tc", "td", "predicted_profit"])

        cumsum = np.concatenate([[0.0], np.cumsum(prices)])
        charge_sum = cumsum[charge_window_size:] - cumsum[:-charge_window_size]
        discharge_sum = cumsum[discharge_window_size:] - cumsum[:-discharge_window_size]
        rows = []
        for tc in range(0, points_per_day - charge_window_size - discharge_window_size + 1):
            first_td = tc + charge_window_size
            for td in range(first_td, points_per_day - discharge_window_size + 1):
                profit = float(power_abs) * (float(discharge_sum[td]) - float(charge_sum[tc]))
                rows.append({"tc": int(tc), "td": int(td), "predicted_profit": profit})
        return pd.DataFrame(rows).sort_values("predicted_profit", ascending=False).reset_index(drop=True)

    def _search_trade_threshold(
        self,
        valid_daily,
        valid_predictions: pd.DataFrame,
        valid_frame: pd.DataFrame,
        valid_price_pred: np.ndarray,
        price_threshold: float,
    ) -> pd.DataFrame:
        base_daily_profit, base_trade_days, base_neg_days = self._daily_actual_profit(
            frame=valid_frame,
            price_pred=valid_price_pred,
            price_threshold=price_threshold,
            keep_dates=None,
        )
        records = [
            {
                "threshold": np.nan,
                "mean_daily_profit": float(base_daily_profit.mean()) if len(base_daily_profit) else 0.0,
                "total_profit": float(base_daily_profit.sum()) if len(base_daily_profit) else 0.0,
                "std_daily_profit": float(base_daily_profit.std(ddof=0)) if len(base_daily_profit) else 0.0,
                "trade_days": int(base_trade_days),
                "negative_profit_days": int(base_neg_days),
                "total_days": int(len(base_daily_profit)),
                "kept_days": int(len(base_daily_profit)),
                "filtered_days": 0,
                "is_base": True,
            }
        ]

        threshold_grid = list(get_config(self.config, "daily_decision.selection.threshold_grid", [0.5]))
        for threshold in threshold_grid:
            keep_dates = set(valid_predictions.loc[valid_predictions["p_trade"] >= float(threshold), "date"])
            daily_profit, trade_days, neg_days = self._daily_actual_profit(
                frame=valid_frame,
                price_pred=valid_price_pred,
                price_threshold=price_threshold,
                keep_dates=keep_dates,
            )
            records.append(
                {
                    "threshold": float(threshold),
                    "mean_daily_profit": float(daily_profit.mean()) if len(daily_profit) else 0.0,
                    "total_profit": float(daily_profit.sum()) if len(daily_profit) else 0.0,
                    "std_daily_profit": float(daily_profit.std(ddof=0)) if len(daily_profit) else 0.0,
                    "trade_days": int(trade_days),
                    "negative_profit_days": int(neg_days),
                    "total_days": int(len(daily_profit)),
                    "kept_days": int(len(keep_dates)),
                    "filtered_days": int(max(0, len(valid_predictions) - len(keep_dates))),
                    "is_base": False,
                }
            )

        report = pd.DataFrame(records)
        base = report[report["is_base"]].iloc[0]
        report["gain_vs_base"] = report["mean_daily_profit"].astype(float) - float(base["mean_daily_profit"])
        ranked = report[~report["is_base"]].sort_values(
            ["mean_daily_profit", "negative_profit_days", "trade_days"],
            ascending=[False, True, False],
        )
        base_part = report[report["is_base"]]
        return pd.concat([ranked, base_part], axis=0, ignore_index=True)

    def _daily_actual_profit(
        self,
        frame: pd.DataFrame,
        price_pred: np.ndarray,
        price_threshold: float,
        keep_dates: set | None,
    ) -> tuple[pd.Series, int, int]:
        datetime_col = self.config.data.datetime_col
        target_col = self.config.data.target_col
        strategy_cfg = self._strategy_params()
        df = frame[[datetime_col, target_col]].copy()
        df[datetime_col] = pd.to_datetime(df[datetime_col])
        df["__pred_price__"] = np.asarray(price_pred, dtype=float)
        df = df.sort_values(datetime_col).reset_index(drop=True)
        df["date"] = df[datetime_col].dt.date

        daily_profit = {}
        daily_traded = {}
        for date, group in df.groupby("date", sort=True):
            power, _, _, _ = optimize_one_day_strategy(
                group["__pred_price__"].to_numpy(dtype=float),
                points_per_day=int(strategy_cfg["points_per_day"]),
                charge_window_size=int(strategy_cfg["charge_window_size"]),
                discharge_window_size=int(strategy_cfg["discharge_window_size"]),
                power_abs=int(strategy_cfg["power_abs"]),
                min_predicted_profit=float(price_threshold),
            )
            if keep_dates is not None and date not in keep_dates:
                power = np.zeros_like(power)
            profit = group[target_col].to_numpy(dtype=float) * power
            daily_profit[date] = float(np.sum(profit))
            daily_traded[date] = bool(np.any(power != 0))

        profit_series = pd.Series(daily_profit, dtype=float).sort_index()
        traded_series = pd.Series(daily_traded, dtype=bool).sort_index()
        trade_days = int(traded_series.sum())
        negative_days = int(((profit_series < 0) & traded_series).sum())
        return profit_series, trade_days, negative_days

    def _apply_gate_to_submission(
        self,
        submission: pd.DataFrame,
        daily_predictions: pd.DataFrame,
        threshold: float,
    ) -> pd.DataFrame:
        datetime_col = self.config.data.datetime_col
        output = submission.copy()
        output[datetime_col] = pd.to_datetime(output[datetime_col])
        keep_dates = set(daily_predictions.loc[daily_predictions["p_trade"] >= float(threshold), "date"])
        output.loc[~output[datetime_col].dt.date.isin(keep_dates), "power"] = 0
        return output

    def _attach_predictions(self, daily, predictions: pd.DataFrame) -> pd.DataFrame:
        output = daily.meta.copy()
        output = pd.concat([output.reset_index(drop=True), predictions.reset_index(drop=True)], axis=1)
        if not daily.labels.empty and "label_trade" in daily.labels.columns:
            labels = daily.labels.drop(columns=["date"], errors="ignore").reset_index(drop=True)
            output = pd.concat([output, labels], axis=1)
            output["correct_trade_label_at_0_5"] = (
                (output["p_trade"] >= 0.5).astype(int) == output["label_trade"].astype(int)
            ).astype(int)
            output["correct_charge_period"] = (
                output["pred_charge_period"].astype(int) == output["label_charge_period"].astype(int)
            ).astype(int)
            output["correct_discharge_period"] = (
                output["pred_discharge_period"].astype(int) == output["label_discharge_period"].astype(int)
            ).astype(int)
        return output

    def _boundary_feature_cols(self, group: pd.DataFrame) -> list[str]:
        raw_cols = list(get_config(self.config, "competition_features.raw_feature_cols", []))
        preferred = raw_cols + [
            "net_load_pred",
            "bidding_space_pred",
            "legacy_supply_demand_gap",
            "renewable_ratio",
            "ramp_pressure_score",
            "net_load_ramp_1h",
            "net_load_ramp_4h",
            "bidding_space_ramp_1h",
            "bidding_space_ramp_4h",
        ]
        return [col for col in preferred if col in group.columns]

    def _weather_feature_cols(self, group: pd.DataFrame) -> list[str]:
        preferred = [
            "weather_renewable_wind_speed_weighted",
            "weather_renewable_pv_ghi_weighted",
            "weather_load_t2m_c_weighted",
            "weather_load_wind100_speed_weighted",
            "weather_load_ghi_weighted",
            "weather_wind100_speed_mean",
            "weather_t2m_c_mean",
            "weather_ghi_capped",
            "weather_wind100_speed_capped",
        ]
        cols = [col for col in preferred if col in group.columns]
        if cols:
            return cols
        # Fallback for base spatial weather when derived representative columns
        # are absent.  Keep this narrow to avoid reintroducing high-dimensional
        # weather noise into the day-level MLP.
        fallback_tokens = ("weather_ghi", "weather_t2m", "weather_u100", "weather_v100")
        return [
            col
            for col in group.columns
            if col.startswith("weather_") and any(token in col for token in fallback_tokens)
        ][:8]

    def _boundary_stats(self) -> list[str]:
        return [str(v) for v in list(get_config(self.config, "daily_decision.features.boundary_stats", ["mean", "min", "max"]))]

    def _weather_stats(self) -> list[str]:
        return [str(v) for v in list(get_config(self.config, "daily_decision.features.weather_stats", ["mean", "max"]))]

    @staticmethod
    def _add_stats(record: dict[str, float | int | object], values: pd.Series, prefix: str, stats: list[str]) -> None:
        series = pd.to_numeric(values, errors="coerce").astype(float)
        if "mean" in stats:
            record[f"{prefix}_mean"] = float(series.mean())
        if "min" in stats:
            record[f"{prefix}_min"] = float(series.min())
        if "max" in stats:
            record[f"{prefix}_max"] = float(series.max())
        if "std" in stats:
            record[f"{prefix}_std"] = float(series.std(ddof=0))
        if "range" in stats:
            record[f"{prefix}_range"] = float(series.max() - series.min())

    def _strategy_params(self) -> dict[str, Any]:
        strategy_params = namespace_to_dict(get_config(self.config, "backtest.strategy_params", {})) or {}
        return {
            "points_per_day": int(strategy_params.get("points_per_day", 96)),
            "charge_window_size": int(strategy_params.get("charge_window_size", 8)),
            "discharge_window_size": int(strategy_params.get("discharge_window_size", 8)),
            "power_abs": int(strategy_params.get("power_abs", 1000)),
        }


@dataclass
class _DailyFrame:
    features: pd.DataFrame
    labels: pd.DataFrame
    meta: pd.DataFrame
    feature_records: pd.DataFrame
