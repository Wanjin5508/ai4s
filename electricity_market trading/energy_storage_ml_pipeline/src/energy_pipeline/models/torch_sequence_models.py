"""
轻量深度时序价格模型。

这些模型遵守现有 BasePriceModel 接口：外部仍只调用 fit(X, y) / predict(X)。
内部按一天 96 个 15 分钟点把 tabular 特征矩阵重组成日级序列，因此不会要求
DataPipeline、ProfitPriceSelector 或导出逻辑改接口。

设计目标：
- DLinearDailyPriceModel：低容量线性时序基线，用于验证历史 lookback 或日内
  shape/profile residual 是否有增益；
- LinearHistoryPriceModel / NLinearHistoryPriceModel / DLinearHistoryPriceModel：
  LTSF-Linear 论文家族的低通道历史价格模型，用于 071 验证线性时序基线；
- NHiTSDailyPriceModel：轻量 residual MLP block，用更强一点的非线性拟合日内
  96 点 residual；
- NBEATSHistoryPriceModel：低通道历史价格 N-BEATS，用历史 A 预测未来一天，
  作为 N-HiTS 失败后的纯 MLP residual/backcast 对照；
- PatchTSTHistoryPriceModel：低通道历史价格 PatchTST，把历史 A 和少量核心
  外生变量切成 patch token，验证 Transformer patch 建模是否提供新信号；
- 默认预测 `A - price_profile_blend`，最后再加回 profile。这样深度模型优先学习
  当前 profile 没解释掉的日内形态，而不是从小样本中硬学绝对价格水平。

注意：
- torch 是可选依赖，只有启用这些 class_key 时才会导入；
- 这些模型不能使用测试期真实价格 lag，避免线上不可用的信息泄漏；
- 输入必须来自完整日过滤后的矩阵，行顺序保持时间升序。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .base import BasePriceModel


def _require_torch():
    try:
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
    except Exception as exc:  # pragma: no cover - optional dependency
        raise ImportError(
            "启用了 Linear/NLinear/DLinear/N-HiTS/N-BEATS/PatchTST 深度时序模型，但当前环境未安装 torch。"
        ) from exc
    return torch, nn, F


class _TorchDailySequencePriceModel(BasePriceModel):
    """Base class for day-level torch price models.

    子类只需要实现 `_build_network()`。本类负责：
    - 将逐点 X/y 转成 [n_days, 96, n_features] / [n_days, 96]；
    - 特征和目标标准化；
    - 可选 residual target；
    - 训练循环、早停、保存和加载。
    """

    model_kind = "base"

    def __init__(self, name: str, params: dict[str, Any] | None = None):
        super().__init__(name=name, params=params or {})
        self.feature_cols_: list[str] | None = None
        self.input_mean_: np.ndarray | None = None
        self.input_std_: np.ndarray | None = None
        self.target_mean_: float | None = None
        self.target_std_: float | None = None
        self.base_col_: str | None = None
        self.model_ = None
        self.fit_index_: pd.Index | None = None
        self.fit_tail_X_points_: np.ndarray | None = None
        self.fitted_: bool = False

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "_TorchDailySequencePriceModel":
        torch, nn, _ = _require_torch()
        self._set_seed()

        self.feature_cols_ = list(X.columns)
        self.fit_index_ = X.index.copy()
        X_days, y_days, base_days = self._make_fit_arrays(X, y)

        self.input_mean_ = X_days.reshape(-1, X_days.shape[-1]).mean(axis=0)
        self.input_std_ = X_days.reshape(-1, X_days.shape[-1]).std(axis=0)
        self.input_std_ = np.where(self.input_std_ < 1e-6, 1.0, self.input_std_)

        target_days = y_days - base_days
        self.target_mean_ = float(target_days.mean())
        self.target_std_ = float(target_days.std())
        if self.target_std_ < 1e-6:
            self.target_std_ = 1.0

        X_scaled = (X_days - self.input_mean_) / self.input_std_
        y_scaled = (target_days - self.target_mean_) / self.target_std_

        device = self._resolve_device(torch)
        train_idx, valid_idx = self._train_valid_day_indices(len(X_days))

        X_tensor = torch.as_tensor(X_scaled, dtype=torch.float32)
        y_tensor = torch.as_tensor(y_scaled, dtype=torch.float32)

        self.model_ = self._build_network(input_size=X_days.shape[-1])
        self.model_.to(device)

        optimizer = torch.optim.AdamW(
            self.model_.parameters(),
            lr=float(self.params.get("lr", 1e-3)),
            weight_decay=float(self.params.get("weight_decay", 1e-4)),
        )
        loss_fn = self._loss_fn(nn)

        batch_size = int(self.params.get("batch_size", 32))
        epochs = int(self.params.get("epochs", 80))
        patience = int(self.params.get("early_stopping_patience", 12))
        best_state = None
        best_loss = np.inf
        stale = 0
        rng = np.random.default_rng(int(self.params.get("random_state", 42)))

        for _ in range(epochs):
            self.model_.train()
            shuffled = rng.permutation(train_idx)
            for start in range(0, len(shuffled), batch_size):
                batch_idx = shuffled[start : start + batch_size]
                xb = X_tensor[batch_idx].to(device)
                yb = y_tensor[batch_idx].to(device)
                optimizer.zero_grad(set_to_none=True)
                pred = self.model_(xb)
                loss = loss_fn(pred, yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    self.model_.parameters(),
                    max_norm=float(self.params.get("grad_clip", 1.0)),
                )
                optimizer.step()

            metric_loss = self._eval_loss(torch, loss_fn, X_tensor, y_tensor, valid_idx, device)
            if metric_loss < best_loss - 1e-6:
                best_loss = metric_loss
                best_state = {k: v.detach().cpu().clone() for k, v in self.model_.state_dict().items()}
                stale = 0
            else:
                stale += 1
                if stale >= patience:
                    break

        if best_state is not None:
            self.model_.load_state_dict(best_state)
        self.model_.to(device)
        self.fitted_ = True
        return self

    def predict(self, X: pd.DataFrame) -> pd.Series:
        if not self.fitted_ or self.model_ is None:
            raise RuntimeError("Model is not fitted.")
        if self.feature_cols_ is None or self.input_mean_ is None or self.input_std_ is None:
            raise RuntimeError("Model preprocessing state is missing.")
        if self.target_mean_ is None or self.target_std_ is None:
            raise RuntimeError("Model target scaling state is missing.")

        torch, _, _ = _require_torch()
        missing = [col for col in self.feature_cols_ if col not in X.columns]
        if missing:
            raise KeyError(f"{self.name} predict 缺少训练时特征列: {missing}")

        X_aligned = X[self.feature_cols_].copy()
        use_fit_tail = not (self.fit_index_ is not None and X.index.equals(self.fit_index_))
        X_days, base_days = self._make_predict_arrays(X_aligned, use_fit_tail=use_fit_tail)
        X_scaled = (X_days - self.input_mean_) / self.input_std_

        device = self._resolve_device(torch)
        self.model_.to(device)
        self.model_.eval()
        batch_size = int(self.params.get("predict_batch_size", self.params.get("batch_size", 32)))

        preds = []
        with torch.no_grad():
            X_tensor = torch.as_tensor(X_scaled, dtype=torch.float32)
            for start in range(0, len(X_tensor), batch_size):
                xb = X_tensor[start : start + batch_size].to(device)
                pred = self.model_(xb).detach().cpu().numpy()
                preds.append(pred)
        pred_scaled = np.concatenate(preds, axis=0)
        pred = pred_scaled * float(self.target_std_) + float(self.target_mean_)
        pred = pred + base_days
        return pd.Series(pred.reshape(-1), index=X.index, name="y_pred")

    def save(self, path: str | Path) -> None:
        if not self.fitted_ or self.model_ is None:
            raise RuntimeError("Model is not fitted.")
        torch, _, _ = _require_torch()
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        checkpoint = {
            "name": self.name,
            "params": self.params,
            "model_kind": self.model_kind,
            "feature_cols": self.feature_cols_,
            "input_mean": self.input_mean_,
            "input_std": self.input_std_,
            "target_mean": self.target_mean_,
            "target_std": self.target_std_,
            "base_col": self.base_col_,
            "fit_tail_X_points": self.fit_tail_X_points_,
            "state_dict": self.model_.state_dict(),
        }
        torch.save(checkpoint, path)

    @classmethod
    def load(cls, path: str | Path):
        torch, _, _ = _require_torch()
        try:
            checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        except TypeError:  # pragma: no cover - older torch
            checkpoint = torch.load(path, map_location="cpu")

        model = cls(name=checkpoint["name"], params=checkpoint.get("params", {}))
        model.feature_cols_ = list(checkpoint["feature_cols"])
        model.input_mean_ = np.asarray(checkpoint["input_mean"], dtype=float)
        model.input_std_ = np.asarray(checkpoint["input_std"], dtype=float)
        model.target_mean_ = float(checkpoint["target_mean"])
        model.target_std_ = float(checkpoint["target_std"])
        model.base_col_ = checkpoint.get("base_col")
        tail_points = checkpoint.get("fit_tail_X_points")
        model.fit_tail_X_points_ = None if tail_points is None else np.asarray(tail_points, dtype=np.float32)
        model.model_ = model._build_network(input_size=len(model.feature_cols_))
        model.model_.load_state_dict(checkpoint["state_dict"])
        model.fitted_ = True
        return model

    def _make_fit_arrays(
        self,
        X: pd.DataFrame,
        y: pd.Series,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        X_days, y_days, base_days = self._make_daily_arrays(X, y)
        assert y_days is not None
        self.fit_tail_X_points_ = self._tail_points_for_prediction(X_days)
        return X_days, y_days, base_days

    def _make_predict_arrays(
        self,
        X: pd.DataFrame,
        use_fit_tail: bool,
    ) -> tuple[np.ndarray, np.ndarray]:
        X_days, _, base_days = self._make_daily_arrays(X, y=None)
        return X_days, base_days

    def _make_daily_arrays(
        self,
        X: pd.DataFrame,
        y: pd.Series | None,
    ) -> tuple[np.ndarray, np.ndarray | None, np.ndarray]:
        points_per_day = int(self.params.get("points_per_day", 96))
        if len(X) % points_per_day != 0:
            raise ValueError(
                f"{self.name} 需要完整日输入: rows={len(X)} 不能被 points_per_day={points_per_day} 整除。"
            )

        if bool(self.params.get("validate_slot_order", True)) and "slot" in X.columns:
            slots = X["slot"].to_numpy(dtype=int).reshape(-1, points_per_day)
            expected = np.arange(points_per_day, dtype=int)
            if not np.all(slots == expected):
                raise ValueError(
                    f"{self.name} 检测到 slot 顺序不是 0..{points_per_day - 1} 的完整日。"
                )

        X_values = X.to_numpy(dtype=np.float32)
        X_days = X_values.reshape(-1, points_per_day, X_values.shape[1])

        base_days = self._base_days(X, points_per_day)
        if y is None:
            return X_days, None, base_days

        y_values = pd.Series(y).to_numpy(dtype=np.float32)
        y_days = y_values.reshape(-1, points_per_day)
        return X_days, y_days, base_days

    def _base_days(self, X: pd.DataFrame, points_per_day: int) -> np.ndarray:
        target_mode = str(self.params.get("target_mode", "residual_profile_blend"))
        if target_mode == "absolute":
            self.base_col_ = None
            return np.zeros((len(X) // points_per_day, points_per_day), dtype=np.float32)

        if target_mode in {"residual_profile_blend", "residual"}:
            base_col = str(self.params.get("residual_base_col", "price_profile_blend"))
            if base_col not in X.columns:
                raise KeyError(
                    f"{self.name} target_mode={target_mode} 需要 X 中存在 residual_base_col={base_col}"
                )
            self.base_col_ = base_col
            return X[base_col].to_numpy(dtype=np.float32).reshape(-1, points_per_day)

        raise ValueError(f"{self.name} 不支持 target_mode={target_mode}，可选 absolute/residual_profile_blend。")

    def _tail_points_for_prediction(self, X_days: np.ndarray) -> np.ndarray:
        """保存训练集尾部上下文，供验证/测试首日 lookback 使用。

        默认日级模型只需要一天上下文；使用 lookback 的子类会重写该逻辑，保存
        `seq_len` 个点。这里保存的是特征，不保存真实价格，因此不会把测试期标签
        泄漏进预测。
        """
        points_per_day = int(self.params.get("points_per_day", 96))
        flat = X_days.reshape(-1, X_days.shape[-1])
        return flat[-points_per_day:].astype(np.float32, copy=True)

    def _train_valid_day_indices(self, n_days: int) -> tuple[np.ndarray, np.ndarray]:
        val_fraction = float(self.params.get("validation_fraction", 0.12))
        min_train_days = int(self.params.get("min_train_days", 60))
        if n_days <= min_train_days or val_fraction <= 0:
            idx = np.arange(n_days)
            return idx, idx
        n_val = max(1, int(round(n_days * val_fraction)))
        n_val = min(n_val, max(1, n_days - min_train_days))
        train_idx = np.arange(0, n_days - n_val)
        valid_idx = np.arange(n_days - n_val, n_days)
        return train_idx, valid_idx

    def _eval_loss(self, torch, loss_fn, X_tensor, y_tensor, valid_idx: np.ndarray, device) -> float:
        self.model_.eval()
        losses = []
        batch_size = int(self.params.get("predict_batch_size", self.params.get("batch_size", 32)))
        with torch.no_grad():
            for start in range(0, len(valid_idx), batch_size):
                batch_idx = valid_idx[start : start + batch_size]
                xb = X_tensor[batch_idx].to(device)
                yb = y_tensor[batch_idx].to(device)
                losses.append(float(loss_fn(self.model_(xb), yb).detach().cpu()))
        return float(np.mean(losses)) if losses else np.inf

    def _loss_fn(self, nn):
        loss_name = str(self.params.get("loss", "huber")).lower()
        if loss_name == "mse":
            return nn.MSELoss()
        if loss_name == "mae":
            return nn.L1Loss()
        if loss_name == "huber":
            return nn.HuberLoss(delta=float(self.params.get("huber_delta", 1.0)))
        raise ValueError(f"{self.name} 不支持 loss={loss_name}")

    def _resolve_device(self, torch):
        device = str(self.params.get("device", "auto")).lower()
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

    def _build_network(self, input_size: int):
        raise NotImplementedError


class DLinearDailyPriceModel(_TorchDailySequencePriceModel):
    """DLinear-style exogenous daily model.

    支持两种配置模式：
    - sequence_mode=target_day：复现 062 逻辑，输入为目标日 96 点已知特征；
    - sequence_mode=lookback：输入为目标日前 `seq_len_days` 天的历史特征，
      输出目标日 96 点 residual。

    lookback 模式允许 `seq_len_days` 取 1.0 / 2.0 / 3.0 / 3.5，对应
    96 / 192 / 288 / 336 个 15 分钟点。moving_avg_kernel 允许 9 / 13 /
    17 / 25 / 33，用于控制趋势项平滑尺度。预测验证集或测试集首日时，会使用
    fit 阶段保存的训练集尾部特征补齐历史窗口；不会使用测试期真实电价 lag。
    """

    model_kind = "dlinear"

    _ALLOWED_SEQ_LEN_DAYS = (1.0, 2.0, 3.0, 3.5)
    _ALLOWED_MOVING_AVG_KERNELS = (9, 13, 17, 25, 33)

    def _make_fit_arrays(
        self,
        X: pd.DataFrame,
        y: pd.Series,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if not self._use_lookback_sequence():
            return super()._make_fit_arrays(X, y)

        X_daily, y_days, base_days = self._make_daily_arrays(X, y)
        assert y_days is not None
        self.fit_tail_X_points_ = self._tail_points_for_prediction(X_daily)
        X_seq = self._build_lookback_sequences(X_daily, prefix_points=None)
        return X_seq, y_days, base_days

    def _make_predict_arrays(
        self,
        X: pd.DataFrame,
        use_fit_tail: bool,
    ) -> tuple[np.ndarray, np.ndarray]:
        if not self._use_lookback_sequence():
            return super()._make_predict_arrays(X, use_fit_tail=use_fit_tail)

        X_daily, _, base_days = self._make_daily_arrays(X, y=None)
        prefix = self.fit_tail_X_points_ if use_fit_tail else None
        X_seq = self._build_lookback_sequences(X_daily, prefix_points=prefix)
        return X_seq, base_days

    def _tail_points_for_prediction(self, X_days: np.ndarray) -> np.ndarray:
        flat = X_days.reshape(-1, X_days.shape[-1])
        seq_len = self._seq_len_points()
        return flat[-seq_len:].astype(np.float32, copy=True)

    def _use_lookback_sequence(self) -> bool:
        mode = str(self.params.get("sequence_mode", "target_day")).lower()
        return mode in {"lookback", "history", "historical"}

    def _seq_len_points(self) -> int:
        points_per_day = int(self.params.get("points_per_day", 96))
        if not self._use_lookback_sequence():
            return points_per_day

        if "seq_len" in self.params:
            seq_len = int(self.params["seq_len"])
        elif "seq_len_points" in self.params:
            seq_len = int(self.params["seq_len_points"])
        else:
            seq_len_days = float(self.params.get("seq_len_days", self.params.get("lookback_days", 1.0)))
            seq_len = int(round(seq_len_days * points_per_day))

        allowed = {int(round(days * points_per_day)) for days in self._ALLOWED_SEQ_LEN_DAYS}
        if bool(self.params.get("validate_seq_len_options", True)) and seq_len not in allowed:
            allowed_text = ", ".join(str(int(round(days * points_per_day))) for days in self._ALLOWED_SEQ_LEN_DAYS)
            raise ValueError(
                f"{self.name} sequence_mode=lookback 仅允许 seq_len 为 {allowed_text} "
                f"个点，即 {self._ALLOWED_SEQ_LEN_DAYS} 天；当前 seq_len={seq_len}。"
            )
        return seq_len

    def _moving_avg_kernel(self) -> int:
        kernel_size = int(self.params.get("moving_avg_kernel", 25))
        if kernel_size % 2 == 0:
            raise ValueError(
                f"{self.name} moving_avg_kernel 必须是奇数，避免 moving-average 后时间轴偏移；"
                f"当前 moving_avg_kernel={kernel_size}。"
            )

        allowed = set(self.params.get("allowed_moving_avg_kernels", self._ALLOWED_MOVING_AVG_KERNELS))
        allowed = {int(value) for value in allowed}
        if bool(self.params.get("validate_moving_avg_kernel_options", True)) and kernel_size not in allowed:
            allowed_text = ", ".join(str(value) for value in sorted(allowed))
            raise ValueError(
                f"{self.name} moving_avg_kernel 仅允许 {allowed_text}；"
                f"当前 moving_avg_kernel={kernel_size}。"
            )
        return kernel_size

    def _build_lookback_sequences(
        self,
        X_days: np.ndarray,
        prefix_points: np.ndarray | None,
    ) -> np.ndarray:
        """构造目标日前历史窗口序列。

        对第 i 个目标日，输入窗口为该日 00:00 之前的 `seq_len` 个 15 分钟点。
        训练集最开头没有足够历史时，用最早可用特征补齐；验证/测试集开头则优先
        使用 fit 阶段保存的训练集尾部特征。
        """
        points_per_day = int(self.params.get("points_per_day", 96))
        seq_len = self._seq_len_points()
        current = X_days.reshape(-1, X_days.shape[-1])
        if prefix_points is not None and len(prefix_points) > 0:
            prefix = np.asarray(prefix_points, dtype=np.float32)
            combined = np.concatenate([prefix, current], axis=0)
            current_offset = len(prefix)
        else:
            combined = current
            current_offset = 0

        sequences = []
        for day_idx in range(len(X_days)):
            forecast_start = current_offset + day_idx * points_per_day
            history_start = forecast_start - seq_len
            if history_start >= 0:
                seq = combined[history_start:forecast_start]
            else:
                available = combined[:forecast_start]
                pad_len = -history_start
                if len(available) == 0:
                    pad_value = combined[forecast_start : forecast_start + 1]
                    seq = np.repeat(pad_value, seq_len, axis=0)
                else:
                    pad = np.repeat(available[0:1], pad_len, axis=0)
                    seq = np.concatenate([pad, available], axis=0)
            if len(seq) != seq_len:
                raise RuntimeError(f"{self.name} lookback 序列长度异常: expected={seq_len}, actual={len(seq)}")
            sequences.append(seq.astype(np.float32, copy=False))
        return np.stack(sequences, axis=0)

    def _build_network(self, input_size: int):
        torch, nn, F = _require_torch()
        seq_len = self._seq_len_points()
        pred_len = int(self.params.get("points_per_day", 96))
        kernel_size = self._moving_avg_kernel()
        dropout = float(self.params.get("dropout", 0.05))

        class DLinearExogenous(nn.Module):
            def __init__(self):
                super().__init__()
                self.kernel_size = kernel_size if kernel_size % 2 == 1 else kernel_size + 1
                self.seasonal_linear = nn.Linear(seq_len, pred_len)
                self.trend_linear = nn.Linear(seq_len, pred_len)
                self.dropout = nn.Dropout(dropout)
                self.head = nn.Linear(input_size, 1)

            def moving_average(self, x):
                pad = (self.kernel_size - 1) // 2
                front = x[:, 0:1, :].repeat(1, pad, 1)
                end = x[:, -1:, :].repeat(1, pad, 1)
                x_pad = torch.cat([front, x, end], dim=1)
                trend = F.avg_pool1d(
                    x_pad.permute(0, 2, 1),
                    kernel_size=self.kernel_size,
                    stride=1,
                ).permute(0, 2, 1)
                return trend

            def forward(self, x):
                trend = self.moving_average(x)
                seasonal = x - trend
                seasonal = self.seasonal_linear(seasonal.transpose(1, 2)).transpose(1, 2)
                trend = self.trend_linear(trend.transpose(1, 2)).transpose(1, 2)
                hidden = self.dropout(seasonal + trend)
                return self.head(hidden).squeeze(-1)

        return DLinearExogenous()


class NHiTSDailyPriceModel(_TorchDailySequencePriceModel):
    """Lightweight N-HiTS-style residual MLP daily model.

    这里保留 N-HiTS 的 residual backcast/forecast 思路，但输入是目标日 exogenous
    特征，而不是测试期真实价格 lag。每个 block 解释一部分 flattened daily feature
    residual，并累加 96 点 forecast residual。
    """

    model_kind = "nhits"

    def _build_network(self, input_size: int):
        _, nn, _ = _require_torch()
        seq_len = int(self.params.get("points_per_day", 96))
        input_dim = seq_len * input_size
        pred_len = seq_len
        hidden_size = int(self.params.get("hidden_size", 256))
        num_blocks = int(self.params.get("num_blocks", 3))
        num_layers = int(self.params.get("num_layers", 2))
        dropout = float(self.params.get("dropout", 0.10))

        class NHiTSBlock(nn.Module):
            def __init__(self):
                super().__init__()
                layers = []
                in_dim = input_dim
                for _ in range(num_layers):
                    layers.append(nn.Linear(in_dim, hidden_size))
                    layers.append(nn.ReLU())
                    layers.append(nn.Dropout(dropout))
                    in_dim = hidden_size
                self.mlp = nn.Sequential(*layers)
                self.backcast = nn.Linear(hidden_size, input_dim)
                self.forecast = nn.Linear(hidden_size, pred_len)

            def forward(self, residual):
                hidden = self.mlp(residual)
                return self.backcast(hidden), self.forecast(hidden)

        class NHiTSExogenous(nn.Module):
            def __init__(self):
                super().__init__()
                self.blocks = nn.ModuleList([NHiTSBlock() for _ in range(num_blocks)])

            def forward(self, x):
                residual = x.reshape(x.shape[0], -1)
                forecast = residual.new_zeros((x.shape[0], pred_len))
                for block in self.blocks:
                    backcast, block_forecast = block(residual)
                    residual = residual - backcast
                    forecast = forecast + block_forecast
                return forecast

        return NHiTSExogenous()


class NHiTSHistoryPriceModel(BasePriceModel):
    """Low-channel N-HiTS model driven by historical price A.

    This model is intentionally separate from ``NHiTSDailyPriceModel``.  The
    previous N-HiTS experiment consumed the same 180 engineered channels as the
    tree models, which is too wide for roughly one year of daily samples.  This
    class starts from a cleaner hypothesis:

    - v1: use only historical target ``A`` as input;
    - v2: optionally append a small YAML-controlled set of core boundary
      features, still avoiding the full engineered feature matrix.

    Validation/test prediction is recursive.  The first predicted day uses the
    true training tail as history; later days use previous model predictions.
    It never uses validation/test true prices as lagged inputs.
    """

    model_kind = "nhits_history"
    _ALLOWED_SEQ_LEN_DAYS = (1.0, 2.0, 3.0, 3.5)

    def __init__(self, name: str, params: dict[str, Any] | None = None):
        super().__init__(name=name, params=params or {})
        self.feature_cols_: list[str] = []
        self.exogenous_feature_cols_: list[str] = []
        self.input_mean_: np.ndarray | None = None
        self.input_std_: np.ndarray | None = None
        self.target_mean_: float | None = None
        self.target_std_: float | None = None
        self.fit_index_: pd.Index | None = None
        self.fit_y_points_: np.ndarray | None = None
        self.fit_tail_y_points_: np.ndarray | None = None
        self.fit_tail_exog_points_: np.ndarray | None = None
        self.input_dim_: int | None = None
        self.model_ = None
        self.fitted_: bool = False

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "NHiTSHistoryPriceModel":
        torch, nn, _ = _require_torch()
        self._set_seed()

        self.fit_index_ = X.index.copy()
        self.exogenous_feature_cols_ = self._configured_exogenous_features(X)
        self.feature_cols_ = self._required_feature_cols()

        X_vec, y_days = self._make_train_vectors(X, y)
        self.input_dim_ = int(X_vec.shape[1])
        self.input_mean_ = X_vec.mean(axis=0)
        self.input_std_ = X_vec.std(axis=0)
        self.input_std_ = np.where(self.input_std_ < 1e-6, 1.0, self.input_std_)

        self.target_mean_ = float(y_days.mean())
        self.target_std_ = float(y_days.std())
        if self.target_std_ < 1e-6:
            self.target_std_ = 1.0

        X_scaled = (X_vec - self.input_mean_) / self.input_std_
        y_scaled = (y_days - self.target_mean_) / self.target_std_

        device = self._resolve_device(torch)
        train_idx, valid_idx = self._train_valid_day_indices(len(X_scaled))
        X_tensor = torch.as_tensor(X_scaled, dtype=torch.float32)
        y_tensor = torch.as_tensor(y_scaled, dtype=torch.float32)

        self.model_ = self._build_network(input_dim=self.input_dim_)
        self.model_.to(device)

        optimizer = torch.optim.AdamW(
            self.model_.parameters(),
            lr=float(self.params.get("lr", 1e-3)),
            weight_decay=float(self.params.get("weight_decay", 1e-4)),
        )
        loss_fn = self._loss_fn(nn)
        batch_size = int(self.params.get("batch_size", 32))
        epochs = int(self.params.get("epochs", 100))
        patience = int(self.params.get("early_stopping_patience", 15))
        best_state = None
        best_loss = np.inf
        stale = 0
        rng = np.random.default_rng(int(self.params.get("random_state", 42)))

        for _ in range(epochs):
            self.model_.train()
            shuffled = rng.permutation(train_idx)
            for start in range(0, len(shuffled), batch_size):
                batch_idx = shuffled[start : start + batch_size]
                xb = X_tensor[batch_idx].to(device)
                yb = y_tensor[batch_idx].to(device)
                optimizer.zero_grad(set_to_none=True)
                pred = self.model_(xb)
                loss = loss_fn(pred, yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    self.model_.parameters(),
                    max_norm=float(self.params.get("grad_clip", 1.0)),
                )
                optimizer.step()

            metric_loss = self._eval_loss(torch, loss_fn, X_tensor, y_tensor, valid_idx, device)
            if metric_loss < best_loss - 1e-6:
                best_loss = metric_loss
                best_state = {k: v.detach().cpu().clone() for k, v in self.model_.state_dict().items()}
                stale = 0
            else:
                stale += 1
                if stale >= patience:
                    break

        if best_state is not None:
            self.model_.load_state_dict(best_state)
        self.model_.to(device)
        self.fitted_ = True
        return self

    def predict(self, X: pd.DataFrame) -> pd.Series:
        if not self.fitted_ or self.model_ is None:
            raise RuntimeError("Model is not fitted.")
        if self.input_mean_ is None or self.input_std_ is None:
            raise RuntimeError("Model preprocessing state is missing.")
        if self.target_mean_ is None or self.target_std_ is None:
            raise RuntimeError("Model target scaling state is missing.")

        missing = [col for col in self.feature_cols_ if col not in X.columns]
        if missing:
            raise KeyError(f"{self.name} predict 缺少所需特征列: {missing}")

        if self.fit_index_ is not None and X.index.equals(self.fit_index_) and self.fit_y_points_ is not None:
            X_vec, _ = self._make_train_vectors(X, pd.Series(self.fit_y_points_, index=X.index))
            pred_days = self._predict_vector_matrix(X_vec)
            return pd.Series(pred_days.reshape(-1), index=X.index, name="y_pred")

        pred_days = self._predict_recursive(X)
        return pd.Series(pred_days.reshape(-1), index=X.index, name="y_pred")

    def save(self, path: str | Path) -> None:
        if not self.fitted_ or self.model_ is None:
            raise RuntimeError("Model is not fitted.")
        torch, _, _ = _require_torch()
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        checkpoint = {
            "name": self.name,
            "params": self.params,
            "model_kind": self.model_kind,
            "feature_cols": self.feature_cols_,
            "exogenous_feature_cols": self.exogenous_feature_cols_,
            "input_mean": self.input_mean_,
            "input_std": self.input_std_,
            "target_mean": self.target_mean_,
            "target_std": self.target_std_,
            "fit_tail_y_points": self.fit_tail_y_points_,
            "fit_tail_exog_points": self.fit_tail_exog_points_,
            "input_dim": self.input_dim_,
            "state_dict": self.model_.state_dict(),
        }
        torch.save(checkpoint, path)

    @classmethod
    def load(cls, path: str | Path):
        torch, _, _ = _require_torch()
        try:
            checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        except TypeError:  # pragma: no cover - older torch
            checkpoint = torch.load(path, map_location="cpu")

        model = cls(name=checkpoint["name"], params=checkpoint.get("params", {}))
        model.feature_cols_ = list(checkpoint.get("feature_cols", []))
        model.exogenous_feature_cols_ = list(checkpoint.get("exogenous_feature_cols", []))
        model.input_mean_ = np.asarray(checkpoint["input_mean"], dtype=np.float32)
        model.input_std_ = np.asarray(checkpoint["input_std"], dtype=np.float32)
        model.target_mean_ = float(checkpoint["target_mean"])
        model.target_std_ = float(checkpoint["target_std"])
        model.fit_tail_y_points_ = np.asarray(checkpoint["fit_tail_y_points"], dtype=np.float32)
        tail_exog = checkpoint.get("fit_tail_exog_points")
        model.fit_tail_exog_points_ = None if tail_exog is None else np.asarray(tail_exog, dtype=np.float32)
        model.input_dim_ = int(checkpoint["input_dim"])
        model.model_ = model._build_network(input_dim=model.input_dim_)
        model.model_.load_state_dict(checkpoint["state_dict"])
        model.fitted_ = True
        return model

    def _make_train_vectors(self, X: pd.DataFrame, y: pd.Series) -> tuple[np.ndarray, np.ndarray]:
        points_per_day = self._points_per_day()
        self._validate_complete_days(X)
        y_points = pd.Series(y).to_numpy(dtype=np.float32)
        if len(y_points) != len(X):
            raise ValueError(f"{self.name} X/y 长度不一致: X={len(X)}, y={len(y_points)}")
        y_days = y_points.reshape(-1, points_per_day)
        exog_points = self._exog_points(X)

        self.fit_y_points_ = y_points.astype(np.float32, copy=True)
        self.fit_tail_y_points_ = y_points[-self._seq_len_points() :].astype(np.float32, copy=True)
        self.fit_tail_exog_points_ = None
        if exog_points is not None:
            self.fit_tail_exog_points_ = exog_points[-self._seq_len_points() :].astype(np.float32, copy=True)

        vectors = []
        for day_idx in range(len(y_days)):
            forecast_start = day_idx * points_per_day
            hist_y = self._history_window(y_points, forecast_start, self._seq_len_points())
            vectors.append(self._assemble_input_vector(hist_y, exog_points, forecast_start))
        return np.stack(vectors, axis=0).astype(np.float32), y_days.astype(np.float32)

    def _predict_recursive(self, X: pd.DataFrame) -> np.ndarray:
        if self.fit_tail_y_points_ is None:
            raise RuntimeError(f"{self.name} 缺少训练集尾部价格，无法递归预测。")

        points_per_day = self._points_per_day()
        self._validate_complete_days(X)
        n_days = len(X) // points_per_day
        current_exog = self._exog_points(X)
        if current_exog is not None and self.fit_tail_exog_points_ is not None:
            combined_exog = np.concatenate([self.fit_tail_exog_points_, current_exog], axis=0)
            exog_offset = len(self.fit_tail_exog_points_)
        else:
            combined_exog = current_exog
            exog_offset = 0

        history_y = list(np.asarray(self.fit_tail_y_points_, dtype=np.float32))
        outputs = []
        for day_idx in range(n_days):
            forecast_start = day_idx * points_per_day
            hist_y = np.asarray(history_y[-self._seq_len_points() :], dtype=np.float32)
            exog_start = exog_offset + forecast_start
            vector = self._assemble_input_vector(hist_y, combined_exog, exog_start)
            pred_day = self._predict_vector_matrix(vector.reshape(1, -1))[0].astype(np.float32)
            outputs.append(pred_day)
            history_y.extend(pred_day.tolist())
        return np.stack(outputs, axis=0)

    def _predict_vector_matrix(self, X_vec: np.ndarray) -> np.ndarray:
        torch, _, _ = _require_torch()
        if self.input_mean_ is None or self.input_std_ is None:
            raise RuntimeError("Model preprocessing state is missing.")
        if self.target_mean_ is None or self.target_std_ is None:
            raise RuntimeError("Model target scaling state is missing.")
        if X_vec.shape[1] != len(self.input_mean_):
            raise ValueError(f"{self.name} 输入维度不一致: expected={len(self.input_mean_)}, actual={X_vec.shape[1]}")

        X_scaled = (X_vec - self.input_mean_) / self.input_std_
        device = self._resolve_device(torch)
        self.model_.to(device)
        self.model_.eval()
        batch_size = int(self.params.get("predict_batch_size", self.params.get("batch_size", 32)))
        preds = []
        with torch.no_grad():
            X_tensor = torch.as_tensor(X_scaled, dtype=torch.float32)
            for start in range(0, len(X_tensor), batch_size):
                xb = X_tensor[start : start + batch_size].to(device)
                preds.append(self.model_(xb).detach().cpu().numpy())
        pred_scaled = np.concatenate(preds, axis=0)
        return pred_scaled * float(self.target_std_) + float(self.target_mean_)

    def _assemble_input_vector(
        self,
        hist_y: np.ndarray,
        exog_points: np.ndarray | None,
        forecast_start: int,
    ) -> np.ndarray:
        parts = [np.asarray(hist_y, dtype=np.float32).reshape(-1)]
        if exog_points is not None and len(self.exogenous_feature_cols_) > 0:
            hist_x = self._history_window(exog_points, forecast_start, self._seq_len_points())
            future_x = exog_points[forecast_start : forecast_start + self._points_per_day()]
            if len(future_x) != self._points_per_day():
                raise RuntimeError(f"{self.name} future exogenous 长度异常: {len(future_x)}")
            parts.extend([hist_x.reshape(-1), future_x.reshape(-1)])
        return np.concatenate(parts).astype(np.float32)

    @staticmethod
    def _history_window(values: np.ndarray, end: int, length: int) -> np.ndarray:
        start = end - length
        if start >= 0:
            return values[start:end]
        available = values[:end]
        pad_len = -start
        if len(available) == 0:
            pad_value = values[0:1]
            return np.repeat(pad_value, length, axis=0)
        pad = np.repeat(available[0:1], pad_len, axis=0)
        return np.concatenate([pad, available], axis=0)

    def _exog_points(self, X: pd.DataFrame) -> np.ndarray | None:
        if not self.exogenous_feature_cols_:
            return None
        return X[self.exogenous_feature_cols_].to_numpy(dtype=np.float32)

    def _configured_exogenous_features(self, X: pd.DataFrame) -> list[str]:
        mode = str(self.params.get("input_mode", "target_history")).strip().lower()
        if mode in {"target_history", "history_price", "price_only"}:
            return []
        if mode in {"target_history_core", "target_history_core_features", "history_price_core"}:
            cols = list(self.params.get("exogenous_feature_cols", []))
            if not cols:
                cols = [
                    "系统负荷预测值",
                    "风光总加预测值",
                    "风电预测值",
                    "光伏预测值",
                    "水电预测值",
                    "联络线预测值",
                    "非市场化机组预测值",
                    "net_load_pred",
                    "bidding_space_pred",
                    "slot_sin",
                    "slot_cos",
                    "is_peak_hour",
                ]
            missing = [col for col in cols if col not in X.columns]
            if missing:
                raise KeyError(f"{self.name} input_mode={mode} 缺少核心边界条件特征: {missing}")
            return [str(col) for col in cols]
        raise ValueError(f"{self.name} 不支持 input_mode={mode}")

    def _required_feature_cols(self) -> list[str]:
        cols = list(self.exogenous_feature_cols_)
        if bool(self.params.get("validate_slot_order", True)) and "slot" not in cols:
            cols.append("slot")
        return list(dict.fromkeys(cols))

    def _validate_complete_days(self, X: pd.DataFrame) -> None:
        points_per_day = self._points_per_day()
        if len(X) % points_per_day != 0:
            raise ValueError(f"{self.name} 需要完整日输入: rows={len(X)} 不能被 {points_per_day} 整除。")
        if bool(self.params.get("validate_slot_order", True)) and "slot" in X.columns:
            slots = X["slot"].to_numpy(dtype=int).reshape(-1, points_per_day)
            expected = np.arange(points_per_day, dtype=int)
            if not np.all(slots == expected):
                raise ValueError(f"{self.name} 检测到 slot 顺序不是 0..{points_per_day - 1} 的完整日。")

    def _points_per_day(self) -> int:
        return int(self.params.get("points_per_day", 96))

    def _seq_len_points(self) -> int:
        points_per_day = self._points_per_day()
        if "seq_len" in self.params:
            seq_len = int(self.params["seq_len"])
        elif "seq_len_points" in self.params:
            seq_len = int(self.params["seq_len_points"])
        else:
            seq_len_days = float(self.params.get("seq_len_days", self.params.get("lookback_days", 3.0)))
            seq_len = int(round(seq_len_days * points_per_day))
        allowed = {int(round(days * points_per_day)) for days in self._ALLOWED_SEQ_LEN_DAYS}
        if bool(self.params.get("validate_seq_len_options", True)) and seq_len not in allowed:
            allowed_text = ", ".join(str(v) for v in sorted(allowed))
            raise ValueError(f"{self.name} seq_len 仅允许 {allowed_text} 个点；当前 seq_len={seq_len}")
        return seq_len

    def _build_network(self, input_dim: int):
        _, nn, _ = _require_torch()
        pred_len = self._points_per_day()
        hidden_size = int(self.params.get("hidden_size", 96))
        num_blocks = int(self.params.get("num_blocks", 2))
        num_layers = int(self.params.get("num_layers", 2))
        dropout = float(self.params.get("dropout", 0.10))

        class NHiTSBlock(nn.Module):
            def __init__(self):
                super().__init__()
                layers = []
                in_dim = input_dim
                for _ in range(num_layers):
                    layers.append(nn.Linear(in_dim, hidden_size))
                    layers.append(nn.ReLU())
                    layers.append(nn.Dropout(dropout))
                    in_dim = hidden_size
                self.mlp = nn.Sequential(*layers)
                self.backcast = nn.Linear(hidden_size, input_dim)
                self.forecast = nn.Linear(hidden_size, pred_len)

            def forward(self, residual):
                hidden = self.mlp(residual)
                return self.backcast(hidden), self.forecast(hidden)

        class NHiTSHistoryNet(nn.Module):
            def __init__(self):
                super().__init__()
                self.blocks = nn.ModuleList([NHiTSBlock() for _ in range(num_blocks)])

            def forward(self, x):
                residual = x
                forecast = residual.new_zeros((x.shape[0], pred_len))
                for block in self.blocks:
                    backcast, block_forecast = block(residual)
                    residual = residual - backcast
                    forecast = forecast + block_forecast
                return forecast

        return NHiTSHistoryNet()

    def _train_valid_day_indices(self, n_days: int) -> tuple[np.ndarray, np.ndarray]:
        val_fraction = float(self.params.get("validation_fraction", 0.12))
        min_train_days = int(self.params.get("min_train_days", 60))
        if n_days <= min_train_days or val_fraction <= 0:
            idx = np.arange(n_days)
            return idx, idx
        n_val = max(1, int(round(n_days * val_fraction)))
        n_val = min(n_val, max(1, n_days - min_train_days))
        return np.arange(0, n_days - n_val), np.arange(n_days - n_val, n_days)

    def _eval_loss(self, torch, loss_fn, X_tensor, y_tensor, valid_idx: np.ndarray, device) -> float:
        self.model_.eval()
        losses = []
        batch_size = int(self.params.get("predict_batch_size", self.params.get("batch_size", 32)))
        with torch.no_grad():
            for start in range(0, len(valid_idx), batch_size):
                batch_idx = valid_idx[start : start + batch_size]
                xb = X_tensor[batch_idx].to(device)
                yb = y_tensor[batch_idx].to(device)
                losses.append(float(loss_fn(self.model_(xb), yb).detach().cpu()))
        return float(np.mean(losses)) if losses else np.inf

    def _loss_fn(self, nn):
        loss_name = str(self.params.get("loss", "huber")).lower()
        if loss_name == "mse":
            return nn.MSELoss()
        if loss_name == "mae":
            return nn.L1Loss()
        if loss_name == "huber":
            return nn.HuberLoss(delta=float(self.params.get("huber_delta", 1.0)))
        raise ValueError(f"{self.name} 不支持 loss={loss_name}")

    def _resolve_device(self, torch):
        device = str(self.params.get("device", "auto")).lower()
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


class LinearHistoryPriceModel(NHiTSHistoryPriceModel):
    """LTSF-Linear style low-channel history model.

    071 的最小线性基线。它复用 `NHiTSHistoryPriceModel` 的时间安全历史窗口：
    训练样本用目标日前历史 A，验证/测试递归预测时只使用训练尾部真实 A 和前序
    预测 A，不读取验证/测试真实 A 作为 lag。

    模型本身只有一个线性层：
    `historical A (+ optional core exogenous) -> next-day 96 prices`。
    如果 Linear 都不能提供稳定增益，复杂 Transformer/MLP 在一年小样本下更需要谨慎。
    """

    model_kind = "linear_history"

    def _build_network(self, input_dim: int):
        _, nn, _ = _require_torch()
        pred_len = self._points_per_day()
        dropout = float(self.params.get("dropout", 0.0))

        class LinearHistoryNet(nn.Module):
            def __init__(self):
                super().__init__()
                self.dropout = nn.Dropout(dropout)
                self.linear = nn.Linear(input_dim, pred_len)

            def forward(self, x):
                return self.linear(self.dropout(x))

        return LinearHistoryNet()


class NLinearHistoryPriceModel(NHiTSHistoryPriceModel):
    """NLinear style history model with last-value normalization.

    NLinear 的核心假设是：直接预测绝对水平容易受分布偏移影响，先减去历史窗口
    最后一个价格，再在线性层输出后加回这个 last value，会让模型专注于未来一天
    相对最近状态的变化。实现时会先把历史 A 从输入标准化尺度还原到原始价格，
    再转换到目标标准化尺度做 last-value normalization，避免不同 lag 的输入
    标准化参数污染 NLinear 的物理含义。
    """

    model_kind = "nlinear_history"

    def _build_network(self, input_dim: int):
        torch, nn, _ = _require_torch()
        seq_len = self._seq_len_points()
        pred_len = self._points_per_day()
        dropout = float(self.params.get("dropout", 0.0))
        hist_mean = np.asarray(self.input_mean_[:seq_len], dtype=np.float32)
        hist_std = np.asarray(self.input_std_[:seq_len], dtype=np.float32)
        target_mean = float(self.target_mean_)
        target_std = float(self.target_std_)

        class NLinearHistoryNet(nn.Module):
            def __init__(self):
                super().__init__()
                self.dropout = nn.Dropout(dropout)
                self.linear = nn.Linear(input_dim, pred_len)
                self.register_buffer("hist_mean", torch.as_tensor(hist_mean).view(1, -1))
                self.register_buffer("hist_std", torch.as_tensor(hist_std).view(1, -1))
                self.register_buffer("target_mean", torch.as_tensor([[target_mean]], dtype=torch.float32))
                self.register_buffer("target_std", torch.as_tensor([[target_std]], dtype=torch.float32))

            def forward(self, x):
                hist_raw = x[:, :seq_len] * self.hist_std + self.hist_mean
                last_raw = hist_raw[:, -1:]
                hist_centered = (hist_raw - last_raw) / self.target_std
                if input_dim > seq_len:
                    centered = torch.cat([hist_centered, x[:, seq_len:]], dim=1)
                else:
                    centered = hist_centered
                last_target_scaled = (last_raw - self.target_mean) / self.target_std
                return self.linear(self.dropout(centered)) + last_target_scaled

        return NLinearHistoryNet()


class DLinearHistoryPriceModel(NHiTSHistoryPriceModel):
    """DLinear style history model with trend/seasonal decomposition.

    与 `DLinearDailyPriceModel` 不同，这个模型严格走 history setup：
    输入是目标日前 `seq_len_days` 天的历史 A，输出未来一天 96 点价格。它只在历史
    A 上做 moving-average 分解，得到 trend 和 seasonal 两条低容量线性投影。
    分解前会把历史 A 还原到目标标准化尺度，避免对逐 lag 标准化后的输入做
    平滑导致日内形态被扭曲；可选核心外生变量只作为额外 context，不改变时间
    安全的递归预测方式。
    """

    model_kind = "dlinear_history"

    _ALLOWED_MOVING_AVG_KERNELS = (9, 13, 17, 25, 33)

    def _moving_avg_kernel(self) -> int:
        kernel_size = int(self.params.get("moving_avg_kernel", 13))
        if kernel_size % 2 == 0:
            raise ValueError(f"{self.name} moving_avg_kernel 必须是奇数，当前={kernel_size}。")
        allowed = {int(value) for value in self.params.get("allowed_moving_avg_kernels", self._ALLOWED_MOVING_AVG_KERNELS)}
        if bool(self.params.get("validate_moving_avg_kernel_options", True)) and kernel_size not in allowed:
            allowed_text = ", ".join(str(value) for value in sorted(allowed))
            raise ValueError(f"{self.name} moving_avg_kernel 仅允许 {allowed_text}，当前={kernel_size}。")
        return kernel_size

    def _build_network(self, input_dim: int):
        torch, nn, F = _require_torch()
        seq_len = self._seq_len_points()
        pred_len = self._points_per_day()
        n_exog = len(self.exogenous_feature_cols_)
        kernel_size = self._moving_avg_kernel()
        dropout = float(self.params.get("dropout", 0.05))
        exog_input_dim = input_dim - seq_len
        hist_mean = np.asarray(self.input_mean_[:seq_len], dtype=np.float32)
        hist_std = np.asarray(self.input_std_[:seq_len], dtype=np.float32)
        target_mean = float(self.target_mean_)
        target_std = float(self.target_std_)

        class DLinearHistoryNet(nn.Module):
            def __init__(self):
                super().__init__()
                self.seasonal_linear = nn.Linear(seq_len, pred_len)
                self.trend_linear = nn.Linear(seq_len, pred_len)
                self.dropout = nn.Dropout(dropout)
                self.exog_context = (
                    nn.Linear(exog_input_dim, pred_len)
                    if n_exog > 0 and exog_input_dim > 0
                    else None
                )
                self.register_buffer("hist_mean", torch.as_tensor(hist_mean).view(1, -1))
                self.register_buffer("hist_std", torch.as_tensor(hist_std).view(1, -1))
                self.register_buffer("target_mean", torch.as_tensor([[target_mean]], dtype=torch.float32))
                self.register_buffer("target_std", torch.as_tensor([[target_std]], dtype=torch.float32))

            def moving_average(self, x):
                pad = (kernel_size - 1) // 2
                front = x[:, 0:1].repeat(1, pad)
                end = x[:, -1:].repeat(1, pad)
                x_pad = torch.cat([front, x, end], dim=1).unsqueeze(1)
                return F.avg_pool1d(x_pad, kernel_size=kernel_size, stride=1).squeeze(1)

            def forward(self, x):
                hist_raw = x[:, :seq_len] * self.hist_std + self.hist_mean
                hist_y = (hist_raw - self.target_mean) / self.target_std
                trend = self.moving_average(hist_y)
                seasonal = hist_y - trend
                forecast = self.seasonal_linear(seasonal) + self.trend_linear(trend)
                if self.exog_context is not None:
                    forecast = forecast + self.exog_context(x[:, seq_len:])
                return self.dropout(forecast)

        return DLinearHistoryNet()


class NBEATSHistoryPriceModel(NHiTSHistoryPriceModel):
    """Low-channel generic N-BEATS model driven by historical price A.

    这是 068 / NB-v1 的第一版深度模型。它复用 `NHiTSHistoryPriceModel`
    的数据构造、标准化、递归预测和保存/加载逻辑，但网络结构改成更接近论文
    N-BEATS 的 generic block：

    - 输入：过去 `seq_len_days` 天的历史 A；
    - 可选输入：YAML 控制的少量核心外生变量，第一轮默认关闭；
    - 输出：未来一天 96 点价格；
    - 结构：多个 fully-connected block 逐步解释 input residual，并累加
      forecast，不使用 N-HiTS 的多尺度插值思想。

    这样能回答一个更干净的问题：在一年小样本下，纯 MLP 的历史形态记忆是否
    比 N-HiTS 更稳定。默认 `input_mode=target_history`，避免把 180 个工程特征
    塞进神经网络导致过拟合。
    """

    model_kind = "nbeats_history"

    def _build_network(self, input_dim: int):
        _, nn, _ = _require_torch()
        pred_len = self._points_per_day()
        hidden_size = int(self.params.get("hidden_size", 96))
        num_blocks = int(self.params.get("num_blocks", 2))
        num_layers = int(self.params.get("num_layers", 2))
        dropout = float(self.params.get("dropout", 0.10))

        class NBEATSBlock(nn.Module):
            def __init__(self):
                super().__init__()
                layers = []
                in_dim = input_dim
                for _ in range(num_layers):
                    layers.append(nn.Linear(in_dim, hidden_size))
                    layers.append(nn.ReLU())
                    if dropout > 0:
                        layers.append(nn.Dropout(dropout))
                    in_dim = hidden_size
                self.mlp = nn.Sequential(*layers)
                self.theta = nn.Linear(hidden_size, input_dim + pred_len)

            def forward(self, residual):
                theta = self.theta(self.mlp(residual))
                backcast = theta[:, :input_dim]
                forecast = theta[:, input_dim:]
                return backcast, forecast

        class NBEATSHistoryNet(nn.Module):
            def __init__(self):
                super().__init__()
                self.blocks = nn.ModuleList([NBEATSBlock() for _ in range(num_blocks)])

            def forward(self, x):
                residual = x
                forecast = residual.new_zeros((x.shape[0], pred_len))
                for block in self.blocks:
                    backcast, block_forecast = block(residual)
                    residual = residual - backcast
                    forecast = forecast + block_forecast
                return forecast

        return NBEATSHistoryNet()


class PatchTSTHistoryPriceModel(NHiTSHistoryPriceModel):
    """Low-channel PatchTST model for 069 / PT-v1.

    该模型继续复用 `NHiTSHistoryPriceModel` 的时间安全数据构造：
    验证/测试递归预测时只使用训练尾部真实 A 和前序预测 A，不读取验证/测试真实
    A 作为 lag。网络结构则改为 PatchTST 风格：

    - 历史 A 与可选核心边界条件按时间轴组成低通道序列；
    - 以 `patch_len` 和 `stride` 切成 patch token；
    - 通过小型 TransformerEncoder 汇总历史形态；
    - 未来日的核心边界条件经一个 context projection 注入 forecast head。

    第一轮配置建议 `input_mode=target_history_core_features`，只使用少量物理含义强的
    核心特征，不把全量工程特征交给 Transformer，避免一年小样本下高维过拟合。
    """

    model_kind = "patchtst_history"

    def _build_network(self, input_dim: int):
        torch, nn, _ = _require_torch()
        seq_len = self._seq_len_points()
        pred_len = self._points_per_day()
        n_exog = len(self.exogenous_feature_cols_)
        patch_len = int(self.params.get("patch_len", 8))
        stride = int(self.params.get("stride", 4))
        d_model = int(self.params.get("d_model", 64))
        n_heads = int(self.params.get("n_heads", 4))
        num_layers = int(self.params.get("num_layers", 2))
        dropout = float(self.params.get("dropout", 0.10))
        dim_feedforward = int(self.params.get("dim_feedforward", d_model * 4))

        if patch_len <= 0 or stride <= 0:
            raise ValueError(f"{self.name} patch_len/stride 必须为正数。")
        if patch_len > seq_len:
            raise ValueError(f"{self.name} patch_len={patch_len} 不能大于 seq_len={seq_len}。")
        if d_model % n_heads != 0:
            raise ValueError(f"{self.name} d_model={d_model} 必须能被 n_heads={n_heads} 整除。")

        n_patches = (seq_len - patch_len) // stride + 1
        hist_channels = 1 + n_exog
        patch_input_dim = patch_len * hist_channels
        future_input_dim = pred_len * n_exog

        class PatchTSTHistoryNet(nn.Module):
            def __init__(self):
                super().__init__()
                self.patch_embed = nn.Linear(patch_input_dim, d_model)
                self.pos_embed = nn.Parameter(torch.zeros(1, n_patches, d_model))
                encoder_layer = nn.TransformerEncoderLayer(
                    d_model=d_model,
                    nhead=n_heads,
                    dim_feedforward=dim_feedforward,
                    dropout=dropout,
                    activation="gelu",
                    batch_first=True,
                    norm_first=True,
                )
                self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
                self.dropout = nn.Dropout(dropout)
                self.future_context = (
                    nn.Linear(future_input_dim, d_model)
                    if future_input_dim > 0
                    else None
                )
                self.head = nn.Sequential(
                    nn.LayerNorm(d_model),
                    nn.Linear(d_model, d_model),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(d_model, pred_len),
                )

            def forward(self, x):
                hist_y = x[:, :seq_len].reshape(x.shape[0], seq_len, 1)
                offset = seq_len
                if n_exog > 0:
                    hist_x_end = offset + seq_len * n_exog
                    hist_x = x[:, offset:hist_x_end].reshape(x.shape[0], seq_len, n_exog)
                    offset = hist_x_end
                    future_x = x[:, offset : offset + pred_len * n_exog]
                    hist_series = torch.cat([hist_y, hist_x], dim=-1)
                else:
                    future_x = None
                    hist_series = hist_y

                patches = hist_series.unfold(dimension=1, size=patch_len, step=stride)
                patches = patches.permute(0, 1, 3, 2).reshape(x.shape[0], n_patches, -1)
                tokens = self.patch_embed(patches) + self.pos_embed
                encoded = self.encoder(tokens)
                pooled = encoded.mean(dim=1)

                if self.future_context is not None and future_x is not None:
                    pooled = pooled + self.future_context(future_x)
                return self.head(self.dropout(pooled))

        return PatchTSTHistoryNet()
