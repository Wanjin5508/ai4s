"""
轻量深度时序价格模型。

这些模型遵守现有 BasePriceModel 接口：外部仍只调用 fit(X, y) / predict(X)。
内部按一天 96 个 15 分钟点把 tabular 特征矩阵重组成日级序列，因此不会要求
DataPipeline、ProfitPriceSelector 或导出逻辑改接口。

设计目标：
- DLinearDailyPriceModel：低容量线性时序基线，用于验证日内 shape / profile
  residual 是否有增益；
- NHiTSDailyPriceModel：轻量 residual MLP block，用更强一点的非线性拟合日内
  96 点 residual；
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
            "启用了 DLinear/N-HiTS 深度时序模型，但当前环境未安装 torch。"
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
        self.fitted_: bool = False

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "_TorchDailySequencePriceModel":
        torch, nn, _ = _require_torch()
        self._set_seed()

        self.feature_cols_ = list(X.columns)
        X_days, y_days, base_days = self._make_daily_arrays(X, y)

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
        X_days, _, base_days = self._make_daily_arrays(X_aligned, y=None)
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
        model.model_ = model._build_network(input_size=len(model.feature_cols_))
        model.model_.load_state_dict(checkpoint["state_dict"])
        model.fitted_ = True
        return model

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

    输入为目标日 96 点已知特征，先做 moving-average 分解，再用线性层学习各特征
    在日内 96 点上的 seasonal/trend 映射，最后通过 step-wise head 输出价格 residual。
    """

    model_kind = "dlinear"

    def _build_network(self, input_size: int):
        torch, nn, F = _require_torch()
        seq_len = int(self.params.get("points_per_day", 96))
        pred_len = seq_len
        kernel_size = int(self.params.get("moving_avg_kernel", 25))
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
