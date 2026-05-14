"""
TCN price model.

Implements a temporal convolutional network (TCN) to forecast prices using
sequence inputs shaped as (points_per_day, n_features).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .base import BasePriceModel


@dataclass
class _SeqBatch:
    X: np.ndarray
    y: np.ndarray | None
    lengths: list[int]


class _Chomp1d(nn.Module):
    def __init__(self, chomp_size: int) -> None:
        super().__init__()
        self.chomp_size = int(chomp_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.chomp_size <= 0:
            return x
        return x[:, :, :-self.chomp_size]


class _TCNBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, dilation: int, dropout: float) -> None:
        super().__init__()
        padding = (kernel_size - 1) * dilation

        self.net = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, kernel_size, padding=padding, dilation=dilation),
            _Chomp1d(padding),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Conv1d(out_channels, out_channels, kernel_size, padding=padding, dilation=dilation),
            _Chomp1d(padding),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        self.downsample = None
        if in_channels != out_channels:
            self.downsample = nn.Conv1d(in_channels, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.net(x)
        residual = x if self.downsample is None else self.downsample(x)
        return torch.relu(out + residual)


class _TCNNet(nn.Module):
    def __init__(self, in_channels: int, channels: Iterable[int], kernel_size: int, dropout: float) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        prev_channels = in_channels

        for i, out_channels in enumerate(channels):
            dilation = 2 ** i
            layers.append(_TCNBlock(prev_channels, out_channels, kernel_size, dilation, dropout))
            prev_channels = out_channels

        self.tcn = nn.Sequential(*layers)
        self.head = nn.Conv1d(prev_channels, 1, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len, features)
        x = x.transpose(1, 2)  # (batch, features, seq_len)
        out = self.tcn(x)
        out = self.head(out)
        out = out.transpose(1, 2).squeeze(-1)  # (batch, seq_len)
        return out


class TCNPriceModel(BasePriceModel):
    """
    Temporal Convolutional Network (TCN) price model.

    The model expects sequential inputs with a fixed number of points per day.
    When the day is incomplete, predictions are padded to full length and then
    truncated to the original length.
    """

    def __init__(self, name: str, params: dict[str, Any] | None = None) -> None:
        super().__init__(name, params)
        self.points_per_day = int(self.params.get("points_per_day", 96))
        self.epochs = int(self.params.get("epochs", 20))
        self.batch_size = int(self.params.get("batch_size", 64))
        self.lr = float(self.params.get("lr", 1e-3))
        self.weight_decay = float(self.params.get("weight_decay", 0.0))
        self.kernel_size = int(self.params.get("kernel_size", 3))
        self.dropout = float(self.params.get("dropout", 0.1))
        self.channels = list(self.params.get("channels", [32, 32, 64]))
        self.device = self._resolve_device(self.params.get("device", "auto"))
        self.seed = int(self.params.get("seed", 42))

        self.model_: _TCNNet | None = None
        self.feature_cols_: list[str] | None = None
        self.feature_mean_: np.ndarray | None = None
        self.feature_std_: np.ndarray | None = None

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "TCNPriceModel":
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)

        X_values = X.to_numpy(dtype=np.float32)
        y_values = y.to_numpy(dtype=np.float32)

        self.feature_cols_ = list(X.columns)

        mean = X_values.mean(axis=0)
        std = X_values.std(axis=0)
        std = np.where(std < 1e-6, 1.0, std)

        self.feature_mean_ = mean
        self.feature_std_ = std

        X_norm = (X_values - mean) / std

        seq_batch = self._build_sequences(
            X_norm,
            y_values,
            X,
            allow_pad=False,
        )

        if seq_batch.X.shape[0] == 0:
            raise RuntimeError("TCN training data has no full-day sequences.")

        dataset = TensorDataset(
            torch.from_numpy(seq_batch.X),
            torch.from_numpy(seq_batch.y),
        )
        loader = DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=True,
            drop_last=False,
        )

        self.model_ = _TCNNet(
            in_channels=seq_batch.X.shape[-1],
            channels=self.channels,
            kernel_size=self.kernel_size,
            dropout=self.dropout,
        ).to(self.device)

        optimizer = torch.optim.Adam(
            self.model_.parameters(),
            lr=self.lr,
            weight_decay=self.weight_decay,
        )
        loss_fn = nn.MSELoss()

        self.model_.train()
        for _ in range(self.epochs):
            for batch_X, batch_y in loader:
                batch_X = batch_X.to(self.device)
                batch_y = batch_y.to(self.device)

                optimizer.zero_grad()
                preds = self.model_(batch_X)
                loss = loss_fn(preds, batch_y)
                loss.backward()
                optimizer.step()

        return self

    def predict(self, X: pd.DataFrame) -> pd.Series:
        if self.model_ is None or self.feature_mean_ is None or self.feature_std_ is None:
            raise RuntimeError("Model is not fitted.")

        X_values = X.to_numpy(dtype=np.float32)
        X_norm = (X_values - self.feature_mean_) / self.feature_std_

        seq_batch = self._build_sequences(
            X_norm,
            None,
            X,
            allow_pad=True,
        )

        if seq_batch.X.shape[0] == 0:
            return pd.Series([], index=X.index, name="y_pred", dtype=float)

        self.model_.eval()
        preds_list: list[np.ndarray] = []

        with torch.no_grad():
            batch_preds = self.model_(
                torch.from_numpy(seq_batch.X).to(self.device)
            ).cpu().numpy()

        for seq_pred, seq_len in zip(batch_preds, seq_batch.lengths):
            preds_list.append(seq_pred[:seq_len])

        flat_preds = np.concatenate(preds_list, axis=0)

        if len(flat_preds) != len(X):
            raise RuntimeError(
                f"Prediction length mismatch: got {len(flat_preds)}, expected {len(X)}"
            )

        return pd.Series(flat_preds, index=X.index, name="y_pred")

    def save(self, path: str | Path) -> None:
        if self.model_ is None:
            raise RuntimeError("Model is not fitted.")

        payload = {
            "state_dict": self.model_.state_dict(),
            "params": self.params,
            "feature_cols": self.feature_cols_,
            "feature_mean": self.feature_mean_,
            "feature_std": self.feature_std_,
        }
        torch.save(payload, Path(path))

    @classmethod
    def load(cls, path: str | Path) -> "TCNPriceModel":
        payload = torch.load(Path(path), map_location="cpu")
        params = payload.get("params", {})
        model = cls(name="tcn_loaded", params=params)

        model.feature_cols_ = payload.get("feature_cols")
        model.feature_mean_ = payload.get("feature_mean")
        model.feature_std_ = payload.get("feature_std")

        in_channels = len(model.feature_cols_ or [])
        model.model_ = _TCNNet(
            in_channels=in_channels,
            channels=list(params.get("channels", [32, 32, 64])),
            kernel_size=int(params.get("kernel_size", 3)),
            dropout=float(params.get("dropout", 0.1)),
        )
        model.model_.load_state_dict(payload["state_dict"])
        model.model_.to(model.device)
        model.model_.eval()

        return model

    def _resolve_device(self, device: str) -> str:
        if device == "auto":
            return "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cuda" and not torch.cuda.is_available():
            return "cpu"
        return device

    def _build_sequences(
        self,
        X_values: np.ndarray,
        y_values: np.ndarray | None,
        X_df: pd.DataFrame,
        allow_pad: bool,
    ) -> _SeqBatch:
        points_per_day = self.points_per_day
        slot_values = None
        if "slot" in X_df.columns:
            slot_values = X_df["slot"].to_numpy()

        sequences: list[np.ndarray] = []
        targets: list[np.ndarray] = []
        lengths: list[int] = []

        buffer_X: list[np.ndarray] = []
        buffer_y: list[float] = []

        def flush_buffer(pad: bool) -> None:
            nonlocal buffer_X, buffer_y
            if not buffer_X:
                return

            if len(buffer_X) < points_per_day and not pad:
                buffer_X = []
                buffer_y = []
                return

            seq_len = len(buffer_X)
            lengths.append(seq_len if seq_len <= points_per_day else points_per_day)

            if len(buffer_X) < points_per_day:
                last_x = buffer_X[-1]
                pad_count = points_per_day - len(buffer_X)
                buffer_X = buffer_X + [last_x] * pad_count
                if y_values is not None:
                    last_y = buffer_y[-1]
                    buffer_y = buffer_y + [last_y] * pad_count

            sequences.append(np.stack(buffer_X, axis=0))
            if y_values is not None:
                targets.append(np.array(buffer_y, dtype=np.float32))

            buffer_X = []
            buffer_y = []

        for i in range(len(X_values)):
            if slot_values is not None and slot_values[i] == 0 and buffer_X:
                flush_buffer(allow_pad)

            buffer_X.append(X_values[i])
            if y_values is not None:
                buffer_y.append(float(y_values[i]))

            if len(buffer_X) == points_per_day:
                flush_buffer(pad=True)

        flush_buffer(allow_pad)

        if not sequences:
            return _SeqBatch(
                X=np.empty((0, points_per_day, X_values.shape[-1]), dtype=np.float32),
                y=np.empty((0, points_per_day), dtype=np.float32) if y_values is not None else None,
                lengths=[],
            )

        X_seq = np.stack(sequences, axis=0).astype(np.float32)
        y_seq = None
        if y_values is not None:
            y_seq = np.stack(targets, axis=0).astype(np.float32)

        return _SeqBatch(X=X_seq, y=y_seq, lengths=lengths)
