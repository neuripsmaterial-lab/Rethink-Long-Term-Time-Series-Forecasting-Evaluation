from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import Ridge

from .defaults import seasonality_for
from .losses import get_loss
from .utils import set_seed


import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


@dataclass
class TrainConfig:
    epochs: int = 12
    batch_size: int = 64
    learning_rate: float = 1e-3
    device: str = "cpu"
    seed: int = 0
    hidden_dim: int = 32
    nhead: int = 4
    num_layers: int = 2


class DLinearNet(nn.Module):
    def __init__(self, context_length: int, horizon: int) -> None:
        super().__init__()
        self.linear = nn.Linear(context_length, horizon)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


class PatchTSTSmall(nn.Module):
    def __init__(self, context_length: int, horizon: int, hidden_dim: int = 32, nhead: int = 4, num_layers: int = 2) -> None:
        super().__init__()
        self.patch_len = max(4, min(8, context_length // 4))
        self.stride = max(2, self.patch_len // 2)
        num_patches = 1 + max(0, (context_length - self.patch_len) // self.stride)
        self.embed = nn.Linear(self.patch_len, hidden_dim)
        self.pos = nn.Parameter(torch.randn(1, num_patches, hidden_dim) * 0.02)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=max(1, nhead),
            dim_feedforward=hidden_dim * 4,
            dropout=0.1,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.head = nn.Linear(hidden_dim, horizon)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        patches = x.unfold(dimension=1, size=self.patch_len, step=self.stride)
        tokens = self.embed(patches) + self.pos[:, : patches.shape[1], :]
        encoded = self.encoder(tokens)
        pooled = encoded.mean(dim=1)
        return self.head(pooled)


def _torch_device(device: str) -> str:
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        return "cpu"
    return device


def _train_torch_model(
    model: nn.Module,
    X_train: np.ndarray,
    y_train: np.ndarray,
    loss_name: str,
    cfg: TrainConfig,
) -> nn.Module:
    set_seed(cfg.seed)
    device = _torch_device(cfg.device)
    model = model.to(device)
    dataset = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.float32),
    )
    loader = DataLoader(dataset, batch_size=min(cfg.batch_size, len(dataset)), shuffle=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate)
    loss_fn = get_loss(loss_name)

    model.train()
    for _ in range(max(1, cfg.epochs)):
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            pred = model(xb)
            loss = loss_fn(pred, yb)
            loss.backward()
            optimizer.step()
    return model.cpu()


def _predict_torch_model(model: nn.Module, X_test: np.ndarray) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        return model(torch.tensor(X_test, dtype=torch.float32)).cpu().numpy()


def fit_predict(
    model_name: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    dataset: str,
    horizon: int,
    context_length: int,
    seed: int = 0,
    loss_name: str = "mse",
    epochs: int = 12,
    batch_size: int = 64,
    learning_rate: float = 1e-3,
    device: str = "auto",
) -> np.ndarray:
    name = model_name.lower()
    if name == "naive":
        return np.repeat(X_test[:, -1:], horizon, axis=1)
    if name in {"seasonal_naive", "drift"}:
        seasonality = min(seasonality_for(dataset), X_test.shape[1])
        if name == "drift":
            slope = (X_test[:, -1] - X_test[:, 0]) / max(1, X_test.shape[1] - 1)
            offsets = np.arange(1, horizon + 1)[None, :]
            return X_test[:, -1:] + slope[:, None] * offsets
        if seasonality < X_test.shape[1]:
            return np.repeat(X_test[:, -seasonality:-seasonality + 1], horizon, axis=1)
        return np.repeat(X_test[:, -1:], horizon, axis=1)
    if name in {"ridge", "lagridge"}:
        model = Ridge(alpha=1.0, random_state=seed)
        model.fit(X_train, y_train)
        return model.predict(X_test)
    cfg = TrainConfig(
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        device=device,
        seed=seed,
    )
    if name == "dlinear":
        model = _train_torch_model(DLinearNet(context_length, horizon), X_train, y_train, loss_name, cfg)
        return _predict_torch_model(model, X_test)
    if name == "patchtst":
        model = _train_torch_model(
            PatchTSTSmall(context_length, horizon, hidden_dim=cfg.hidden_dim, nhead=cfg.nhead, num_layers=cfg.num_layers),
            X_train,
            y_train,
            loss_name,
            cfg,
        )
        return _predict_torch_model(model, X_test)
    raise ValueError(f"Unsupported model: {model_name}")
