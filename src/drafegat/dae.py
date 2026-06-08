"""Denoising autoencoder front-end for DRA-FEGAT."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .utils import get_device


@dataclass
class DAEFeatures:
    """Features extracted from a trained denoising autoencoder."""

    latent: np.ndarray
    reconstruction_error: np.ndarray
    residual: np.ndarray


class TabularCorruptor(nn.Module):
    """Feature corruption used to train a denoising autoencoder.

    Continuous features receive small Gaussian noise. Binary-like features can
    be masked without Gaussian perturbation when their column indices are
    provided. The implementation operates on scaled tensors, so it keeps the
    corruption mild by default.
    """

    def __init__(
        self,
        noise_std: float = 0.05,
        mask_prob: float = 0.05,
        binary_indices: Optional[Sequence[int]] = None,
    ) -> None:
        super().__init__()
        self.noise_std = noise_std
        self.mask_prob = mask_prob
        self.binary_indices = set(binary_indices or [])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training:
            return x
        out = x.clone()
        if self.noise_std > 0:
            noise = torch.randn_like(out) * self.noise_std
            if self.binary_indices:
                idx = torch.tensor(sorted(self.binary_indices), device=out.device)
                noise[:, idx] = 0.0
            out = out + noise
        if self.mask_prob > 0:
            mask = torch.rand_like(out) < self.mask_prob
            out = out.masked_fill(mask, 0.0)
        return out


class DenoisingAutoencoder(nn.Module):
    """A compact MLP denoising autoencoder for tabular traffic features."""

    def __init__(
        self,
        input_dim: int,
        latent_dim: int = 8,
        hidden_dims: Sequence[int] = (64, 32),
        dropout: float = 0.1,
        corruptor: Optional[TabularCorruptor] = None,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self.corruptor = corruptor or TabularCorruptor()

        encoder_layers: List[nn.Module] = []
        prev = input_dim
        for hidden in hidden_dims:
            encoder_layers.extend(
                [
                    nn.Linear(prev, hidden),
                    nn.BatchNorm1d(hidden),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                ]
            )
            prev = hidden
        encoder_layers.append(nn.Linear(prev, latent_dim))
        self.encoder = nn.Sequential(*encoder_layers)

        decoder_layers: List[nn.Module] = []
        prev = latent_dim
        for hidden in reversed(tuple(hidden_dims)):
            decoder_layers.extend(
                [
                    nn.Linear(prev, hidden),
                    nn.BatchNorm1d(hidden),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                ]
            )
            prev = hidden
        decoder_layers.append(nn.Linear(prev, input_dim))
        self.decoder = nn.Sequential(*decoder_layers)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        noisy = self.corruptor(x)
        z = self.encoder(noisy)
        recon = self.decoder(z)
        return recon, z

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)


def infer_binary_indices(feature_names: Sequence[str]) -> List[int]:
    """Infer binary/categorical indicator columns by name."""

    prefixes = (
        "protocol_type_",
        "src_ip_",
        "dst_ip_",
        "tcp_flags_",
    )
    return [
        idx
        for idx, name in enumerate(feature_names)
        if name.startswith(prefixes)
    ]


def train_dae(
    model: DenoisingAutoencoder,
    X_train: pd.DataFrame | np.ndarray,
    y_train: Optional[pd.Series | np.ndarray] = None,
    *,
    normal_only: bool = True,
    X_val: Optional[pd.DataFrame | np.ndarray] = None,
    epochs: int = 100,
    batch_size: int = 64,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    patience: int = 12,
    device: Optional[str] = None,
) -> Dict[str, List[float]]:
    """Train the DAE and restore the best validation state."""

    dev = get_device(device)
    model.to(dev)
    train_np = _to_numpy(X_train)
    if normal_only and y_train is not None:
        y_np = np.asarray(y_train).astype(int)
        train_np = train_np[y_np == 0]
    val_np = _to_numpy(X_val) if X_val is not None else train_np

    train_tensor = torch.as_tensor(train_np, dtype=torch.float32)
    loader = DataLoader(TensorDataset(train_tensor), batch_size=batch_size, shuffle=True)
    val_tensor = torch.as_tensor(val_np, dtype=torch.float32, device=dev)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.MSELoss()

    history: Dict[str, List[float]] = {"train_loss": [], "val_loss": []}
    best_state = None
    best_val = float("inf")
    bad_epochs = 0

    for _epoch in range(epochs):
        model.train()
        running = 0.0
        count = 0
        for (batch,) in loader:
            batch = batch.to(dev)
            optimizer.zero_grad()
            recon, _ = model(batch)
            loss = loss_fn(recon, batch)
            loss.backward()
            optimizer.step()
            running += float(loss.item()) * len(batch)
            count += len(batch)

        model.eval()
        with torch.no_grad():
            recon_val, _ = model(val_tensor)
            val_loss = float(loss_fn(recon_val, val_tensor).item())
        train_loss = running / max(1, count)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        if val_loss < best_val - 1e-6:
            best_val = val_loss
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return history


def extract_dae_features(
    model: DenoisingAutoencoder,
    X: pd.DataFrame | np.ndarray,
    *,
    batch_size: int = 256,
    device: Optional[str] = None,
) -> DAEFeatures:
    """Extract latent vectors, scalar reconstruction errors, and residuals."""

    dev = get_device(device)
    model.to(dev)
    model.eval()
    x_np = _to_numpy(X)
    loader = DataLoader(
        TensorDataset(torch.as_tensor(x_np, dtype=torch.float32)),
        batch_size=batch_size,
        shuffle=False,
    )
    latents: List[np.ndarray] = []
    errors: List[np.ndarray] = []
    residuals: List[np.ndarray] = []
    with torch.no_grad():
        for (batch,) in loader:
            batch = batch.to(dev)
            z = model.encode(batch)
            recon = model.decoder(z)
            residual = torch.abs(batch - recon)
            error = torch.mean((batch - recon) ** 2, dim=1, keepdim=True)
            latents.append(z.detach().cpu().numpy())
            errors.append(error.detach().cpu().numpy())
            residuals.append(residual.detach().cpu().numpy())
    return DAEFeatures(
        latent=np.vstack(latents),
        reconstruction_error=np.vstack(errors),
        residual=np.vstack(residuals),
    )


def _to_numpy(x: pd.DataFrame | np.ndarray) -> np.ndarray:
    if isinstance(x, pd.DataFrame):
        return x.to_numpy(dtype=np.float32)
    return np.asarray(x, dtype=np.float32)

