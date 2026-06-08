"""Normal-abnormal prototype residual features."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional, Sequence

import numpy as np
import pandas as pd

from .dae import DAEFeatures


@dataclass
class PrototypeResidualTransformer:
    """Compute residual distances to normal and anomaly prototypes."""

    normal_proto: Optional[np.ndarray] = None
    anomaly_proto: Optional[np.ndarray] = None
    eps: float = 1e-8

    def fit(self, latent: np.ndarray, labels: Sequence[int]) -> "PrototypeResidualTransformer":
        y = np.asarray(labels).astype(int)
        z = np.asarray(latent, dtype=np.float32)
        if (y == 0).sum() == 0:
            raise ValueError("Need at least one normal sample to fit normal prototype.")
        if (y == 1).sum() == 0:
            raise ValueError("Need at least one anomaly sample to fit anomaly prototype.")
        self.normal_proto = z[y == 0].mean(axis=0)
        self.anomaly_proto = z[y == 1].mean(axis=0)
        return self

    def transform(self, latent: np.ndarray) -> pd.DataFrame:
        if self.normal_proto is None or self.anomaly_proto is None:
            raise RuntimeError("PrototypeResidualTransformer must be fitted first.")
        z = np.asarray(latent, dtype=np.float32)
        d_normal = np.linalg.norm(z - self.normal_proto[None, :], axis=1)
        d_anomaly = np.linalg.norm(z - self.anomaly_proto[None, :], axis=1)
        gap = d_normal - d_anomaly
        ratio = d_normal / (d_anomaly + self.eps)
        return pd.DataFrame(
            {
                "proto_d_normal": d_normal,
                "proto_d_anomaly": d_anomaly,
                "proto_gap": gap,
                "proto_ratio": ratio,
            }
        )

    def fit_transform(self, latent: np.ndarray, labels: Sequence[int]) -> pd.DataFrame:
        return self.fit(latent, labels).transform(latent)


def make_enhanced_features(
    X: pd.DataFrame,
    dae_features: DAEFeatures,
    prototype_features: Optional[pd.DataFrame] = None,
    *,
    include_dae_latent: bool = True,
    include_reconstruction_error: bool = True,
    include_residual: bool = True,
    include_prototype: bool = True,
) -> pd.DataFrame:
    """Concatenate raw scaled features, DAE outputs, and prototype residuals."""

    base = X.reset_index(drop=True).copy()
    parts = [base]
    if include_dae_latent:
        latent = pd.DataFrame(
            dae_features.latent,
            columns=[f"dae_z_{idx}" for idx in range(dae_features.latent.shape[1])],
        )
        parts.append(latent)
    if include_reconstruction_error:
        recon_error = pd.DataFrame(
            dae_features.reconstruction_error,
            columns=["dae_recon_error"],
        )
        parts.append(recon_error)
    if include_residual:
        residual = pd.DataFrame(
            dae_features.residual,
            columns=[f"dae_resid_{col}" for col in X.columns],
        )
        parts.append(residual)
    if include_prototype and prototype_features is not None:
        parts.append(prototype_features.reset_index(drop=True))
    return pd.concat(parts, axis=1)
