"""Feature engineering utilities for DRA-FEGAT.

This module keeps feature transformations deterministic and reusable across
baselines, the DAE front-end, and the graph construction stage.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Mapping, MutableMapping, Sequence

import numpy as np
import pandas as pd


LABEL_COL = "label"
RATE_X_IAT = "rate_x_iat"
ENTROPY_X_ENERGY = "entropy_x_energy"
PACKET_COUNT_5S = "packet_count_5s"

RHYTHM_BIN_COLUMNS = (PACKET_COUNT_5S, RATE_X_IAT)
FREQUENCY_BIN_COLUMNS = ("spectral_entropy", "frequency_band_energy", ENTROPY_X_ENERGY)


def bool_to_int(df: pd.DataFrame, copy: bool = True) -> pd.DataFrame:
    """Convert boolean columns to 0/1 integers."""

    out = df.copy() if copy else df
    bool_cols = out.select_dtypes(include=["bool"]).columns
    for col in bool_cols:
        out[col] = out[col].astype(int)
    return out


def add_engineered_features(df: pd.DataFrame, copy: bool = True) -> pd.DataFrame:
    """Add interaction features used by the DRA-FEGAT pipeline.

    The two interactions are intentionally simple and interpretable:
    - rate_x_iat captures traffic rhythm.
    - entropy_x_energy captures frequency-domain interaction.
    """

    out = df.copy() if copy else df
    if {"packet_count_5s", "inter_arrival_time"}.issubset(out.columns):
        out[RATE_X_IAT] = out["packet_count_5s"] * out["inter_arrival_time"]
    if {"spectral_entropy", "frequency_band_energy"}.issubset(out.columns):
        out[ENTROPY_X_ENERGY] = out["spectral_entropy"] * out["frequency_band_energy"]
    return out


def get_feature_groups(columns: Iterable[str]) -> Dict[str, List[str]]:
    """Return domain-aware feature groups restricted to existing columns."""

    existing = set(columns)
    groups = {
        "traffic_rhythm": [
            "packet_count_5s",
            "inter_arrival_time",
            RATE_X_IAT,
        ],
        "packet_statistics": ["packet_size"],
        "frequency_features": [
            "spectral_entropy",
            "frequency_band_energy",
            ENTROPY_X_ENERGY,
        ],
        "port_features": ["src_port", "dst_port"],
        "protocol_flags": [
            "protocol_type_TCP",
            "protocol_type_UDP",
            "tcp_flags_FIN",
            "tcp_flags_SYN",
            "tcp_flags_SYN-ACK",
        ],
        "ip_context": [
            "src_ip_192.168.1.2",
            "src_ip_192.168.1.3",
            "dst_ip_192.168.1.5",
            "dst_ip_192.168.1.6",
        ],
    }
    return {
        name: [col for col in group_cols if col in existing]
        for name, group_cols in groups.items()
    }


@dataclass(frozen=True)
class QuantileBinner:
    """Train-only quantile binner for graph entity construction."""

    columns: Sequence[str] = RHYTHM_BIN_COLUMNS + FREQUENCY_BIN_COLUMNS
    n_bins: int = 3
    suffix: str = "_bin"

    def fit(self, train_df: pd.DataFrame) -> Dict[str, np.ndarray]:
        """Fit bin edges on the training split only."""

        edges: Dict[str, np.ndarray] = {}
        for col in self.columns:
            if col not in train_df.columns:
                continue
            values = pd.to_numeric(train_df[col], errors="coerce").dropna()
            if values.nunique() <= 1:
                continue
            quantiles = np.linspace(0.0, 1.0, self.n_bins + 1)
            col_edges = np.quantile(values.to_numpy(dtype=float), quantiles)
            col_edges = np.unique(col_edges)
            if len(col_edges) < 2:
                continue
            col_edges[0] = -np.inf
            col_edges[-1] = np.inf
            edges[col] = col_edges
        return edges

    def transform(
        self,
        df: pd.DataFrame,
        bin_edges: Mapping[str, np.ndarray],
        copy: bool = True,
    ) -> pd.DataFrame:
        """Apply fitted bin edges and append categorical bin columns."""

        out = df.copy() if copy else df
        for col, edges in bin_edges.items():
            if col not in out.columns:
                continue
            labels = _labels_for_edges(edges)
            binned = pd.cut(
                pd.to_numeric(out[col], errors="coerce"),
                bins=edges,
                labels=labels,
                include_lowest=True,
            )
            out[f"{col}{self.suffix}"] = binned.astype("string").fillna("missing")
        return out

    def fit_transform(self, train_df: pd.DataFrame) -> tuple[pd.DataFrame, Dict[str, np.ndarray]]:
        """Fit on train and return transformed train dataframe plus edges."""

        edges = self.fit(train_df)
        return self.transform(train_df, edges), edges


def _labels_for_edges(edges: Sequence[float]) -> List[str]:
    n_bins = max(1, len(edges) - 1)
    if n_bins == 3:
        return ["low", "mid", "high"]
    return [f"bin_{idx}" for idx in range(n_bins)]


def apply_feature_pipeline(df: pd.DataFrame, copy: bool = True) -> pd.DataFrame:
    """Apply deterministic feature preparation before splitting."""

    out = df.copy() if copy else df
    out = bool_to_int(out, copy=False)
    out = add_engineered_features(out, copy=False)
    return out
