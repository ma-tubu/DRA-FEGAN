"""Feature-entity graph construction for DRA-FEGAT."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Iterable, List, Mapping, Optional, Sequence

import numpy as np
import pandas as pd
import torch


UNKNOWN_ENTITY = "__UNK__"


@dataclass
class GraphData:
    """A small heterogeneous graph represented as relation-wise bipartite edges.

    Edges are stored as ``relation_edges[relation]`` with shape ``[2, E]``:
    row 0 contains flow node indices, row 1 contains relation-specific entity
    indices. The model learns one entity embedding table per relation.
    """

    flow_features: torch.Tensor
    residual_context: torch.Tensor
    labels: Optional[torch.Tensor]
    relation_edges: Dict[str, torch.Tensor]
    entity_counts: Dict[str, int]
    flow_index: Optional[torch.Tensor] = None

    @property
    def num_flows(self) -> int:
        return int(self.flow_features.shape[0])

    @property
    def feature_dim(self) -> int:
        return int(self.flow_features.shape[1])

    @property
    def residual_dim(self) -> int:
        return int(self.residual_context.shape[1])

    def to(self, device: torch.device | str) -> "GraphData":
        dev = torch.device(device)
        return GraphData(
            flow_features=self.flow_features.to(dev),
            residual_context=self.residual_context.to(dev),
            labels=None if self.labels is None else self.labels.to(dev),
            relation_edges={key: value.to(dev) for key, value in self.relation_edges.items()},
            entity_counts=self.entity_counts,
            flow_index=None if self.flow_index is None else self.flow_index.to(dev),
        )


class FeatureEntityGraphBuilder:
    """Build semantic flow-entity graphs using train-fitted entity vocabularies."""

    def __init__(self, bin_suffix: str = "_bin") -> None:
        self.bin_suffix = bin_suffix
        self.entity_maps: Dict[str, Dict[str, int]] = {}
        self.relation_names: List[str] = []

    def fit(self, raw_df: pd.DataFrame) -> "FeatureEntityGraphBuilder":
        relation_values = self._relation_values(raw_df)
        self.entity_maps = {}
        for relation, values in relation_values.items():
            vocab = sorted(set(values))
            if UNKNOWN_ENTITY not in vocab:
                vocab.append(UNKNOWN_ENTITY)
            self.entity_maps[relation] = {value: idx for idx, value in enumerate(vocab)}
        self.relation_names = sorted(self.entity_maps)
        return self

    def transform(
        self,
        raw_df: pd.DataFrame,
        flow_features: pd.DataFrame | np.ndarray,
        labels: Optional[Sequence[int]] = None,
        residual_columns: Optional[Sequence[str]] = None,
    ) -> GraphData:
        if not self.entity_maps:
            raise RuntimeError("FeatureEntityGraphBuilder must be fitted before transform.")

        flow_tensor = torch.as_tensor(_to_numpy(flow_features), dtype=torch.float32)
        residual_context = _residual_context_frame(flow_features, residual_columns)
        residual_tensor = torch.as_tensor(residual_context.to_numpy(dtype=np.float32), dtype=torch.float32)
        label_tensor = None
        if labels is not None:
            label_tensor = torch.as_tensor(np.asarray(labels).astype(np.float32), dtype=torch.float32)

        relation_values = self._relation_values(raw_df)
        relation_edges: Dict[str, torch.Tensor] = {}
        for relation in self.relation_names:
            values = relation_values.get(relation, [UNKNOWN_ENTITY] * len(raw_df))
            entity_map = self.entity_maps[relation]
            flow_idx: List[int] = []
            entity_idx: List[int] = []
            unknown_idx = entity_map[UNKNOWN_ENTITY]
            for row_idx, value in enumerate(values):
                entity = entity_map.get(value, unknown_idx)
                flow_idx.append(row_idx)
                entity_idx.append(entity)
            edge = torch.tensor([flow_idx, entity_idx], dtype=torch.long)
            relation_edges[relation] = edge

        entity_counts = {
            relation: len(entity_map)
            for relation, entity_map in self.entity_maps.items()
        }
        return GraphData(
            flow_features=flow_tensor,
            residual_context=residual_tensor,
            labels=label_tensor,
            relation_edges=relation_edges,
            entity_counts=entity_counts,
            flow_index=torch.arange(flow_tensor.shape[0], dtype=torch.long),
        )

    def fit_transform(
        self,
        raw_df: pd.DataFrame,
        flow_features: pd.DataFrame | np.ndarray,
        labels: Optional[Sequence[int]] = None,
        residual_columns: Optional[Sequence[str]] = None,
    ) -> GraphData:
        return self.fit(raw_df).transform(raw_df, flow_features, labels, residual_columns)

    def _relation_values(self, raw_df: pd.DataFrame) -> Dict[str, List[str]]:
        values: Dict[str, List[str]] = {}
        n_rows = len(raw_df)
        values["src_ip"] = [_ip_category(raw_df, idx, "src_ip_") for idx in range(n_rows)]
        values["dst_ip"] = [_ip_category(raw_df, idx, "dst_ip_") for idx in range(n_rows)]
        values["dst_port"] = [f"dst_port={_safe_value(raw_df, idx, 'dst_port')}" for idx in range(n_rows)]
        values["protocol"] = [_protocol_category(raw_df, idx) for idx in range(n_rows)]
        values["tcp_flag"] = [_flag_category(raw_df, idx) for idx in range(n_rows)]

        for col in raw_df.columns:
            if col.endswith(self.bin_suffix):
                relation = col
                values[relation] = [f"{col}={str(raw_df.iloc[idx][col])}" for idx in range(n_rows)]
        return values


def _to_numpy(x: pd.DataFrame | np.ndarray) -> np.ndarray:
    if isinstance(x, pd.DataFrame):
        return x.to_numpy(dtype=np.float32)
    return np.asarray(x, dtype=np.float32)


def _residual_context_frame(
    flow_features: pd.DataFrame | np.ndarray,
    residual_columns: Optional[Sequence[str]],
) -> pd.DataFrame:
    if isinstance(flow_features, pd.DataFrame):
        if residual_columns is None:
            cols = _default_residual_columns(flow_features.columns)
        else:
            cols = list(residual_columns)
        cols = [col for col in cols if col in flow_features.columns]
        if cols:
            return flow_features[cols].reset_index(drop=True)
        return pd.DataFrame({"residual_context_zero": np.zeros(len(flow_features), dtype=np.float32)})
    arr = _to_numpy(flow_features)
    if residual_columns is not None and len(residual_columns) == 0:
        return pd.DataFrame({"residual_context_zero": np.zeros(arr.shape[0], dtype=np.float32)})
    return pd.DataFrame(
        {
            "residual_context_mean": np.mean(np.abs(arr), axis=1),
            "residual_context_max": np.max(np.abs(arr), axis=1),
        }
    )


def _default_residual_columns(columns: Iterable[str]) -> List[str]:
    selected = []
    for col in columns:
        if col == "dae_recon_error":
            selected.append(col)
        elif col.startswith("dae_resid_"):
            selected.append(col)
        elif col.startswith("proto_"):
            selected.append(col)
    return selected


def _ip_category(raw_df: pd.DataFrame, idx: int, prefix: str) -> str:
    row = raw_df.iloc[idx]
    for col in raw_df.columns:
        if col.startswith(prefix) and _is_active(row[col]):
            return f"{prefix}{col[len(prefix):]}"
    return f"{prefix}other"


def _protocol_category(raw_df: pd.DataFrame, idx: int) -> str:
    row = raw_df.iloc[idx]
    if "protocol_type_TCP" in raw_df.columns and _is_active(row["protocol_type_TCP"]):
        return "protocol=TCP"
    if "protocol_type_UDP" in raw_df.columns and _is_active(row["protocol_type_UDP"]):
        return "protocol=UDP"
    if "protocol_type_ICMP" in raw_df.columns and _is_active(row["protocol_type_ICMP"]):
        return "protocol=ICMP"
    return "protocol=other"


def _flag_category(raw_df: pd.DataFrame, idx: int) -> str:
    row = raw_df.iloc[idx]
    flags = []
    for name in ("tcp_flags_FIN", "tcp_flags_SYN", "tcp_flags_SYN-ACK"):
        if name in raw_df.columns and _is_active(row[name]):
            flags.append(name.replace("tcp_flags_", ""))
    if not flags:
        return "tcp_flag=none"
    return "tcp_flag=" + "+".join(flags)


def _safe_value(raw_df: pd.DataFrame, idx: int, col: str) -> str:
    if col not in raw_df.columns:
        return "missing"
    value = raw_df.iloc[idx][col]
    if pd.isna(value):
        return "missing"
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def _is_active(value: object) -> bool:
    if pd.isna(value):
        return False
    try:
        return float(value) >= 0.5
    except (TypeError, ValueError):
        return bool(value)
