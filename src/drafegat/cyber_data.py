"""Adapter for the multi-class cybersecurity dataset.

The new CSV uses a different schema from the original embedded-system dataset:
categorical fields are stored as strings, the target is a multi-class
``AttackLabel`` column, and ``AnomalyScore`` is already provided as a numeric
security signal. This module converts that schema into the same PreparedData
contract used by the DRA-FEGAT pipeline.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from .data import PreparedData
from .features import LABEL_COL, QuantileBinner


DEFAULT_CYBER_CSV = "dataset/cybersecurity_dataset.csv"
ATTACK_LABEL_COL = "AttackLabel"
ATTACK_TYPE_COL = "attack_type"
NORMAL_ATTACK_NAME = "Normal"

RAW_NUMERIC_TO_INTERNAL: Mapping[str, str] = {
    "PacketSize": "packet_size",
    "ResponseTime": "response_time",
    "SrcPort": "src_port",
    "DstPort": "dst_port",
    "PacketRate": "packet_rate",
    "FlowDuration": "flow_duration",
    "NumPackets": "num_packets",
    "PayloadSize": "payload_size",
    "FlagCount": "flag_count",
    "AnomalyScore": "anomaly_score",
    "Entropy": "entropy",
    "BytesSent": "bytes_sent",
    "BytesReceived": "bytes_received",
    "FlowRate": "flow_rate",
    "ActiveTime": "active_time",
    "IdleTime": "idle_time",
}

CATEGORICAL_TO_PREFIX: Mapping[str, str] = {
    "Protocol": "protocol_type_",
    "SrcIP": "src_ip_",
    "DstIP": "dst_ip_",
}

CYBER_BIN_COLUMNS: Sequence[str] = (
    "packet_rate",
    "flow_duration",
    "num_packets",
    "payload_size",
    "flag_count",
    "anomaly_score",
    "entropy",
    "flow_rate",
    "bytes_total",
    "byte_balance",
    "active_idle_ratio",
)


def load_cybersecurity_csv(csv_path: str | Path = DEFAULT_CYBER_CSV) -> pd.DataFrame:
    """Load the cybersecurity CSV and validate the expected columns."""

    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(path)

    df = pd.read_csv(path)
    required = set(RAW_NUMERIC_TO_INTERNAL) | set(CATEGORICAL_TO_PREFIX) | {ATTACK_LABEL_COL}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Missing required columns in {path}: {missing}")
    return df


def prepare_cybersecurity_data(
    csv_path: str | Path = DEFAULT_CYBER_CSV,
    *,
    test_size: float = 0.2,
    val_size: float = 0.2,
    random_state: int = 42,
    scale: bool = True,
    add_bins: bool = True,
    include_anomaly_score: bool = True,
    add_engineered_features: bool = True,
    binner: Optional[QuantileBinner] = None,
) -> PreparedData:
    """Prepare train/validation/test splits for the new cybersecurity dataset.

    Label mapping:
    - ``AttackLabel == "Normal"`` -> ``label = 0``
    - every other attack type -> ``label = 1``

    ``AnomalyScore`` is included by default as ``anomaly_score`` and is also
    binned for graph entity construction.
    """

    df = load_cybersecurity_csv(csv_path)
    df = df.copy()
    df[ATTACK_TYPE_COL] = df[ATTACK_LABEL_COL].astype(str)
    df[LABEL_COL] = (df[ATTACK_TYPE_COL] != NORMAL_ATTACK_NAME).astype(int)

    train_val_df, test_df = train_test_split(
        df,
        test_size=test_size,
        stratify=df[LABEL_COL],
        random_state=random_state,
    )
    relative_val_size = val_size / (1.0 - test_size)
    train_df, val_df = train_test_split(
        train_val_df,
        test_size=relative_val_size,
        stratify=train_val_df[LABEL_COL],
        random_state=random_state,
    )

    train_df = train_df.reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    categorical_vocabs = _fit_categorical_vocabs(train_df)
    train_medians = _fit_numeric_medians(train_df, include_anomaly_score)

    X_train_raw = adapt_cybersecurity_frame(
        train_df,
        categorical_vocabs=categorical_vocabs,
        numeric_medians=train_medians,
        include_anomaly_score=include_anomaly_score,
        add_engineered_features=add_engineered_features,
    )
    X_val_raw = adapt_cybersecurity_frame(
        val_df,
        categorical_vocabs=categorical_vocabs,
        numeric_medians=train_medians,
        include_anomaly_score=include_anomaly_score,
        add_engineered_features=add_engineered_features,
    )
    X_test_raw = adapt_cybersecurity_frame(
        test_df,
        categorical_vocabs=categorical_vocabs,
        numeric_medians=train_medians,
        include_anomaly_score=include_anomaly_score,
        add_engineered_features=add_engineered_features,
    )

    y_train = train_df[LABEL_COL].astype(int).reset_index(drop=True)
    y_val = val_df[LABEL_COL].astype(int).reset_index(drop=True)
    y_test = test_df[LABEL_COL].astype(int).reset_index(drop=True)

    dropped_constant_columns = _constant_columns(X_train_raw)
    if dropped_constant_columns:
        X_train_raw = X_train_raw.drop(columns=dropped_constant_columns)
        X_val_raw = X_val_raw.drop(columns=dropped_constant_columns)
        X_test_raw = X_test_raw.drop(columns=dropped_constant_columns)

    bin_edges: Dict[str, object] = {}
    if add_bins:
        active_bin_columns = [
            col for col in CYBER_BIN_COLUMNS
            if col in X_train_raw.columns and (include_anomaly_score or col != "anomaly_score")
        ]
        binner = binner or QuantileBinner(columns=active_bin_columns)
        bin_edges = binner.fit(X_train_raw)
        X_train_raw = binner.transform(X_train_raw, bin_edges)
        X_val_raw = binner.transform(X_val_raw, bin_edges)
        X_test_raw = binner.transform(X_test_raw, bin_edges)

    numeric_features = _numeric_columns(X_train_raw)
    scaler = StandardScaler()
    if scale:
        X_train = pd.DataFrame(
            scaler.fit_transform(X_train_raw[numeric_features]),
            columns=numeric_features,
        )
        X_val = pd.DataFrame(
            scaler.transform(X_val_raw[numeric_features]),
            columns=numeric_features,
        )
        X_test = pd.DataFrame(
            scaler.transform(X_test_raw[numeric_features]),
            columns=numeric_features,
        )
    else:
        X_train = X_train_raw[numeric_features].reset_index(drop=True)
        X_val = X_val_raw[numeric_features].reset_index(drop=True)
        X_test = X_test_raw[numeric_features].reset_index(drop=True)

    train_raw = _attach_labels_and_attack_type(X_train_raw, train_df, y_train)
    val_raw = _attach_labels_and_attack_type(X_val_raw, val_df, y_val)
    test_raw = _attach_labels_and_attack_type(X_test_raw, test_df, y_test)

    return PreparedData(
        train_raw=train_raw,
        val_raw=val_raw,
        test_raw=test_raw,
        X_train=X_train,
        X_val=X_val,
        X_test=X_test,
        y_train=y_train,
        y_val=y_val,
        y_test=y_test,
        feature_names=list(numeric_features),
        feature_groups=get_cyber_feature_groups(numeric_features),
        dropped_constant_columns=dropped_constant_columns,
        scaler=scaler,
        bin_edges=bin_edges,
    )


def adapt_cybersecurity_frame(
    df: pd.DataFrame,
    *,
    categorical_vocabs: Mapping[str, Sequence[str]],
    numeric_medians: Mapping[str, float],
    include_anomaly_score: bool = True,
    add_engineered_features: bool = True,
) -> pd.DataFrame:
    """Convert one raw split to model-ready numeric/categorical graph features."""

    out = pd.DataFrame(index=df.index)

    for raw_col, internal_col in RAW_NUMERIC_TO_INTERNAL.items():
        if raw_col == "AnomalyScore" and not include_anomaly_score:
            continue
        values = pd.to_numeric(df[raw_col], errors="coerce")
        out[internal_col] = values.fillna(numeric_medians.get(internal_col, 0.0)).astype(float)

    if add_engineered_features:
        out = _add_cyber_engineered_features(out, copy=False)

    one_hot_frames = [
        _one_hot_frame(df[raw_col], prefix, categorical_vocabs.get(raw_col, ()))
        for raw_col, prefix in CATEGORICAL_TO_PREFIX.items()
    ]
    if one_hot_frames:
        out = pd.concat([out.reset_index(drop=True), *one_hot_frames], axis=1)

    return out.reset_index(drop=True)


def get_cyber_feature_groups(columns: Iterable[str]) -> Dict[str, List[str]]:
    """Return interpretable feature groups for the cybersecurity dataset."""

    cols = list(columns)
    existing = set(cols)
    groups = {
        "size_volume": [
            "packet_size",
            "payload_size",
            "bytes_sent",
            "bytes_received",
            "bytes_total",
            "payload_ratio",
            "byte_balance",
            "traffic_load",
        ],
        "timing_rate": [
            "response_time",
            "packet_rate",
            "flow_duration",
            "flow_rate",
            "active_time",
            "idle_time",
            "active_idle_ratio",
            "packet_rate_x_duration",
        ],
        "packet_behavior": ["num_packets", "flag_count"],
        "security_score": ["anomaly_score"],
        "entropy": ["entropy", "entropy_x_payload"],
        "port_features": ["src_port", "dst_port"],
        "protocol": [col for col in cols if col.startswith("protocol_type_")],
        "ip_context": [
            col for col in cols
            if col.startswith("src_ip_") or col.startswith("dst_ip_")
        ],
    }
    return {
        name: [col for col in group_cols if col in existing]
        for name, group_cols in groups.items()
    }


def cyber_split_summary(data: PreparedData) -> pd.DataFrame:
    """Return split-level binary and attack-type counts."""

    rows = []
    for split_name, raw_df, y in [
        ("train", data.train_raw, data.y_train),
        ("validation", data.val_raw, data.y_val),
        ("test", data.test_raw, data.y_test),
    ]:
        attack_counts = raw_df[ATTACK_TYPE_COL].value_counts().to_dict()
        rows.append(
            {
                "split": split_name,
                "rows": int(len(y)),
                "normal": int((y == 0).sum()),
                "anomaly": int((y == 1).sum()),
                "anomaly_rate": float((y == 1).mean()),
                "attack_counts": attack_counts,
            }
        )
    return pd.DataFrame(rows)


def _fit_categorical_vocabs(train_df: pd.DataFrame) -> Dict[str, List[str]]:
    vocabs: Dict[str, List[str]] = {}
    for raw_col in CATEGORICAL_TO_PREFIX:
        values = train_df[raw_col].fillna("missing").astype(str)
        vocabs[raw_col] = sorted(values.unique().tolist())
    return vocabs


def _fit_numeric_medians(train_df: pd.DataFrame, include_anomaly_score: bool) -> Dict[str, float]:
    medians: Dict[str, float] = {}
    for raw_col, internal_col in RAW_NUMERIC_TO_INTERNAL.items():
        if raw_col == "AnomalyScore" and not include_anomaly_score:
            continue
        values = pd.to_numeric(train_df[raw_col], errors="coerce")
        median = values.median()
        medians[internal_col] = 0.0 if pd.isna(median) else float(median)
    return medians


def _add_cyber_engineered_features(df: pd.DataFrame, copy: bool = True) -> pd.DataFrame:
    out = df.copy() if copy else df
    eps = 1e-6

    if {"bytes_sent", "bytes_received"}.issubset(out.columns):
        out["bytes_total"] = out["bytes_sent"] + out["bytes_received"]
        out["byte_balance"] = (out["bytes_sent"] - out["bytes_received"]) / (out["bytes_total"] + eps)

    if {"payload_size", "packet_size"}.issubset(out.columns):
        out["payload_ratio"] = out["payload_size"] / (out["packet_size"] + eps)

    if {"packet_size", "num_packets"}.issubset(out.columns):
        out["traffic_load"] = out["packet_size"] * out["num_packets"]

    if {"packet_rate", "flow_duration"}.issubset(out.columns):
        out["packet_rate_x_duration"] = out["packet_rate"] * out["flow_duration"]

    if {"active_time", "idle_time"}.issubset(out.columns):
        out["active_idle_ratio"] = out["active_time"] / (out["idle_time"] + eps)

    if {"entropy", "payload_size"}.issubset(out.columns):
        out["entropy_x_payload"] = out["entropy"] * out["payload_size"]

    return out


def _one_hot_frame(
    source: pd.Series,
    prefix: str,
    vocab: Sequence[str],
) -> pd.DataFrame:
    values = source.fillna("missing").astype(str).reset_index(drop=True)
    data = {
        f"{prefix}{value}": (values == value).astype(int).to_numpy()
        for value in vocab
    }
    return pd.DataFrame(data)


def _attach_labels_and_attack_type(
    X_raw: pd.DataFrame,
    split_df: pd.DataFrame,
    labels: pd.Series,
) -> pd.DataFrame:
    raw = X_raw.reset_index(drop=True).copy()
    raw[ATTACK_TYPE_COL] = split_df[ATTACK_TYPE_COL].reset_index(drop=True).astype(str)
    raw[LABEL_COL] = labels.reset_index(drop=True).astype(int)
    return raw


def _constant_columns(df: pd.DataFrame) -> List[str]:
    return sorted([col for col in df.columns if df[col].nunique(dropna=False) <= 1])


def _numeric_columns(df: pd.DataFrame) -> List[str]:
    return [
        col
        for col in df.columns
        if pd.api.types.is_numeric_dtype(df[col])
    ]
