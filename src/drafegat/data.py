"""Data loading, splitting, constant-column removal, and scaling."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from .features import LABEL_COL, QuantileBinner, apply_feature_pipeline, get_feature_groups


@dataclass
class PreparedData:
    """Container returned by :func:`prepare_data`."""

    train_raw: pd.DataFrame
    val_raw: pd.DataFrame
    test_raw: pd.DataFrame
    X_train: pd.DataFrame
    X_val: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_val: pd.Series
    y_test: pd.Series
    feature_names: List[str]
    feature_groups: dict[str, List[str]]
    dropped_constant_columns: List[str]
    scaler: StandardScaler
    bin_edges: dict[str, object]


def load_csv(csv_path: str | Path, label_col: str = LABEL_COL) -> pd.DataFrame:
    """Load a CSV dataset and validate the label column."""

    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(path)
    df = pd.read_csv(path)
    if label_col not in df.columns:
        raise ValueError(f"Expected label column {label_col!r}, got {list(df.columns)!r}")
    return df


def prepare_data(
    csv_path: str | Path = "dataset/embedded_system_network_security_dataset.csv",
    *,
    label_col: str = LABEL_COL,
    test_size: float = 0.2,
    val_size: float = 0.2,
    random_state: int = 42,
    scale: bool = True,
    add_bins: bool = True,
    binner: Optional[QuantileBinner] = None,
) -> PreparedData:
    """Prepare train/validation/test splits for DRA-FEGAT.

    ``val_size`` and ``test_size`` are fractions of the full dataset. With the
    defaults, the output split is 60/20/20.
    """

    df = load_csv(csv_path, label_col=label_col)
    df = apply_feature_pipeline(df)
    df[label_col] = df[label_col].astype(int)

    train_val_df, test_df = train_test_split(
        df,
        test_size=test_size,
        stratify=df[label_col],
        random_state=random_state,
    )
    relative_val_size = val_size / (1.0 - test_size)
    train_df, val_df = train_test_split(
        train_val_df,
        test_size=relative_val_size,
        stratify=train_val_df[label_col],
        random_state=random_state,
    )

    train_df = train_df.reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    y_train = train_df[label_col].copy()
    y_val = val_df[label_col].copy()
    y_test = test_df[label_col].copy()

    X_train_raw = train_df.drop(columns=[label_col]).copy()
    X_val_raw = val_df.drop(columns=[label_col]).copy()
    X_test_raw = test_df.drop(columns=[label_col]).copy()

    dropped_constant_columns = _constant_columns(X_train_raw)
    if dropped_constant_columns:
        X_train_raw = X_train_raw.drop(columns=dropped_constant_columns)
        X_val_raw = X_val_raw.drop(columns=dropped_constant_columns)
        X_test_raw = X_test_raw.drop(columns=dropped_constant_columns)

    bin_edges: dict[str, object] = {}
    if add_bins:
        binner = binner or QuantileBinner()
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

    train_raw = pd.concat([X_train_raw.reset_index(drop=True), y_train.reset_index(drop=True)], axis=1)
    val_raw = pd.concat([X_val_raw.reset_index(drop=True), y_val.reset_index(drop=True)], axis=1)
    test_raw = pd.concat([X_test_raw.reset_index(drop=True), y_test.reset_index(drop=True)], axis=1)

    return PreparedData(
        train_raw=train_raw,
        val_raw=val_raw,
        test_raw=test_raw,
        X_train=X_train,
        X_val=X_val,
        X_test=X_test,
        y_train=y_train.reset_index(drop=True),
        y_val=y_val.reset_index(drop=True),
        y_test=y_test.reset_index(drop=True),
        feature_names=list(numeric_features),
        feature_groups=get_feature_groups(numeric_features),
        dropped_constant_columns=dropped_constant_columns,
        scaler=scaler,
        bin_edges=bin_edges,
    )


def _constant_columns(df: pd.DataFrame) -> List[str]:
    return sorted([col for col in df.columns if df[col].nunique(dropna=False) <= 1])


def _numeric_columns(df: pd.DataFrame) -> List[str]:
    return [
        col
        for col in df.columns
        if pd.api.types.is_numeric_dtype(df[col])
    ]


def split_summary(data: PreparedData) -> pd.DataFrame:
    """Return a compact split summary table."""

    rows = []
    for name, y in [
        ("train", data.y_train),
        ("validation", data.y_val),
        ("test", data.y_test),
    ]:
        counts = y.value_counts().to_dict()
        rows.append(
            {
                "split": name,
                "rows": int(len(y)),
                "normal": int(counts.get(0, 0)),
                "anomaly": int(counts.get(1, 0)),
                "anomaly_rate": float((y == 1).mean()),
            }
        )
    return pd.DataFrame(rows)

