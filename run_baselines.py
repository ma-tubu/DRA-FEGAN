#!/usr/bin/env python
"""Reproducible baselines for the local network traffic anomaly dataset.

The script has two layers:
1. local_numpy baselines: run with only pandas/numpy, useful for a first sanity check.
2. optional sklearn/xgboost baselines: run when those packages are installed.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


LABEL_COL = "label"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run network-traffic anomaly-detection baselines. "
            "Default baselines only need pandas/numpy."
        )
    )
    parser.add_argument(
        "--csv",
        default="dataset/embedded_system_network_security_dataset.csv",
        help="Path to the dataset CSV.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.3,
        help=(
            "Stratified test fraction. Default 0.3 gives a 300-row test set, "
            "matching the exact-dataset IJERT AdaBoost/XGBoost paper."
        ),
    )
    parser.add_argument(
        "--k",
        type=int,
        default=10,
        help="Number of neighbors for the normal-only KNN distance baseline.",
    )
    parser.add_argument(
        "--pca-components",
        type=int,
        default=5,
        help="Maximum PCA components for the reconstruction-error baseline.",
    )
    parser.add_argument(
        "--include-sklearn",
        action="store_true",
        help=(
            "Also run scikit-learn baselines: IsolationForest, LOF, OneClassSVM, "
            "LogisticRegression, RandomForest, AdaBoost, HistGradientBoosting."
        ),
    )
    parser.add_argument(
        "--include-xgboost",
        action="store_true",
        help="Also run XGBoost if xgboost is installed.",
    )
    parser.add_argument(
        "--keep-constant",
        action="store_true",
        help="Keep constant columns. By default constant columns are dropped.",
    )
    parser.add_argument(
        "--output",
        default="results/baseline_results.csv",
        help="Where to save the result table.",
    )
    return parser.parse_args()


def as_numeric_features(df: pd.DataFrame) -> pd.DataFrame:
    features = df.drop(columns=[LABEL_COL]).copy()
    for col in features.columns:
        if features[col].dtype == bool:
            features[col] = features[col].astype(int)
    return features.apply(pd.to_numeric)


def stratified_split(
    y: np.ndarray, test_size: float, seed: int
) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    train_parts: List[np.ndarray] = []
    test_parts: List[np.ndarray] = []
    for cls in np.unique(y):
        idx = np.where(y == cls)[0]
        rng.shuffle(idx)
        n_test = max(1, int(round(len(idx) * test_size)))
        test_parts.append(idx[:n_test])
        train_parts.append(idx[n_test:])
    train_idx = np.concatenate(train_parts)
    test_idx = np.concatenate(test_parts)
    rng.shuffle(train_idx)
    rng.shuffle(test_idx)
    return train_idx, test_idx


def standardize(
    train: pd.DataFrame, test: pd.DataFrame
) -> Tuple[np.ndarray, np.ndarray]:
    med = train.median(axis=0)
    train_filled = train.fillna(med)
    test_filled = test.fillna(med)
    mean = train_filled.mean(axis=0)
    std = train_filled.std(axis=0, ddof=0).replace(0, 1.0)
    x_train = ((train_filled - mean) / std).to_numpy(dtype=float)
    x_test = ((test_filled - mean) / std).to_numpy(dtype=float)
    return x_train, x_test


def average_rank(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    sorted_values = values[order]
    ranks = np.empty(len(values), dtype=float)
    i = 0
    while i < len(values):
        j = i + 1
        while j < len(values) and sorted_values[j] == sorted_values[i]:
            j += 1
        avg_rank = (i + 1 + j) / 2.0
        ranks[order[i:j]] = avg_rank
        i = j
    return ranks


def roc_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    y_true = y_true.astype(int)
    pos = y_true == 1
    neg = y_true == 0
    n_pos = int(pos.sum())
    n_neg = int(neg.sum())
    if n_pos == 0 or n_neg == 0:
        return math.nan
    ranks = average_rank(scores)
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def average_precision(y_true: np.ndarray, scores: np.ndarray) -> float:
    y_true = y_true.astype(int)
    n_pos = int(y_true.sum())
    if n_pos == 0:
        return math.nan
    order = np.argsort(-scores, kind="mergesort")
    y_sorted = y_true[order]
    precision = np.cumsum(y_sorted) / (np.arange(len(y_sorted)) + 1)
    return float(precision[y_sorted == 1].sum() / n_pos)


def f1_at_rate(
    y_true: np.ndarray, scores: np.ndarray, anomaly_rate: float
) -> Tuple[float, float, float]:
    y_true = y_true.astype(int)
    k = max(1, int(round(len(y_true) * anomaly_rate)))
    order = np.argsort(-scores, kind="mergesort")
    pred = np.zeros(len(y_true), dtype=int)
    pred[order[:k]] = 1
    tp = int(((pred == 1) & (y_true == 1)).sum())
    fp = int(((pred == 1) & (y_true == 0)).sum())
    fn = int(((pred == 0) & (y_true == 1)).sum())
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall)
        else 0.0
    )
    return float(precision), float(recall), float(f1)


def diag_gaussian_normal(
    x_train: np.ndarray, y_train: np.ndarray, x_test: np.ndarray
) -> np.ndarray:
    normal = x_train[y_train == 0]
    mu = normal.mean(axis=0)
    std = normal.std(axis=0, ddof=0)
    std = np.where(std < 1e-8, 1.0, std)
    return np.sum(((x_test - mu) / std) ** 2, axis=1)


def knn_distance_normal(
    x_train: np.ndarray, y_train: np.ndarray, x_test: np.ndarray, k: int
) -> np.ndarray:
    normal = x_train[y_train == 0]
    k = max(1, min(k, len(normal)))
    scores = np.empty(len(x_test), dtype=float)
    normal_sq = np.sum(normal * normal, axis=1)
    for start in range(0, len(x_test), 256):
        chunk = x_test[start : start + 256]
        dist_sq = (
            np.sum(chunk * chunk, axis=1, keepdims=True)
            + normal_sq[None, :]
            - 2.0 * chunk.dot(normal.T)
        )
        dist_sq = np.maximum(dist_sq, 0.0)
        nearest = np.partition(dist_sq, kth=k - 1, axis=1)[:, :k]
        scores[start : start + len(chunk)] = np.sqrt(nearest).mean(axis=1)
    return scores


def pca_reconstruction_normal(
    x_train: np.ndarray, y_train: np.ndarray, x_test: np.ndarray, max_components: int
) -> np.ndarray:
    normal = x_train[y_train == 0]
    center = normal.mean(axis=0)
    normal_centered = normal - center
    n_components = min(max_components, x_train.shape[1] - 1, len(normal) - 1)
    n_components = max(1, n_components)
    _, _, vt = np.linalg.svd(normal_centered, full_matrices=False)
    components = vt[:n_components]
    test_centered = x_test - center
    recon = test_centered.dot(components.T).dot(components)
    return np.mean((test_centered - recon) ** 2, axis=1)


def supervised_diag_gaussian(
    x_train: np.ndarray, y_train: np.ndarray, x_test: np.ndarray
) -> np.ndarray:
    log_probs = []
    for cls in (0, 1):
        subset = x_train[y_train == cls]
        mu = subset.mean(axis=0)
        var = subset.var(axis=0) + 1e-6
        log_prior = math.log(len(subset) / len(x_train))
        log_prob = (
            log_prior
            - 0.5 * np.sum(np.log(2.0 * math.pi * var))
            - 0.5 * np.sum(((x_test - mu) ** 2) / var, axis=1)
        )
        log_probs.append(log_prob)
    return np.asarray(log_probs[1] - log_probs[0], dtype=float)


def score_local_numpy(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    k: int,
    pca_components: int,
) -> Dict[str, Tuple[str, str, np.ndarray]]:
    return {
        "diag_gaussian_normal_only": (
            "local_numpy",
            "normal_only",
            diag_gaussian_normal(x_train, y_train, x_test),
        ),
        "knn_distance_normal_only": (
            "local_numpy",
            "normal_only",
            knn_distance_normal(x_train, y_train, x_test, k),
        ),
        "pca_reconstruction_normal_only": (
            "local_numpy",
            "normal_only",
            pca_reconstruction_normal(x_train, y_train, x_test, pca_components),
        ),
        "supervised_diag_gaussian": (
            "local_numpy",
            "supervised",
            supervised_diag_gaussian(x_train, y_train, x_test),
        ),
    }


def class_weights(y_train: np.ndarray) -> np.ndarray:
    n = len(y_train)
    n_pos = max(1, int((y_train == 1).sum()))
    n_neg = max(1, int((y_train == 0).sum()))
    return np.where(y_train == 1, n / (2.0 * n_pos), n / (2.0 * n_neg))


def score_sklearn(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    anomaly_rate: float,
    seed: int,
) -> Dict[str, Tuple[str, str, np.ndarray]]:
    try:
        from sklearn.ensemble import (
            AdaBoostClassifier,
            HistGradientBoostingClassifier,
            IsolationForest,
            RandomForestClassifier,
        )
        from sklearn.linear_model import LogisticRegression
        from sklearn.neighbors import LocalOutlierFactor
        from sklearn.svm import OneClassSVM
    except Exception as exc:  # pragma: no cover - depends on local env
        print("Skipping --include-sklearn because scikit-learn is unavailable:", exc)
        return {}

    normal = x_train[y_train == 0]
    results: Dict[str, Tuple[str, str, np.ndarray]] = {}

    iso = IsolationForest(
        n_estimators=100,
        max_samples=min(256, len(normal)),
        contamination=anomaly_rate,
        random_state=seed,
    )
    iso.fit(normal)
    results["isolation_forest_normal_only"] = (
        "sklearn",
        "normal_only",
        -iso.decision_function(x_test),
    )

    lof = LocalOutlierFactor(n_neighbors=10, metric="euclidean", novelty=True)
    lof.fit(normal)
    results["local_outlier_factor_normal_only"] = (
        "sklearn",
        "normal_only",
        -lof.decision_function(x_test),
    )

    ocsvm = OneClassSVM(kernel="rbf", gamma="scale", nu=max(0.01, min(0.5, anomaly_rate)))
    ocsvm.fit(normal)
    results["one_class_svm_normal_only"] = (
        "sklearn",
        "normal_only",
        -ocsvm.decision_function(x_test),
    )

    logreg = LogisticRegression(max_iter=2000, class_weight="balanced")
    logreg.fit(x_train, y_train)
    results["logistic_regression_balanced"] = (
        "sklearn",
        "supervised",
        logreg.predict_proba(x_test)[:, 1],
    )

    rf = RandomForestClassifier(
        n_estimators=300,
        class_weight="balanced",
        random_state=seed,
        n_jobs=-1,
    )
    rf.fit(x_train, y_train)
    results["random_forest_balanced"] = (
        "sklearn",
        "supervised",
        rf.predict_proba(x_test)[:, 1],
    )

    ada = AdaBoostClassifier(n_estimators=100, random_state=seed)
    ada.fit(x_train, y_train, sample_weight=class_weights(y_train))
    results["adaboost_weighted"] = (
        "sklearn",
        "supervised",
        ada.predict_proba(x_test)[:, 1],
    )

    hgb = HistGradientBoostingClassifier(random_state=seed)
    hgb.fit(x_train, y_train, sample_weight=class_weights(y_train))
    results["hist_gradient_boosting_weighted"] = (
        "sklearn",
        "supervised",
        hgb.predict_proba(x_test)[:, 1],
    )

    return results


def score_xgboost(
    x_train: np.ndarray, y_train: np.ndarray, x_test: np.ndarray, seed: int
) -> Dict[str, Tuple[str, str, np.ndarray]]:
    try:
        from xgboost import XGBClassifier
    except Exception as exc:  # pragma: no cover - depends on local env
        print("Skipping --include-xgboost because xgboost is unavailable:", exc)
        return {}

    n_pos = max(1, int((y_train == 1).sum()))
    n_neg = max(1, int((y_train == 0).sum()))
    model = XGBClassifier(
        n_estimators=200,
        max_depth=3,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.9,
        eval_metric="logloss",
        scale_pos_weight=n_neg / n_pos,
        random_state=seed,
    )
    model.fit(x_train, y_train)
    return {
        "xgboost_weighted": (
            "xgboost",
            "supervised",
            model.predict_proba(x_test)[:, 1],
        )
    }


def evaluate_scores(
    y_test: np.ndarray,
    scores_by_model: Dict[str, Tuple[str, str, np.ndarray]],
    anomaly_rate: float,
) -> List[Dict[str, object]]:
    rows = []
    for model, (source, protocol, scores) in scores_by_model.items():
        precision, recall, f1 = f1_at_rate(y_test, scores, anomaly_rate)
        rows.append(
            {
                "model": model,
                "source": source,
                "training_protocol": protocol,
                "roc_auc": roc_auc(y_test, scores),
                "average_precision": average_precision(y_test, scores),
                "precision_at_rate": precision,
                "recall_at_rate": recall,
                "f1_at_rate": f1,
            }
        )
    return rows


def format_table(results: pd.DataFrame) -> str:
    display = results.copy()
    for col in [
        "roc_auc",
        "average_precision",
        "precision_at_rate",
        "recall_at_rate",
        "f1_at_rate",
    ]:
        display[col] = display[col].map(lambda value: f"{value:.4f}")
    return display[
        [
            "model",
            "source",
            "training_protocol",
            "roc_auc",
            "average_precision",
            "precision_at_rate",
            "recall_at_rate",
            "f1_at_rate",
        ]
    ].to_string(index=False)


def main() -> None:
    args = parse_args()
    csv_path = Path(args.csv)
    if not csv_path.exists():
        raise FileNotFoundError(csv_path)

    df = pd.read_csv(csv_path)
    if LABEL_COL not in df.columns:
        raise ValueError("Expected label column named %r" % LABEL_COL)

    y = df[LABEL_COL].astype(int).to_numpy()
    features = as_numeric_features(df)

    dropped_constant = []
    if not args.keep_constant:
        nunique = features.nunique(dropna=False)
        dropped_constant = sorted(nunique[nunique <= 1].index.tolist())
        features = features.drop(columns=dropped_constant)

    train_idx, test_idx = stratified_split(y, args.test_size, args.seed)
    train_raw = features.iloc[train_idx].reset_index(drop=True)
    test_raw = features.iloc[test_idx].reset_index(drop=True)
    y_train = y[train_idx]
    y_test = y[test_idx]
    x_train, x_test = standardize(train_raw, test_raw)
    anomaly_rate = float(y.mean())

    scores = score_local_numpy(x_train, y_train, x_test, args.k, args.pca_components)
    if args.include_sklearn:
        scores.update(score_sklearn(x_train, y_train, x_test, anomaly_rate, args.seed))
    if args.include_xgboost:
        scores.update(score_xgboost(x_train, y_train, x_test, args.seed))

    results = pd.DataFrame(evaluate_scores(y_test, scores, anomaly_rate))
    results = results.sort_values(
        by=["average_precision", "roc_auc"], ascending=[False, False]
    ).reset_index(drop=True)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(output_path, index=False)

    print("Dataset:", csv_path)
    print("Rows:", len(df), "Features used:", features.shape[1], "Anomaly rate:", f"{y.mean():.2%}")
    print("Train/Test:", len(train_idx), "/", len(test_idx))
    if dropped_constant:
        print("Dropped constant columns:", ", ".join(dropped_constant))
    print("Saved:", output_path)
    print()
    print(format_table(results))


if __name__ == "__main__":
    main()
