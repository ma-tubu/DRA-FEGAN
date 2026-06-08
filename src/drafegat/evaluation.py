"""Evaluation utilities for anomaly detection."""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def select_threshold_by_f1(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Select threshold maximizing anomaly-class F1."""

    y = np.asarray(y_true).astype(int)
    s = np.asarray(scores, dtype=float)
    thresholds = np.unique(np.quantile(s, np.linspace(0.0, 1.0, 201)))
    thresholds = np.unique(np.concatenate(([0.5], thresholds)))
    best_threshold = 0.5
    best_f1 = -1.0
    for threshold in thresholds:
        pred = (s >= threshold).astype(int)
        f1 = f1_score(y, pred, zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_threshold = float(threshold)
    return best_threshold


def recall_at_fpr(y_true: np.ndarray, scores: np.ndarray, max_fpr: float = 0.05) -> float:
    """Return the best recall achievable under a false-positive-rate budget."""

    y = np.asarray(y_true).astype(int)
    s = np.asarray(scores, dtype=float)
    thresholds = np.unique(np.quantile(s, np.linspace(0.0, 1.0, 501)))
    best_recall = 0.0
    n_neg = max(1, int((y == 0).sum()))
    for threshold in thresholds:
        pred = (s >= threshold).astype(int)
        fp = int(((pred == 1) & (y == 0)).sum())
        fpr = fp / n_neg
        if fpr <= max_fpr:
            best_recall = max(best_recall, recall_score(y, pred, zero_division=0))
    return float(best_recall)


def classification_metrics(
    y_true: np.ndarray,
    scores: np.ndarray,
    threshold: Optional[float] = None,
) -> Dict[str, float]:
    """Compute anomaly-focused binary classification metrics."""

    y = np.asarray(y_true).astype(int)
    s = np.asarray(scores, dtype=float)
    if threshold is None:
        threshold = select_threshold_by_f1(y, s)
    pred = (s >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    out = {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "pr_auc": float(average_precision_score(y, s)),
        "recall_at_5fpr": recall_at_fpr(y, s, max_fpr=0.05),
        "tn": float(tn),
        "fp": float(fp),
        "fn": float(fn),
        "tp": float(tp),
    }
    try:
        out["roc_auc"] = float(roc_auc_score(y, s))
    except ValueError:
        out["roc_auc"] = float("nan")
    return out

