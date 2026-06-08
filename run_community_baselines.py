#!/usr/bin/env python
"""Run cleaned command-line versions of the community notebook baselines.

This script reimplements the practical parts of these local Kaggle notebooks:
- network-traffic-anomaly-detection-xgboost.ipynb
- notebooke3b18137c6.ipynb
- ai-network-traffic.ipynb

Compared with the notebooks, the default protocol is less leaky: it tunes the
classification threshold on a validation split, then evaluates once on test.
Use --threshold-source test only if you intentionally want notebook-like output.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


LABEL_COL = "label"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run command-line community baselines for network anomaly detection."
    )
    parser.add_argument(
        "--csv",
        default="dataset/embedded_system_network_security_dataset.csv",
        help="Path to the local dataset CSV.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument(
        "--val-size",
        type=float,
        default=0.25,
        help="Validation fraction from the train+val split. With test-size=0.2, 0.25 gives 60/20/20.",
    )
    parser.add_argument(
        "--top-k-features",
        type=int,
        default=15,
        help="RandomForest feature-importance top-k selection, matching the XGBoost notebook idea.",
    )
    parser.add_argument(
        "--threshold-source",
        choices=["validation", "fixed", "test"],
        default="validation",
        help=(
            "validation: fair threshold tuning; fixed: threshold=0.5; "
            "test: notebook-like but leaky threshold tuning."
        ),
    )
    parser.add_argument(
        "--no-svm",
        action="store_true",
        help="Skip SVM if you want a faster run.",
    )
    parser.add_argument(
        "--output",
        default="results/community_baseline_results.csv",
        help="Where to save the metrics table.",
    )
    return parser.parse_args()


def require_sklearn():
    try:
        from sklearn.compose import ColumnTransformer  # noqa: F401
        from sklearn.ensemble import RandomForestClassifier  # noqa: F401
    except Exception as exc:
        print("scikit-learn is required for this script but is not installed.")
        print("Install it in this folder's virtual environment:")
        print("  pip install -r requirements.txt")
        print("Original error:", exc)
        return False
    return True


def load_dataset(csv_path: Path) -> Tuple[pd.DataFrame, pd.Series]:
    df = pd.read_csv(csv_path)
    if LABEL_COL not in df.columns:
        raise ValueError("Expected a label column named %r" % LABEL_COL)
    y = df[LABEL_COL].astype(int)
    x = df.drop(columns=[LABEL_COL]).copy()
    for col in x.columns:
        if x[col].dtype == bool:
            x[col] = x[col].astype(int)
    x = x.apply(pd.to_numeric)
    constant_cols = [c for c in x.columns if x[c].nunique(dropna=False) <= 1]
    if constant_cols:
        x = x.drop(columns=constant_cols)
        print("Dropped constant columns:", ", ".join(constant_cols))
    return x, y


def class_weight_array(y: np.ndarray) -> np.ndarray:
    n = len(y)
    n_pos = max(1, int((y == 1).sum()))
    n_neg = max(1, int((y == 0).sum()))
    return np.where(y == 1, n / (2.0 * n_pos), n / (2.0 * n_neg))


def best_threshold_for_f1(y_true: np.ndarray, scores: np.ndarray) -> float:
    from sklearn.metrics import f1_score

    thresholds = np.unique(np.quantile(scores, np.linspace(0.01, 0.99, 99)))
    thresholds = np.unique(np.concatenate(([0.05, 0.1, 0.2, 0.3, 0.5], thresholds)))
    best_t = 0.5
    best_f1 = -1.0
    for threshold in thresholds:
        pred = (scores >= threshold).astype(int)
        f1 = f1_score(y_true, pred, zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_t = float(threshold)
    return best_t


def evaluate(
    name: str,
    protocol: str,
    y_true: np.ndarray,
    scores: np.ndarray,
    threshold: float,
) -> Dict[str, object]:
    from sklearn.metrics import (
        accuracy_score,
        average_precision_score,
        confusion_matrix,
        f1_score,
        precision_score,
        recall_score,
        roc_auc_score,
    )

    pred = (scores >= threshold).astype(int)
    cm = confusion_matrix(y_true, pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    row = {
        "model": name,
        "protocol": protocol,
        "threshold": threshold,
        "accuracy": accuracy_score(y_true, pred),
        "precision_anomaly": precision_score(y_true, pred, zero_division=0),
        "recall_anomaly": recall_score(y_true, pred, zero_division=0),
        "f1_anomaly": f1_score(y_true, pred, zero_division=0),
        "macro_f1": f1_score(y_true, pred, average="macro", zero_division=0),
        "weighted_f1": f1_score(y_true, pred, average="weighted", zero_division=0),
        "roc_auc": roc_auc_score(y_true, scores),
        "pr_auc": average_precision_score(y_true, scores),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "support_normal": int((y_true == 0).sum()),
        "support_anomaly": int((y_true == 1).sum()),
    }
    return row


def get_scores(model, x) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        return model.predict_proba(x)[:, 1]
    if hasattr(model, "decision_function"):
        raw = model.decision_function(x)
        return 1.0 / (1.0 + np.exp(-raw))
    raise TypeError("Model does not expose predict_proba or decision_function")


def fit_model(name: str, model, x_train, y_train):
    if name in {"AdaBoost_weighted", "HistGradientBoosting_weighted"}:
        try:
            model.fit(x_train, y_train, sample_weight=class_weight_array(y_train))
            return model
        except TypeError:
            pass
    model.fit(x_train, y_train)
    return model


def build_models(y_train: np.ndarray, seed: int, include_svm: bool):
    from sklearn.ensemble import (
        AdaBoostClassifier,
        HistGradientBoostingClassifier,
        RandomForestClassifier,
    )
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import SVC
    from sklearn.tree import DecisionTreeClassifier

    n_pos = max(1, int((y_train == 1).sum()))
    n_neg = max(1, int((y_train == 0).sum()))
    imbalance_ratio = n_neg / n_pos

    models = {
        "LogisticRegression_balanced": LogisticRegression(
            class_weight="balanced", max_iter=2000, random_state=seed
        ),
        "DecisionTree_balanced": DecisionTreeClassifier(
            max_depth=10, class_weight="balanced", random_state=seed
        ),
        "RandomForest_balanced": RandomForestClassifier(
            n_estimators=200,
            max_depth=15,
            class_weight="balanced",
            random_state=seed,
            n_jobs=-1,
        ),
        "RandomForest_weighted_1_to_5": RandomForestClassifier(
            n_estimators=100,
            class_weight={0: 1, 1: 5},
            random_state=seed,
            n_jobs=-1,
        ),
        "AdaBoost_weighted": AdaBoostClassifier(n_estimators=100, random_state=seed),
        "HistGradientBoosting_weighted": HistGradientBoostingClassifier(random_state=seed),
    }

    if include_svm:
        models["SVM_rbf_balanced"] = SVC(
            kernel="rbf", class_weight="balanced", probability=True, random_state=seed
        )

    try:
        from xgboost import XGBClassifier

        models["XGBoost_weighted"] = XGBClassifier(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.9,
            colsample_bytree=0.9,
            scale_pos_weight=imbalance_ratio,
            random_state=seed,
            eval_metric="logloss",
            verbosity=0,
        )
    except Exception as exc:
        print("Skipping XGBoost because xgboost is unavailable:", exc)

    return models


def main() -> int:
    args = parse_args()
    if not require_sklearn():
        return 2

    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler

    csv_path = Path(args.csv)
    x, y = load_dataset(csv_path)
    x_train_val, x_test, y_train_val, y_test = train_test_split(
        x, y, test_size=args.test_size, stratify=y, random_state=args.seed
    )
    x_train, x_val, y_train, y_val = train_test_split(
        x_train_val,
        y_train_val,
        test_size=args.val_size,
        stratify=y_train_val,
        random_state=args.seed,
    )

    scaler = StandardScaler()
    x_train_s = scaler.fit_transform(x_train)
    x_val_s = scaler.transform(x_val)
    x_test_s = scaler.transform(x_test)

    selector = RandomForestClassifier(
        n_estimators=100, class_weight="balanced", random_state=args.seed, n_jobs=-1
    )
    selector.fit(x_train_s, y_train)
    importances = selector.feature_importances_
    top_k = min(args.top_k_features, x_train_s.shape[1])
    top_idx = np.argsort(importances)[::-1][:top_k]
    selected_features = x.columns[top_idx].tolist()

    x_train_sel = x_train_s[:, top_idx]
    x_val_sel = x_val_s[:, top_idx]
    x_test_sel = x_test_s[:, top_idx]

    print("Dataset:", csv_path)
    print("Shape:", x.shape, "anomaly_rate:", f"{y.mean():.2%}")
    print("Train/Val/Test:", len(y_train), len(y_val), len(y_test))
    print("Selected features:", ", ".join(selected_features))
    print("Threshold source:", args.threshold_source)

    rows: List[Dict[str, object]] = []
    models = build_models(y_train.to_numpy(), args.seed, include_svm=not args.no_svm)
    for name, model in models.items():
        print("Running", name)
        model = fit_model(name, model, x_train_sel, y_train.to_numpy())
        val_scores = get_scores(model, x_val_sel)
        test_scores = get_scores(model, x_test_sel)

        if args.threshold_source == "fixed":
            threshold = 0.5
        elif args.threshold_source == "test":
            threshold = best_threshold_for_f1(y_test.to_numpy(), test_scores)
        else:
            threshold = best_threshold_for_f1(y_val.to_numpy(), val_scores)

        rows.append(
            evaluate(
                name,
                "community_notebook_cleaned",
                y_test.to_numpy(),
                test_scores,
                threshold,
            )
        )

    results = pd.DataFrame(rows).sort_values(
        by=["f1_anomaly", "pr_auc"], ascending=[False, False]
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(output, index=False)

    display_cols = [
        "model",
        "threshold",
        "accuracy",
        "precision_anomaly",
        "recall_anomaly",
        "f1_anomaly",
        "macro_f1",
        "roc_auc",
        "pr_auc",
        "tn",
        "fp",
        "fn",
        "tp",
    ]
    printable = results[display_cols].copy()
    for col in [
        "threshold",
        "accuracy",
        "precision_anomaly",
        "recall_anomaly",
        "f1_anomaly",
        "macro_f1",
        "roc_auc",
        "pr_auc",
    ]:
        printable[col] = printable[col].map(lambda v: f"{v:.4f}")
    print()
    print(printable.to_string(index=False))
    print()
    print("Saved:", output)
    if args.threshold_source == "test":
        print("WARNING: --threshold-source test tunes on the test set and is leaky.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
