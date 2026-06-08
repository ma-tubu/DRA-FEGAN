"""Run six baselines on the cybersecurity dataset.

Baselines:
- SVM
- Random Forest
- KNN Distance
- Supervised Diag Gaussian
- Dilated CNN
- BiLSTM+Attention

Protocol:
- Use ``prepare_cybersecurity_data`` so splits, scaling, and AnomalyScore match
  the DRA-FEGAT cybersecurity experiments.
- Fit models on train only.
- Select the classification threshold on validation by anomaly-class F1.
- Report validation and test metrics with the same threshold.

Example:
    conda run -n mope_env python scripts/run_cyber_baselines.py --seed 42
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve
from sklearn.svm import SVC
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from drafegat.cyber_data import ATTACK_TYPE_COL, DEFAULT_CYBER_CSV, prepare_cybersecurity_data  # noqa: E402
from drafegat.evaluation import classification_metrics, select_threshold_by_f1  # noqa: E402


BASELINES = [
    "svm",
    "random_forest",
    "knn_distance",
    "supervised_diag_gaussian",
    "dilated_cnn",
    "bilstm_attention",
]


@dataclass
class BaselineScores:
    key: str
    name: str
    source: str
    protocol: str
    val_score: np.ndarray
    test_score: np.ndarray


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run cybersecurity baselines.")
    parser.add_argument("--csv", default=DEFAULT_CYBER_CSV)
    parser.add_argument("--seed", type=int, default=42, help="Single seed. Ignored when --seeds is provided.")
    parser.add_argument("--seeds", default=None, help="Seed list, e.g. 1-5,42.")
    parser.add_argument(
        "--baselines",
        default=",".join(BASELINES),
        help=f"Comma-separated baseline keys. Available: {', '.join(BASELINES)}",
    )
    parser.add_argument("--output-dir", default="results/cyber_baselines")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--epochs", type=int, default=60, help="Max epochs for deep baselines.")
    parser.add_argument("--patience", type=int, default=10, help="Early stopping patience for deep baselines.")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--deep-lr", type=float, default=7e-4)
    parser.add_argument("--deep-weight-decay", type=float, default=1e-4)
    parser.add_argument("--knn-k", type=int, default=10)
    parser.add_argument("--rf-trees", type=int, default=300)
    parser.add_argument("--without-anomaly-score", action="store_true")
    parser.add_argument("--without-cyber-engineered-features", action="store_true")
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument("--verbose-epochs", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    selected = parse_baselines(args.baselines)
    seeds = parse_seed_spec(args.seeds) if args.seeds else [args.seed]
    output_dir = REPO_ROOT / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    all_rows: List[Dict[str, object]] = []
    for seed in seeds:
        print("=" * 72)
        print(f"Running cybersecurity baselines, seed={seed}")
        print("Baselines:", selected)
        print("=" * 72)
        seed_rows = run_seed(args, selected, seed, output_dir)
        all_rows.extend(seed_rows)

    metrics = pd.DataFrame(all_rows)
    metrics.to_csv(output_dir / "cyber_baseline_metrics.csv", index=False)
    aggregate = aggregate_metrics(metrics)
    aggregate.to_csv(output_dir / "cyber_baseline_metrics_summary.csv", index=False)

    with (output_dir / "run_config.json").open("w", encoding="utf-8") as f:
        json.dump(vars(args), f, indent=2)

    print("\nSaved metrics to:", output_dir / "cyber_baseline_metrics.csv")
    print("Saved summary to:", output_dir / "cyber_baseline_metrics_summary.csv")
    print("\nTest metrics:")
    test_metrics = metrics[metrics["split"] == "test"].copy()
    print(
        test_metrics[
            ["model", "seed", "threshold", "accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "recall_at_5fpr"]
        ]
        .sort_values(["f1", "pr_auc"], ascending=False)
        .to_string(index=False)
    )


def run_seed(
    args: argparse.Namespace,
    selected: Sequence[str],
    seed: int,
    output_dir: Path,
) -> List[Dict[str, object]]:
    set_seed(seed)
    data = prepare_cybersecurity_data(
        args.csv,
        random_state=seed,
        include_anomaly_score=not args.without_anomaly_score,
        add_engineered_features=not args.without_cyber_engineered_features,
    )
    print_split_info(data)

    X_train = data.X_train.to_numpy(dtype=np.float32)
    X_val = data.X_val.to_numpy(dtype=np.float32)
    X_test = data.X_test.to_numpy(dtype=np.float32)
    y_train = data.y_train.to_numpy(dtype=int)
    y_val = data.y_val.to_numpy(dtype=int)
    y_test = data.y_test.to_numpy(dtype=int)

    results: List[BaselineScores] = []
    if "svm" in selected:
        results.append(run_svm(X_train, y_train, X_val, X_test, seed))
    if "random_forest" in selected:
        results.append(run_random_forest(X_train, y_train, X_val, X_test, seed, args.rf_trees))
    if "knn_distance" in selected:
        results.append(run_knn_distance(X_train, y_train, X_val, X_test, args.knn_k))
    if "supervised_diag_gaussian" in selected:
        results.append(run_supervised_diag_gaussian(X_train, y_train, X_val, X_test))
    if "dilated_cnn" in selected:
        results.append(
            run_deep_model(
                "dilated_cnn",
                "Dilated CNN",
                DilatedCNN(X_train.shape[1]),
                X_train,
                y_train,
                X_val,
                y_val,
                X_test,
                args,
                seed,
            )
        )
    if "bilstm_attention" in selected:
        results.append(
            run_deep_model(
                "bilstm_attention",
                "BiLSTM+Attention",
                BiLSTMAttention(X_train.shape[1]),
                X_train,
                y_train,
                X_val,
                y_val,
                X_test,
                args,
                seed,
            )
        )

    prediction_dir = output_dir / "predictions" / f"seed_{seed}"
    prediction_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for result in results:
        threshold = select_threshold_by_f1(y_val, result.val_score)
        val_metrics = classification_metrics(y_val, result.val_score, threshold)
        test_metrics = classification_metrics(y_test, result.test_score, threshold)
        rows.extend(
            [
                make_metric_row(result, seed, "validation", val_metrics),
                make_metric_row(result, seed, "test", test_metrics),
            ]
        )
        save_predictions(prediction_dir, result, data, threshold)

    if not args.no_plots:
        plot_curves(results, y_test, output_dir / "figures" / f"seed_{seed}_roc_pr_curves.png")
    return rows


def run_svm(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    X_test: np.ndarray,
    seed: int,
) -> BaselineScores:
    print("[baseline] Training SVM")
    model = SVC(kernel="rbf", class_weight="balanced", probability=False, random_state=seed)
    model.fit(X_train, y_train)
    return BaselineScores(
        key="svm",
        name="SVM",
        source="notebooke3b18137c6.ipynb style",
        protocol="RBF SVM, class_weight=balanced, validation F1 threshold",
        val_score=model.decision_function(X_val),
        test_score=model.decision_function(X_test),
    )


def run_random_forest(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    X_test: np.ndarray,
    seed: int,
    n_estimators: int,
) -> BaselineScores:
    print("[baseline] Training Random Forest")
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        class_weight="balanced",
        max_features="sqrt",
        random_state=seed,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    return BaselineScores(
        key="random_forest",
        name="Random Forest",
        source="notebooke3b18137c6.ipynb style",
        protocol="balanced RandomForest, validation F1 threshold",
        val_score=model.predict_proba(X_val)[:, 1],
        test_score=model.predict_proba(X_test)[:, 1],
    )


def run_knn_distance(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    X_test: np.ndarray,
    k: int,
) -> BaselineScores:
    print("[baseline] Scoring KNN Distance")
    return BaselineScores(
        key="knn_distance",
        name="KNN Distance",
        source="run_baselines.py",
        protocol=f"normal-only mean distance to {k} nearest normal train samples",
        val_score=knn_distance_normal(X_train, y_train, X_val, k),
        test_score=knn_distance_normal(X_train, y_train, X_test, k),
    )


def run_supervised_diag_gaussian(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    X_test: np.ndarray,
) -> BaselineScores:
    print("[baseline] Scoring Supervised Diag Gaussian")
    return BaselineScores(
        key="supervised_diag_gaussian",
        name="Supervised Diag Gaussian",
        source="run_baselines.py",
        protocol="class-conditional diagonal Gaussian log-likelihood ratio",
        val_score=supervised_diag_gaussian(X_train, y_train, X_val),
        test_score=supervised_diag_gaussian(X_train, y_train, X_test),
    )


def run_deep_model(
    key: str,
    name: str,
    model: nn.Module,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    args: argparse.Namespace,
    seed: int,
) -> BaselineScores:
    print(f"[baseline] Training {name}")
    train_torch_model(
        model,
        X_train,
        y_train,
        X_val,
        y_val,
        epochs=args.epochs,
        patience=args.patience,
        batch_size=args.batch_size,
        lr=args.deep_lr,
        weight_decay=args.deep_weight_decay,
        device=args.device,
        seed=seed,
        name=name,
        verbose=args.verbose_epochs,
    )
    return BaselineScores(
        key=key,
        name=name,
        source="embedded-system-network-security-anomaly-detecti.ipynb PyTorch port",
        protocol="PyTorch baseline, train early-stopping by validation PR-AUC, threshold by validation F1",
        val_score=predict_torch(model, X_val, args.device),
        test_score=predict_torch(model, X_test, args.device),
    )


class DilatedCNN(nn.Module):
    def __init__(self, input_dim: int) -> None:
        super().__init__()
        self.noise_std = 0.03
        self.conv1 = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=3, padding=1, dilation=1),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout1d(0.15),
        )
        self.conv2 = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=3, padding=2, dilation=2),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout1d(0.15),
        )
        self.conv3 = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=3, padding=4, dilation=4),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout1d(0.15),
        )
        self.fuse = nn.Sequential(nn.Conv1d(96, 64, kernel_size=1), nn.ReLU())
        self.head = nn.Sequential(
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(0.30),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.training and self.noise_std > 0:
            x = x + torch.randn_like(x) * self.noise_std
        x = x.unsqueeze(1)
        h = torch.cat([self.conv1(x), self.conv2(x), self.conv3(x)], dim=1)
        h = self.fuse(h).mean(dim=-1)
        return self.head(h).squeeze(-1)


class BiLSTMAttention(nn.Module):
    def __init__(self, input_dim: int) -> None:
        super().__init__()
        self.lstm = nn.LSTM(input_size=1, hidden_size=48, batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(0.25)
        self.attn = nn.Linear(96, 1, bias=False)
        self.head = nn.Sequential(
            nn.Linear(96, 32),
            nn.ReLU(),
            nn.Dropout(0.20),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.unsqueeze(-1)
        h, _ = self.lstm(x)
        h = self.dropout(h)
        weights = torch.softmax(self.attn(h).squeeze(-1), dim=1)
        context = torch.sum(h * weights.unsqueeze(-1), dim=1)
        return self.head(context).squeeze(-1)


def train_torch_model(
    model: nn.Module,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    *,
    epochs: int,
    patience: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    device: str,
    seed: int,
    name: str,
    verbose: bool,
) -> None:
    set_seed(seed)
    dev = torch.device(device)
    model.to(dev)
    X_train_t = torch.as_tensor(X_train, dtype=torch.float32)
    y_train_t = torch.as_tensor(y_train.astype(np.float32), dtype=torch.float32)
    loader = DataLoader(TensorDataset(X_train_t, y_train_t), batch_size=batch_size, shuffle=True)

    n_pos = max(1, int((y_train == 1).sum()))
    n_neg = max(1, int((y_train == 0).sum()))
    pos_weight = torch.tensor([n_neg / n_pos], dtype=torch.float32, device=dev)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    best_state = None
    best_val = -float("inf")
    bad_epochs = 0
    for epoch in range(epochs):
        model.train()
        total = 0.0
        seen = 0
        for xb, yb in loader:
            xb = xb.to(dev)
            yb = yb.to(dev)
            optimizer.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            optimizer.step()
            total += float(loss.item()) * len(xb)
            seen += len(xb)

        val_score = predict_torch(model, X_val, device)
        try:
            val_pr_auc = average_precision_score(y_val, val_score)
        except ValueError:
            val_pr_auc = 0.0
        if verbose:
            val_roc = safe_roc_auc(y_val, val_score)
            print(
                f"[{name}] epoch {epoch + 1:03d}/{epochs:03d} "
                f"loss={total / max(1, seen):.6f} val_pr_auc={val_pr_auc:.6f} val_roc_auc={val_roc:.6f}",
                flush=True,
            )
        if val_pr_auc > best_val + 1e-6:
            best_val = val_pr_auc
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)


def predict_torch(model: nn.Module, X: np.ndarray, device: str) -> np.ndarray:
    dev = torch.device(device)
    model.to(dev)
    model.eval()
    scores: List[np.ndarray] = []
    loader = DataLoader(TensorDataset(torch.as_tensor(X, dtype=torch.float32)), batch_size=256, shuffle=False)
    with torch.no_grad():
        for (xb,) in loader:
            logits = model(xb.to(dev))
            scores.append(torch.sigmoid(logits).detach().cpu().numpy())
    return np.concatenate(scores)


def knn_distance_normal(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_eval: np.ndarray,
    k: int,
) -> np.ndarray:
    normal = X_train[y_train == 0]
    k = max(1, min(k, len(normal)))
    scores = np.empty(len(X_eval), dtype=float)
    normal_sq = np.sum(normal * normal, axis=1)
    for start in range(0, len(X_eval), 256):
        chunk = X_eval[start : start + 256]
        dist_sq = (
            np.sum(chunk * chunk, axis=1, keepdims=True)
            + normal_sq[None, :]
            - 2.0 * chunk.dot(normal.T)
        )
        dist_sq = np.maximum(dist_sq, 0.0)
        nearest = np.partition(dist_sq, kth=k - 1, axis=1)[:, :k]
        scores[start : start + len(chunk)] = np.sqrt(nearest).mean(axis=1)
    return scores


def supervised_diag_gaussian(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_eval: np.ndarray,
) -> np.ndarray:
    log_probs = []
    for cls in (0, 1):
        subset = X_train[y_train == cls]
        mu = subset.mean(axis=0)
        var = subset.var(axis=0) + 1e-6
        log_prior = math.log(len(subset) / len(X_train))
        log_prob = (
            log_prior
            - 0.5 * np.sum(np.log(2.0 * math.pi * var))
            - 0.5 * np.sum(((X_eval - mu) ** 2) / var, axis=1)
        )
        log_probs.append(log_prob)
    return np.asarray(log_probs[1] - log_probs[0], dtype=float)


def make_metric_row(
    result: BaselineScores,
    seed: int,
    split: str,
    metrics: Dict[str, float],
) -> Dict[str, object]:
    return {
        "model": result.name,
        "key": result.key,
        "source": result.source,
        "protocol": result.protocol,
        "seed": seed,
        "split": split,
        **metrics,
    }


def save_predictions(
    prediction_dir: Path,
    result: BaselineScores,
    data: object,
    threshold: float,
) -> None:
    for split, y, score, raw in [
        ("validation", data.y_val.to_numpy(dtype=int), result.val_score, data.val_raw),
        ("test", data.y_test.to_numpy(dtype=int), result.test_score, data.test_raw),
    ]:
        payload = {
            "y_true": y,
            "score": score,
            "threshold": threshold,
            "y_pred": (score >= threshold).astype(int),
        }
        if ATTACK_TYPE_COL in raw.columns:
            payload["attack_type"] = raw[ATTACK_TYPE_COL].astype(str).to_numpy()
        pd.DataFrame(payload).to_csv(prediction_dir / f"{safe_name(result.name)}_{split}.csv", index=False)


def plot_curves(results: Sequence[BaselineScores], y_test: np.ndarray, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    ax = axes[0]
    for result in results:
        fpr, tpr, _ = roc_curve(y_test, result.test_score)
        roc_auc = safe_roc_auc(y_test, result.test_score)
        ax.plot(fpr, tpr, lw=1.8, label=f"{result.name} ({roc_auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1.0, alpha=0.6)
    ax.set_title("ROC Curve")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate / Recall")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)

    ax = axes[1]
    random_ap = float(np.mean(y_test))
    for result in results:
        precision, recall, _ = precision_recall_curve(y_test, result.test_score)
        ap = average_precision_score(y_test, result.test_score)
        ax.plot(recall, precision, lw=1.8, label=f"{result.name} (AP={ap:.3f})")
    ax.axhline(random_ap, color="gray", linestyle="--", lw=1.0, label=f"Random AP≈{random_ap:.3f}")
    ax.set_title("Precision-Recall Curve")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def aggregate_metrics(metrics: pd.DataFrame) -> pd.DataFrame:
    numeric_cols = [
        "threshold",
        "accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "pr_auc",
        "recall_at_5fpr",
        "tn",
        "fp",
        "fn",
        "tp",
    ]
    available = [col for col in numeric_cols if col in metrics.columns]
    summary = (
        metrics.groupby(["model", "key", "split"])[available]
        .agg(["mean", "std", "max"])
        .reset_index()
    )
    summary.columns = flatten_columns(summary.columns)
    return summary


def print_split_info(data: object) -> None:
    for name, y in [("train", data.y_train), ("validation", data.y_val), ("test", data.y_test)]:
        y_np = y.to_numpy(dtype=int)
        print(
            f"{name:>10}: rows={len(y_np):4d} "
            f"normal={(y_np == 0).sum():4d} anomaly={(y_np == 1).sum():4d} "
            f"anomaly_rate={float((y_np == 1).mean()):.3f}"
        )
    print(f"feature_dim={len(data.feature_names)} contains_anomaly_score={'anomaly_score' in data.feature_names}")


def parse_baselines(value: str) -> List[str]:
    selected = [part.strip() for part in value.split(",") if part.strip()]
    unknown = [name for name in selected if name not in BASELINES]
    if unknown:
        raise ValueError(f"Unknown baseline(s): {unknown}. Available: {BASELINES}")
    return selected


def parse_seed_spec(spec: str) -> List[int]:
    seeds: List[int] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            start_str, end_str = part.split("-", 1)
            start, end = int(start_str), int(end_str)
            step = 1 if end >= start else -1
            seeds.extend(range(start, end + step, step))
        else:
            seeds.append(int(part))
    return sorted(set(seeds))


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def safe_roc_auc(y_true: np.ndarray, score: np.ndarray) -> float:
    try:
        return float(roc_auc_score(y_true, score))
    except ValueError:
        return float("nan")


def safe_name(value: str) -> str:
    return (
        value.lower()
        .replace("+", "plus")
        .replace("/", "_")
        .replace(" ", "_")
        .replace("-", "_")
    )


def flatten_columns(columns: pd.Index) -> List[str]:
    flattened = []
    for col in columns:
        if isinstance(col, tuple):
            flattened.append("_".join([str(part) for part in col if part]))
        else:
            flattened.append(str(col))
    return flattened


if __name__ == "__main__":
    main()
