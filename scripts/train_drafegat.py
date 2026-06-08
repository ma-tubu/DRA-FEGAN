"""Train DRA-FEGAT on the local network traffic anomaly dataset.

Example:
    conda run -n mope_env python scripts/train_drafegat.py --seed 42
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
import torch


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from drafegat.dae import (  # noqa: E402
    DenoisingAutoencoder,
    TabularCorruptor,
    extract_dae_features,
    infer_binary_indices,
    train_dae,
)
from drafegat.cyber_data import (  # noqa: E402
    ATTACK_TYPE_COL,
    DEFAULT_CYBER_CSV,
    cyber_split_summary,
    prepare_cybersecurity_data,
)
from drafegat.data import prepare_data, split_summary  # noqa: E402
from drafegat.evaluation import classification_metrics, select_threshold_by_f1  # noqa: E402
from drafegat.graph_builder import FeatureEntityGraphBuilder  # noqa: E402
from drafegat.model import DRAFegatModel  # noqa: E402
from drafegat.prototypes import PrototypeResidualTransformer, make_enhanced_features  # noqa: E402
from drafegat.trainer import predict_scores, train_drafegat  # noqa: E402
from drafegat.utils import set_seed  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train DRA-FEGAT.")
    parser.add_argument(
        "--data-adapter",
        choices=["embedded", "cyber"],
        default="embedded",
        help="Dataset adapter to use. embedded keeps the original dataset behavior; cyber uses AttackLabel and AnomalyScore.",
    )
    parser.add_argument(
        "--csv",
        default=None,
        help="Path to dataset CSV. Defaults depend on --data-adapter.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--val-size", type=float, default=0.2)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, cuda:0, ...")

    parser.add_argument("--dae-epochs", type=int, default=120)
    parser.add_argument("--dae-patience", type=int, default=15)
    parser.add_argument("--dae-batch-size", type=int, default=64)
    parser.add_argument("--dae-lr", type=float, default=1e-3)
    parser.add_argument("--dae-latent-dim", type=int, default=8)
    parser.add_argument("--dae-hidden-dims", default="64,32")
    parser.add_argument("--dae-dropout", type=float, default=0.1)
    parser.add_argument("--dae-noise-std", type=float, default=0.03)
    parser.add_argument("--dae-mask-prob", type=float, default=0.03)
    parser.add_argument(
        "--dae-use-all-train",
        action="store_true",
        help="Train DAE on all training samples instead of normal-only samples.",
    )

    parser.add_argument("--gat-epochs", type=int, default=250)
    parser.add_argument("--gat-patience", type=int, default=35)
    parser.add_argument("--gat-lr", type=float, default=1e-3)
    parser.add_argument("--gat-weight-decay", type=float, default=1e-4)
    parser.add_argument("--gat-hidden-dim", type=int, default=64)
    parser.add_argument("--gat-layers", type=int, default=2)
    parser.add_argument("--gat-heads", type=int, default=2)
    parser.add_argument("--gat-dropout", type=float, default=0.15)
    parser.add_argument("--focal-alpha-pos", type=float, default=0.9)
    parser.add_argument("--focal-gamma", type=float, default=2.0)
    parser.add_argument(
        "--ablation",
        choices=[
            "full",
            "no_dae_augmentation",
            "no_prototype",
            "no_residual_guidance",
            "no_relation_attention",
            "bce_loss",
        ],
        default="full",
        help="Ablation variant. Defaults to the full DRA-FEGAT model.",
    )
    parser.add_argument(
        "--loss-type",
        choices=["focal", "bce"],
        default=None,
        help="Override loss function. By default this is inferred from --ablation.",
    )

    parser.add_argument(
        "--without-anomaly-score",
        action="store_true",
        help="Only for --data-adapter cyber: drop AnomalyScore/anomaly_score from features.",
    )
    parser.add_argument(
        "--without-cyber-engineered-features",
        action="store_true",
        help="Only for --data-adapter cyber: disable simple cyber interaction features.",
    )

    parser.add_argument("--output-dir", default="results/drafegat")
    parser.add_argument("--checkpoint-dir", default="checkpoints/drafegat")
    parser.add_argument("--run-name", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_name = args.run_name or f"seed_{args.seed}"
    output_dir = Path(args.output_dir) / run_name
    checkpoint_dir = Path(args.checkpoint_dir) / run_name
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    device = None if args.device == "auto" else args.device
    ablation_cfg = make_ablation_config(args.ablation, args.loss_type)
    set_seed(args.seed)

    csv_path = resolve_csv_path(args)
    print(f"[1/8] Loading and splitting data from {csv_path} ({args.data_adapter})")
    data, summary = load_prepared_data(args, csv_path)
    print_split_summary(summary)
    summary.to_csv(output_dir / "split_summary.csv", index=False)
    save_attack_type_summary_if_available(data, output_dir)

    hidden_dims = parse_hidden_dims(args.dae_hidden_dims)
    dae = None
    if ablation_cfg["use_dae_augmentation"]:
        print("[2/8] Training domain-constrained DAE front-end")
        binary_idx = infer_binary_indices(data.feature_names)
        dae = DenoisingAutoencoder(
            input_dim=data.X_train.shape[1],
            latent_dim=args.dae_latent_dim,
            hidden_dims=hidden_dims,
            dropout=args.dae_dropout,
            corruptor=TabularCorruptor(
                noise_std=args.dae_noise_std,
                mask_prob=args.dae_mask_prob,
                binary_indices=binary_idx,
            ),
        )
        dae_history = train_dae(
            dae,
            data.X_train,
            data.y_train,
            normal_only=not args.dae_use_all_train,
            X_val=data.X_val,
            epochs=args.dae_epochs,
            batch_size=args.dae_batch_size,
            lr=args.dae_lr,
            patience=args.dae_patience,
            device=device,
        )
        save_history(dae_history, output_dir / "dae_history.csv")
        print(
            "DAE epochs:",
            len(dae_history["train_loss"]),
            "best_val_loss:",
            f"{min(dae_history['val_loss']):.6f}",
        )

        print("[3/8] Extracting DAE latent/error/residual features")
        train_dae_feat = extract_dae_features(dae, data.X_train, device=device)
        val_dae_feat = extract_dae_features(dae, data.X_val, device=device)
        test_dae_feat = extract_dae_features(dae, data.X_test, device=device)

        if ablation_cfg["include_prototype"]:
            print("[4/8] Computing normal-abnormal prototype residuals")
            proto = PrototypeResidualTransformer().fit(train_dae_feat.latent, data.y_train)
            train_proto = proto.transform(train_dae_feat.latent)
            val_proto = proto.transform(val_dae_feat.latent)
            test_proto = proto.transform(test_dae_feat.latent)
        else:
            print("[4/8] Skipping prototype residual features for ablation")
            train_proto = val_proto = test_proto = None

        h_train = make_enhanced_features(
            data.X_train,
            train_dae_feat,
            train_proto,
            include_prototype=ablation_cfg["include_prototype"],
        )
        h_val = make_enhanced_features(
            data.X_val,
            val_dae_feat,
            val_proto,
            include_prototype=ablation_cfg["include_prototype"],
        )
        h_test = make_enhanced_features(
            data.X_test,
            test_dae_feat,
            test_proto,
            include_prototype=ablation_cfg["include_prototype"],
        )
        residual_columns = None
    else:
        print("[2/8] Skipping DAE front-end for ablation: raw standardized features only")
        print("[3/8] Skipping DAE latent/error/residual extraction")
        print("[4/8] Skipping prototype residual features")
        h_train = data.X_train.reset_index(drop=True).copy()
        h_val = data.X_val.reset_index(drop=True).copy()
        h_test = data.X_test.reset_index(drop=True).copy()
        residual_columns = []
    print("Enhanced feature dim:", h_train.shape[1])

    print("[5/8] Building feature-entity heterogeneous graphs")
    builder = FeatureEntityGraphBuilder().fit(data.train_raw)
    train_graph = builder.transform(data.train_raw, h_train, data.y_train, residual_columns=residual_columns)
    val_graph = builder.transform(data.val_raw, h_val, data.y_val, residual_columns=residual_columns)
    test_graph = builder.transform(data.test_raw, h_test, data.y_test, residual_columns=residual_columns)
    print("Relations/entity counts:", train_graph.entity_counts)

    print(f"[6/8] Training GAT variant: {args.ablation}")
    model = DRAFegatModel(
        input_dim=train_graph.feature_dim,
        residual_dim=train_graph.residual_dim,
        entity_counts=train_graph.entity_counts,
        hidden_dim=args.gat_hidden_dim,
        num_layers=args.gat_layers,
        num_heads=args.gat_heads,
        dropout=args.gat_dropout,
        use_residual_guidance=ablation_cfg["use_residual_guidance"],
        use_relation_attention=ablation_cfg["use_relation_attention"],
    )
    gat_history = train_drafegat(
        model,
        train_graph,
        val_graph,
        epochs=args.gat_epochs,
        lr=args.gat_lr,
        weight_decay=args.gat_weight_decay,
        patience=args.gat_patience,
        alpha_pos=args.focal_alpha_pos,
        gamma=args.focal_gamma,
        loss_type=ablation_cfg["loss_type"],
        device=device,
    )
    save_history(gat_history, output_dir / "gat_history.csv")
    print(
        "GAT epochs:",
        len(gat_history["train_loss"]),
        "best_val_pr_auc:",
        f"{max(gat_history['val_pr_auc']):.6f}",
        "best_val_f1:",
        f"{max(gat_history['val_f1']):.6f}",
    )

    print("[7/8] Calibrating threshold on validation set")
    val_scores = predict_scores(model, val_graph, device=device)
    threshold = select_threshold_by_f1(data.y_val.to_numpy(), val_scores)
    val_metrics = classification_metrics(data.y_val.to_numpy(), val_scores, threshold)
    print("Selected threshold:", f"{threshold:.6f}")
    print("Validation metrics:", format_metrics(val_metrics))

    print("[8/8] Evaluating once on test set")
    test_scores = predict_scores(model, test_graph, device=device)
    test_metrics = classification_metrics(data.y_test.to_numpy(), test_scores, threshold)
    print("Test metrics:", format_metrics(test_metrics))

    metrics_df = pd.DataFrame(
        [
            {"split": "validation", **val_metrics},
            {"split": "test", **test_metrics},
        ]
    )
    metrics_df.to_csv(output_dir / "metrics.csv", index=False)
    with (output_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(
            {
                "validation": val_metrics,
                "test": test_metrics,
                "args": vars(args),
            },
            f,
            indent=2,
        )

    save_predictions(
        output_dir / "validation_predictions.csv",
        data.y_val.to_numpy(),
        val_scores,
        threshold,
        attack_type=get_attack_type_values(data.val_raw),
    )
    save_predictions(
        output_dir / "test_predictions.csv",
        data.y_test.to_numpy(),
        test_scores,
        threshold,
        attack_type=get_attack_type_values(data.test_raw),
    )

    if dae is not None:
        torch.save(
            {
                "state_dict": dae.state_dict(),
                "input_dim": data.X_train.shape[1],
                "latent_dim": args.dae_latent_dim,
                "hidden_dims": hidden_dims,
                "feature_names": data.feature_names,
            },
            checkpoint_dir / "dae.pt",
        )
    torch.save(
        {
            "state_dict": model.state_dict(),
            "threshold": threshold,
            "input_dim": train_graph.feature_dim,
            "residual_dim": train_graph.residual_dim,
            "entity_counts": train_graph.entity_counts,
            "entity_maps": builder.entity_maps,
            "args": vars(args),
            "ablation": ablation_cfg,
        },
        checkpoint_dir / "drafegat.pt",
    )

    with (checkpoint_dir / "metadata.json").open("w", encoding="utf-8") as f:
        json.dump(
            {
                "run_name": run_name,
                "threshold": threshold,
                "feature_names": data.feature_names,
                "dropped_constant_columns": data.dropped_constant_columns,
                "entity_counts": train_graph.entity_counts,
                "args": vars(args),
                "data_adapter": args.data_adapter,
                "ablation": ablation_cfg,
            },
            f,
            indent=2,
        )

    print("Saved outputs to:", output_dir)
    print("Saved checkpoints to:", checkpoint_dir)


def parse_hidden_dims(value: str) -> List[int]:
    return [int(part.strip()) for part in value.split(",") if part.strip()]


def make_ablation_config(ablation: str, loss_type_override: Optional[str]) -> Dict[str, Any]:
    cfg: Dict[str, Any] = {
        "name": ablation,
        "use_dae_augmentation": True,
        "include_prototype": True,
        "use_residual_guidance": True,
        "use_relation_attention": True,
        "loss_type": "focal",
    }
    if ablation == "no_dae_augmentation":
        cfg["use_dae_augmentation"] = False
        cfg["include_prototype"] = False
    elif ablation == "no_prototype":
        cfg["include_prototype"] = False
    elif ablation == "no_residual_guidance":
        cfg["use_residual_guidance"] = False
    elif ablation == "no_relation_attention":
        cfg["use_relation_attention"] = False
    elif ablation == "bce_loss":
        cfg["loss_type"] = "bce"
    elif ablation != "full":
        raise ValueError(f"Unknown ablation: {ablation}")
    if loss_type_override is not None:
        cfg["loss_type"] = loss_type_override
    return cfg


def resolve_csv_path(args: argparse.Namespace) -> str:
    if args.csv:
        return args.csv
    if args.data_adapter == "cyber":
        return DEFAULT_CYBER_CSV
    return "dataset/embedded_system_network_security_dataset.csv"


def load_prepared_data(args: argparse.Namespace, csv_path: str) -> tuple[Any, pd.DataFrame]:
    if args.data_adapter == "cyber":
        data = prepare_cybersecurity_data(
            csv_path,
            test_size=args.test_size,
            val_size=args.val_size,
            random_state=args.seed,
            include_anomaly_score=not args.without_anomaly_score,
            add_engineered_features=not args.without_cyber_engineered_features,
        )
        return data, cyber_split_summary(data)

    data = prepare_data(
        csv_path,
        test_size=args.test_size,
        val_size=args.val_size,
        random_state=args.seed,
    )
    return data, split_summary(data)


def print_split_summary(summary: pd.DataFrame) -> None:
    compact_cols = ["split", "rows", "normal", "anomaly", "anomaly_rate"]
    visible_cols = [col for col in compact_cols if col in summary.columns]
    print(summary[visible_cols].to_string(index=False))
    if "attack_counts" in summary.columns:
        print("Attack-type counts:")
        for _, row in summary.iterrows():
            print(f"  {row['split']}: {row['attack_counts']}")


def save_attack_type_summary_if_available(data: Any, output_dir: Path) -> None:
    rows = []
    for split_name, raw_df in [
        ("train", data.train_raw),
        ("validation", data.val_raw),
        ("test", data.test_raw),
    ]:
        if ATTACK_TYPE_COL not in raw_df.columns:
            continue
        counts = raw_df[ATTACK_TYPE_COL].value_counts().sort_index()
        for attack_type, count in counts.items():
            rows.append(
                {
                    "split": split_name,
                    "attack_type": attack_type,
                    "count": int(count),
                }
            )
    if rows:
        pd.DataFrame(rows).to_csv(output_dir / "attack_type_summary.csv", index=False)


def get_attack_type_values(raw_df: pd.DataFrame) -> Optional[np.ndarray]:
    if ATTACK_TYPE_COL not in raw_df.columns:
        return None
    return raw_df[ATTACK_TYPE_COL].astype(str).to_numpy()


def save_history(history: Dict[str, List[float]], path: Path) -> None:
    pd.DataFrame(history).to_csv(path, index=False)


def save_predictions(
    path: Path,
    y_true: np.ndarray,
    scores: np.ndarray,
    threshold: float,
    attack_type: Optional[np.ndarray] = None,
) -> None:
    pred = (scores >= threshold).astype(int)
    payload = {
        "y_true": y_true.astype(int),
        "score": scores,
        "threshold": threshold,
        "y_pred": pred,
    }
    if attack_type is not None:
        payload["attack_type"] = attack_type
    pd.DataFrame(payload).to_csv(path, index=False)


def format_metrics(metrics: Dict[str, Any]) -> Dict[str, float]:
    keys = [
        "pr_auc",
        "roc_auc",
        "precision",
        "recall",
        "f1",
        "recall_at_5fpr",
        "accuracy",
        "tn",
        "fp",
        "fn",
        "tp",
    ]
    return {key: round(float(metrics[key]), 6) for key in keys if key in metrics}


if __name__ == "__main__":
    main()
