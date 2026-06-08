"""Quick inspection for the cybersecurity dataset adapter.

Example:
    conda run -n mope_env python scripts/check_cyber_data_adapter.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from drafegat.cyber_data import (  # noqa: E402
    ATTACK_TYPE_COL,
    DEFAULT_CYBER_CSV,
    cyber_split_summary,
    prepare_cybersecurity_data,
)
from drafegat.graph_builder import FeatureEntityGraphBuilder  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inspect the cybersecurity data adapter.")
    parser.add_argument("--csv", default=DEFAULT_CYBER_CSV, help="Path to cybersecurity CSV.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--val-size", type=float, default=0.2)
    parser.add_argument(
        "--without-anomaly-score",
        action="store_true",
        help="Drop AnomalyScore/anomaly_score from the adapted feature table.",
    )
    parser.add_argument(
        "--without-engineered-features",
        action="store_true",
        help="Disable simple interaction features derived from the raw columns.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data = prepare_cybersecurity_data(
        args.csv,
        random_state=args.seed,
        test_size=args.test_size,
        val_size=args.val_size,
        include_anomaly_score=not args.without_anomaly_score,
        add_engineered_features=not args.without_engineered_features,
    )

    print("Dataset:", args.csv)
    print("\nSplit summary:")
    summary = cyber_split_summary(data)
    print(summary[["split", "rows", "normal", "anomaly", "anomaly_rate"]].to_string(index=False))

    print("\nAttack-type counts by split:")
    for split_name, raw_df in [
        ("train", data.train_raw),
        ("validation", data.val_raw),
        ("test", data.test_raw),
    ]:
        counts = raw_df[ATTACK_TYPE_COL].value_counts().sort_index()
        print(f"{split_name}: {counts.to_dict()}")

    print("\nFeature table:")
    print(f"numeric_feature_dim: {len(data.feature_names)}")
    print(f"contains_anomaly_score: {'anomaly_score' in data.feature_names}")
    print(f"dropped_constant_columns: {len(data.dropped_constant_columns)}")
    if data.dropped_constant_columns:
        print(data.dropped_constant_columns)

    print("\nFeature groups:")
    group_rows = [
        {"group": group_name, "n_features": len(cols), "example_features": ", ".join(cols[:6])}
        for group_name, cols in data.feature_groups.items()
    ]
    print(pd.DataFrame(group_rows).to_string(index=False))

    builder = FeatureEntityGraphBuilder().fit(data.train_raw)
    print("\nGraph relations/entity counts:")
    for relation, entity_map in sorted(builder.entity_maps.items()):
        print(f"{relation}: {len(entity_map)}")

    print("\nBinned columns:")
    print(sorted(data.bin_edges))


if __name__ == "__main__":
    main()
