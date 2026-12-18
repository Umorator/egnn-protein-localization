"""Build the unified dataset table, deduplicate, cluster, assign splits.

Usage: python scripts/prepare_dataset.py [--config configs/default.yaml]
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import yaml

from egnn_loc.data import build_dataset_table, deduplicate_sequences
from egnn_loc.clustering import cluster_sequences, assign_splits

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
log = logging.getLogger("prepare_dataset")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))

    df = build_dataset_table(cfg["project1_root"], cfg["dataset"]["hosts"])
    log.info("joined dataset: %d proteins", len(df))
    print("\nPer host / class:")
    print(df.groupby(["host", "localization"]).size().unstack(fill_value=0))

    df = deduplicate_sequences(df)

    sp = cfg["splits"]
    clusters = cluster_sequences(df["sequence"].tolist(), k=sp["kmer"], threshold=sp["containment_threshold"])
    df["cluster"] = clusters
    df["split"] = assign_splits(df, clusters, sp["train_frac"], sp["val_frac"], sp["seed"]).values

    out = Path(cfg["data_dir"])
    out.mkdir(exist_ok=True)
    path = out / "dataset.csv"
    df.to_csv(path, index=False)
    log.info("wrote %s", path)
    print("\nSplit x class:")
    print(df.groupby(["split", "localization"]).size().unstack(fill_value=0))
    print(f"\nClusters: {df['cluster'].nunique()} for {len(df)} proteins")
    # leakage check: no cluster spans splits
    assert (df.groupby("cluster")["split"].nunique() == 1).all(), "cluster spans splits!"
    print("Leakage check passed: every cluster is entirely within one split.")


if __name__ == "__main__":
    main()
