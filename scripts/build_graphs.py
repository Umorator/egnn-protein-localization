"""Build and cache PyG graphs for all dataset proteins and graph variants.

Usage: python scripts/build_graphs.py [--config configs/default.yaml]
Resumable: existing per-protein .pt files are skipped.
"""

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from egnn_loc.graphs import build_graph

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
log = logging.getLogger("build_graphs")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    g = cfg["graphs"]

    df = pd.read_csv(f"{cfg['data_dir']}/dataset.csv")
    emb_dir = Path(cfg["embeddings_dir"])
    out_root = Path(cfg["graphs_dir"])

    skipped = {v["name"]: 0 for v in g["variants"]}
    for rec in df.itertuples():
        npz = emb_dir / f"{rec.accession}.npz"
        if not npz.exists():
            log.warning("%s: missing ESM-2 embedding -- skipped", rec.accession)
            continue
        emb = np.load(npz)["emb"].astype(np.float32)
        for v in g["variants"]:
            out = out_root / v["name"] / f"{rec.accession}.pt"
            if out.exists():
                continue
            out.parent.mkdir(parents=True, exist_ok=True)
            data = build_graph(
                rec.accession, rec.sequence, rec.pdb_path, emb, v,
                backbone_edges=g["backbone_edges"],
                rbf_centers=g["rbf_centers"], rbf_max=g["rbf_max"],
            )
            if data is None:
                skipped[v["name"]] += 1
                continue
            data.y = torch.tensor([rec.label], dtype=torch.long)
            torch.save(data, out)
    for name, n in skipped.items():
        log.info("%s: %d proteins skipped on mismatch", name, n)
    log.info("graph building done")


if __name__ == "__main__":
    main()
