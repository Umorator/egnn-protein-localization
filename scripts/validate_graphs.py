"""Validate cached graphs: dimensions, alignment, edge sanity.

Usage: python scripts/validate_graphs.py [--config configs/default.yaml]
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--n", type=int, default=300, help="graphs to sample per variant")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    df = pd.read_csv(f"{cfg['data_dir']}/dataset.csv").set_index("accession")
    rng = np.random.default_rng(0)

    for v in cfg["graphs"]["variants"]:
        files = sorted((Path(cfg["graphs_dir"]) / v["name"]).glob("*.pt"))
        sample = rng.choice(files, size=min(args.n, len(files)), replace=False)
        n_edges, n_nodes, problems = [], [], []
        for f in sample:
            d = torch.load(f, weights_only=False)
            acc = d.accession
            L = len(df.loc[acc, "sequence"])
            ok = True
            if d.pos.shape != (L, 3):
                problems.append(f"{acc}: pos {d.pos.shape} vs seq {L}"); ok = False
            if d.x_esm2.shape[0] != L or d.x_pc.shape[0] != L:
                problems.append(f"{acc}: node feature rows != {L}"); ok = False
            ei = d.edge_index.numpy()
            if (ei[0] == ei[1]).any():
                problems.append(f"{acc}: self-loops"); ok = False
            pairs = set(map(tuple, ei.T.tolist()))
            if any((j, i) not in pairs for i, j in pairs):
                problems.append(f"{acc}: asymmetric edges"); ok = False
            if len(pairs) != ei.shape[1]:
                problems.append(f"{acc}: duplicate edges"); ok = False
            if not torch.isfinite(d.x_esm2).all() or not torch.isfinite(d.pos).all():
                problems.append(f"{acc}: non-finite values"); ok = False
            if ok:
                n_nodes.append(L)
                n_edges.append(ei.shape[1])
        print(f"[{v['name']}] checked {len(sample)} graphs")
        print(f"  nodes/graph: {np.mean(n_nodes):.0f} +/- {np.std(n_nodes):.0f} "
              f"(min {min(n_nodes, default=0)}, max {max(n_nodes, default=0)})")
        print(f"  edges/graph: {np.mean(n_edges):.0f} +/- {np.std(n_edges):.0f}")
        print(f"  avg degree:  {2 * np.mean(n_edges) / max(np.mean(n_nodes), 1):.1f}")
        if problems:
            print(f"  PROBLEMS ({len(problems)}):"); [print("   -", p) for p in problems[:10]]
        else:
            print("  all checks passed (dims, alignment, symmetry, no self-loops/dups, finite)")


if __name__ == "__main__":
    main()
