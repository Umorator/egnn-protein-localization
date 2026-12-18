"""Predict subcellular localization for a new protein with a trained EGNN.

Given a sequence (FASTA) and an AlphaFold DB accession (or local PDB),
builds the graph on the fly and prints class probabilities.

Usage:
  python scripts/predict.py --ckpt results/egnn/egnn_radius8_C_s42.pt \
      --variant radius8 --accession P0A6M8
  python scripts/predict.py --ckpt ... --pdb my_protein.pdb --fasta my_protein.fasta
"""

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from egnn_loc.esm2 import embed_sequence, load_model as load_esm
from egnn_loc.graphs import build_graph
from egnn_loc.training import CLASSES
from attribution import load_model  # reuses checkpoint loader

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")


def read_single_fasta(path):
    lines = [l.strip() for l in open(path) if not l.startswith(">")]
    return "".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--variant", default="radius8")
    ap.add_argument("--accession", help="AlphaFold DB / UniProt accession")
    ap.add_argument("--pdb", help="local PDB file (overrides --accession)")
    ap.add_argument("--fasta", help="local FASTA (required with --pdb)")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))

    if args.pdb:
        pdb_path, seq, acc = args.pdb, read_single_fasta(args.fasta), Path(args.pdb).stem
    else:
        acc = args.accession
        pdb_path = Path(cfg["project1_root"]) / "results_survey" / "structures" / f"{acc}.pdb"
        df = pd.read_csv(f"{cfg['data_dir']}/dataset.csv")
        hit = df[df.accession == acc]
        if len(hit):
            seq = hit.iloc[0]["sequence"]
        else:  # fetch from UniProt
            import urllib.request
            with urllib.request.urlopen(f"https://rest.uniprot.org/uniprotkb/{acc}.fasta") as r:
                seq = "".join(l.decode().strip() for l in r if not l.startswith(b">"))

    esm_model, alphabet, layer = load_esm()
    bc = alphabet.get_batch_converter()
    emb = embed_sequence(seq, esm_model, bc)
    spec = next(v for v in cfg["graphs"]["variants"] if v["name"] == args.variant)
    data = build_graph(acc, seq, pdb_path, emb, spec,
                       backbone_edges=cfg["graphs"]["backbone_edges"],
                       rbf_centers=cfg["graphs"]["rbf_centers"],
                       rbf_max=cfg["graphs"]["rbf_max"])
    # standardize physicochemical features with the training statistics
    import json
    stats = json.loads((Path(cfg["graphs_dir"]) / f"{args.variant}_pc_stats.json").read_text())
    data.x_pc = (data.x_pc - torch.tensor(stats["mean"])) / torch.tensor(stats["std"])
    data.batch = torch.zeros(data.pos.shape[0], dtype=torch.long)

    model, _ = load_model(args.ckpt, cfg)
    with torch.no_grad():
        probs = torch.softmax(model(data), -1)[0]
    print(f"\n{acc} ({len(seq)} aa)")
    for c, p in zip(CLASSES, probs):
        print(f"  {c:12s} {p:.3f}")
    print(f"  prediction: {CLASSES[int(probs.argmax())]}")


if __name__ == "__main__":
    main()
