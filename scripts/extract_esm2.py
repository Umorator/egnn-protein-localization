"""Extract per-residue ESM-2 embeddings for the whole dataset (resumable).

Usage: python scripts/extract_esm2.py [--config configs/default.yaml]
"""

import argparse
import logging

import pandas as pd
import yaml

from egnn_loc.esm2 import extract_all

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    df = pd.read_csv(f"{cfg['data_dir']}/dataset.csv")
    extract_all(
        df,
        cfg["embeddings_dir"],
        layer=cfg["esm2"]["layer"],
        max_context=cfg["esm2"]["max_context"],
        overlap=cfg["esm2"]["window_overlap"],
    )
