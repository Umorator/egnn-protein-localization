"""Residue-level attribution for trained EGNN models.

Gradient x Input attribution on the ESM-2 node block: for a protein, the
score of residue i is the L2 norm over embedding dimensions of
d(logit_true_class)/d(x_i) * x_i. Scores are exported as:
  - a CSV (accession, residue index, score)
  - a ChimeraX attribute file (.defattr) that maps scores onto the
    AlphaFold structure for 3D coloring
  - a matplotlib profile along the sequence

Usage:
  python scripts/attribution.py --ckpt results/egnn/egnn_radius8_C_s42.pt \
      --variant radius8 --accessions P0A6M8 P23456 ...
  python scripts/attribution.py --ckpt ... --variant radius8 --top-secreted 5
"""

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from egnn_loc.models import EGNNClassifier

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
log = logging.getLogger("attribution")


def load_model(ckpt_path: str | Path, cfg) -> tuple[EGNNClassifier, dict]:
    metrics = json.loads(Path(str(ckpt_path).replace(".pt", "_metrics.json")).read_text())
    p = metrics["params"]
    m = cfg["model"]
    model = EGNNClassifier(
        esm2_dim=cfg["node_features"]["esm2_dim"],
        pc_dim=cfg["node_features"]["physchem_dim"],
        edge_dim=cfg["graphs"]["rbf_centers"] + 1,
        hidden_dim=p["hidden_dim"], n_layers=p["n_layers"], dropout=m["dropout"],
        pooling=p["pooling"], update_coords=p["update_coords"],
        use_esm2=p["use_esm2"], use_pc=p["use_pc"], use_plddt=p["use_plddt"],
    )
    model.load_state_dict(torch.load(ckpt_path, weights_only=True))
    model.eval()
    return model, p


def residue_scores(model, data) -> np.ndarray:
    d = data.clone()
    d.x_esm2 = d.x_esm2.requires_grad_(True)
    d.batch = torch.zeros(d.pos.shape[0], dtype=torch.long)
    out = model(d)[0, int(data.y)]
    out.backward()
    return (d.x_esm2.grad * d.x_esm2).norm(dim=-1).detach().numpy()


def write_defattr(path: str | Path, scores: np.ndarray) -> None:
    with open(path, "w") as fh:
        fh.write("attribute: attribution\nmatch mode: 1-to-1\nrecipient: residues\n")
        for i, s in enumerate(scores, start=1):
            fh.write(f"\t:{i}\t{s:.4f}\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--variant", default="radius8")
    ap.add_argument("--accessions", nargs="*", default=None)
    ap.add_argument("--top-secreted", type=int, default=0,
                    help="pick N correctly-classified secreted test proteins")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    df = pd.read_csv(f"{cfg['data_dir']}/dataset.csv")
    model, _ = load_model(args.ckpt, cfg)

    if args.top_secreted:
        cand = df[(df.split == "test") & (df.localization == "secreted")]
        scored = []
        for rec in cand.head(60).itertuples():
            f = Path(cfg["graphs_dir"]) / args.variant / f"{rec.accession}.pt"
            if not f.exists():
                continue
            d = torch.load(f, weights_only=False)
            d.batch = torch.zeros(d.pos.shape[0], dtype=torch.long)
            with torch.no_grad():
                p = model(d).argmax(-1).item()
            if p == rec.label:
                scored.append(rec.accession)
            if len(scored) >= args.top_secreted:
                break
        accessions = scored
    else:
        accessions = args.accessions or []

    out = Path(cfg["results_dir"]) / "attribution"
    out.mkdir(parents=True, exist_ok=True)
    for acc in accessions:
        d = torch.load(Path(cfg["graphs_dir"]) / args.variant / f"{acc}.pt", weights_only=False)
        scores = residue_scores(model, d)
        scores = scores / (scores.max() + 1e-8)
        np.save(out / f"{acc}_scores.npy", scores)
        write_defattr(out / f"{acc}_attribution.defattr", scores)
        fig, ax = plt.subplots(figsize=(10, 2.5))
        ax.plot(scores, lw=1)
        ax.set(xlabel="residue", ylabel="attribution (norm.)",
               title=f"{acc} — residue attribution")
        fig.tight_layout()
        fig.savefig(out / f"{acc}_profile.png", dpi=150)
        plt.close(fig)
        log.info("%s: top residues %s", acc,
                 np.argsort(scores)[-5:][::-1].tolist())


if __name__ == "__main__":
    main()
