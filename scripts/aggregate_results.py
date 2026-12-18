"""Aggregate all runs into comparison tables and figures.

Usage: python scripts/aggregate_results.py [--config configs/default.yaml]
"""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import yaml


def collect(results_dir: Path) -> pd.DataFrame:
    rows = []
    for f in sorted(results_dir.rglob("*_metrics.json")):
        r = json.loads(f.read_text())
        if "params" in r:  # EGNN run
            p = r["params"]
            row = {"group": "egnn", "run": f.stem.replace("_metrics", ""),
                   "variant": p["variant"], "ablation": p.get("ablation"),
                   "seed": p["seed"], "n_params": None}
        else:  # baseline
            run = f.stem.replace("_metrics", "")
            model, block = run.split("_", 1)
            row = {"group": "baseline", "run": run, "variant": "-",
                   "ablation": "-", "seed": 42, "n_params": None}
        for split in ("val", "test"):
            row[f"{split}_accuracy"] = r[split]["accuracy"]
            row[f"{split}_macro_f1"] = r[split]["macro_f1"]
            row[f"{split}_roc_auc"] = r[split]["roc_auc_ovr"]
            row[f"{split}_confusion"] = json.dumps(r[split]["confusion_matrix"])
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    results = Path(cfg["results_dir"])
    fig_dir = results / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    df = collect(results)
    df.to_csv(results / "all_runs.csv", index=False)

    def agg(sub, by):
        return (sub.groupby(by)
                .agg(test_acc_mean=("test_accuracy", "mean"),
                     test_acc_std=("test_accuracy", "std"),
                     test_f1_mean=("test_macro_f1", "mean"),
                     test_f1_std=("test_macro_f1", "std"),
                     n=("test_accuracy", "size"))
                .round(4).reset_index())

    egnn = df[df.group == "egnn"].copy()
    base = df[df.group == "baseline"].copy()

    abl = agg(egnn[egnn.run.str.match(r"egnn_radius8_[ABCD]_s\d+")], "ablation")
    abl.to_csv(results / "table_ablations.csv", index=False)
    var = agg(egnn[egnn.run.str.match(r"egnn_(radius8|radius10|knn10)_C_s\d+")], "variant")
    var.to_csv(results / "table_graph_variants.csv", index=False)
    base_out = base[["run", "test_accuracy", "test_macro_f1"]].round(4)
    base_out.to_csv(results / "table_baselines.csv", index=False)

    print("== Ablations (radius8) =="); print(abl.to_string(index=False))
    print("\n== Graph variants (ablation C) =="); print(var.to_string(index=False))
    print("\n== Baselines =="); print(base_out.to_string(index=False))

    # training curves of the default model, one panel per seed
    hist_files = sorted(results.glob("egnn/egnn_radius8_C_s*_history.csv"))
    if hist_files:
        fig, ax = plt.subplots(1, 2, figsize=(10, 4))
        for f in hist_files:
            h = pd.read_csv(f)
            seed = f.stem.split("_s")[-1]
            ax[0].plot(h.epoch, h.train_loss, label=f"seed {seed}")
            ax[1].plot(h.epoch, h.val_macro_f1, label=f"seed {seed}")
        ax[0].set(xlabel="epoch", ylabel="train loss", title="Training loss")
        ax[1].set(xlabel="epoch", ylabel="val macro-F1", title="Validation macro-F1")
        for a in ax:
            a.legend()
        fig.tight_layout()
        fig.savefig(fig_dir / "training_curves.png", dpi=150)
        plt.close(fig)

    # confusion matrix: best EGNN run (mean over seeds) vs best baseline
    def mean_cm(run_df):
        cms = [np.array(json.loads(c)) for c in run_df["test_confusion"]]
        return np.round(np.mean(cms, axis=0)).astype(int)

    labels = ["secreted", "membrane", "cytoplasmic"]
    panels = []
    best_egnn = egnn[egnn.run.str.match(r"egnn_radius8_C_s\d+")]
    if len(best_egnn):
        panels.append(("EGNN (radius8, C)", mean_cm(best_egnn)))
    if len(base):
        best_base = base.loc[base.test_accuracy.idxmax()]
        panels.append((f"baseline {best_base.run}", np.array(json.loads(best_base.test_confusion))))
    if panels:
        fig, axes = plt.subplots(1, len(panels), figsize=(5 * len(panels), 4))
        if len(panels) == 1:
            axes = [axes]
        for a, (title, cm) in zip(axes, panels):
            sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                        xticklabels=labels, yticklabels=labels, ax=a)
            a.set(xlabel="predicted", ylabel="true", title=title)
        fig.tight_layout()
        fig.savefig(fig_dir / "confusion_matrices.png", dpi=150)
        plt.close(fig)
    print("\nwrote tables + figures to", results)


if __name__ == "__main__":
    main()
