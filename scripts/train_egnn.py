"""Train one EGNN configuration with MLflow tracking.

Example:
  python scripts/train_egnn.py --variant radius8 --ablation C --seed 42
"""

import argparse
import json
import logging
from pathlib import Path

import mlflow
import pandas as pd
import yaml

from egnn_loc.models import EGNNClassifier
from egnn_loc.training import train_one

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
log = logging.getLogger("train_egnn")

ABLATIONS = {
    # name -> (use_esm2, use_pc, geometry, use_plddt); geometry=False -> MLP (0 layers)
    "A": dict(use_esm2=True, use_pc=False, use_plddt=False, n_layers=0),
    "B": dict(use_esm2=True, use_pc=True, use_plddt=False, n_layers=0),
    "C": dict(use_esm2=True, use_pc=True, use_plddt=False),
    "D": dict(use_esm2=True, use_pc=True, use_plddt=True),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--variant", default="radius8")
    ap.add_argument("--ablation", default="C", choices=list(ABLATIONS) + ["custom"])
    ap.add_argument("--hidden-dim", type=int, default=None)
    ap.add_argument("--n-layers", type=int, default=None)
    ap.add_argument("--pooling", default=None)
    ap.add_argument("--update-coords", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--run-name", default=None)
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    m, t = cfg["model"], cfg["training"]

    ab = ABLATIONS[args.ablation].copy()
    n_layers = args.n_layers if args.n_layers is not None else ab.get("n_layers", m["n_layers"])
    model = EGNNClassifier(
        esm2_dim=cfg["node_features"]["esm2_dim"],
        pc_dim=cfg["node_features"]["physchem_dim"],
        edge_dim=cfg["graphs"]["rbf_centers"] + 1,
        hidden_dim=args.hidden_dim or m["hidden_dim"],
        n_layers=n_layers,
        dropout=m["dropout"],
        pooling=args.pooling or m["pooling"],
        update_coords=args.update_coords,
        use_esm2=ab["use_esm2"], use_pc=ab["use_pc"], use_plddt=ab["use_plddt"],
    )
    df = pd.read_csv(f"{cfg['data_dir']}/dataset.csv")
    out = Path(cfg["results_dir"]) / "egnn"
    out.mkdir(parents=True, exist_ok=True)
    run_name = args.run_name or f"egnn_{args.variant}_{args.ablation}_s{args.seed}"

    mlflow.set_experiment("egnn-localization")
    with mlflow.start_run(run_name=run_name):
        params = dict(variant=args.variant, ablation=args.ablation, seed=args.seed,
                      hidden_dim=model.proj[0].out_features, n_layers=n_layers,
                      pooling=args.pooling or m["pooling"], update_coords=args.update_coords,
                      **{k: ab[k] for k in ("use_esm2", "use_pc", "use_plddt")})
        mlflow.log_params(params)
        mlflow.log_params({f"train_{k}": v for k, v in t.items() if k != "seeds"})

        def log_fn(row):
            mlflow.log_metrics({"train_loss": row["train_loss"], "val_accuracy": row["val_accuracy"],
                                "val_macro_f1": row["val_macro_f1"]}, step=row["epoch"])

        res = train_one(
            model, df, cfg["graphs_dir"], args.variant,
            epochs=args.epochs or t["epochs"], batch_size=t["batch_size"],
            lr=t["lr"], weight_decay=t["weight_decay"],
            class_weight=t["class_weight"], seed=args.seed,
            ckpt_path=out / f"{run_name}.pt", log_fn=log_fn,
        )
        for split in ("val", "test"):
            for k, v in res[split].items():
                if isinstance(v, (int, float)):
                    mlflow.log_metric(f"{split}_{k}", v)
        pd.DataFrame(res["history"]).to_csv(out / f"{run_name}_history.csv", index=False)
        (out / f"{run_name}_metrics.json").write_text(json.dumps(
            {"params": params, "val": res["val"], "test": res["test"],
             "n_train": res["n_train"], "n_val": res["n_val"], "n_test": res["n_test"]}, indent=2))
        log.info("test accuracy %.4f macro-F1 %.4f", res["test"]["accuracy"], res["test"]["macro_f1"])


if __name__ == "__main__":
    main()
