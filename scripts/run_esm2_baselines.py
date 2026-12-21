"""Classical baselines on ESM-2 protein-level features.

Mean-pools the cached per-residue ESM-2 embeddings (320-d, optionally
plus the 8 physicochemical features averaged per protein) and trains
GradientBoosting / RandomForest on the identical clustered splits.

This isolates "better features" (ESM-2 vs engineered descriptors) from
"better classifier" (tree ensembles vs MLP/EGNN): together with ablation
A (MLP on the same ESM-2 features) it completes the comparison matrix.

Usage: python scripts/run_esm2_baselines.py [--config configs/default.yaml]
"""

import argparse
import json
import logging
from pathlib import Path

import joblib
import mlflow
import numpy as np
import pandas as pd
import yaml
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier

from run_baselines import metrics_dict

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
log = logging.getLogger("esm2_baselines")


def esm2_protein_features(cfg, df: pd.DataFrame, with_pc: bool) -> np.ndarray:
    emb_dir = Path(cfg["embeddings_dir"])
    X = np.stack([
        np.load(emb_dir / f"{a}.npz")["emb"].astype(np.float32).mean(axis=0)
        for a in df["accession"]
    ])
    if with_pc:
        from egnn_loc.node_features import physchem_features
        pc = np.stack([physchem_features(s).mean(axis=0) for s in df["sequence"]])
        X = np.concatenate([X, pc], axis=1)
    return np.nan_to_num(X)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    df = pd.read_csv(f"{cfg['data_dir']}/dataset.csv")
    out = Path(cfg["results_dir"]) / "baselines"
    out.mkdir(parents=True, exist_ok=True)
    mlflow.set_experiment("egnn-localization")

    y = df["label"].to_numpy()
    splits = df["split"].to_numpy()
    summary = []
    for block, with_pc in (("esm2", False), ("esm2+pc", True)):
        X = esm2_protein_features(cfg, df, with_pc)
        for name, clf in [
            ("gbc", GradientBoostingClassifier(n_estimators=300, max_depth=3,
                                               learning_rate=0.08, subsample=0.8,
                                               random_state=42)),
            ("rf", RandomForestClassifier(n_estimators=400, n_jobs=-1,
                                          class_weight="balanced", random_state=42)),
        ]:
            run = f"{name}_{block}"
            with mlflow.start_run(run_name=run):
                mlflow.log_params({"model": name, "features": block, "n_features": X.shape[1]})
                clf.fit(X[splits == "train"], y[splits == "train"])
                res = {}
                for split in ("val", "test"):
                    m = splits == split
                    res[split] = metrics_dict(y[m], clf.predict(X[m]), clf.predict_proba(X[m]))
                    for k, v in res[split].items():
                        if isinstance(v, float):
                            mlflow.log_metric(f"{split}_{k}", v)
                joblib.dump(clf, out / f"{run}.joblib")
                (out / f"{run}_metrics.json").write_text(json.dumps(res, indent=2))
                summary.append({"run": run, "test_acc": res["test"]["accuracy"],
                                "test_macro_f1": res["test"]["macro_f1"]})
                log.info("%s: test acc %.4f macro-F1 %.4f",
                         run, res["test"]["accuracy"], res["test"]["macro_f1"])
    print(pd.DataFrame(summary).to_string(index=False))


if __name__ == "__main__":
    main()
