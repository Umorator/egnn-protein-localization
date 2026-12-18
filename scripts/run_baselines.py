"""Classical baselines on the identical clustered splits.

Models: GradientBoosting (the published classifier of the companion
project) and RandomForest, both on engineered 3D descriptor blocks:
manual 40 (20 full-protein + 20 N-terminal-50), RCC 26, or the union.

The MLP-on-ESM-2 baseline of the project spec is covered by EGNN
ablations A/B with n_layers=0 (same per-residue inputs, pooling, and
classification head, no message passing).

Usage: python scripts/run_baselines.py [--config configs/default.yaml]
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

from egnn_loc.training import CLASSES, evaluate  # noqa: F401  (evaluate is torch-based)
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score,
    precision_recall_fscore_support, roc_auc_score, average_precision_score,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
log = logging.getLogger("baselines")

MANUAL_COLS = None  # inferred: numeric feature columns of the survey CSVs


def metrics_dict(y, p, pr) -> dict:
    prec, rec, _, _ = precision_recall_fscore_support(y, p, labels=[0, 1, 2], zero_division=0)
    return {
        "accuracy": float(accuracy_score(y, p)),
        "macro_f1": float(f1_score(y, p, average="macro")),
        "weighted_f1": float(f1_score(y, p, average="weighted")),
        "per_class_precision": dict(zip(CLASSES, prec.round(4).tolist())),
        "per_class_recall": dict(zip(CLASSES, rec.round(4).tolist())),
        "confusion_matrix": confusion_matrix(y, p).tolist(),
        "roc_auc_ovr": float(roc_auc_score(y, pr, multi_class="ovr", average="macro")),
        "pr_auc_ovr": float(average_precision_score(np.eye(3)[y], pr, average="macro")),
    }


def load_features(cfg, df: pd.DataFrame, block: str) -> np.ndarray:
    root = Path(cfg["project1_root"])
    feats = []
    if "manual" in block:
        surveys = pd.concat(
            [pd.read_csv(root / "results_survey" / f"survey_{h}.csv")
             for h in cfg["dataset"]["hosts"]])
        drop = {"protein_id", "accession", "localization", "status"}
        cols = [c for c in surveys.columns if c not in drop]
        surveys = surveys.set_index("accession")
        feats.append(surveys.loc[df["accession"], cols].to_numpy(dtype=np.float32))
    if "rcc" in block:
        rcc = np.stack([
            np.load(root / "results_survey" / "rcc" / f"{a}.npy") for a in df["accession"]
        ]).astype(np.float32)
        feats.append(rcc)
    X = np.concatenate(feats, axis=1)
    return np.nan_to_num(X)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    df = pd.read_csv(f"{cfg["data_dir"]}/dataset.csv")
    out = Path(cfg["results_dir"]) / "baselines"
    out.mkdir(parents=True, exist_ok=True)
    mlflow.set_experiment("egnn-localization")

    y = df["label"].to_numpy()
    splits = df["split"].to_numpy()
    summary = []
    for block in ("manual", "rcc", "manual+rcc"):
        X = load_features(cfg, df, block)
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
                    res[split] = metrics_dict(y[m], clf.predict(X[m]),
                                              clf.predict_proba(X[m]))
                    for k, v in res[split].items():
                        if isinstance(v, float):
                            mlflow.log_metric(f"{split}_{k}", v)
                joblib.dump(clf, out / f"{run}.joblib")
                (out / f"{run}_metrics.json").write_text(json.dumps(res, indent=2))
                summary.append({"run": run, "features": block, "model": name,
                                "val_acc": res["val"]["accuracy"],
                                "test_acc": res["test"]["accuracy"],
                                "test_macro_f1": res["test"]["macro_f1"]})
                log.info("%s: test acc %.4f macro-F1 %.4f",
                         run, res["test"]["accuracy"], res["test"]["macro_f1"])
    pd.DataFrame(summary).to_csv(out / "baselines_summary.csv", index=False)
    print(pd.DataFrame(summary).to_string(index=False))


if __name__ == "__main__":
    main()
