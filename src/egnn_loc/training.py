"""Dataset loading, training loop and evaluation for the EGNN benchmark."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
    average_precision_score,
)
from torch_geometric.loader import DataLoader

log = logging.getLogger(__name__)

CLASSES = ["secreted", "membrane", "cytoplasmic"]


class GraphDataset(torch.utils.data.Dataset):
    """Loads cached per-protein graphs for a given split.

    Physicochemical features are standardized with statistics computed on
    the training split only (fit once, stored, reused for val/test).
    """

    def __init__(self, df: pd.DataFrame, graphs_dir: str | Path, variant: str,
                 split: str, pc_stats: dict | None = None):
        sub = df[df["split"] == split]
        self.files, self.labels, self.accessions = [], [], []
        gdir = Path(graphs_dir) / variant
        for rec in sub.itertuples():
            f = gdir / f"{rec.accession}.pt"
            if f.exists():
                self.files.append(f)
                self.labels.append(rec.label)
                self.accessions.append(rec.accession)
        self.pc_stats = pc_stats

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        d = torch.load(self.files[i], weights_only=False)
        if self.pc_stats is not None:
            mean = torch.tensor(self.pc_stats["mean"], dtype=d.x_pc.dtype)
            std = torch.tensor(self.pc_stats["std"], dtype=d.x_pc.dtype)
            d.x_pc = (d.x_pc - mean) / std
        return d


def fit_pc_stats(df: pd.DataFrame, graphs_dir: str | Path, variant: str) -> dict:
    """Mean/std of the 8 physicochemical features over train nodes only."""
    ds = GraphDataset(df, graphs_dir, variant, "train")
    s, ss, n = np.zeros(8), np.zeros(8), 0
    for i in range(len(ds)):
        x = ds[i].x_pc.numpy()
        s += x.sum(0)
        ss += (x**2).sum(0)
        n += len(x)
    mean = s / n
    std = np.sqrt(ss / n - mean**2) + 1e-8
    return {"mean": mean.tolist(), "std": std.tolist()}


@torch.no_grad()
def evaluate(model, loader, device) -> dict:
    model.eval()
    ys, ps, probs = [], [], []
    for data in loader:
        data = data.to(device)
        out = model(data)
        probs.append(torch.softmax(out, -1).cpu())
        ps.append(out.argmax(-1).cpu())
        ys.append(data.y.cpu())
    y = torch.cat(ys).numpy()
    p = torch.cat(ps).numpy()
    pr = torch.cat(probs).numpy()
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


def train_one(
    model,
    df: pd.DataFrame,
    graphs_dir: str | Path,
    variant: str,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    class_weight: bool,
    seed: int,
    ckpt_path: str | Path | None = None,
    log_fn=None,
) -> dict:
    """Train one model; returns {'val': metrics, 'test': metrics}."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)

    stats_path = Path(graphs_dir) / f"{variant}_pc_stats.json"
    if stats_path.exists():
        pc_stats = json.loads(stats_path.read_text())
    else:
        pc_stats = fit_pc_stats(df, graphs_dir, variant)
        stats_path.write_text(json.dumps(pc_stats))

    train_ds = GraphDataset(df, graphs_dir, variant, "train", pc_stats)
    val_ds = GraphDataset(df, graphs_dir, variant, "val", pc_stats)
    test_ds = GraphDataset(df, graphs_dir, variant, "test", pc_stats)
    train_ld = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_ld = DataLoader(val_ds, batch_size=128)
    test_ld = DataLoader(test_ds, batch_size=128)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    if class_weight:
        w = 1.0 / np.bincount(train_ds.labels, minlength=3)
        w = torch.tensor(w / w.sum() * 3, dtype=torch.float32, device=device)
    else:
        w = None
    loss_fn = torch.nn.CrossEntropyLoss(weight=w)

    best_val, best_state, history = -1.0, None, []
    for epoch in range(1, epochs + 1):
        model.train()
        tot = 0.0
        for data in train_ld:
            data = data.to(device)
            opt.zero_grad()
            loss = loss_fn(model(data), data.y)
            loss.backward()
            opt.step()
            tot += loss.item() * data.num_graphs
        sched.step()
        val = evaluate(model, val_ld, device)
        history.append({"epoch": epoch, "train_loss": tot / len(train_ds),
                        "val_accuracy": val["accuracy"], "val_macro_f1": val["macro_f1"]})
        if log_fn:
            log_fn(history[-1])
        if val["macro_f1"] > best_val:
            best_val = val["macro_f1"]
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    if ckpt_path:
        torch.save(model.state_dict(), ckpt_path)
    return {"val": evaluate(model, val_ld, device),
            "test": evaluate(model, test_ld, device),
            "history": history,
            "n_train": len(train_ds), "n_val": len(val_ds), "n_test": len(test_ds)}
