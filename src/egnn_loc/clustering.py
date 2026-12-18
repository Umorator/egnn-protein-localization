"""Sequence-identity clustering and cluster-aware dataset splits.

CD-HIT-like greedy clustering: sequences are represented by amino-acid
k-mer count vectors; a pair is linked when the k-mer containment
|A intersect B| / min(|A|, |B|) meets the threshold, which at k=3 and a
0.4 threshold approximates >= ~30% pairwise sequence identity (the
conventional "remote homology" cut-off used in protein ML benchmarks).
Connected components of the link graph form clusters, and clusters are
assigned to train/val/test as indivisible units, so no near-identical
sequence can appear in two splits.

This is a documented approximation of CD-HIT/MMseqs2 clustering chosen
to keep the project dependency-free on Windows; the threshold and k-mer
size are configurable.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.csgraph import connected_components

log = logging.getLogger(__name__)

AA = "ACDEFGHIKLMNPQRSTVWY"
_AA_IDX = {a: i for i, a in enumerate(AA)}


def kmer_count_vector(seq: str, k: int, vocab: dict[tuple, int]) -> dict[int, int]:
    idxs = [_AA_IDX.get(c, -1) for c in seq]
    counts: dict[int, int] = {}
    for i in range(len(idxs) - k + 1):
        word = idxs[i : i + k]
        if -1 in word:
            continue
        j = vocab.get(tuple(word))
        if j is not None:
            counts[j] = counts.get(j, 0) + 1
    return counts


def build_kmer_matrix(seqs: list[str], k: int) -> sparse.csr_matrix:
    vocab: dict[tuple, int] = {}
    if k <= 3:
        # full 20^k vocabulary keeps indices deterministic
        import itertools

        for word in itertools.product(range(len(AA)), repeat=k):
            vocab[word] = len(vocab)
    rows, cols, vals = [], [], []
    for i, seq in enumerate(seqs):
        for j, c in kmer_count_vector(seq, k, vocab).items():
            rows.append(i)
            cols.append(j)
            vals.append(c)
    n_cols = max(len(vocab), max(cols, default=-1) + 1)
    return sparse.csr_matrix((vals, (rows, cols)), shape=(len(seqs), n_cols), dtype=np.float32)


def cluster_sequences(seqs: list[str], k: int = 3, threshold: float = 0.4) -> np.ndarray:
    """Return cluster ids (int array, one per sequence)."""
    X = build_kmer_matrix(seqs, k)
    X = X.astype(bool).astype(np.float32)  # distinct k-mer presence
    inter = (X @ X.T).tocoo()  # number of shared distinct k-mers
    totals = np.asarray(X.sum(axis=1)).ravel()  # distinct k-mers per sequence
    min_tot = np.minimum(totals[inter.row], totals[inter.col])
    keep = (inter.row < inter.col) & (min_tot > 0) & (inter.data >= threshold * min_tot)
    rows, cols = inter.row[keep], inter.col[keep]
    n = len(seqs)
    adj = sparse.csr_matrix(
        (np.ones(len(rows)), (rows, cols)), shape=(n, n), dtype=np.int8
    )
    adj = adj + adj.T
    n_comp, labels = connected_components(adj, directed=False)
    log.info("clustering: %d sequences -> %d clusters", n, n_comp)
    return labels


def assign_splits(
    df: pd.DataFrame,
    cluster_ids: np.ndarray,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
    seed: int = 42,
    label_col: str = "label",
) -> pd.Series:
    """Assign whole clusters to train/val/test, greedily balancing class counts.

    Clusters are processed largest-first (shuffled ties) and placed in the
    split that is furthest below its target size, with a penalty for
    worsening class imbalance. Returns a Series of split names.
    """
    rng = np.random.default_rng(seed)
    df = df.assign(cluster=cluster_ids)
    size: dict[int, int] = {}
    counts: dict[int, np.ndarray] = {}
    for c, grp in df.groupby("cluster"):
        size[c] = len(grp)
        counts[c] = grp[label_col].value_counts().reindex([0, 1, 2], fill_value=0).to_numpy()
    order = list(size)
    rng.shuffle(order)
    order.sort(key=lambda c: -size[c])

    n = len(df)
    targets = np.array([train_frac, val_frac, 1.0 - train_frac - val_frac]) * n
    sizes = np.zeros(3)
    class_counts = np.zeros((3, 3))  # split x class
    split_of: dict[int, int] = {}
    for c in order:
        sz = size[c]
        cc = counts[c]
        # score each split: room left, minus class-imbalance penalty
        best, best_score = 0, None
        for s in range(3):
            room = targets[s] - sizes[s]
            new_cc = class_counts[s] + cc
            imbalance = new_cc.std()
            score = room - 0.25 * n * imbalance / max(new_cc.sum(), 1)
            if best_score is None or score > best_score:
                best, best_score = s, score
        split_of[c] = best
        sizes[best] += sz
        class_counts[best] += cc
    names = np.array(["train", "val", "test"])
    out = pd.Series([names[split_of[c]] for c in df["cluster"]], index=df.index, name="split")
    log.info(
        "splits: %s",
        out.value_counts().to_dict(),
    )
    return out
