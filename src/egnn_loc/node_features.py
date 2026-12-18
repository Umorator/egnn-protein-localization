"""Residue-level physicochemical descriptors.

Eight per-residue properties, all standard literature scales:
hydrophobicity (Kyte-Doolittle), molecular weight, net charge at pH 7,
polarity (Grantham), side-chain pKa (isoelectric-related), aromaticity,
hydrogen-bond donor count, hydrogen-bond acceptor count.
"""

from __future__ import annotations

import numpy as np

AA = "ACDEFGHIKLMNPQRSTVWY"

# order: A C D E F G H I K L M N P Q R S T V W Y
_TABLE = np.array(
    [
        # hydropathy  MW      charge  polarity  pKa    arom  HBD  HBA
        [1.8, 89.09, 0.0, 0.0, 0.0, 0, 0, 1],  # A
        [2.5, 121.16, 0.0, 0.0, 8.3, 0, 1, 1],  # C
        [-3.5, 133.10, -1.0, 1.0, 3.9, 0, 1, 3],  # D
        [-3.5, 147.13, -1.0, 1.0, 4.2, 0, 1, 3],  # E
        [2.8, 165.19, 0.0, 0.0, 0.0, 1, 0, 1],  # F
        [-0.4, 75.07, 0.0, 0.0, 0.0, 0, 1, 1],  # G
        [-3.2, 155.16, 0.1, 1.0, 6.0, 1, 1, 2],  # H
        [4.5, 131.17, 0.0, 0.0, 0.0, 0, 0, 1],  # I
        [-3.9, 146.19, 1.0, 1.0, 10.5, 0, 2, 1],  # K
        [3.8, 131.17, 0.0, 0.0, 0.0, 0, 0, 1],  # L
        [1.9, 149.21, 0.0, 0.0, 0.0, 0, 0, 2],  # M
        [-3.5, 132.12, 0.0, 1.0, 0.0, 0, 2, 2],  # N
        [-1.6, 115.13, 0.0, 0.0, 0.0, 0, 0, 1],  # P
        [-3.5, 146.15, 0.0, 1.0, 0.0, 0, 2, 2],  # Q
        [-4.5, 174.20, 1.0, 1.0, 12.5, 0, 4, 2],  # R
        [-0.8, 105.09, 0.0, 1.0, 0.0, 0, 2, 2],  # S
        [-0.7, 119.12, 0.0, 1.0, 0.0, 0, 2, 2],  # T
        [4.2, 149.21, 0.0, 0.0, 0.0, 0, 0, 1],  # V (MW corrected below)
        [-0.9, 204.23, 0.0, 0.0, 0.0, 1, 1, 2],  # W
        [-1.3, 181.19, 0.0, 1.0, 10.1, 1, 1, 2],  # Y
    ],
    dtype=np.float32,
)
_TABLE[17, 1] = 131.17  # V molecular weight

FEATURE_NAMES = [
    "hydrophobicity",
    "mol_weight",
    "charge_ph7",
    "polarity",
    "sidechain_pka",
    "aromaticity",
    "hbond_donors",
    "hbond_acceptors",
]

_IDX = {a: i for i, a in enumerate(AA)}


def physchem_features(seq: str) -> np.ndarray:
    """Return (L, 8) physicochemical features; unknown residues get zeros."""
    out = np.zeros((len(seq), len(FEATURE_NAMES)), dtype=np.float32)
    for i, c in enumerate(seq):
        j = _IDX.get(c)
        if j is not None:
            out[i] = _TABLE[j]
    return out


def fit_normalizer(seqs: list[str]) -> dict[str, list[float]]:
    """Feature-wise mean/std over all residues of the *training* sequences."""
    X = np.concatenate([physchem_features(s) for s in seqs], axis=0)
    return {"mean": X.mean(0).tolist(), "std": (X.std(0) + 1e-8).tolist()}
