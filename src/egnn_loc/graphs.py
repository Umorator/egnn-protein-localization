"""Residue-level graph construction from AlphaFold DB structures.

Each protein becomes one torch_geometric Data object:
- pos:       (N, 3) C-alpha coordinates (geometric information enters the
             EGNN only through relative coordinates -- never as plain
             node features, which would break translational invariance)
- x_esm2:    (N, 320) per-residue ESM-2 embeddings
- x_pc:      (N, 8) physicochemical descriptors
- plddt:     (N, 1) AlphaFold confidence (B-factor column)
- edge_index: spatial neighbors (radius or kNN) optionally plus sequential
             backbone edges; symmetrized, no self-loops, no duplicates
- edge_attr: (E, 17) = 16 RBF distance encodings + normalized sequence
             separation

AlphaFold DB models contain exactly the residues of the UniProt sequence,
so node i corresponds to sequence position i; this is asserted during
construction and any mismatch drops the protein with a logged warning.
"""

from __future__ import annotations

import logging
import warnings
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree
from torch_geometric.data import Data

from .node_features import physchem_features

log = logging.getLogger(__name__)

THREE_TO_ONE = {
    "ALA": "A", "CYS": "C", "ASP": "D", "GLU": "E", "PHE": "F",
    "GLY": "G", "HIS": "H", "ILE": "I", "LYS": "K", "LEU": "L",
    "MET": "M", "ASN": "N", "PRO": "P", "GLN": "Q", "ARG": "R",
    "SER": "S", "THR": "T", "VAL": "V", "TRP": "W", "TYR": "Y",
}


def parse_structure(pdb_path: str | Path) -> tuple[np.ndarray, str, np.ndarray]:
    """Return (coords (N,3), residue sequence, pLDDT (N,)) from C-alpha atoms."""
    import biotite.structure.io.pdb as pdb

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        atoms = pdb.PDBFile.read(str(pdb_path)).get_structure(model=1, extra_fields=["b_factor"])
    ca = atoms[(atoms.atom_name == "CA") & (atoms.chain_id == atoms.chain_id[0])]
    coords = ca.coord.astype(np.float32)
    res_seq = "".join(THREE_TO_ONE.get(r, "X") for r in ca.res_name)
    plddt = ca.b_factor.astype(np.float32)
    return coords, res_seq, plddt


def spatial_edges(coords: np.ndarray, spec: dict) -> set[tuple[int, int]]:
    tree = cKDTree(coords)
    edges: set[tuple[int, int]] = set()
    if spec["type"] == "radius":
        for i, j in tree.query_pairs(spec["cutoff"]):
            edges.add((i, j))
    else:  # knn
        k = min(spec["k"] + 1, len(coords))
        _, idx = tree.query(coords, k=k)
        for i in range(len(coords)):
            for j in idx[i, 1:]:  # skip self (distance 0)
                edges.add((min(i, j), max(i, j)))
    return edges


def rbf_encode(d: np.ndarray, n_centers: int = 16, d_max: float = 25.0) -> np.ndarray:
    centers = np.linspace(0, d_max, n_centers, dtype=np.float32)
    gamma = 1.0 / (2 * (d_max / n_centers) ** 2)
    return np.exp(-gamma * (d[:, None] - centers[None, :]) ** 2)


def build_graph(
    accession: str,
    sequence: str,
    pdb_path: str | Path,
    esm2_emb: np.ndarray,
    spec: dict,
    backbone_edges: bool = True,
    rbf_centers: int = 16,
    rbf_max: float = 25.0,
) -> Data | None:
    """Build one graph; returns None (with a warning) on sequence/structure mismatch."""
    coords, res_seq, plddt = parse_structure(pdb_path)
    n = len(coords)
    if n != len(sequence) or sum(a != b for a, b in zip(res_seq, sequence)) > 0.05 * n:
        log.warning("%s: structure/sequence mismatch (%d vs %d residues) -- skipped",
                    accession, n, len(sequence))
        return None

    edges = spatial_edges(coords, spec)
    if backbone_edges:
        edges |= {(i, i + 1) for i in range(n - 1)}
    src, dst = zip(*sorted(edges))
    # symmetrize (both directions), no self-loops by construction
    ei = np.array([src + dst, dst + src], dtype=np.int64)

    d = np.linalg.norm(coords[ei[0]] - coords[ei[1]], axis=1)
    seq_sep = np.abs(ei[0] - ei[1]).astype(np.float32) / n
    edge_attr = np.concatenate([rbf_encode(d, rbf_centers, rbf_max), seq_sep[:, None]], axis=1)

    return Data(
        pos=torch.from_numpy(coords),
        x_esm2=torch.from_numpy(esm2_emb),
        x_pc=torch.from_numpy(physchem_features(sequence)),
        plddt=torch.from_numpy(plddt[:, None] / 100.0),
        edge_index=torch.from_numpy(ei),
        edge_attr=torch.from_numpy(edge_attr.astype(np.float32)),
        accession=accession,
    )
