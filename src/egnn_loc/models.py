"""E(n)-Equivariant Graph Neural Network for localization classification.

Message passing (Satorras et al. 2021), with per-layer coordinate updates
optional (default: coordinates fixed to the AlphaFold structure):

    m_ij = phi_e([h_i, h_j, ||x_i - x_j||^2, a_ij])      (edge message)
    m_i  = sum_{j in N(i)} m_ij                           (aggregation)
    h_i' = phi_h([h_i, m_i])                              (node update)
    x_i' = x_i + sum_j (x_i - x_j) * phi_x(m_ij)          (optional coord update)

Equivariance: messages depend on coordinates only through squared
distances (invariant to E(n)), and coordinate updates are a weighted sum
of relative positions (equivariant). Absolute coordinates are never used
as node features. Pooling (mean / max / attention) is permutation
invariant, so the protein-level prediction is permutation invariant.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch_geometric.nn import global_add_pool, global_max_pool, global_mean_pool
from torch_geometric.utils import softmax


class EGNNLayer(nn.Module):
    def __init__(self, dim: int, edge_dim: int, update_coords: bool = False):
        super().__init__()
        self.update_coords = update_coords
        self.edge_mlp = nn.Sequential(
            nn.Linear(2 * dim + 1 + edge_dim, dim), nn.SiLU(),
            nn.Linear(dim, dim), nn.SiLU(),
        )
        self.node_mlp = nn.Sequential(
            nn.Linear(2 * dim, dim), nn.SiLU(), nn.Linear(dim, dim),
        )
        self.norm = nn.LayerNorm(dim)
        if update_coords:
            self.coord_mlp = nn.Sequential(
                nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, 1, bias=False)
            )
            nn.init.zeros_(self.coord_mlp[-1].weight)

    def forward(self, h, pos, edge_index, edge_attr):
        row, col = edge_index
        rel = pos[row] - pos[col]
        dist2 = (rel**2).sum(-1, keepdim=True)
        m = self.edge_mlp(torch.cat([h[row], h[col], dist2, edge_attr], dim=-1))
        agg = torch.zeros_like(h)
        agg.index_add_(0, row, m)
        h = self.norm(h + self.node_mlp(torch.cat([h, agg], dim=-1)))
        if self.update_coords:
            w = self.coord_mlp(m)
            delta = torch.zeros_like(pos)
            delta.index_add_(0, row, rel * w)
            pos = pos + delta
        return h, pos


class AttentionPool(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.gate = nn.Sequential(nn.Linear(dim, dim // 2), nn.Tanh(), nn.Linear(dim // 2, 1))

    def forward(self, h, batch):
        w = softmax(self.gate(h).squeeze(-1), batch)
        return global_add_pool(h * w[:, None], batch)


class EGNNClassifier(nn.Module):
    """Input projection -> N EGNN layers -> pooling -> classification head.

    Node feature blocks are concatenated according to `use_esm2`, `use_pc`,
    `use_plddt` so ablations A-D share one architecture.
    """

    def __init__(
        self,
        esm2_dim: int = 320,
        pc_dim: int = 8,
        edge_dim: int = 17,
        hidden_dim: int = 128,
        n_layers: int = 4,
        dropout: float = 0.2,
        pooling: str = "mean",
        update_coords: bool = False,
        use_esm2: bool = True,
        use_pc: bool = True,
        use_plddt: bool = False,
        n_classes: int = 3,
    ):
        super().__init__()
        self.use_esm2, self.use_pc, self.use_plddt = use_esm2, use_pc, use_plddt
        in_dim = (esm2_dim if use_esm2 else 0) + (pc_dim if use_pc else 0) + (1 if use_plddt else 0)
        self.proj = nn.Sequential(nn.Linear(in_dim, hidden_dim), nn.SiLU(), nn.Dropout(dropout))
        self.layers = nn.ModuleList(
            [EGNNLayer(hidden_dim, edge_dim, update_coords) for _ in range(n_layers)]
        )
        self.pool = {"mean": global_mean_pool, "max": global_max_pool}.get(pooling)
        if self.pool is None:
            self.pool = AttentionPool(hidden_dim)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, n_classes),
        )

    def forward(self, data):
        blocks = []
        if self.use_esm2:
            blocks.append(data.x_esm2)
        if self.use_pc:
            blocks.append(data.x_pc)
        if self.use_plddt:
            blocks.append(data.plddt)
        h = self.proj(torch.cat(blocks, dim=-1))
        pos = data.pos
        for layer in self.layers:
            h, pos = layer(h, pos, data.edge_index, data.edge_attr)
        g = self.pool(h, data.batch)
        return self.head(g)
