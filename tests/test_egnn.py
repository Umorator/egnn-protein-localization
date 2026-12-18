"""EGNN correctness: E(n) invariance of predictions, permutation invariance."""

import torch
from torch_geometric.data import Data

from egnn_loc.models import EGNNClassifier


def make_graph(n=12, seed=0):
    g = torch.Generator().manual_seed(seed)
    pos = torch.randn(n, 3, generator=g) * 5
    # ring graph, symmetrized
    ei = torch.tensor([[i, (i + 1) % n] for i in range(n)]).t()
    ei = torch.cat([ei, ei.flip(0)], dim=1)
    return Data(
        pos=pos,
        x_esm2=torch.randn(n, 320, generator=g),
        x_pc=torch.randn(n, 8, generator=g),
        plddt=torch.rand(n, 1, generator=g),
        edge_index=ei,
        edge_attr=torch.randn(ei.shape[1], 17, generator=g),
        batch=torch.zeros(n, dtype=torch.long),
    )


def random_rotation(seed=1):
    q = torch.randn(3, 3, generator=torch.Generator().manual_seed(seed))
    q, _ = torch.linalg.qr(q)
    return q


def test_rotation_translation_invariance():
    torch.manual_seed(0)
    model = EGNNClassifier(hidden_dim=32, n_layers=2).eval()
    d = make_graph()
    with torch.no_grad():
        out1 = model(d)
        d2 = d.clone()
        d2.pos = d.pos @ random_rotation() + torch.tensor([10.0, -5.0, 3.0])
        out2 = model(d2)
    assert torch.allclose(out1, out2, atol=1e-4), (out1 - out2).abs().max()


def test_permutation_invariance():
    torch.manual_seed(0)
    model = EGNNClassifier(hidden_dim=32, n_layers=2).eval()
    d = make_graph()
    perm = torch.randperm(d.pos.shape[0], generator=torch.Generator().manual_seed(3))
    with torch.no_grad():
        out1 = model(d)
        d2 = d.clone()
        d2.pos, d2.x_esm2, d2.x_pc, d2.plddt = (
            d.pos[perm], d.x_esm2[perm], d.x_pc[perm], d.plddt[perm])
        inv = torch.empty_like(perm)
        inv[perm] = torch.arange(len(perm))
        ei = inv[d.edge_index]
        # keep edge order canonical by sorting on (src, dst)
        order = (ei[0] * len(perm) + ei[1]).argsort()
        d2.edge_index = ei[:, order]
        d2.edge_attr = d.edge_attr[order]
        out2 = model(d2)
    assert torch.allclose(out1, out2, atol=1e-4), (out1 - out2).abs().max()


def test_ablation_blocks():
    for kw in [dict(use_pc=False), dict(use_plddt=True), dict(use_esm2=False, use_pc=True)]:
        model = EGNNClassifier(hidden_dim=32, n_layers=2, **kw).eval()
        with torch.no_grad():
            out = model(make_graph())
        assert out.shape == (1, 3)


def test_mlp_ablation_zero_layers():
    model = EGNNClassifier(hidden_dim=32, n_layers=0).eval()
    with torch.no_grad():
        out = model(make_graph())
    assert out.shape == (1, 3)
