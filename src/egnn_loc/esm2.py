"""Per-residue ESM-2 embedding extraction (esm2_t6_8M_UR50D).

Design decisions (documented per project spec):
- Per-residue representations from the final layer are kept, not pooled.
- Proteins longer than the 1022-residue context are processed in
  overlapping windows and the overlapping positions are averaged --
  no protein is silently truncated.
- BOS/EOS special tokens are stripped so embedding row i corresponds to
  sequence position i (0-based), which is also the structural residue
  index used by the graph builder (AlphaFold DB models contain every
  residue of the UniProt sequence).
- Embeddings are cached as one .npz per protein (float16) and existing
  files are skipped, so reruns are cheap.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import torch

log = logging.getLogger(__name__)


def load_model():
    import esm

    model, alphabet = esm.pretrained.esm2_t6_8M_UR50D()
    model.eval()
    return model, alphabet, 6  # 6 layers -> final layer index 6


def embed_sequence(
    seq: str,
    model,
    batch_converter,
    layer: int = 6,
    max_context: int = 1022,
    overlap: int = 128,
) -> np.ndarray:
    """Return (L, 320) per-residue embeddings for one sequence."""
    L = len(seq)
    if L <= max_context:
        windows = [(0, L)]
    else:
        step = max_context - overlap
        windows = [(s, min(s + max_context, L)) for s in range(0, L, step)]
        # merge the final window if it is tiny
        if len(windows) > 1 and windows[-1][1] - windows[-1][0] < overlap:
            windows[-2] = (windows[-2][0], L)
            windows.pop()

    out = np.zeros((L, model.embed_dim), dtype=np.float32)
    weight = np.zeros(L, dtype=np.float32)
    for s, e in windows:
        _, _, tokens = batch_converter([("p", seq[s:e])])
        with torch.no_grad():
            res = model(tokens, repr_layers=[layer])
        emb = res["representations"][layer][0, 1 : e - s + 1].cpu().numpy()
        out[s:e] += emb
        weight[s:e] += 1
    return out / weight[:, None]


def extract_all(
    df,
    out_dir: str | Path,
    layer: int = 6,
    max_context: int = 1022,
    overlap: int = 128,
) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    todo = [
        (r.accession, r.sequence)
        for r in df.itertuples()
        if not (out_dir / f"{r.accession}.npz").exists()
    ]
    log.info("ESM-2 extraction: %d to compute, %d cached", len(todo), len(df) - len(todo))
    if not todo:
        return
    model, alphabet, final_layer = load_model()
    layer = layer or final_layer
    batch_converter = alphabet.get_batch_converter()
    for i, (acc, seq) in enumerate(todo):
        emb = embed_sequence(seq, model, batch_converter, layer, max_context, overlap)
        np.savez_compressed(out_dir / f"{acc}.npz", emb=emb.astype(np.float16))
        if (i + 1) % 50 == 0:
            log.info("  %d/%d", i + 1, len(todo))
    log.info("ESM-2 extraction done")
