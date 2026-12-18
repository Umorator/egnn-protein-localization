# EGNN for Protein Subcellular Localization

Can **geometric deep learning** beat carefully engineered 3D descriptors at
predicting where a protein lives in the cell?

This project benchmarks an **E(n)-Equivariant Graph Neural Network (EGNN)**
against classical machine-learning baselines (Gradient Boosting, Random
Forest, MLP) on **protein subcellular localization classification**
(secreted / membrane / cytoplasmic), using the dataset, labels, and
evaluation protocol of the companion project
[3D-protein-feature-extractor](https://github.com/Umorator/3D-protein-feature-extractor).

## Scientific motivation

Subcellular localization is fundamentally a structural problem: signal
peptides, transmembrane helices and surface properties are all 3D
phenomena. The companion project showed that hand-crafted 3D descriptors
(surface hydrophobicity, SASA, contact order, ...) plus ESM-IF1 embeddings
reach ~0.83 accuracy. The open question this project answers: **can an
equivariant GNN learn these geometric regularities directly from residue
graphs, and does it outperform the engineered features?**

## Dataset

- **2,499 proteins** (after exact-deduplication) from three reviewed
  UniProtKB/Swiss-Prot proteomes: *Bacillus subtilis* 168, *Escherichia
  coli* K12, *Saccharomyces cerevisiae* S288c.
- **Labels** come from curated UniProtKB subcellular-location annotations
  (ECO-coded evidence), three mutually exclusive classes
  (single-label 3-class problem).
- **Structures**: AlphaFold DB models (Cα coordinates + pLDDT).
- **Leakage control**: exact duplicates removed; sequences clustered with
  a CD-HIT-like k-mer containment criterion (k=3, ≥0.4 containment ≈ ≥30%
  identity) and **whole clusters assigned to one split** — no
  near-identical sequence can appear in both train and test.
  Splits: 1,766 train / 363 val / 370 test, class-balanced.

## Methods

### Residue graphs

Each protein is a graph: nodes = residues, edges = spatial neighbors.

| Node feature block | Dim | Source |
|---|---|---|
| ESM-2 per-residue embeddings (`esm2_t6_8M_UR50D`, final layer) | 320 | sequence |
| Physicochemical descriptors (hydrophobicity, MW, charge, polarity, side-chain pKa, aromaticity, H-bond donors/acceptors) | 8 | sequence |
| pLDDT confidence (ablation D only) | 1 | structure |

Long proteins (>1022 aa) are embedded in overlapping windows with averaged
overlaps — no silent truncation. Physicochemical features are standardized
with **training-split statistics only**.

| Edge construction | Variants |
|---|---|
| Radius graph | 8 Å, 10 Å |
| k-nearest neighbors | k = 10 |
| + sequential backbone edges (i, i+1) in all variants | |

Edges are symmetrized, self-loop- and duplicate-free; edge features are
16 radial-basis distance encodings + normalized sequence separation.

### EGNN

Implementation of Satorras et al. (2021) in PyTorch Geometric:
input projection → N EGNN message-passing layers → pooling
(mean / max / attention) → MLP head. Messages depend on coordinates only
through **squared distances** (E(n)-invariant); coordinate updates are
optional and disabled by default (AlphaFold coordinates kept fixed).
Absolute coordinates are never used as node features. Invariance to
rotation, translation and node permutation is verified by unit tests
(`tests/test_egnn.py`).

### Baselines

1. **Gradient Boosting** on engineered 3D descriptors (manual 40 + RCC 26)
   — the published classifier of the companion project, retrained on the
   identical clustered splits.
2. **Random Forest** on the same descriptors.
3. **MLP** on ESM-2 + physicochemical features (EGNN with 0 message-passing
   layers = ablation B).

## Results

<!-- RESULTS-START -->
*(populated by `scripts/aggregate_results.py` after the benchmark runs)*
<!-- RESULTS-END -->

## Reproduce

```bash
pip install -e ".[dev]"

# 1. dataset table + clustered splits (needs the companion project locally)
python scripts/prepare_dataset.py

# 2. node features: ESM-2 per-residue embeddings (cached, resumable)
python scripts/extract_esm2.py

# 3. graph construction + validation
python scripts/build_graphs.py
python scripts/validate_graphs.py

# 4. baselines and EGNN benchmark (MLflow tracking, local file store)
python scripts/run_baselines.py
python scripts/run_benchmark.py
mlflow ui   # browse all runs

# 5. tables + figures
python scripts/aggregate_results.py

# 6. residue attribution (ChimeraX .defattr + profiles)
python scripts/attribution.py --ckpt results/egnn/egnn_radius8_C_s42.pt --top-secreted 5

# 7. inference on a new protein
python scripts/predict.py --ckpt results/egnn/egnn_radius8_C_s42.pt --accession P0A6M8
```

All experiments are configured in `configs/default.yaml` (graph variants,
model size, seeds 42/7/123, training hyperparameters) and tracked with
MLflow; every run stores its full config, metrics JSON and checkpoint.

## Project layout

```
src/egnn_loc/
  data.py          # join labels, sequences, structures from companion project
  clustering.py    # sequence-identity clustering + cluster-aware splits
  esm2.py          # per-residue ESM-2 extraction (windowed, cached)
  node_features.py # 8 physicochemical scales per residue
  graphs.py        # PDB parsing, radius/kNN graphs, RBF edge features
  models.py        # EGNN layers + classifier (mean/max/attention pooling)
  training.py      # dataset, training loop, full metric suite
scripts/           # one CLI entry point per pipeline stage
tests/             # equivariance + architecture tests
```

## Limitations

- AlphaFold structures are predictions; pLDDT-weighted learning is left to
  future work (pLDDT currently only used in ablation D).
- The k-mer clustering approximates CD-HIT; exact identity thresholds would
  require MMseqs2 (not Windows-native).
- Three proteomes, three classes — conclusions may not transfer to other
  compartments or organisms.
- Trained on CPU; hyperparameter search is deliberately small.
