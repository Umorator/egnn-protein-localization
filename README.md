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
All numbers are test-set results on the cluster-aware splits (mean ± std
over seeds 42/7/123 where applicable). Full per-run data: `results/all_runs.csv`,
tracked experiment: `mlruns/` (MLflow).

### Classical baselines (identical splits)

| Model | Features | Test acc | Test macro-F1 |
|---|---|---|---|
| Random Forest | manual 40 + RCC 26 | 0.816 | 0.810 |
| Gradient Boosting | manual 40 + RCC 26 | 0.814 | 0.809 |
| Random Forest | manual 40 | 0.811 | 0.806 |
| Gradient Boosting | manual 40 | 0.800 | 0.795 |
| Random Forest | RCC 26 only | 0.676 | 0.666 |
| Gradient Boosting | RCC 26 only | 0.678 | 0.675 |
| Random Forest | **ESM-2 pooled (320)** | 0.849 | 0.845 |
| Gradient Boosting | ESM-2 pooled (320) | 0.832 | 0.827 |
| Random Forest | ESM-2 pooled + physchem | 0.843 | 0.838 |
| Gradient Boosting | ESM-2 pooled + physchem | 0.841 | 0.834 |

### EGNN ablations (radius 8 Å graphs, mean pooling, 3 seeds)

| Ablation | Input | Test acc | Test macro-F1 |
|---|---|---|---|
| A | ESM-2 (MLP, no message passing) | 0.869 ± 0.009 | 0.865 ± 0.008 |
| B | ESM-2 + physicochemical (MLP) | 0.858 ± 0.007 | 0.853 ± 0.006 |
| C | B + EGNN geometry | 0.859 ± 0.019 | 0.854 ± 0.022 |
| D | C + pLDDT | 0.860 ± 0.012 | 0.855 ± 0.012 |

### Graph construction (ablation C, 3 seeds)

| Variant | Test acc |
|---|---|
| radius 10 Å | 0.861 ± 0.009 |
| radius 8 Å | 0.859 ± 0.019 |
| kNN k=10 | 0.850 ± 0.004 |

### Architecture variants (ablation C, radius 8 Å)

| Variant | Seeds | Test acc |
|---|---|---|
| pooling: attention | 3 | 0.895 ± 0.005 |
| pooling: max | 3 | 0.880 ± 0.017 |
| pooling: mean (default) | 3 | 0.859 ± 0.019 |
| ablation A + attention pooling | 3 | 0.887 ± 0.008 |
| ablation B + attention pooling | 3 | 0.886 ± 0.009 |
| layers: 6 | 1 | 0.873 |
| layers: 2 | 1 | 0.854 |
| hidden dim: 64 | 1 | 0.854 |
| hidden dim: 256 | 1 | 0.803 (overfits) |
| learnable coordinate updates | 1 | 0.851 (no gain over fixed) |

### What we conclude

1. **Learned representations beat engineered descriptors — regardless of
   classifier.** Holding the classifier fixed (Random Forest), swapping
   engineered descriptors for mean-pooled ESM-2 features lifts accuracy
   from 0.816 to 0.849. Every neural variant (0.85-0.90) outperforms the
   best classical baseline on identical, homology-aware splits. The gain
   decomposes as: features 0.816 → 0.849 (same RF), model class
   0.849 → 0.869 (MLP) → 0.895 (EGNN + attention pooling).
2. **Explicit 3D geometry adds no significant gain on this task.**
   Adding EGNN message passing on top of ESM-2+physicochemical features
   (B → C) changes accuracy by ~0.001 with mean pooling (0.858 → 0.859)
   and by ~0.009 with attention pooling (0.886 → 0.895) — within seed
   noise. pLDDT (D) is neutral. Geometric inductive bias does not replace
   what the protein language model already encodes. We report this
   negative result deliberately: we do not claim the EGNN is better,
   because the data does not support that claim.
3. **Pooling matters more than geometry.** Switching from mean to
   attention pooling lifts the ESM-2 MLP from 0.869 to 0.887 and the full
   EGNN from 0.859 to 0.895 — the largest single gain in the study, and
   it is orthogonal to the geometric layers.
4. **The model rediscovers known biology.** Gradient×Input attribution on
   correctly classified secreted proteins concentrates on the N-terminal
   ~30 residues: 61% of the top-20 attributed residues lie in the signal
   peptide region vs 13% expected by chance — the classifier has learned
   the signal peptide without ever being told about it.

![Attribution on structure](results/figures/attribution_structure.png)

![Training curves](results/figures/training_curves.png)

![Confusion matrices](results/figures/confusion_matrices.png)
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
