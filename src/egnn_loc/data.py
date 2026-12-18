"""Dataset preparation.

Builds one unified table from the outputs of the companion project
(3D-protein-feature-extractor): UniProtKB-reviewed proteomes labeled by
curated subcellular-location annotations, each mapped to an AlphaFold DB
structure cached as PDB (C-alpha coordinates + pLDDT in B-factors).

Nothing here re-derives labels or structures; this module only joins the
existing artifacts and validates the sequence/structure correspondence.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

log = logging.getLogger(__name__)

CLASSES = ["secreted", "membrane", "cytoplasmic"]


def parse_fasta(path: str | Path) -> dict[str, str]:
    """Parse a UniProt FASTA file into {accession: sequence}."""
    seqs: dict[str, list[str]] = {}
    acc: str | None = None
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if line.startswith(">"):
                # header: >sp|ACCESSION|ID description
                acc = line[1:].split("|")[1] if "|" in line else line[1:].split()[0]
                seqs[acc] = []
            elif line:
                seqs[acc].append(line)
    return {a: "".join(parts) for a, parts in seqs.items()}


def build_dataset_table(project1_root: str | Path, hosts: list[str]) -> pd.DataFrame:
    """Join survey CSVs (labels + status) with FASTA sequences and PDB paths.

    Returns a DataFrame with one row per labeled protein that has all three
    artifacts: curated label, sequence, and structure file.
    """
    root = Path(project1_root)
    rows = []
    for host in hosts:
        survey = pd.read_csv(root / "results_survey" / f"survey_{host}.csv")
        survey = survey[survey["status"] == "ok"]
        seqs = parse_fasta(root / "data" / f"{host}.fasta")
        n_missing_seq = 0
        for rec in survey.itertuples():
            acc = rec.accession
            seq = seqs.get(acc)
            pdb = root / "results_survey" / "structures" / f"{acc}.pdb"
            if seq is None:
                n_missing_seq += 1
                continue
            if not pdb.exists():
                n_missing_seq += 1
                continue
            rows.append(
                dict(
                    accession=acc,
                    protein_id=rec.protein_id,
                    host=host,
                    localization=rec.localization,
                    sequence=seq,
                    length=len(seq),
                    pdb_path=str(pdb),
                )
            )
        if n_missing_seq:
            log.warning("%s: skipped %d proteins missing sequence or structure", host, n_missing_seq)
    df = pd.DataFrame(rows)
    df["label"] = df["localization"].map({c: i for i, c in enumerate(CLASSES)})
    assert df["label"].notna().all(), "unexpected localization value"
    return df.reset_index(drop=True)


def deduplicate_sequences(df: pd.DataFrame) -> pd.DataFrame:
    """Drop exact duplicate sequences, keeping the first occurrence.

    Exact duplicates would otherwise guarantee train/test leakage.
    """
    before = len(df)
    df = df.drop_duplicates(subset="sequence", keep="first").reset_index(drop=True)
    log.info("deduplication: %d -> %d proteins", before, len(df))
    return df
