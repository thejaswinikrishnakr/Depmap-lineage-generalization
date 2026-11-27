"""Load the raw DepMap files, match them on ModelID and cache aligned matrices.

This is the *split-independent* preprocessing only:
  - keep the default omics entry per model (expression, mutations)
  - keep cell lines that have both CRISPR and expression data
  - binarise the damaging-mutation matrix (>0 -> 1)
  - attach lineage metadata (OncotreeLineage)
  - store everything as float32 / int8 Parquet with identical row order

Anything fitted on data values (feature/target selection, imputation, scaling)
is deliberately NOT done here: it must be fitted inside each training split
(see src/preprocess.py) to avoid leakage.

Usage:
    python -m src.data                       # data/raw -> data/processed
    python -m src.data --raw DIR --out DIR
Downstream code should call `load_processed()`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
DEFAULT_RAW = REPO / "data" / "raw"
DEFAULT_OUT = REPO / "data" / "processed"

# DepMap Public 26Q3 file names (keep in sync with README.md).
RAW_FILES = {
    "crispr": "CRISPRGeneEffect.csv",
    "expression": "OmicsExpressionTPMLogp1HumanProteinCodingGenes.csv",
    "mutation": "OmicsSomaticMutationsMatrixDamaging.csv",
    "model": "Model.csv",
}
# Per-row metadata columns in the long-format omics files.
OMICS_META_COLS = ["SequencingID", "ModelConditionID", "ModelID",
                   "IsDefaultEntryForMC", "IsDefaultEntryForModel"]
LINEAGE_COL = "OncotreeLineage"
SAMPLE_COLS = ["CellLineName", LINEAGE_COL, "OncotreePrimaryDisease", "OncotreeSubtype"]
MIN_LINEAGE_SIZE = 20  # lineages with >= this many matched lines are LOLO test lineages

_GENE_RE = re.compile(r"^(?P<symbol>.+) \((?P<entrez>\d+|Unknown)\)$")


# --------------------------------------------------------------------------- helpers
def parse_gene_label(label: str) -> tuple[str, int | None]:
    """'KRAS (3845)' -> ('KRAS', 3845); 'X (Unknown)' -> ('X', None); other -> (label, None)."""
    m = _GENE_RE.match(label)
    if m is None:
        return label, None
    return m["symbol"], (None if m["entrez"] == "Unknown" else int(m["entrez"]))


def gene_table(columns) -> pd.DataFrame:
    """Data frame of column label, symbol and Entrez ID for a matrix's gene columns."""
    parsed = [parse_gene_label(c) for c in columns]
    return pd.DataFrame({"label": list(columns),
                         "symbol": [p[0] for p in parsed],
                         "entrez": pd.array([p[1] for p in parsed], dtype="Int64")})


def find_gene(columns, symbol: str) -> str | None:
    """Return the column label for a gene symbol (e.g. 'KRAS'), or None."""
    for c in columns:
        if parse_gene_label(c)[0] == symbol:
            return c
    return None


def _md5(path: Path, chunk: int = 1 << 24) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def _log(msg: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


# --------------------------------------------------------------------------- loaders
def load_crispr(path: Path) -> pd.DataFrame:
    """CRISPR gene effect: rows = ModelID, columns = 'SYMBOL (Entrez)', float32 (NaN kept)."""
    df = pd.read_csv(path, index_col=0)
    df.index.name = "ModelID"
    if df.index.duplicated().any():
        raise ValueError(f"{path.name}: duplicated ModelIDs")
    return df.astype(np.float32)


def load_omics_long(path: Path) -> pd.DataFrame:
    """Long-format omics file -> one row per model (IsDefaultEntryForModel == 'Yes')."""
    df = pd.read_csv(path, index_col=0)
    missing = [c for c in OMICS_META_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"{path.name}: missing metadata columns {missing}")
    df = df[df["IsDefaultEntryForModel"] == "Yes"]
    if df["ModelID"].duplicated().any():
        raise ValueError(f"{path.name}: >1 default entry for some ModelIDs")
    df = df.set_index("ModelID").drop(columns=[c for c in OMICS_META_COLS if c != "ModelID"])
    return df


def load_model(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, usecols=["ModelID", *SAMPLE_COLS]).set_index("ModelID")
    if df.index.duplicated().any():
        raise ValueError(f"{path.name}: duplicated ModelIDs")
    return df


# --------------------------------------------------------------------------- pipeline
def build(raw_dir: Path) -> tuple[dict[str, pd.DataFrame], dict]:
    """Load + match everything. Returns (tables, summary)."""
    raw_dir = Path(raw_dir)
    paths = {k: raw_dir / v for k, v in RAW_FILES.items()}
    for k, p in paths.items():
        if not p.exists():
            raise FileNotFoundError(f"{k}: expected {p}")

    _log("loading CRISPR");     crispr = load_crispr(paths["crispr"])
    _log("loading expression"); expr = load_omics_long(paths["expression"]).astype(np.float32)
    _log("loading mutations");  mut_raw = load_omics_long(paths["mutation"])
    _log("loading model metadata"); model = load_model(paths["model"])

    n_raw = {"crispr": len(crispr), "expression": len(expr), "mutation": len(mut_raw),
             "model": len(model)}

    # Binarise damaging mutations (raw values are counts, e.g. 0/1/2).
    mut_values = pd.Series(mut_raw.to_numpy().ravel()).value_counts(dropna=False)
    mut = (mut_raw.fillna(0) > 0).astype(np.int8)

    # Match: lines with both CRISPR and expression.
    lines = crispr.index.intersection(expr.index).sort_values()
    no_meta = lines.difference(model.index)
    if len(no_meta):
        raise ValueError(f"{len(no_meta)} matched lines missing from {RAW_FILES['model']}: "
                         f"{list(no_meta[:5])}")
    no_mut = lines.difference(mut.index)
    if len(no_mut):
        # The expr+mut variant must use the same samples as expr; fail loudly.
        raise ValueError(f"{len(no_mut)} matched lines have no mutation data: {list(no_mut[:5])}")

    crispr, expr, mut = crispr.loc[lines], expr.loc[lines], mut.loc[lines]
    samples = model.loc[lines].copy()
    n_no_lineage = int(samples[LINEAGE_COL].isna().sum())
    samples[LINEAGE_COL] = samples[LINEAGE_COL].fillna("Unknown")

    counts = samples[LINEAGE_COL].value_counts()
    eligible = sorted(counts[counts >= MIN_LINEAGE_SIZE].index)
    samples["lolo_eligible"] = samples[LINEAGE_COL].isin(eligible)

    unparsed = {name: [c for c in df.columns if parse_gene_label(c)[1] is None]
                for name, df in [("crispr", crispr), ("expression", expr), ("mutation", mut)]}

    summary = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "raw_files": {k: {"name": p.name, "bytes": p.stat().st_size, "md5": _md5(p)}
                      for k, p in paths.items()},
        "n_lines_raw_default_entries": {k: int(v) for k, v in n_raw.items()},
        "n_matched_lines": int(len(lines)),
        "shapes": {"crispr": list(crispr.shape), "expression": list(expr.shape),
                   "mutation": list(mut.shape)},
        "crispr_missing_fraction": float(crispr.isna().to_numpy().mean()),
        "crispr_genes_all_missing": int(crispr.isna().all().sum()),
        "crispr_lines_with_any_missing": int(crispr.isna().any(axis=1).sum()),
        "expression_missing_fraction": float(expr.isna().to_numpy().mean()),
        "mutation_raw_value_counts": {str(k): int(v) for k, v in mut_values.items()},
        "mutation_genes_mutated_in_any_matched_line": int((mut.sum() > 0).sum()),
        "lines_without_lineage": n_no_lineage,
        "lineage_col": LINEAGE_COL,
        "n_lineages": int(len(counts)),
        "min_lineage_size": MIN_LINEAGE_SIZE,
        "lolo_lineages": eligible,
        "n_lolo_lineages": len(eligible),
        "n_lines_in_lolo_lineages": int(samples["lolo_eligible"].sum()),
        "lineage_counts": {k: int(v) for k, v in counts.items()},
        "gene_labels_without_entrez": {k: len(v) for k, v in unparsed.items()},
    }
    tables = {"crispr": crispr, "expression": expr, "mutation": mut, "samples": samples}
    return tables, summary


def save(tables: dict[str, pd.DataFrame], summary: dict, out_dir: Path) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        df.to_parquet(out_dir / f"{name}.parquet")
        _log(f"wrote {name}.parquet {df.shape}")
    lc = pd.Series(summary["lineage_counts"], name="n_lines").rename_axis(LINEAGE_COL).to_frame()
    lc["lolo_eligible"] = lc["n_lines"] >= MIN_LINEAGE_SIZE
    lc.to_csv(out_dir / "lineage_counts.csv")
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    _log(f"wrote summary.json, lineage_counts.csv -> {out_dir}")


def load_processed(out_dir: Path = DEFAULT_OUT) -> dict[str, pd.DataFrame]:
    """Load the cached matrices. All share the same row index (ModelID, sorted)."""
    out_dir = Path(out_dir)
    tables = {n: pd.read_parquet(out_dir / f"{n}.parquet")
              for n in ["crispr", "expression", "mutation", "samples"]}
    idx = tables["samples"].index
    for n, df in tables.items():
        if not df.index.equals(idx):
            raise ValueError(f"{n}.parquet row order differs from samples.parquet")
    return tables


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--raw", type=Path, default=DEFAULT_RAW)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args(argv)

    tables, summary = build(args.raw)
    save(tables, summary, args.out)
    s = summary
    print(f"\nmatched lines: {s['n_matched_lines']} | lineages: {s['n_lineages']} "
          f"| LOLO lineages (>= {MIN_LINEAGE_SIZE}): {s['n_lolo_lineages']} "
          f"({s['n_lines_in_lolo_lineages']} lines)")
    print(f"crispr {s['shapes']['crispr']} (missing {s['crispr_missing_fraction']:.4f}) | "
          f"expression {s['shapes']['expression']} | mutation {s['shapes']['mutation']}")


if __name__ == "__main__":
    sys.exit(main())
