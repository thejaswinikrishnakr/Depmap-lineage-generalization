"""Tests for src/data.py on tiny synthetic DepMap-shaped files."""
import numpy as np
import pandas as pd
import pytest

from src import data


def _write_raw(tmp_path):
    genes = ["KRAS (3845)", "BRAF (673)", "TP53 (7157)"]
    # CRISPR: lines A-D (D has no expression), one NaN
    crispr = pd.DataFrame(np.random.default_rng(0).normal(size=(4, 3)),
                          index=["ACH-A", "ACH-B", "ACH-C", "ACH-D"], columns=genes)
    crispr.iloc[0, 1] = np.nan
    crispr.to_csv(tmp_path / data.RAW_FILES["crispr"])

    def long(rows):
        df = pd.DataFrame(rows, columns=["ModelID", "IsDefaultEntryForModel", *genes])
        df.insert(0, "SequencingID", [f"S{i}" for i in range(len(df))])
        df.insert(1, "ModelConditionID", "MC")
        df.insert(3, "IsDefaultEntryForMC", "Yes")
        df.index = range(len(df))  # real files: unnamed row index, then SequencingID column
        return df

    # expression: A, B, C default; B also has a non-default row; E not in CRISPR
    long([["ACH-A", "Yes", 1, 2, 3], ["ACH-B", "Yes", 4, 5, 6], ["ACH-B", "No", 9, 9, 9],
          ["ACH-C", "Yes", 7, 8, 9], ["ACH-E", "Yes", 0, 0, 0]]
         ).to_csv(tmp_path / data.RAW_FILES["expression"])
    long([["ACH-A", "Yes", 0, 2, 1], ["ACH-B", "Yes", 1, 0, 0], ["ACH-C", "Yes", 0, 0, 0]]
         ).to_csv(tmp_path / data.RAW_FILES["mutation"])
    pd.DataFrame({"ModelID": ["ACH-A", "ACH-B", "ACH-C", "ACH-D"],
                  "CellLineName": list("abcd"),
                  "OncotreeLineage": ["Lung", "Lung", None, "Skin"],
                  "OncotreePrimaryDisease": "x", "OncotreeSubtype": "y"}
                 ).to_csv(tmp_path / data.RAW_FILES["model"], index=False)


def test_build_and_roundtrip(tmp_path):
    _write_raw(tmp_path)
    tables, summary = data.build(tmp_path)
    s = tables["samples"]
    assert list(s.index) == ["ACH-A", "ACH-B", "ACH-C"]          # CRISPR ∩ expr, sorted
    for name in ["crispr", "expression", "mutation"]:
        assert tables[name].index.equals(s.index)
    assert tables["crispr"].dtypes.eq(np.float32).all()
    assert tables["expression"].dtypes.eq(np.float32).all()
    assert tables["crispr"].isna().sum().sum() == 1                # NaNs kept, not imputed
    assert tables["expression"].loc["ACH-B"].tolist() == [4, 5, 6]  # default entry used
    mut = tables["mutation"]
    assert mut.dtypes.eq(np.int8).all() and set(np.unique(mut)) <= {0, 1}
    assert mut.loc["ACH-A"].tolist() == [0, 1, 1]                  # 2 -> 1
    assert s.loc["ACH-C", data.LINEAGE_COL] == "Unknown"
    assert summary["lines_without_lineage"] == 1

    data.save(tables, summary, tmp_path / "out")
    loaded = data.load_processed(tmp_path / "out")
    pd.testing.assert_frame_equal(loaded["crispr"], tables["crispr"])
    pd.testing.assert_frame_equal(loaded["mutation"], tables["mutation"])


def test_parse_gene_label():
    assert data.parse_gene_label("KRAS (3845)") == ("KRAS", 3845)
    assert data.parse_gene_label("HLA-A (3105)") == ("HLA-A", 3105)
    assert data.parse_gene_label("LINC00970 (Unknown)") == ("LINC00970", None)
    assert data.parse_gene_label("weird") == ("weird", None)
    assert data.find_gene(["KRAS (3845)", "BRAF (673)"], "BRAF") == "BRAF (673)"


def test_missing_mutation_fails(tmp_path):
    _write_raw(tmp_path)
    p = tmp_path / data.RAW_FILES["mutation"]
    m = pd.read_csv(p, index_col=0)
    m[m["ModelID"] != "ACH-C"].to_csv(p)
    with pytest.raises(ValueError, match="no mutation data"):
        data.build(tmp_path)
