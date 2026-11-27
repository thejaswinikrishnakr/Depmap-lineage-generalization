"""Tests for src/preprocess.py: correctness + no leakage from non-training lines."""
import numpy as np
import pandas as pd
import pytest

from src.preprocess import Preprocessor, PreprocessConfig

LINEAGES = ["Lung"] * 30 + ["Skin"] * 30 + ["Bone"] * 20


def _tables(seed=0, n_expr=60, n_crispr=40, n_mut=30):
    rng = np.random.default_rng(seed)
    n = len(LINEAGES)
    ids = [f"ACH-{i:04d}" for i in range(n)]
    expr = pd.DataFrame(rng.gamma(2.0, 1.5, size=(n, n_expr)) * rng.uniform(0.1, 2, n_expr),
                        index=ids, columns=[f"E{j} ({j})" for j in range(n_expr)],
                        dtype=np.float32)
    expr.iloc[:, 0] = np.float32(0.01)                       # not expressed
    expr.iloc[3, 5] = np.nan                     # needs imputation
    crispr = pd.DataFrame(rng.normal(0, rng.uniform(0.05, 0.6, n_crispr), size=(n, n_crispr)),
                          index=ids, columns=[f"C{j} ({j})" for j in range(n_crispr)],
                          dtype=np.float32)
    crispr.iloc[:, 0] = (-2.0 + rng.normal(0, 1.0, n)).astype(np.float32)   # common essential, high SD
    crispr.iloc[:40, 1] = np.nan                        # mostly unobserved, high SD
    crispr.iloc[40:, 1] = rng.normal(0, 3.0, n - 40).astype(np.float32)
    crispr.iloc[7, 2] = np.nan                          # one missing -> mask
    mut = pd.DataFrame((rng.random((n, n_mut)) < np.linspace(0.02, 0.5, n_mut)).astype(np.int8),
                       index=ids, columns=[f"M{j} ({j})" for j in range(n_mut)])
    samples = pd.DataFrame({"OncotreeLineage": LINEAGES}, index=pd.Index(ids, name="ModelID"))
    return {"expression": expr, "crispr": crispr, "mutation": mut, "samples": samples}


CFG = dict(n_features=20, n_targets=10, use_mutations=True, min_mutated_lines=10)


def _assert_same_state(a, b):
    sa, sb = a.state(), b.state()
    assert sa.keys() == sb.keys()
    for k in sa:
        if isinstance(sa[k], list):
            assert sa[k] == sb[k], k
        else:
            np.testing.assert_array_equal(sa[k], sb[k], err_msg=k)


def _scramble(tables, rows, seed=99):
    """Overwrite `rows` with wild values in every matrix (simulates a different test set)."""
    rng = np.random.default_rng(seed)
    t = {k: v.copy() for k, v in tables.items()}
    for k in ["expression", "crispr"]:
        t[k].loc[rows] = rng.normal(5, 20, size=(len(rows), t[k].shape[1])).astype(t[k].dtypes.iloc[0])
    t["mutation"].loc[rows] = 1
    return t


def test_shapes_and_standardisation():
    t = _tables()
    train = t["samples"].index[:60]
    pre = Preprocessor(PreprocessConfig(**CFG)).fit(t, train)
    d = pre.transform(t, train)
    assert d.X.dtype == np.float32 and d.Y.dtype == np.float32 and d.M.dtype == bool
    assert d.n_expr_features == 20
    assert d.X.shape == (60, 20 + len(pre.mut_genes_))
    assert len(d.target_names) == 10 and d.Y.shape == (60, 10)
    np.testing.assert_allclose(d.X[:, :20].mean(0), 0, atol=1e-5)
    np.testing.assert_allclose(d.X[:, :20].std(0), 1, atol=1e-4)
    assert not np.isnan(d.X).any()
    assert set(np.unique(d.X[:, 20:])) <= {0.0, 1.0}      # mutations unscaled by default


def test_expressed_filter_and_imputation():
    t = _tables()
    pre = Preprocessor(PreprocessConfig(**CFG)).fit(t, t["samples"].index)
    assert "E0 (0)" not in pre.expr_genes_


def test_target_selection_rules():
    t = _tables()
    pre = Preprocessor(PreprocessConfig(**CFG)).fit(t, t["samples"].index)
    assert "C0 (0)" not in pre.target_genes_          # common essential
    assert "C1 (1)" not in pre.target_genes_          # observed in < 90% of lines
    assert pre.target_stats_["n_common_essential"] >= 1
    assert pre.target_stats_["n_low_observed"] >= 1


def test_mask_matches_missing():
    t = _tables()
    ids = t["samples"].index
    pre = Preprocessor(PreprocessConfig(**CFG, fixed_targets=["C2 (2)", "C3 (3)"])).fit(t, ids)
    d = pre.transform(t, ids)
    assert not d.M[7, 0] and d.Y[7, 0] == 0.0
    assert d.M.sum() == d.M.size - 1


def test_mutation_filter_counts_train_only():
    t = _tables()
    train = t["samples"].index[:60]
    pre = Preprocessor(PreprocessConfig(**CFG)).fit(t, train)
    counts = t["mutation"].loc[train].sum()
    assert pre.mut_genes_ == sorted(counts.index[counts >= 10])


def test_no_leakage_random_split():
    t = _tables()
    ids = t["samples"].index
    train, held = ids[::2], ids[1::2]
    a = Preprocessor(PreprocessConfig(**CFG)).fit(t, train)
    b = Preprocessor(PreprocessConfig(**CFG)).fit(_scramble(t, held), train)
    _assert_same_state(a, b)
    # transform of training rows is unaffected too
    np.testing.assert_array_equal(a.transform(t, train).X, b.transform(_scramble(t, held), train).X)


@pytest.mark.parametrize("lineage", ["Lung", "Skin", "Bone"])
def test_no_leakage_lolo(lineage):
    t = _tables()
    s = t["samples"]
    held = s.index[s["OncotreeLineage"] == lineage]
    train = s.index[s["OncotreeLineage"] != lineage]
    a = Preprocessor(PreprocessConfig(**CFG)).fit(t, train)
    b = Preprocessor(PreprocessConfig(**CFG)).fit(_scramble(t, held), train)
    _assert_same_state(a, b)
    assert a.transform(t, held).X.shape[0] == len(held)


def test_fit_differs_when_train_differs():
    """Sanity check that the leakage tests are not vacuous."""
    t = _tables()
    ids = t["samples"].index
    a = Preprocessor(PreprocessConfig(**CFG)).fit(t, ids[:40])
    b = Preprocessor(PreprocessConfig(**CFG)).fit(t, ids[40:])
    assert not np.array_equal(a.state()["expr_mean"], b.state()["expr_mean"]) \
        or a.expr_genes_ != b.expr_genes_


def test_config_rejects_unknown_keys():
    with pytest.raises(ValueError):
        PreprocessConfig.from_dict({"n_feature": 10})
