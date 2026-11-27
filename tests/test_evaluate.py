"""Tests for metrics and baselines."""
import numpy as np
import pandas as pd
import pytest
from scipy.stats import pearsonr

from src import evaluate as ev
from src.models.baselines import GlobalMean, LineageMean
from src.preprocess import Dataset


def _ds(Y, M, lineage, ids=None):
    n, m = Y.shape
    return Dataset(X=np.zeros((n, 1), np.float32), Y=np.where(M, Y, 0).astype(np.float32),
                   M=M, ids=pd.Index(ids or [f"L{i}" for i in range(n)]),
                   lineage=np.asarray(lineage), feature_names=["f"],
                   target_names=[f"G{j}" for j in range(m)])


def _long(rng, n_per=10, lineages=("A", "B"), genes=("g1", "g2", "g3")):
    rows = []
    for l in lineages:
        for i in range(n_per):
            for g in genes:
                y = rng.normal()
                rows.append((f"{l}{i}", l, g, y, y + rng.normal(0, 0.5)))
    return pd.DataFrame(rows, columns=["ModelID", "lineage", "gene", "y", "pred"])


def test_pearson_and_mse_match_scipy():
    long = _long(np.random.default_rng(0))
    m = ev.gene_metrics(long).set_index(["lineage", "gene"])
    for (l, g), d in long.groupby(["lineage", "gene"]):
        assert m.loc[(l, g), "pearson"] == pytest.approx(pearsonr(d.y, d.pred)[0], abs=1e-6)
        assert m.loc[(l, g), "mse"] == pytest.approx(((d.y - d.pred) ** 2).mean(), rel=1e-5)
        assert m.loc[(l, g), "n_test"] == len(d)


def test_undefined_r_counted_but_mse_kept():
    long = _long(np.random.default_rng(1))
    long.loc[long.gene == "g1", "pred"] = 0.3              # constant prediction
    long.loc[(long.gene == "g2") & (long.lineage == "A"), "y"] = -1.0   # constant target
    m = ev.gene_metrics(long).set_index(["lineage", "gene"])
    assert m.loc[("A", "g1"), "pearson"] != m.loc[("A", "g1"), "pearson"]   # NaN
    assert not m.loc[("A", "g1"), "r_defined"] and not m.loc[("A", "g2"), "r_defined"]
    assert m.loc[("B", "g2"), "r_defined"]
    assert np.isfinite(m["mse"]).all()
    s = ev.lineage_summary(m.reset_index()).set_index("lineage")
    assert s.loc["A", "n_undefined"] == 2 and s.loc["A", "n_evaluable"] == 1
    assert s.loc["B", "n_undefined"] == 1


def test_too_few_lines_undefined():
    long = _long(np.random.default_rng(2), n_per=2)
    assert not ev.gene_metrics(long)["r_defined"].any()


def test_lineage_equal_weight():
    lin = pd.DataFrame({"lineage": ["big", "small"], "mean_pearson": [0.8, 0.2],
                        "median_pearson": [0.8, 0.2], "prop_r_gt": [1.0, 0.0],
                        "mean_mse": [0.1, 0.3], "n_undefined": [0, 2]})
    s = ev.overall_summary(lin)
    assert s["mean_pearson"] == pytest.approx(0.5) and s["n_lineages"] == 2


def test_r_threshold_counts():
    m = pd.DataFrame({"lineage": "A", "gene": list("abcd"), "n_test": 10,
                      "pearson": [0.5, 0.41, 0.4, np.nan], "mse": 0.1,
                      "r_defined": [True, True, True, False]})
    s = ev.lineage_summary(m).iloc[0]
    assert s["n_r_gt"] == 2 and s["prop_r_gt"] == pytest.approx(2 / 3)


def test_matched_comparison_uses_common_pairs():
    rng = np.random.default_rng(3)
    a = _long(rng)
    b = a.copy()
    b["pred"] = b["y"]                                          # perfect
    b = b[~((b.gene == "g3") | (b.ModelID == "A0"))]             # g3 / line A0 absent in b
    out = ev.matched_comparison(a, b).set_index(["lineage", "gene"])
    assert "g3" not in out.index.get_level_values("gene")
    assert out.loc[("A", "g1"), "n_test"] == 9 and out.loc[("B", "g1"), "n_test"] == 10
    assert (out["pearson_lolo"] > 0.999).all() and (out["delta_pearson"] > 0).all()


def test_to_long_drops_unobserved():
    Y = np.arange(6, dtype=np.float32).reshape(3, 2)
    M = np.array([[1, 1], [0, 1], [1, 0]], bool)
    d = _ds(Y, M, ["A", "A", "B"])
    long = ev.to_long(d, Y + 1, seed=0)
    assert len(long) == 4 and (long.pred - long.y == 1).all() and (long.seed == 0).all()


def test_global_mean_masked():
    Y = np.array([[1.0, 5.0], [3.0, 0.0], [100.0, 1.0]], np.float32)
    M = np.array([[1, 1], [1, 0], [0, 1]], bool)              # 100 and 0 are unobserved
    tr = _ds(Y, M, ["A", "B", "B"])
    p = GlobalMean().fit(tr).predict(_ds(Y[:2], M[:2], ["C", "C"]))
    np.testing.assert_allclose(p, [[2.0, 3.0], [2.0, 3.0]])


def test_lineage_mean_and_unseen_lineage():
    Y = np.array([[1.0], [3.0], [10.0]], np.float32)
    M = np.ones((3, 1), bool)
    tr = _ds(Y, M, ["A", "A", "B"])
    te = _ds(Y, M, ["B", "A", "Z"])
    p = LineageMean().fit(tr).predict(te)
    np.testing.assert_allclose(p[:, 0], [10.0, 2.0, 14 / 3], rtol=1e-6)  # Z -> global mean
    with pytest.raises(ValueError):
        LineageMean(fallback="error").fit(tr).predict(te)


def test_constant_within_split_is_undefined():
    """Global-mean-style predictions pooled over folds must not get a spurious r."""
    long = _long(np.random.default_rng(4), n_per=20)
    long["split"] = np.where(long.ModelID.str[1:].astype(int) < 10, "f0", "f1")
    long["pred"] = np.where(long.split == "f0", -0.1, -0.2)
    m = ev.gene_metrics(long)
    assert not m["r_defined"].any() and np.isfinite(m["mse"]).all()
    assert ev.gene_metrics(long.drop(columns="split"))["r_defined"].all()  # without split info
