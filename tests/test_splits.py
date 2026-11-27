"""Leakage tests for splits (CLAUDE.md: run after any change to split/preprocess code)."""
from collections import Counter

import numpy as np
import pandas as pd
import pytest

from src import splits as S
from src.data import DEFAULT_OUT, LINEAGE_COL
from src.preprocess import Preprocessor, PreprocessConfig

# 4 eligible lineages (>=20) + 2 small ones that must never be LOLO test sets
SIZES = {"Lung": 40, "Skin": 30, "Bone": 25, "Breast": 20, "Eye": 15, "Testis": 4}


def _samples():
    lin = [l for l, n in SIZES.items() for _ in range(n)]
    ids = [f"ACH-{i:04d}" for i in np.random.default_rng(0).permutation(len(lin))]
    return pd.DataFrame({LINEAGE_COL: lin}, index=pd.Index(ids, name="ModelID"))


def _check_partition(sp, all_ids):
    tr, va, te = set(sp.train), set(sp.val), set(sp.test)
    assert not (tr & va) and not (tr & te) and not (va & te), sp.name
    assert tr | va | te == set(all_ids), sp.name
    assert len(tr) == len(sp.train) and len(te) == len(sp.test)


@pytest.mark.parametrize("seed", S.SEEDS)
def test_random_cv(seed):
    s = _samples()
    sp = S.random_cv_splits(s, seed)
    assert len(sp) == S.N_FOLDS
    for x in sp:
        _check_partition(x, s.index)
        assert abs(len(x.val) - S.VAL_FRAC * (len(x.train) + len(x.val))) <= 1
    # each line is tested exactly once
    c = Counter(i for x in sp for i in x.test)
    assert set(c) == set(s.index) and set(c.values()) == {1}


@pytest.mark.parametrize("seed", S.SEEDS)
def test_lolo(seed):
    s = _samples()
    sp = S.lolo_splits(s, seed)
    assert [x.fold for x in sp] == sorted(l for l, n in SIZES.items() if n >= 20)
    for x in sp:
        _check_partition(x, s.index)
        lin = s[LINEAGE_COL]
        assert set(lin.loc[list(x.test)]) == {x.fold}
        assert (lin == x.fold).sum() == len(x.test)            # whole lineage held out
        assert x.fold not in set(lin.loc[list(x.train + x.val)])
    tested = {x.fold for x in sp}
    assert "Eye" not in tested and "Testis" not in tested


def test_deterministic_and_seed_dependent():
    s = _samples()
    a, b = S.make_splits(s), S.make_splits(s)
    assert a == b
    r0, r1 = S.random_cv_splits(s, 0), S.random_cv_splits(s, 1)
    assert [x.test for x in r0] != [x.test for x in r1]
    l0, l1 = S.lolo_splits(s, 0), S.lolo_splits(s, 1)
    assert [x.test for x in l0] == [x.test for x in l1]        # same held-out lineage
    assert [x.val for x in l0] != [x.val for x in l1]          # different val subset


def test_independent_of_row_order():
    s = _samples()
    shuffled = s.sample(frac=1, random_state=3)
    assert S.make_splits(s) == S.make_splits(shuffled)


def test_save_load_roundtrip(tmp_path):
    s = _samples()
    sp = S.make_splits(s)
    S.save_splits(sp, tmp_path / "splits.json")
    assert S.load_splits(tmp_path / "splits.json") == sp
    assert all(x.scheme == "lolo" and x.seed == 1
               for x in S.load_splits(tmp_path / "splits.json", scheme="lolo", seed=1))


def _tables(samples):
    rng = np.random.default_rng(1)
    ids, n = samples.index, len(samples)
    expr = pd.DataFrame(rng.gamma(2, 1.5, (n, 50)).astype(np.float32), index=ids,
                        columns=[f"E{j} ({j})" for j in range(50)])
    crispr = pd.DataFrame(rng.normal(0, rng.uniform(.05, .6, 30), (n, 30)).astype(np.float32),
                          index=ids, columns=[f"C{j} ({j})" for j in range(30)])
    mut = pd.DataFrame((rng.random((n, 20)) < .3).astype(np.int8), index=ids,
                       columns=[f"M{j} ({j})" for j in range(20)])
    return {"expression": expr, "crispr": crispr, "mutation": mut, "samples": samples}


def test_preprocess_on_splits_ignores_val_and_test():
    """End to end: preprocessing fitted on a split's train is unchanged when val+test change."""
    s = _samples()
    t = _tables(s)
    cfg = PreprocessConfig(n_features=10, n_targets=5, use_mutations=True, min_mutated_lines=5)
    for sp in S.make_splits(s, seeds=(0,)):
        other = list(sp.val + sp.test)
        t2 = {k: v.copy() for k, v in t.items()}
        t2["expression"].loc[other] = np.float32(99.0)
        t2["crispr"].loc[other] = np.float32(-9.0)
        t2["mutation"].loc[other] = 1
        a = Preprocessor(cfg).fit(t, list(sp.train)).state()
        b = Preprocessor(cfg).fit(t2, list(sp.train)).state()
        for k in a:
            if isinstance(a[k], list):
                assert a[k] == b[k], (sp.name, k)
            else:
                np.testing.assert_array_equal(a[k], b[k], err_msg=f"{sp.name} {k}")


@pytest.mark.skipif(not S.DEFAULT_SPLITS.exists(), reason="splits.json not generated")
def test_saved_real_splits():
    from src.data import load_processed
    samples = load_processed(DEFAULT_OUT)["samples"]
    saved = S.load_splits()
    assert saved == S.make_splits(samples)                     # file matches current code/data
    for x in saved:
        _check_partition(x, samples.index)
        if x.scheme == "lolo":
            assert x.fold not in set(samples.loc[list(x.train + x.val), LINEAGE_COL])
