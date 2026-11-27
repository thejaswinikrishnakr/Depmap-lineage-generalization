"""End-to-end test of the experiment runner on synthetic data."""
import numpy as np
import pandas as pd
import pytest

from src import run_experiment as rx
from src import splits as S
from src.data import LINEAGE_COL

SIZES = {"Lung": 30, "Skin": 25, "Bone": 20, "Eye": 8}


def _tables():
    rng = np.random.default_rng(0)
    lin = [l for l, n in SIZES.items() for _ in range(n)]
    n = len(lin)
    ids = pd.Index([f"ACH-{i:04d}" for i in range(n)], name="ModelID")
    expr = pd.DataFrame(rng.gamma(2, 1.5, (n, 40)).astype(np.float32), index=ids,
                        columns=[f"E{j} ({j})" for j in range(40)])
    # targets partly driven by expression + a lineage offset
    offs = {l: rng.normal(0, 0.5, 20) for l in SIZES}
    base = expr.iloc[:, :20].to_numpy() * 0.1 + np.stack([offs[l] for l in lin])
    crispr = pd.DataFrame((base + rng.normal(0, 0.1, (n, 20))).astype(np.float32), index=ids,
                          columns=[f"C{j} ({j})" for j in range(20)])
    crispr.iloc[5, 3] = np.nan
    mut = pd.DataFrame((rng.random((n, 10)) < .3).astype(np.int8), index=ids,
                       columns=[f"M{j} ({j})" for j in range(10)])
    samples = pd.DataFrame({LINEAGE_COL: lin}, index=ids)
    return {"expression": expr, "crispr": crispr, "mutation": mut, "samples": samples}


def _cfg(tmp_path, **kw):
    return rx.DEFAULTS | {"model": "global_mean", "features": "expr", "scheme": "random",
                          "seeds": [0, 1], "preprocess": {"n_features": 10, "n_targets": 8},
                          "results_dir": str(tmp_path)} | kw


@pytest.mark.parametrize("model,scheme", [("global_mean", "random"), ("global_mean", "lolo"),
                                          ("lineage_mean", "random")])
def test_run_end_to_end(tmp_path, model, scheme):
    t = _tables()
    cfg = _cfg(tmp_path, model=model, scheme=scheme)
    summary = rx.run(cfg, tables=t, splits=S.make_splits(t["samples"]))
    assert list(summary.columns) == ["mean", "sd"]
    for seed in cfg["seeds"]:
        name = rx.run_name(cfg, seed)
        m = pd.read_csv(tmp_path / f"{name}.csv")
        assert {"lineage", "gene", "n_test", "pearson", "mse", "n_train"} <= set(m.columns)
        assert set(m["lineage"]) == {"Lung", "Skin", "Bone"}      # Eye (<20) not evaluated
        assert m["pearson"].isna().all()                           # constant within lineage
        assert (tmp_path / "predictions" / f"{name}.parquet").exists()
        p = pd.read_parquet(tmp_path / "predictions" / f"{name}.parquet")
        if scheme == "random":   # every line predicted once per seed (for each of its genes)
            assert p.groupby("ModelID")["split"].nunique().max() == 1
            assert set(p["ModelID"]) == set(t["samples"].index)


def test_lineage_mean_beats_global_mean_random_cv(tmp_path):
    t = _tables()
    sp = S.make_splits(t["samples"])
    mse = {}
    for model in ["global_mean", "lineage_mean"]:
        cfg = _cfg(tmp_path, model=model, seeds=[0])
        mse[model] = rx.run(cfg, tables=t, splits=sp).loc["mean_mse", "mean"]
    assert mse["lineage_mean"] < mse["global_mean"]


def test_lineage_mean_rejected_under_lolo(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("model: lineage_mean\nfeatures: expr\nscheme: lolo\n")
    with pytest.raises(ValueError):
        rx.load_config(p)


def test_job_array_matches_single_run(tmp_path):
    t = _tables()
    sp = S.make_splits(t["samples"])
    cfg_a = _cfg(tmp_path / "a", scheme="lolo")
    cfg_b = _cfg(tmp_path / "b", scheme="lolo")
    full = rx.run(cfg_a, tables=t, splits=sp)
    _, todo, _ = rx._setup(cfg_b, t, sp)
    assert len(todo) == 3 * 2                                     # 3 lineages x 2 seeds
    with pytest.raises(FileNotFoundError):
        rx.aggregate_tasks(cfg_b, tables=t, splits=sp)
    for i in range(len(todo)):
        rx.run_task(cfg_b, i, tables=t, splits=sp)
    arr = rx.aggregate_tasks(cfg_b, tables=t, splits=sp)
    pd.testing.assert_frame_equal(full, arr)


def test_eval_lineages_restricts_lolo(tmp_path):
    t = _tables()
    cfg = _cfg(tmp_path, scheme="lolo", seeds=[0], eval_lineages=["Skin"])
    rx.run(cfg, tables=t, splits=S.make_splits(t["samples"]))
    info = pd.read_csv(tmp_path / "summary" / f"{rx.run_name(cfg, 0)}_splits.csv")
    assert list(info["fold"]) == ["Skin"]
