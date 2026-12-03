"""MLP model, runner integration and MLP/Elastic Net comparison checks on synthetic data."""
import numpy as np
import pandas as pd
import pytest

from src.preprocess import Dataset

TINY = {"hidden": [[16]], "dropout": [0.0], "weight_decay": [0.0], "lr": [0.01]}


def _dataset(n, rng, w, lineage="Lung", missing=0.1):
    X = rng.normal(size=(n, w.shape[0])).astype(np.float32)
    y = X @ w + rng.normal(0, 0.1, (n, w.shape[1]))
    M = rng.random(y.shape) > missing
    Y = np.where(M, y, 0.0).astype(np.float32)
    return Dataset(X=X, Y=Y, M=M, ids=pd.Index([f"ACH-{i}" for i in range(n)]),
                   lineage=np.array([lineage] * n, dtype=object),
                   feature_names=[f"F{j}" for j in range(w.shape[0])],
                   target_names=[f"G{j}" for j in range(w.shape[1])], n_expr_features=w.shape[0])


@pytest.fixture
def data():
    pytest.importorskip("torch")
    rng = np.random.default_rng(0)
    w = rng.normal(0, 0.5, (12, 6))
    return _dataset(120, rng, w), _dataset(40, rng, w), _dataset(40, rng, w)


def _model(**kw):
    from src.models.mlp import MLPModel
    return MLPModel(**({"seed": 0, "grid": TINY, "max_epochs": 60, "patience": 10,
                        "batch_size": 32, "device": "cpu"} | kw))


def test_fit_predict_shape_and_learns(data):
    train, val, test = data
    model = _model().fit(train, val)
    pred = model.predict(test)
    assert pred.shape == test.Y.shape and pred.dtype == np.float32 and np.isfinite(pred).all()
    mean = np.where(train.M, train.Y, 0).sum(0) / train.M.sum(0)
    mse = lambda p: (((p - test.Y) ** 2) * test.M).sum() / test.M.sum()
    assert mse(pred) < 0.5 * mse(np.tile(mean, (len(test.ids), 1)))
    s = model.summary()
    assert s["selected"] == {"hidden": [16], "dropout": 0.0, "weight_decay": 0.0, "lr": 0.01}
    assert 0 <= s["best_epoch"] < s["candidates"][0]["epochs_run"] <= 60
    assert s["candidates"][0]["val_pred_sd"] > 0.01 and not s["candidates"][0]["collapsed"]


def test_collapsed_network_flagged(data):
    train, val, _ = data
    # Identical validation features -> identical predictions on every validation line.
    flat = Dataset(**{**val.__dict__, "X": np.zeros_like(val.X)})
    c = _model().fit(train, flat).summary()["candidates"][0]
    assert c["collapsed"] and c["val_pred_sd"] < 1e-3


def test_deterministic_for_seed(data):
    train, val, test = data
    a = _model().fit(train, val).predict(test)
    b = _model().fit(train, val).predict(test)
    np.testing.assert_array_equal(a, b)


def test_unobserved_labels_and_lineage_ignored(data):
    train, val, test = data
    ref = _model().fit(train, val).predict(test)
    rng = np.random.default_rng(1)
    noisy = lambda d: Dataset(**{**d.__dict__, "Y": np.where(d.M, d.Y, rng.normal(0, 50, d.Y.shape))
                                 .astype(np.float32),
                                 "lineage": np.array(["Skin"] * len(d.ids), dtype=object)})
    out = _model().fit(noisy(train), noisy(val)).predict(test)
    np.testing.assert_array_equal(ref, out)


def test_grid_selects_lowest_validation_loss(data):
    train, val, _ = data
    grid = {"hidden": [[16]], "dropout": [0.0], "weight_decay": [0.0, 10.0], "lr": [0.01]}
    model = _model(grid=grid).fit(train, val)
    losses = [c["val_mse"] for c in model.summary()["candidates"]]
    assert model.choice_ == int(np.argmin(losses)) == 0       # huge weight decay underfits


@pytest.mark.parametrize("bad", [{"hidden": [[0]]}, {"dropout": [1.0]}, {"lr": [0.0]},
                                 {"momentum": [0.9]}])
def test_invalid_grid_rejected(bad):
    from src.models.mlp import MLPModel
    with pytest.raises(ValueError):
        MLPModel(grid=TINY | bad)


def test_runner_end_to_end_lolo(tmp_path):
    pytest.importorskip("torch")
    from src import run_experiment as rx
    from src import splits as S
    from tests.test_run_experiment import _tables
    t = _tables()
    cfg = rx.DEFAULTS | {"model": "mlp", "features": "expr+mut", "scheme": "lolo", "seeds": [0],
                         "preprocess": {"n_features": 10, "n_targets": 8},
                         "model_params": {"grid": TINY, "max_epochs": 20, "patience": 5,
                                          "device": "cpu"},
                         "results_dir": str(tmp_path)}
    rx.run(cfg, tables=t, splits=S.make_splits(t["samples"]))
    p = pd.read_parquet(tmp_path / "predictions" / f"{rx.run_name(cfg, 0)}.parquet")
    assert {"ModelID", "lineage", "gene", "y", "pred", "seed", "split"} <= set(p.columns)
    assert not p.duplicated(["seed", "ModelID", "gene"]).any()
    info = pd.read_csv(tmp_path / "summary" / f"{rx.run_name(cfg, 0)}_splits.csv")
    assert info["model_summary"].str.contains("best_epoch").all()


# ------------------------------------------------------------- comparison (no torch needed)
def _long(rng, seeds=(0, 1), noise=0.1):
    rows = []
    for seed in seeds:
        for lin, n in [("Lung", 30), ("Skin", 25)]:
            for i in range(n):
                for g in range(5):
                    y = rng.normal()
                    rows.append(dict(ModelID=f"{lin}-{i}", lineage=lin, gene=f"G{g}", y=y,
                                     pred=y + rng.normal(0, noise), seed=seed,
                                     split=f"lolo_seed{seed}_{lin}"))
    return pd.DataFrame(rows)


def test_model_comparison_pairs_and_signs():
    from src.compare_mlp import model_comparison
    rng = np.random.default_rng(0)
    en = _long(rng, noise=0.1)
    mlp = en.assign(pred=en.y + np.random.default_rng(1).normal(0, 1.0, len(en)))
    g = model_comparison(en, mlp, ["Lung", "Skin"])
    assert len(g) == 2 * 2 * 5                                       # seeds x lineages x genes
    assert (g.delta_mse > 0).all() and (g.delta_pearson < 0).all()  # MLP worse here


def test_model_comparison_rejects_different_populations():
    from src.compare_mlp import model_comparison
    rng = np.random.default_rng(0)
    en = _long(rng)
    with pytest.raises(ValueError, match="keys differ"):
        model_comparison(en, en.iloc[1:], ["Lung", "Skin"])
    with pytest.raises(ValueError, match="labels differ"):
        model_comparison(en, en.assign(y=en.y + 1), ["Lung", "Skin"])
    with pytest.raises(ValueError, match="provenance"):
        model_comparison(en, en.assign(split="other"), ["Lung", "Skin"])
