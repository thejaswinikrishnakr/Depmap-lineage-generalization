from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import ElasticNet

from src.models.elastic_net import ElasticNetModel


def dataset(X, Y, prefix, mask=None):
    X, Y = np.asarray(X, dtype=np.float32), np.asarray(Y, dtype=np.float32)
    return SimpleNamespace(X=X, Y=Y, M=np.ones_like(Y, dtype=bool) if mask is None else mask,
                           ids=pd.Index([f'{prefix}-{i}' for i in range(len(X))]),
                           feature_names=[f'x{i}' for i in range(X.shape[1])],
                           target_names=[f'g{i}' for i in range(Y.shape[1])],
                           lineage=np.repeat('unused', len(X)))


@pytest.fixture
def data():
    rng = np.random.default_rng(12)
    X = rng.normal(size=(150, 6))
    Y = np.c_[1.5 * X[:, 0] - 0.5 * X[:, 2], -X[:, 1]]
    Y += rng.normal(scale=0.02, size=Y.shape)
    return (dataset(X[:90], Y[:90], 'train'), dataset(X[90:120], Y[90:120], 'val'),
            dataset(X[120:], Y[120:], 'test'))


def test_recovers_signal_and_matches_validation_grid(data):
    train, val, test = data
    model = ElasticNetModel(alphas=[0.001, 0.03, 1], l1_ratios=[0.2, 0.8]).fit(train, val)
    pred = model.predict(test)
    assert pred.shape == test.Y.shape and pred.dtype == np.float32
    assert np.mean((pred - test.Y) ** 2) < 0.01
    for j, diagnostic in enumerate(model.diagnostics_):
        scores = []
        for alpha in (1, 0.03, 0.001):
            for ratio in (0.2, 0.8):
                fit = ElasticNet(alpha=alpha, l1_ratio=ratio, max_iter=10000, tol=1e-4)
                fit.fit(train.X.astype(float), train.Y[:, j].astype(float))
                scores.append((np.mean((fit.predict(val.X) - val.Y[:, j]) ** 2), alpha, ratio))
        best = min(scores, key=lambda x: x[0])
        assert (diagnostic['alpha'], diagnostic['l1_ratio']) == best[1:]


def test_masked_values_cannot_affect_fit_or_selection(data):
    train, val, test = deepcopy(data)
    train.M[::3, 0] = False
    val.M[::4, 1] = False
    expected = ElasticNetModel().fit(train, val).predict(test)
    train.Y[~train.M] = np.nan
    val.Y[~val.M] = 1e20
    actual = ElasticNetModel().fit(train, val).predict(test)
    np.testing.assert_allclose(expected, actual, rtol=0, atol=0)


def test_predict_never_uses_labels_masks_or_lineage(data):
    train, val, test = data
    model = ElasticNetModel().fit(train, val)
    expected = model.predict(test)
    del test.Y, test.M, test.lineage
    np.testing.assert_array_equal(expected, model.predict(test))


def test_precomputed_solver_matches_original_with_missing_targets(data):
    train, val, test = deepcopy(data)
    train.M[::4, 0] = False
    val.M[::3, 1] = False
    kwargs = dict(alphas=[0.001, 0.01, 0.1], l1_ratios=[0.1, 0.5, 0.9])
    original = ElasticNetModel(**kwargs).fit(train, val)
    accelerated = ElasticNetModel(**kwargs, precompute=True).fit(train, val)
    np.testing.assert_allclose(original.predict(test), accelerated.predict(test), atol=1e-6, rtol=1e-6)
    for a, b in zip(original.diagnostics_, accelerated.diagnostics_):
        assert (a['alpha'], a['l1_ratio'], a['status']) == (b['alpha'], b['l1_ratio'], b['status'])
        np.testing.assert_allclose(a['validation_mse'], b['validation_mse'], atol=1e-10)


def test_validation_changes_selection_but_not_training_coefficients(data):
    train, val, test = data
    model = ElasticNetModel(alphas=[0.001, 10], l1_ratios=[0.5]).fit(train, val)
    val2 = deepcopy(val)
    val2.Y[:] = train.Y.mean(axis=0)
    other = ElasticNetModel(alphas=[0.001, 10], l1_ratios=[0.5]).fit(train, val2)
    assert model.diagnostics_[0]['alpha'] != other.diagnostics_[0]['alpha']
    assert other.diagnostics_[0]['alpha'] == 10
    # Validation labels must not affect fitted coefficients.
    np.testing.assert_allclose(other.predict(test)[:, 0], train.Y[:, 0].mean(), atol=1e-6)


@pytest.mark.parametrize('reason', ['constant_train', 'insufficient_train', 'insufficient_validation'])
def test_fallback_is_observed_training_mean_and_logged(data, reason):
    train, val, test = deepcopy(data)
    if reason == 'constant_train':
        train.Y[:, 0] = 0.123
    elif reason == 'insufficient_train':
        train.M[2:, 0] = False
    else:
        val.M[2:, 0] = False
    model = ElasticNetModel().fit(train, val)
    assert model.diagnostics_[0]['status'] == reason
    np.testing.assert_allclose(model.predict(test)[:, 0], train.Y[train.M[:, 0], 0].mean(), atol=1e-6)


def test_unobserved_training_target_fails(data):
    train, val, _ = deepcopy(data)
    train.M[:, 0] = False
    with pytest.raises(ValueError, match='no observed training'):
        ElasticNetModel().fit(train, val)


def test_nonconvergence_is_not_silently_selected(data):
    train, val, _ = data
    with pytest.raises(RuntimeError, match='no converged'):
        ElasticNetModel(alphas=[1e-10], l1_ratios=[0.5], max_iter=1, tol=1e-14).fit(train, val)


@pytest.mark.parametrize('kwargs', [{'alphas': []}, {'alphas': [0]}, {'alphas': [np.nan]},
                                   {'l1_ratios': [0]}, {'l1_ratios': [2]}, {'max_iter': 0},
                                   {'tol': 0}, {'min_val_observed': 1}])
def test_invalid_parameters(kwargs):
    with pytest.raises(ValueError):
        ElasticNetModel(**kwargs)


def test_train_validation_overlap_rejected(data):
    train, val, _ = deepcopy(data)
    val.ids = pd.Index([train.ids[0], *val.ids[1:]])
    with pytest.raises(ValueError, match='overlap'):
        ElasticNetModel().fit(train, val)


def test_feature_order_rejected(data):
    train, val, test = deepcopy(data)
    model = ElasticNetModel().fit(train, val)
    test.feature_names.reverse()
    with pytest.raises(ValueError, match='features differ'):
        model.predict(test)


def test_repeatable(data):
    train, val, test = data
    a, b = ElasticNetModel(seed=0).fit(train, val), ElasticNetModel(seed=0).fit(train, val)
    np.testing.assert_array_equal(a.predict(test), b.predict(test))
    assert a.summary() == b.summary()
