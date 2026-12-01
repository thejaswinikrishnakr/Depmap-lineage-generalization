"""Per-target Elastic Net with validation-only tuning."""
from __future__ import annotations

import warnings
from collections import Counter
from typing import TYPE_CHECKING

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import ElasticNet

if TYPE_CHECKING:
    from src.preprocess import Dataset


class ElasticNetModel:
    def __init__(self, seed=0, alphas=(0.001, 0.01, 0.1, 1.0),
                 l1_ratios=(0.1, 0.5, 0.9), max_iter=10000, tol=1e-4,
                 min_train_observed=3, min_val_observed=3, precompute=False):
        self.seed = int(seed)
        self.alphas = tuple(sorted(set(float(a) for a in alphas), reverse=True))
        self.l1_ratios = tuple(sorted(set(float(r) for r in l1_ratios)))
        if not self.alphas or any(not np.isfinite(a) or a <= 0 for a in self.alphas):
            raise ValueError("alphas must be finite and strictly positive")
        if not self.l1_ratios or any(not np.isfinite(r) or not 0 < r <= 1
                                     for r in self.l1_ratios):
            raise ValueError("l1_ratios must be in (0, 1]")
        if int(max_iter) != max_iter or max_iter < 1 or not np.isfinite(tol) or tol <= 0:
            raise ValueError("max_iter must be a positive integer and tol positive")
        for n in (min_train_observed, min_val_observed):
            if int(n) != n or n < 2:
                raise ValueError("minimum observed counts must be integers >= 2")
        self.max_iter, self.tol = int(max_iter), float(tol)
        if not isinstance(precompute, bool):
            raise ValueError("precompute must be a boolean")
        self.precompute = precompute
        self.min_train_observed = int(min_train_observed)
        self.min_val_observed = int(min_val_observed)
        self.fitted_ = False

    @staticmethod
    def _check(data):
        X, Y, M = np.asarray(data.X), np.asarray(data.Y), np.asarray(data.M)
        if X.ndim != 2 or Y.ndim != 2 or M.shape != Y.shape or len(X) != len(Y):
            raise ValueError("invalid Dataset array shapes")
        if M.dtype != np.bool_:
            raise ValueError("M must be a boolean observation mask")
        if len(data.feature_names) != X.shape[1] or len(data.target_names) != Y.shape[1]:
            raise ValueError("Dataset names do not match array shapes")
        if not np.isfinite(X).all() or not np.isfinite(Y[M]).all():
            raise ValueError("features and observed labels must be finite")
        if not X.shape[1] or not Y.shape[1]:
            raise ValueError("Dataset must have features and targets")
        if len(data.ids) != len(X) or len(set(data.ids)) != len(data.ids):
            raise ValueError("Dataset IDs must be unique and aligned")

    def fit(self, train: Dataset, val: Dataset):
        self.fitted_ = False
        self._check(train)
        self._check(val)
        if list(train.feature_names) != list(val.feature_names) or \
                list(train.target_names) != list(val.target_names):
            raise ValueError("train/validation names or order differ")
        if set(train.ids) & set(val.ids):
            raise ValueError("training and validation IDs overlap")
        self.feature_names_ = list(train.feature_names)
        self.target_names_ = list(train.target_names)
        self.models_, self.constants_, self.diagnostics_ = [], [], []
        for j, gene in enumerate(self.target_names_):
            tm, vm = train.M[:, j], val.M[:, j]
            y = np.asarray(train.Y[tm, j], dtype=np.float64)
            nv = int(vm.sum())
            if len(y) == 0:
                raise ValueError(f"{gene}: no observed training labels")
            mean = float(y.mean())
            info = {"gene": gene, "n_train_observed": len(y), "n_val_observed": nv,
                    "status": "fitted", "alpha": None, "l1_ratio": None,
                    "validation_mse": None, "n_candidates": 0,
                    "n_nonconverged": 0, "n_iter": 0, "n_nonzero": 0}
            reason = None
            if len(y) < self.min_train_observed:
                reason = "insufficient_train"
            elif np.var(y) <= 1e-12:
                reason = "constant_train"
            elif nv < self.min_val_observed:
                reason = "insufficient_validation"
            best, best_loss = None, np.inf
            if reason is None:
                X = np.asfortranarray(train.X[tm], dtype=np.float64)
                Xv = np.asarray(val.X[vm], dtype=np.float64)
                yv = np.asarray(val.Y[vm, j], dtype=np.float64)
                # Break ties by grid order.
                for alpha in self.alphas:
                    for ratio in self.l1_ratios:
                        candidate = ElasticNet(alpha=alpha, l1_ratio=ratio,
                                               max_iter=self.max_iter, tol=self.tol,
                                               selection="cyclic", random_state=self.seed,
                                               precompute=self.precompute)
                        with warnings.catch_warnings(record=True) as caught:
                            warnings.simplefilter("always", ConvergenceWarning)
                            candidate.fit(X, y)
                        info["n_candidates"] += 1
                        bad = any(issubclass(w.category, ConvergenceWarning) for w in caught)
                        for warning in caught:
                            if not issubclass(warning.category, ConvergenceWarning):
                                warnings.warn(str(warning.message), warning.category)
                        if bad:
                            info["n_nonconverged"] += 1
                            continue
                        loss = float(np.mean((candidate.predict(Xv) - yv) ** 2))
                        if np.isfinite(loss) and loss < best_loss:
                            best, best_loss = candidate, loss
                if best is None:
                    raise RuntimeError(f"{gene}: no converged, finite candidate; "
                                       "increase max_iter or regularization")
                info.update(alpha=float(best.alpha), l1_ratio=float(best.l1_ratio),
                            validation_mse=best_loss, n_iter=int(best.n_iter_),
                            n_nonzero=int(np.count_nonzero(best.coef_)))
            else:
                info["status"] = reason
                if nv:
                    info["validation_mse"] = float(np.mean((val.Y[vm, j] - mean) ** 2))
            self.models_.append(best)
            self.constants_.append(mean)
            self.diagnostics_.append(info)
        self.fitted_ = True
        return self

    def predict(self, data: Dataset) -> np.ndarray:
        if not self.fitted_:
            raise RuntimeError("call fit() before predict()")
        # Predict from features only.
        X = np.asarray(data.X, dtype=np.float64)
        if X.ndim != 2 or list(data.feature_names) != self.feature_names_ or \
                X.shape[1] != len(self.feature_names_) or not np.isfinite(X).all():
            raise ValueError("prediction features differ from training or are nonfinite")
        if list(data.target_names) != self.target_names_:
            raise ValueError("prediction target names/order differ from training")
        pred = np.empty((len(X), len(self.models_)), dtype=np.float32)
        for j, model in enumerate(self.models_):
            pred[:, j] = self.constants_[j] if model is None else model.predict(X)
        if not np.isfinite(pred).all():
            raise ValueError("nonfinite predictions")
        return pred

    def summary(self) -> dict:
        if not self.fitted_:
            raise RuntimeError("call fit() before summary()")
        return {"model": "elastic_net", "seed": self.seed,
                "precompute": self.precompute,
                "selection": "per-gene observed validation MSE; no train+val refit",
                "status_counts": dict(Counter(d["status"] for d in self.diagnostics_)),
                "n_nonconverged_candidates": sum(d["n_nonconverged"] for d in self.diagnostics_),
                "targets": self.diagnostics_}
