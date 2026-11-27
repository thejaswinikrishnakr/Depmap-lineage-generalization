"""Trivial baselines (fit on training lines only; val is unused).

GlobalMean  : per-gene mean dependency over training lines. Valid under both schemes.
LineageMean : per-gene mean over training lines of the same lineage. Random CV only - it is
              undefined for an unseen lineage, so predicting one raises.
Both give constant predictions within a lineage, so their within-lineage Pearson r is
undefined by construction; they are compared with models on MSE.
"""
from __future__ import annotations

import numpy as np

from src.preprocess import Dataset


def masked_mean(Y: np.ndarray, M: np.ndarray) -> np.ndarray:
    """Column means over observed entries; 0 for a column with nothing observed."""
    n = M.sum(0)
    s = np.where(M, Y, 0.0).sum(0, dtype=np.float64)
    return np.where(n > 0, s / np.maximum(n, 1), 0.0).astype(np.float32)


class GlobalMean:
    def fit(self, train: Dataset, val: Dataset | None = None) -> "GlobalMean":
        self.mean_ = masked_mean(train.Y, train.M)
        return self

    def predict(self, data: Dataset) -> np.ndarray:
        return np.tile(self.mean_, (len(data.ids), 1))


class LineageMean:
    """Per-lineage training means. `fallback="global"` predicts the global mean for a lineage
    with no training lines (only happens for tiny lineages under random CV, which are never
    evaluated); `fallback="error"` raises instead."""

    def __init__(self, fallback: str = "global"):
        if fallback not in {"global", "error"}:
            raise ValueError("fallback must be 'global' or 'error'")
        self.fallback = fallback

    def fit(self, train: Dataset, val: Dataset | None = None) -> "LineageMean":
        self.global_ = masked_mean(train.Y, train.M)
        self.means_ = {l: masked_mean(train.Y[train.lineage == l], train.M[train.lineage == l])
                       for l in np.unique(train.lineage)}
        return self

    def predict(self, data: Dataset) -> np.ndarray:
        out = np.empty((len(data.ids), len(self.global_)), dtype=np.float32)
        self.n_fallback_ = 0
        for l in np.unique(data.lineage):
            rows = data.lineage == l
            if l in self.means_:
                out[rows] = self.means_[l]
            elif self.fallback == "global":
                out[rows] = self.global_
                self.n_fallback_ += int(rows.sum())
            else:
                raise ValueError(f"lineage {l!r} has no training lines (unseen lineage)")
        return out
