"""Model interface and registry.

Every model implements:
    fit(train: Dataset, val: Dataset) -> self     # tune on val; never see test
    predict(data: Dataset) -> np.ndarray           # (n_lines, n_targets) float32
Models use only X, Y and M from a Dataset. `lineage` is reserved for evaluation and for the
lineage-mean *baseline* (which exists to measure "just recognise the tissue").
"""
from __future__ import annotations

from typing import Protocol

import numpy as np

from src.preprocess import Dataset


class Model(Protocol):
    def fit(self, train: Dataset, val: Dataset) -> "Model": ...
    def predict(self, data: Dataset) -> np.ndarray: ...


def get_model(name: str, params: dict | None = None, seed: int = 0) -> Model:
    params = dict(params or {})
    if name == "global_mean":
        from src.models.baselines import GlobalMean
        return GlobalMean(**params)
    if name == "lineage_mean":
        from src.models.baselines import LineageMean
        return LineageMean(**params)
    if name == "elastic_net":
        from src.models.elastic_net import ElasticNetModel
        return ElasticNetModel(seed=seed, **params)
    if name == "mlp":
        from src.models.mlp import MLPModel
        return MLPModel(seed=seed, **params)
    raise ValueError(f"unknown model {name!r}")


# Models that need the test lineage to have been seen in training.
REQUIRES_SEEN_LINEAGE = {"lineage_mean"}
