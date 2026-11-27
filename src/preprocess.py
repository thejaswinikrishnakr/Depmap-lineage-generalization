"""Split-dependent preprocessing: everything here is fitted on TRAINING lines only.

    pre = Preprocessor(PreprocessConfig(use_mutations=True)).fit(tables, train_ids)
    train = pre.transform(tables, train_ids)
    val   = pre.transform(tables, val_ids)
    test  = pre.transform(tables, test_ids)

`tables` is the dict from `src.data.load_processed()`. `fit` reads only the rows in
`train_ids` (pass training lines *excluding* the validation set), so values of
validation/test lines - or of a held-out LOLO lineage - cannot influence:
  - expression feature selection (expressed + top-N variance)
  - imputation (training median) and standardisation (training mean / SD)
  - mutation feature filter (mutated in >= min_mutated_lines training lines)
  - target gene selection (see `_select_targets`)
Lineage is never used as a feature. tests/test_preprocess.py asserts the no-leakage property.

Target criterion (HANDOVER open decision #1), on training lines:
  1. observed (non-NaN) in >= min_target_observed of training lines
  2. not common-essential: effect < essential_threshold in <= max_essential_fraction of lines
  3. top n_targets by standard deviation
`fixed_targets` bypasses selection; the caller is then responsible for that list having been
chosen without test data (under LOLO: without the held-out lineage).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Iterable

import numpy as np
import pandas as pd


@dataclass
class PreprocessConfig:
    n_features: int = 5000
    min_mean_expression: float = 1.0      # "expressed": training mean log2(TPM+1) >= this
    n_targets: int = 1000
    min_target_observed: float = 0.9
    essential_threshold: float = -0.5
    max_essential_fraction: float = 0.9
    use_mutations: bool = False
    min_mutated_lines: int = 10
    scale_mutations: bool = False         # binary features left as 0/1 by default
    fixed_targets: list[str] | None = None

    @classmethod
    def from_dict(cls, d: dict | None) -> "PreprocessConfig":
        d = dict(d or {})
        unknown = set(d) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"unknown preprocess options: {sorted(unknown)}")
        return cls(**d)


@dataclass
class Dataset:
    """Model-ready arrays for one set of lines (rows aligned with `ids`)."""
    X: np.ndarray                 # (n, p) float32, imputed + standardised
    Y: np.ndarray                 # (n, m) float32, 0 where unobserved
    M: np.ndarray                 # (n, m) bool, True where Y observed
    ids: pd.Index                 # ModelIDs
    lineage: np.ndarray           # for grouping/evaluation only - NOT a feature
    feature_names: list[str]
    target_names: list[str]
    n_expr_features: int = field(default=0)


def _top_by(values: pd.Series, n: int) -> list[str]:
    """Labels of the n largest values; ties broken by label for determinism."""
    order = np.lexsort((values.index.to_numpy(dtype=str), -values.to_numpy()))
    return list(values.index[order[:n]])


class Preprocessor:
    def __init__(self, config: PreprocessConfig | None = None):
        self.config = config or PreprocessConfig()
        self.fitted_ = False

    # ------------------------------------------------------------------ fit
    def fit(self, tables: dict[str, pd.DataFrame], train_ids: Iterable[str]) -> "Preprocessor":
        cfg = self.config
        train_ids = pd.Index(train_ids)
        if train_ids.has_duplicates:
            raise ValueError("duplicated train ids")
        self.train_ids_ = train_ids
        # statistics in float64 (exact + layout-independent), stored as float32
        expr = tables["expression"].loc[train_ids].astype(np.float64)
        crispr = tables["crispr"].loc[train_ids].astype(np.float64)

        # Expression features: expressed, then most variable.
        mean = expr.mean(skipna=True)
        expressed = mean.index[mean >= cfg.min_mean_expression]
        var = expr[expressed].var(skipna=True).dropna()
        var = var[var > 0]
        self.expr_genes_ = _top_by(var, cfg.n_features)
        self.n_expressed_ = len(expressed)

        e = expr[self.expr_genes_]
        self.expr_median_ = e.median(skipna=True).astype(np.float32)
        e = e.fillna(self.expr_median_)
        self.expr_mean_ = e.mean().astype(np.float32)
        sd = e.std(ddof=0).astype(np.float32)
        self.expr_scale_ = sd.where(sd > 0, 1.0).astype(np.float32)

        # Mutation features.
        self.mut_genes_: list[str] = []
        if cfg.use_mutations:
            mut = tables["mutation"].loc[train_ids]
            counts = (mut.fillna(0) > 0).sum()
            self.mut_genes_ = sorted(counts.index[counts >= cfg.min_mutated_lines])
            m = (mut[self.mut_genes_].fillna(0) > 0).astype(np.float64)
            self.mut_mean_ = m.mean().astype(np.float32)
            msd = m.std(ddof=0).astype(np.float32)
            self.mut_scale_ = msd.where(msd > 0, 1.0).astype(np.float32)

        # Targets.
        self.target_genes_ = self._select_targets(crispr)
        self.fitted_ = True
        return self

    def _select_targets(self, crispr: pd.DataFrame) -> list[str]:
        cfg = self.config
        if cfg.fixed_targets is not None:
            missing = [g for g in cfg.fixed_targets if g not in crispr.columns]
            if missing:
                raise ValueError(f"fixed_targets not in CRISPR matrix: {missing[:5]}")
            self.target_stats_ = {"mode": "fixed", "n_selected": len(cfg.fixed_targets)}
            return list(cfg.fixed_targets)

        n = len(crispr)
        observed = crispr.notna().sum() / n
        essential = (crispr < cfg.essential_threshold).sum() / crispr.notna().sum().clip(lower=1)
        ok_obs = observed >= cfg.min_target_observed
        ok_ess = essential <= cfg.max_essential_fraction
        sd = crispr.loc[:, ok_obs & ok_ess].std(skipna=True).dropna()
        sd = sd[sd > 0]
        chosen = _top_by(sd, cfg.n_targets)
        self.target_stats_ = {
            "mode": "selected",
            "n_genes": int(crispr.shape[1]),
            "n_low_observed": int((~ok_obs).sum()),
            "n_common_essential": int((ok_obs & ~ok_ess).sum()),
            "n_candidates": int(len(sd)),
            "n_selected": len(chosen),
            "min_selected_sd": float(sd[chosen].min()) if chosen else float("nan"),
        }
        return chosen

    # ------------------------------------------------------------------ transform
    def transform(self, tables: dict[str, pd.DataFrame], ids: Iterable[str]) -> Dataset:
        if not self.fitted_:
            raise RuntimeError("call fit() first")
        ids = pd.Index(ids)
        e = tables["expression"].loc[ids, self.expr_genes_].fillna(self.expr_median_)
        X = ((e.to_numpy(np.float64) - self.expr_mean_.to_numpy(np.float64))
             / self.expr_scale_.to_numpy(np.float64)).astype(np.float32)
        names = list(self.expr_genes_)
        if self.mut_genes_:
            m = (tables["mutation"].loc[ids, self.mut_genes_].fillna(0) > 0).to_numpy(np.float64)
            if self.config.scale_mutations:
                m = (m - self.mut_mean_.to_numpy(np.float64)) / self.mut_scale_.to_numpy(np.float64)
            X = np.hstack([X, m.astype(np.float32)])
            names += [f"MUT_{g}" for g in self.mut_genes_]

        y = tables["crispr"].loc[ids, self.target_genes_].to_numpy(np.float32)
        M = ~np.isnan(y)
        Y = np.where(M, y, 0.0).astype(np.float32)
        lineage = tables["samples"].loc[ids, "OncotreeLineage"].to_numpy()
        return Dataset(X=X, Y=Y, M=M, ids=ids, lineage=lineage, feature_names=names,
                       target_names=list(self.target_genes_),
                       n_expr_features=len(self.expr_genes_))

    # ------------------------------------------------------------------ reporting
    def summary(self) -> dict:
        """Fitted-state summary for logging alongside results (training-set size etc.)."""
        return {
            "config": asdict(self.config) | {"fixed_targets": None if self.config.fixed_targets
                                             is None else len(self.config.fixed_targets)},
            "n_train": len(self.train_ids_),
            "n_expressed_genes": self.n_expressed_,
            "n_expr_features": len(self.expr_genes_),
            "n_mut_features": len(self.mut_genes_),
            "targets": self.target_stats_,
        }

    def state(self) -> dict:
        """Everything fitted, for equality checks in the leakage tests."""
        s = {"expr_genes": self.expr_genes_, "mut_genes": self.mut_genes_,
             "target_genes": self.target_genes_,
             "expr_median": self.expr_median_.to_numpy(), "expr_mean": self.expr_mean_.to_numpy(),
             "expr_scale": self.expr_scale_.to_numpy()}
        if self.mut_genes_:
            s |= {"mut_mean": self.mut_mean_.to_numpy(), "mut_scale": self.mut_scale_.to_numpy()}
        return s
