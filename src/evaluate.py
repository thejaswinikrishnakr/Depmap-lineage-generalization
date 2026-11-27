"""Metrics. All computed per target gene *within each evaluated lineage*.

Predictions are stored in long format, one row per observed (line, gene):
    ModelID, lineage, gene, y, pred          (+ scheme, seed, split)
Long format is needed because target genes are selected per split: under random CV a
lineage's lines are spread over folds whose target lists differ, so each (lineage, gene)
is evaluated on the lines that have a prediction for it, and `n_test` records how many.

Pearson r is undefined (NaN, counted, excluded from r summaries) when n < 3 or the
predictions or targets are constant within the lineage. MSE is always computed.

Pooled random-CV predictions come from 5 different fitted models. A model that is constant
within each split (e.g. the global-mean baseline) would otherwise get a spurious, typically
negative r from fold-to-fold shifts in its training mean (the mean of the training lines moves
opposite to the held-out lines' mean). So when a `split` column is present, r is also
undefined if the predictions are constant within every split.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.preprocess import Dataset

R_THRESHOLD = 0.4
MIN_N_FOR_R = 3
_VAR_EPS = 1e-10


def to_long(data: Dataset, pred: np.ndarray, **extra) -> pd.DataFrame:
    """Observed entries of one split's test set as a long data frame."""
    if pred.shape != data.Y.shape:
        raise ValueError(f"pred shape {pred.shape} != Y shape {data.Y.shape}")
    r, c = np.nonzero(data.M)
    df = pd.DataFrame({
        "ModelID": np.asarray(data.ids)[r],
        "lineage": data.lineage[r],
        "gene": np.asarray(data.target_names)[c],
        "y": data.Y[r, c].astype(np.float32),
        "pred": pred[r, c].astype(np.float32),
    })
    for k, v in extra.items():
        df[k] = v
    return df


def gene_metrics(long: pd.DataFrame, lineages=None) -> pd.DataFrame:
    """Per (lineage, gene): n_test, pearson (NaN if undefined), mse, r_defined."""
    df = long if lineages is None else long[long["lineage"].isin(lineages)]
    has_split = "split" in df.columns
    df = df[["lineage", "gene", "y", "pred"] + (["split"] if has_split else [])].copy()
    df["y"] = df["y"].astype(np.float64)
    df["pred"] = df["pred"].astype(np.float64)
    g = df.groupby(["lineage", "gene"], sort=True, observed=True)
    df["yc"] = df["y"] - g["y"].transform("mean")
    df["pc"] = df["pred"] - g["pred"].transform("mean")
    df["se"] = (df["y"] - df["pred"]) ** 2
    df["yy"], df["pp"], df["yp"] = df["yc"] ** 2, df["pc"] ** 2, df["yc"] * df["pc"]
    if has_split:
        w = df["pred"] - df.groupby(["lineage", "gene", "split"], observed=True)["pred"] \
            .transform("mean")
        df["pw"] = w ** 2
    else:
        df["pw"] = df["pp"]
    agg = df.groupby(["lineage", "gene"], sort=True, observed=True).agg(
        n_test=("y", "size"), mse=("se", "mean"), syy=("yy", "sum"), spp=("pp", "sum"),
        syp=("yp", "sum"), spw=("pw", "sum"))
    n = agg["n_test"]
    defined = ((n >= MIN_N_FOR_R) & (agg["syy"] / n > _VAR_EPS) & (agg["spp"] / n > _VAR_EPS)
               & (agg["spw"] / n > _VAR_EPS))
    r = agg["syp"] / np.sqrt(agg["syy"] * agg["spp"])
    agg["pearson"] = r.where(defined).clip(-1, 1)
    agg["r_defined"] = defined
    return agg[["n_test", "pearson", "mse", "r_defined"]].reset_index()


def lineage_summary(metrics: pd.DataFrame, threshold: float = R_THRESHOLD) -> pd.DataFrame:
    """One row per lineage from per-gene metrics."""
    def f(d):
        r = d["pearson"].dropna()
        return pd.Series({
            "n_genes": len(d),
            "n_evaluable": len(r),
            "n_undefined": int((~d["r_defined"]).sum()),
            "mean_pearson": r.mean() if len(r) else np.nan,
            "median_pearson": r.median() if len(r) else np.nan,
            "n_r_gt": int((r > threshold).sum()),
            "prop_r_gt": (r > threshold).mean() if len(r) else np.nan,
            "mean_mse": d["mse"].mean(),
            "median_n_test": d["n_test"].median(),
        })
    return metrics.groupby("lineage", sort=True).apply(f, include_groups=False).reset_index()


def overall_summary(lin_summary: pd.DataFrame) -> pd.Series:
    """Equal weight per lineage: plain mean over lineage rows."""
    cols = ["mean_pearson", "median_pearson", "prop_r_gt", "mean_mse", "n_undefined"]
    s = lin_summary[cols].mean()
    s["n_lineages"] = len(lin_summary)
    return s


def summarize_seeds(per_seed: dict[int, pd.Series]) -> pd.DataFrame:
    """mean and SD across seeds of the overall (lineage-equal-weight) summaries."""
    df = pd.DataFrame(per_seed).T
    return pd.DataFrame({"mean": df.mean(), "sd": df.std(ddof=1) if len(df) > 1 else np.nan})


def matched_comparison(long_a: pd.DataFrame, long_b: pd.DataFrame,
                       labels=("random", "lolo"), lineages=None) -> pd.DataFrame:
    """Compare two schemes on identical (line, gene) pairs only.

    Keeps the intersection of observed (ModelID, gene) pairs - i.e. the same test lines and
    the genes selected as targets in both settings - then computes per-gene metrics within
    each lineage for both. Returns one row per (lineage, gene) with suffixed columns and
    `delta_pearson` = b - a, `delta_mse` = b - a.
    """
    a, b = labels
    key = ["ModelID", "gene"]
    extra = lambda d: ["split"] if "split" in d.columns else []
    m = long_a[key + ["lineage", "y", "pred"] + extra(long_a)].merge(
        long_b[key + ["pred"] + extra(long_b)], on=key, suffixes=(f"_{a}", f"_{b}"))
    if lineages is not None:
        m = m[m["lineage"].isin(lineages)]
    out = None
    for lab in labels:
        cols = {f"pred_{lab}": "pred", f"split_{lab}": "split"}
        part = m[["lineage", "gene", "y"] + [c for c in cols if c in m.columns]] \
            .rename(columns=cols)
        gm = gene_metrics(part).set_index(["lineage", "gene"])
        gm.columns = [f"{c}_{lab}" if c != "n_test" else c for c in gm.columns]
        out = gm if out is None else out.join(gm.drop(columns="n_test"))
    out["delta_pearson"] = out[f"pearson_{b}"] - out[f"pearson_{a}"]
    out["delta_mse"] = out[f"mse_{b}"] - out[f"mse_{a}"]
    return out.reset_index()
