"""Paired Random/LOLO comparisons by seed."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src import evaluate as ev

KEY = ["ModelID", "gene"]


def _validate_predictions(frame, label):
    needed = {*KEY, "lineage", "y", "pred", "seed", "split"}
    if not needed.issubset(frame):
        raise ValueError(f"{label}: missing columns {sorted(needed - set(frame))}")
    if frame.empty or frame[list(needed)].isna().any().any():
        raise ValueError(f"{label}: empty predictions or null required fields")
    if not np.isfinite(frame[["y", "pred"]].to_numpy(dtype=float)).all():
        raise ValueError(f"{label}: nonfinite labels/predictions")
    if frame.duplicated(["seed", *KEY]).any():
        raise ValueError(f"{label}: duplicate (seed, ModelID, gene) predictions")
    if (frame.groupby(["seed", "ModelID"])["lineage"].nunique() != 1).any():
        raise ValueError(f"{label}: inconsistent lineage for a cell line")


def compare_predictions(random, lolo, lineages=None):
    """Pair observations; compare Pearson only where both are defined."""
    _validate_predictions(random, "random")
    _validate_predictions(lolo, "lolo")
    if set(random.seed) != set(lolo.seed):
        raise ValueError("random and lolo seed sets differ")
    if lineages is not None:
        lineages = list(lineages)
        if not lineages or len(set(lineages)) != len(lineages):
            raise ValueError("lineages must be nonempty and unique")
    genes, summaries, coverage = [], [], []
    for seed in sorted(random.seed.unique()):
        a = random[random.seed == seed]
        b = lolo[lolo.seed == seed]
        wanted = lineages if lineages is not None else sorted(b.lineage.unique())
        for name, frame in (("random", a), ("lolo", b)):
            missing = set(wanted) - set(frame.lineage)
            if missing:
                raise ValueError(f"seed {seed}: {name} missing lineages {sorted(missing)}")
        a, b = a[a.lineage.isin(wanted)], b[b.lineage.isin(wanted)]
        matched = a.merge(b, on=KEY, suffixes=("_random", "_lolo"), validate="one_to_one")
        if matched.empty:
            raise ValueError(f"seed {seed}: no common observed (ModelID, gene) pairs")
        if not (matched.lineage_random == matched.lineage_lolo).all():
            raise ValueError("lineage mismatch for matched prediction rows")
        if not np.allclose(matched.y_random, matched.y_lolo, rtol=0, atol=1e-7):
            raise ValueError("true labels differ between runs; check data provenance")
        gm = ev.matched_comparison(a, b, lineages=wanted)
        gm.insert(0, "seed", seed)
        genes.append(gm)
        for lineage in wanted:
            d = gm[gm.lineage == lineage]
            if d.empty:
                raise ValueError(f"seed {seed}, {lineage}: no matched pairs")
            paired = d[d.r_defined_random & d.r_defined_lolo]
            row = {"seed": seed, "lineage": lineage, "n_genes": len(d),
                   "n_r_paired": len(paired), "n_r_undefined_random": int((~d.r_defined_random).sum()),
                   "n_r_undefined_lolo": int((~d.r_defined_lolo).sum()),
                   "n_genes_n_test_lt20": int((d.n_test < 20).sum()),
                   "min_n_test": int(d.n_test.min()), "median_n_test": float(d.n_test.median()),
                   "delta_pearson": paired.delta_pearson.mean(), "delta_mse": d.delta_mse.mean()}
            for scheme in ("random", "lolo"):
                r = paired[f"pearson_{scheme}"]
                row[f"mean_pearson_{scheme}"] = r.mean()
                row[f"prop_r_gt_04_{scheme}"] = (r > ev.R_THRESHOLD).mean() if len(r) else np.nan
                row[f"mean_mse_{scheme}"] = d[f"mse_{scheme}"].mean()
            summaries.append(row)
            ac, bc = a[a.lineage == lineage], b[b.lineage == lineage]
            mc = matched[matched.lineage_random == lineage]
            coverage.append({"seed": seed, "lineage": lineage,
                             "n_random_pairs": len(ac), "n_lolo_pairs": len(bc),
                             "n_matched_pairs": len(mc), "n_matched_lines": mc.ModelID.nunique(),
                             "n_matched_genes": mc.gene.nunique(),
                             "retained_random_fraction": len(mc) / len(ac),
                             "retained_lolo_fraction": len(mc) / len(bc)})
    return pd.concat(genes, ignore_index=True), pd.DataFrame(summaries), pd.DataFrame(coverage)


def write_comparison(random, lolo, output, lineages=None, metadata=None):
    genes, lineage, coverage = compare_predictions(random, lolo, lineages)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    genes.to_csv(output / "paired_genes.csv", index=False)
    lineage.to_csv(output / "paired_lineages.csv", index=False)
    coverage.to_csv(output / "coverage.csv", index=False)
    metric_cols = [c for c in lineage if c.startswith(("mean_", "delta_", "prop_"))]
    overall = lineage.groupby("seed")[metric_cols].mean()
    overall["n_lineages"] = lineage.groupby("seed").size()
    overall["n_lineages_r_paired"] = lineage.assign(ok=lineage.n_r_paired > 0).groupby("seed").ok.sum()
    overall.to_csv(output / "paired_seeds.csv")
    seed_summary = pd.DataFrame({"mean": overall[metric_cols].mean(),
                                 "sd": overall[metric_cols].std(ddof=1),
                                 "n_seeds": overall[metric_cols].count()})
    seed_summary.to_csv(output / "paired_seed_summary.csv", index_label="metric")
    manifest = {"delta_convention": "LOLO minus Random; negative delta_r / positive delta_mse = worse LOLO",
                "pearson_population": "same pairs, genes defined in both schemes",
                "mse_population": "all matched genes",
                "overall_weighting": "equal weight per lineage; undefined lineage r excluded and counted",
                "n_seeds": int(random.seed.nunique()),
                "single_seed_note": "SD undefined with one seed; pilot is not a final estimate",
                "metadata": metadata or {}}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    return overall


def compare_configs(random_config, lolo_config, output):
    from src.data import REPO
    from src.run_experiment import load_config, run_name
    a, b = load_config(random_config), load_config(lolo_config)
    if (a["scheme"], b["scheme"]) != ("random", "lolo"):
        raise ValueError("pass random config first and lolo second")
    for key in ("model", "features", "model_params", "preprocess"):
        if a[key] != b[key]:
            raise ValueError(f"configs differ in {key}; this command compares schemes only")
    for cfg in (a, b):
        if not cfg["seeds"] or len(set(cfg["seeds"])) != len(cfg["seeds"]):
            raise ValueError("config seeds must be nonempty and unique")
    if set(a["seeds"]) != set(b["seeds"]):
        raise ValueError("config seed sets differ")
    def path(cfg, key):
        p = Path(cfg[key])
        return p if p.is_absolute() else REPO / p
    for key in ("processed", "splits"):
        if path(a, key).resolve() != path(b, key).resolve():
            raise ValueError(f"configs use different {key}")
    def load(cfg):
        parts = []
        for seed in cfg["seeds"]:
            p = path(cfg, "results_dir") / "predictions" / f"{run_name(cfg, seed)}.parquet"
            frame = pd.read_parquet(p)
            if set(frame.seed) != {seed}:
                raise ValueError(f"wrong seed in {p}")
            if not frame["split"].astype(str).str.startswith(cfg["scheme"] + "_").all():
                raise ValueError(f"wrong scheme in {p}")
            parts.append(frame)
        return pd.concat(parts, ignore_index=True)
    lineages = b["eval_lineages"]
    if a["eval_lineages"] is not None and lineages is not None and not set(lineages) <= set(a["eval_lineages"]):
        raise ValueError("random eval_lineages must include lolo eval_lineages")
    return write_comparison(load(a), load(b), output, lineages,
                            {"random_config": a, "lolo_config": b})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("random_config", type=Path)
    parser.add_argument("lolo_config", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(compare_configs(args.random_config, args.lolo_config, args.output).to_string())


if __name__ == "__main__":
    main()
