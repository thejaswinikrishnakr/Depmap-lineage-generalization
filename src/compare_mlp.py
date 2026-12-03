"""MLP analysis and MLP versus Elastic Net comparison (ELASTIC_NET_HANDOVER.txt).

Inputs
  --en    Elastic Net output directory from src.run_elastic_complete. Uses
          predictions/{model}_{features}_{scheme}_seed{s}_complete.parquet for
          elastic_net, global_mean and lineage_mean, and experiment_manifest.json if present.
  --mlp   results_dir of the MLP configs (configs/mlp_*.yaml), holding
          predictions/mlp_{features}_{scheme}_seed{s}_complete.parquet.
  --out   output directory for the tables below.

Comparisons (all paired on identical observed (seed, ModelID, gene) keys):
  mlp_scheme_*    MLP Random versus LOLO           (src.compare_experiments.compare_predictions)
  mlp_feature_*   MLP expr versus expr+mut          (src.compare_elastic_complete.feature_comparison)
  model_*         Elastic Net versus MLP, same scheme and features; Pearson and MSE
  mlp_baseline_*  MLP versus mean baselines, MSE only
  sensitivity_*_min20_*  the same, restricted to genes with >= 20 paired observations
  combined_table.csv     one row per model/features, the handover's suggested results table
Metrics are computed per gene within lineage, averaged over genes, then lineages equally per
seed; summaries give mean, SD and count over seeds. Differences are right minus left
(LOLO - Random, expr+mut - expr, MLP - Elastic Net).

    python -m src.compare_mlp --en <EN output> --mlp results/mlp_complete --out results/mlp_complete/compare
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src import evaluate as ev
from src.compare_elastic_complete import feature_comparison, summarize_pairs, write_summary
from src.compare_experiments import _validate_predictions, compare_predictions

SEEDS = (0, 1, 2)
FEATURES = ("expr", "expr+mut")
SCHEMES = ("random", "lolo")
KEYS = ["seed", "ModelID", "gene"]


def load_predictions(root: Path, model: str, features: str, scheme: str,
                     seeds=SEEDS, tag: str = "complete") -> pd.DataFrame:
    parts = []
    for seed in seeds:
        path = Path(root) / "predictions" / f"{model}_{features}_{scheme}_seed{seed}_{tag}.parquet"
        frame = pd.read_parquet(path)
        if set(frame.seed) != {seed}:
            raise ValueError(f"wrong seed in {path}")
        if not frame["split"].astype(str).str.startswith(scheme + "_").all():
            raise ValueError(f"wrong scheme in {path}")
        parts.append(frame)
    return pd.concat(parts, ignore_index=True)


def check_same_population(left: pd.DataFrame, right: pd.DataFrame, labels, lineages):
    """Both models must have the same observed keys, labels, lineages and split provenance."""
    for frame, label in zip((left, right), labels):
        _validate_predictions(frame, label)
    cols = KEYS + ["lineage", "split", "y"]
    a = left[left.lineage.isin(lineages)][cols].sort_values(KEYS).reset_index(drop=True)
    b = right[right.lineage.isin(lineages)][cols].sort_values(KEYS).reset_index(drop=True)
    if len(a) != len(b) or not a[KEYS].equals(b[KEYS]):
        raise ValueError(f"{labels}: observed (seed, ModelID, gene) keys differ; "
                         "check that both runs used the same splits.json and preprocessing")
    if not (a.lineage.equals(b.lineage) and a.split.astype(str).equals(b.split.astype(str))):
        raise ValueError(f"{labels}: lineage or split provenance differs")
    if not np.allclose(a.y.to_numpy(float), b.y.to_numpy(float), rtol=0, atol=1e-7):
        raise ValueError(f"{labels}: true labels differ; check data provenance")


def model_comparison(left: pd.DataFrame, right: pd.DataFrame, lineages,
                     labels=("elastic_net", "mlp")) -> pd.DataFrame:
    """Per (seed, lineage, gene) metrics for two models on identical observations."""
    check_same_population(left, right, labels, lineages)
    rows = []
    for seed in sorted(left.seed.unique()):
        d = ev.matched_comparison(left[left.seed == seed], right[right.seed == seed],
                                  labels=labels, lineages=lineages)
        rows.append(d.assign(seed=seed))
    return pd.concat(rows, ignore_index=True)


def baseline_comparison(model: pd.DataFrame, baseline: pd.DataFrame, name: str, lineages):
    """MSE of the MLP versus a mean baseline (baseline Pearson is undefined by design)."""
    g = model_comparison(model, baseline, lineages, labels=("mlp", name))
    if g[f"r_defined_{name}"].any():
        raise ValueError(f"{name} Pearson must be undefined")
    g = g.rename(columns={f"mse_{name}": "mse_baseline"}).assign(baseline=name)
    g["delta_mse"] = g["mse_mlp"] - g["mse_baseline"]          # negative = MLP better
    return g[["seed", "baseline", "lineage", "gene", "n_test", "mse_mlp", "mse_baseline",
              "delta_mse"]]


def _write(genes, groups, left, right, out: Path, name: str, min20: bool = True):
    genes.to_csv(out / f"{name}_genes.csv", index=False)
    lin = summarize_pairs(genes, groups + ["seed", "lineage"], left, right)
    lin.to_csv(out / f"{name}_lineages.csv", index=False)
    seeds = write_summary(lin, out / name, groups)
    if min20:
        sens = summarize_pairs(genes[genes.n_test >= 20], groups + ["seed", "lineage"], left, right)
        sens.to_csv(out / f"sensitivity_{name}_min20_lineages.csv", index=False)
        write_summary(sens, out / f"sensitivity_{name}_min20", groups)
    return seeds


def check_inputs(en_dir: Path, processed: Path) -> dict:
    """If the EN manifest is available, confirm the local inputs match its hashes.

    The manifest stores the Elastic Net machine's absolute paths, so files are matched by
    name (crispr.parquet, splits.json, ...) inside the local `processed` directory. Parquet
    bytes can differ across pyarrow versions even when the contents are identical; if only
    parquet files mismatch, compare their contents before trusting or rejecting the pairing.
    """
    manifest_path = en_dir / "experiment_manifest.json"
    if not manifest_path.exists():
        return {"en_manifest": "not found; input hashes NOT checked"}
    from src.run_formal import sha256
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    mismatched = []
    for remote, expected in manifest["protocol"]["input_sha256"].items():
        local = Path(processed) / Path(remote.replace("\\", "/")).name
        if not local.exists() or sha256(local) != expected:
            mismatched.append(str(local))
    if mismatched:
        raise ValueError(f"inputs differ from the Elastic Net run: {mismatched}")
    return {"en_manifest": _portable(manifest_path), "input_sha256": "match",
            "processed": _portable(processed), "lineages": manifest["protocol"]["lineages"]}


def _portable(path) -> str:
    """Path relative to the repository when inside it, so committed provenance carries no
    machine- or user-specific prefix; otherwise just the final path component."""
    path = Path(path).resolve()
    try:
        return path.relative_to(Path(__file__).resolve().parents[1]).as_posix()
    except ValueError:
        return path.name


def analyze(en_dir: Path, mlp_dir: Path, out: Path, seeds=SEEDS, lineages=None,
            processed: Path | None = None) -> pd.DataFrame:
    en_dir, mlp_dir, out = Path(en_dir), Path(mlp_dir), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    from src.data import DEFAULT_OUT
    provenance = check_inputs(en_dir, Path(processed) if processed else DEFAULT_OUT)
    lineages = list(lineages or provenance.get("lineages") or [])
    if not lineages:
        raise ValueError("pass --lineages or provide the EN experiment_manifest.json")

    load_en = lambda m, f, s: load_predictions(en_dir, m, f, s, seeds)
    load_mlp = lambda f, s: load_predictions(mlp_dir, "mlp", f, s, seeds)

    scheme_genes, coverage, feature_genes, model_genes, base_genes = [], [], [], [], []
    for features in FEATURES:
        r, l = load_mlp(features, "random"), load_mlp(features, "lolo")
        g, _, c = compare_predictions(r, l, lineages)
        scheme_genes.append(g.assign(features=features))
        coverage.append(c.assign(features=features))
        for scheme, mlp in (("random", r), ("lolo", l)):
            en = load_en("elastic_net", features, scheme)
            model_genes.append(model_comparison(en, mlp, lineages)
                               .assign(features=features, scheme=scheme))
            for name in (["global_mean", "lineage_mean"] if scheme == "random" else ["global_mean"]):
                base = load_en(name, "expr", scheme)
                base_genes.append(baseline_comparison(mlp, base, name, lineages)
                                  .assign(features=features, scheme=scheme))
    for scheme in SCHEMES:
        a, b = load_mlp("expr", scheme), load_mlp("expr+mut", scheme)
        feature_genes.append(feature_comparison(a, b, lineages).assign(scheme=scheme))

    pd.concat(coverage, ignore_index=True).to_csv(out / "mlp_paired_coverage.csv", index=False)
    sch = _write(pd.concat(scheme_genes, ignore_index=True), ["features"], "random", "lolo",
                 out, "mlp_scheme")
    fea = _write(pd.concat(feature_genes, ignore_index=True), ["scheme"], "expr", "expr_mut",
                 out, "mlp_feature")
    _write(pd.concat(model_genes, ignore_index=True), ["features", "scheme"], "elastic_net",
           "mlp", out, "model")

    bg = pd.concat(base_genes, ignore_index=True)
    bg.to_csv(out / "mlp_baseline_genes.csv", index=False)
    bl = bg.groupby(["features", "scheme", "baseline", "seed", "lineage"])[
        ["mse_mlp", "mse_baseline", "delta_mse"]].mean().reset_index()
    bl.to_csv(out / "mlp_baseline_lineages.csv", index=False)
    bs = bl.groupby(["features", "scheme", "baseline", "seed"])[
        ["mse_mlp", "mse_baseline", "delta_mse"]].mean().reset_index()
    bs["relative_mse_improvement"] = (bs.mse_baseline - bs.mse_mlp) / bs.mse_baseline
    bs.to_csv(out / "mlp_baseline_seeds.csv", index=False)
    bs.groupby(["features", "scheme", "baseline"]).agg(
        {c: ["mean", "std", "count"] for c in ["mse_mlp", "mse_baseline", "delta_mse",
                                               "relative_mse_improvement"]}) \
        .to_csv(out / "mlp_baseline_summary.csv")

    table = combined_table(en_dir, sch, fea, bs)
    table.to_csv(out / "combined_table.csv", index=False)
    (out / "provenance.json").write_text(json.dumps(
        provenance | {"seeds": list(seeds), "n_lineages": len(lineages),
                      "difference_convention": "LOLO - Random; expr+mut - expr; MLP - Elastic Net",
                      "pearson_population": "genes with r defined in both compared settings",
                      "mse_population": "all paired genes",
                      "uncertainty": "3-seed SD describes split variation, not a confidence interval"},
        indent=2), encoding="utf-8")
    return table


def _mean_sd(seeds: pd.DataFrame, col: str, mask=None) -> str:
    v = seeds[col] if mask is None else seeds.loc[mask, col]
    return f"{v.mean():.4f} ± {v.std(ddof=1):.4f}" if len(v) > 1 else f"{v.mean():.4f}"


def combined_table(en_dir: Path, mlp_scheme: pd.DataFrame, mlp_feature: pd.DataFrame,
                   mlp_base: pd.DataFrame) -> pd.DataFrame:
    """Handover's suggested table: rows per model/features, mean ± SD across seeds.
    Elastic Net rows come from its committed seed tables, if present in --en."""
    rows = []
    def scheme_rows(model, sch, fea):
        for features in FEATURES:
            s = sch[sch.features == features]
            row = {"model": model, "features": features}
            for col in ["mean_pearson_random", "mean_pearson_lolo", "mean_mse_random",
                        "mean_mse_lolo", "delta_pearson", "delta_mse", "prop_r_gt04_random",
                        "prop_r_gt04_lolo"]:
                row[col] = _mean_sd(s, col) if col in s else ""
            if fea is not None and features == "expr+mut":
                for scheme in SCHEMES:
                    f = fea[fea.scheme == scheme]
                    row[f"mutation_delta_pearson_{scheme}"] = _mean_sd(f, "delta_pearson")
                    row[f"mutation_delta_mse_{scheme}"] = _mean_sd(f, "delta_mse")
            rows.append(row)
    en_sch, en_fea = en_dir / "paired_scheme_seeds.csv", en_dir / "paired_feature_seeds.csv"
    if en_sch.exists() and en_fea.exists():
        scheme_rows("elastic_net", pd.read_csv(en_sch), pd.read_csv(en_fea))
    scheme_rows("mlp", mlp_scheme, mlp_feature)
    base = mlp_base[mlp_base.features == "expr"]
    for name in ["global_mean", "lineage_mean"]:
        row = {"model": name, "features": "-"}
        for scheme in SCHEMES:
            m = (base.baseline == name) & (base.scheme == scheme)
            row[f"mean_mse_{scheme}"] = _mean_sd(base, "mse_baseline", m) if m.any() else "n/a"
        rows.append(row)
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--en", type=Path, required=True)
    ap.add_argument("--mlp", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--lineages", nargs="*", help="default: from the EN manifest")
    ap.add_argument("--processed", type=Path, default=None,
                    help="local data/processed used for the MLP run (default: data/processed)")
    args = ap.parse_args(argv)
    print(analyze(args.en, args.mlp, args.out, lineages=args.lineages,
                  processed=args.processed).to_string(index=False))


if __name__ == "__main__":
    main()
