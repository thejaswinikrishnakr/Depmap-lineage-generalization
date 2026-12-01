"""Run the expression-only pilot and paired analysis."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.compare_experiments import compare_configs
from src.data import REPO, load_processed
from src.run_experiment import load_config, run
from src.splits import load_splits, make_splits, save_splits


def synthetic_tables():
    rng = np.random.default_rng(6301)
    n, p, m = 160, 64, 24
    ids = pd.Index([f"SYNTHETIC-{i:04d}" for i in range(n)], name="ModelID")
    lineage = np.repeat(["Synthetic-A", "Synthetic-B", "Synthetic-C", "Synthetic-D"], 40)
    x = rng.normal(size=(n, p))
    coef = np.zeros((p, m))
    coef[:8] = rng.normal(scale=0.12, size=(8, m))
    y = x @ coef + rng.normal(scale=0.05, size=(n, m))
    y[:, 12:] += np.repeat([-0.15, 0.15, -0.1, 0.1], 40)[:, None]
    y[rng.random(y.shape) < 0.025] = np.nan
    expression = x + 4.0
    expression[rng.random(expression.shape) < 0.01] = np.nan
    return {"expression": pd.DataFrame(expression.astype("float32"), index=ids,
                                       columns=[f"E{i}" for i in range(p)]),
            "crispr": pd.DataFrame(y.astype("float32"), index=ids, columns=[f"G{i}" for i in range(m)]),
            "mutation": pd.DataFrame(np.zeros((n, 1), dtype="int8"), index=ids, columns=["M0"]),
            "samples": pd.DataFrame({"OncotreeLineage": lineage}, index=ids)}


def validate_splits(splits, samples, seed, lineages):
    """Check split coverage and partition isolation."""
    ids = set(samples.index)
    chosen = [s for s in splits if s.seed == seed and
              (s.scheme == "random" or (s.scheme == "lolo" and s.fold in lineages))]
    if len({s.name for s in chosen}) != len(chosen):
        raise ValueError("duplicate split names")
    for s in chosen:
        tr, va, te = set(s.train), set(s.val), set(s.test)
        if not tr or not va or not te or any(len(v) != len(set(v)) for v in (s.train, s.val, s.test)):
            raise ValueError(f"{s.name}: empty partition or duplicate IDs")
        if tr & va or tr & te or va & te or tr | va | te != ids:
            raise ValueError(f"{s.name}: split overlap or incorrect sample coverage")
        if s.scheme == "lolo":
            expected = set(samples.index[samples.OncotreeLineage == s.fold])
            if te != expected:
                raise ValueError(f"{s.name}: held-out lineage is not isolated")
    random = [s for s in chosen if s.scheme == "random"]
    tests = [i for s in random for i in s.test]
    if len(random) != 5 or len(tests) != len(set(tests)) or set(tests) != ids:
        raise ValueError("random CV must contain five folds covering each sample once")
    if sorted(s.fold for s in chosen if s.scheme == "lolo") != sorted(lineages):
        raise ValueError("missing/duplicate LOLO lineage folds")


def _sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed", type=Path, default=REPO / "data/processed")
    parser.add_argument("--splits", type=Path, default=REPO / "data/processed/splits.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--lineages", nargs="+", default=["Lung", "Breast"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--synthetic", action="store_true")
    args = parser.parse_args(argv)
    out = args.output.resolve()
    if out.exists() and any(out.iterdir()):
        raise ValueError(f"refusing to overwrite nonempty output directory: {out}")
    started = time.time()
    if args.synthetic:
        tables = synthetic_tables()
        lineages = ["Synthetic-A", "Synthetic-B"]
        splits = make_splits(tables["samples"], seeds=[args.seed])
        processed, split_path = out / "synthetic_data", out / "synthetic_data/splits.json"
        processed.mkdir(parents=True, exist_ok=True)
        for name, frame in tables.items():
            frame.to_parquet(processed / f"{name}.parquet")
        save_splits(splits, split_path, meta={"synthetic": True})
        features, targets = 50, 12
    else:
        processed, split_path = args.processed.resolve(), args.splits.resolve()
        tables, splits = load_processed(processed), load_splits(split_path)
        lineages, features, targets = args.lineages, 500, 50
    if len(lineages) != len(set(lineages)):
        raise ValueError("lineages must be unique")
    validate_splits(splits, tables["samples"], args.seed, lineages)
    for name in lineages:
        if int((tables["samples"].OncotreeLineage == name).sum()) < 20:
            raise ValueError(f"{name}: need at least 20 matched samples")
    out.mkdir(parents=True, exist_ok=True)
    base = {"model": "elastic_net", "features": "expr", "seeds": [args.seed],
            "preprocess": {"n_features": features, "n_targets": targets},
            "model_params": {"alphas": [0.001, 0.01, 0.1], "l1_ratios": [0.1, 0.5, 0.9],
                             "max_iter": 10000, "tol": 0.0001},
            "eval_lineages": lineages, "tag": "synthetic_pilot" if args.synthetic else "pilot",
            "processed": str(processed), "splits": str(split_path), "results_dir": str(out)}
    manifest = {"data_kind": "SYNTHETIC_INTEGRATION_ONLY" if args.synthetic else "USER_PROVIDED_DEPMAP",
                "status": "running", "python": platform.python_version(),
                "packages": {p: importlib.metadata.version(p) for p in
                             ["numpy", "pandas", "scipy", "scikit-learn", "pyarrow", "PyYAML"]},
                "n_samples": len(tables["samples"]), "lineages": lineages,
                "config": base, "input_sha256": {str(p): _sha256(p) for p in
                  [split_path, *(processed / f"{n}.parquet" for n in tables)]}}
    manifest_path = out / "pilot_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    configs = []
    try:
        for scheme in ("random", "lolo"):
            p = out / f"config_{scheme}.yaml"
            p.write_text(yaml.safe_dump(base | {"scheme": scheme}, sort_keys=False), encoding="utf-8")
            configs.append(p)
            run(load_config(p), tables=tables, splits=splits)
        overall = compare_configs(*configs, out / "paired")
        print("\nPAIRED RESULTS (LOLO minus Random):\n" + overall.to_string())
        manifest["status"] = "complete"
    except Exception as exc:
        manifest.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        manifest["elapsed_seconds"] = round(time.time() - started, 3)
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
