"""Entry point: one config = one model x feature set x scheme, over its seeds.

    python -m src.run_experiment configs/baseline_global_expr_random.yaml          # everything
    python -m src.run_experiment CONFIG --n-tasks                                    # print #splits
    python -m src.run_experiment CONFIG --task-id $SLURM_ARRAY_TASK_ID               # one split
    python -m src.run_experiment CONFIG --aggregate                                  # after array

Per split: fit Preprocessor on split.train -> transform train/val/test -> model.fit(train, val)
-> model.predict(test). Test predictions are kept in long format and, per seed, pooled over
splits (random CV: the 5 folds cover every line once) before computing metrics per lineage.

Outputs (run = {model}_{features}_{scheme}_seed{s}[_{tag}]):
    results/{run}.csv                    per (lineage, gene): n_test, pearson, mse, n_train ...
    results/summary/{run}_lineages.csv   per lineage summary
    results/summary/{run}_splits.csv     per split sizes / preprocessing / runtime
    results/predictions/{run}.parquet    long-format test predictions (git-ignored)

Config keys (YAML):
    model: global_mean | lineage_mean | elastic_net | mlp
    model_params: {}            # passed to the model constructor
    features: expr | expr+mut
    scheme: random | lolo
    seeds: [0, 1, 2]
    preprocess: {}              # PreprocessConfig overrides (n_features, n_targets, ...)
    eval_lineages: null         # null = all lineages with >= 20 lines; a list restricts
                                # evaluation and (under lolo) which lineages are held out
    tag: ""                     # suffix for output names, e.g. "debug"
    splits: data/processed/splits.json
    processed: data/processed
    results_dir: results
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src import evaluate as ev
from src.data import REPO, load_processed
from src.models import REQUIRES_SEEN_LINEAGE, get_model
from src.preprocess import Preprocessor, PreprocessConfig
from src.splits import Split, load_splits, lolo_lineages

FEATURES = {"expr": False, "expr+mut": True}
DEFAULTS = {"model_params": {}, "seeds": [0, 1, 2], "preprocess": {}, "eval_lineages": None,
            "tag": "", "splits": "data/processed/splits.json", "processed": "data/processed",
            "results_dir": "results"}


# --------------------------------------------------------------------------- config
def load_config(path) -> dict:
    with open(path) as f:
        cfg = DEFAULTS | (yaml.safe_load(f) or {})
    for k in ["model", "features", "scheme"]:
        if k not in cfg:
            raise ValueError(f"config missing {k!r}")
    if cfg["features"] not in FEATURES:
        raise ValueError(f"features must be one of {list(FEATURES)}")
    if cfg["scheme"] not in {"random", "lolo"}:
        raise ValueError("scheme must be 'random' or 'lolo'")
    if cfg["model"] in REQUIRES_SEEN_LINEAGE and cfg["scheme"] == "lolo":
        raise ValueError(f"{cfg['model']} is undefined for unseen lineages (random CV only)")
    return cfg


def run_name(cfg: dict, seed: int) -> str:
    tag = f"_{cfg['tag']}" if cfg.get("tag") else ""
    return f"{cfg['model']}_{cfg['features']}_{cfg['scheme']}_seed{seed}{tag}"


def _path(cfg, key) -> Path:
    p = Path(cfg[key])
    return p if p.is_absolute() else REPO / p


def select_splits(cfg: dict, all_splits: list[Split], eval_lineages: list[str]) -> list[Split]:
    """Ordered (seed, split) list for this config - the job-array task index runs over it."""
    out = []
    for seed in cfg["seeds"]:
        sp = [s for s in all_splits if s.scheme == cfg["scheme"] and s.seed == seed]
        if cfg["scheme"] == "lolo":
            sp = [s for s in sp if s.fold in eval_lineages]
        if not sp:
            raise ValueError(f"no {cfg['scheme']} splits for seed {seed}")
        out += sp
    return out


# --------------------------------------------------------------------------- running
def run_split(cfg: dict, tables: dict, split: Split) -> tuple[pd.DataFrame, dict]:
    t0 = time.time()
    pcfg = PreprocessConfig.from_dict(cfg["preprocess"] | {"use_mutations":
                                                           FEATURES[cfg["features"]]})
    pre = Preprocessor(pcfg).fit(tables, list(split.train))
    train, val, test = (pre.transform(tables, list(ids))
                        for ids in (split.train, split.val, split.test))
    t1 = time.time()
    model = get_model(cfg["model"], cfg["model_params"], seed=split.seed)
    model.fit(train, val)
    pred = model.predict(test)
    if pred.shape != test.Y.shape or not np.isfinite(pred).all():
        raise ValueError(f"{split.name}: bad predictions {pred.shape}, finite="
                         f"{np.isfinite(pred).all()}")
    long = ev.to_long(test, pred, split=split.name, seed=split.seed)
    ps = pre.summary()
    info = {"split": split.name, "scheme": split.scheme, "seed": split.seed, "fold": split.fold,
            **split.sizes, "n_features": train.X.shape[1], "n_expr_features":
            ps["n_expr_features"], "n_mut_features": ps["n_mut_features"],
            "n_targets": len(test.target_names), "preprocess_s": round(t1 - t0, 1),
            "model_s": round(time.time() - t1, 1)}
    if hasattr(model, "summary"):
        info["model_summary"] = json.dumps(model.summary(), default=str)
    print(f"  {split.name}: train {info['n_train']} val {info['n_val']} test {info['n_test']} "
          f"| p={info['n_features']} m={info['n_targets']} | {info['preprocess_s']}s + "
          f"{info['model_s']}s", flush=True)
    return long, info


def aggregate_seed(cfg: dict, seed: int, long: pd.DataFrame, info: pd.DataFrame,
                   eval_lineages: list[str]) -> pd.Series:
    name = run_name(cfg, seed)
    res = _path(cfg, "results_dir")
    (res / "summary").mkdir(parents=True, exist_ok=True)
    (res / "predictions").mkdir(parents=True, exist_ok=True)

    long.to_parquet(res / "predictions" / f"{name}.parquet", index=False)
    metrics = ev.gene_metrics(long, eval_lineages)

    # training-set size per lineage: mean over the splits that contributed its test lines
    contrib = (long[["lineage", "split"]].drop_duplicates()
               .merge(info[["split", "n_train"]], on="split"))
    n_train = contrib.groupby("lineage")["n_train"].mean().rename("n_train")
    metrics = metrics.merge(n_train, on="lineage", how="left")
    for k in ["model", "features", "scheme"]:
        metrics[k] = cfg[k]
    metrics["seed"] = seed
    metrics.to_csv(res / f"{name}.csv", index=False)

    lin = ev.lineage_summary(metrics).merge(n_train, on="lineage", how="left")
    lin.to_csv(res / "summary" / f"{name}_lineages.csv", index=False)
    info.to_csv(res / "summary" / f"{name}_splits.csv", index=False)
    overall = ev.overall_summary(lin)
    print(f"[{name}] lineages={int(overall['n_lineages'])} "
          f"mean r={overall['mean_pearson']:.3f} prop r>{ev.R_THRESHOLD}="
          f"{overall['prop_r_gt']:.3f} MSE={overall['mean_mse']:.4f} "
          f"undefined/lineage={overall['n_undefined']:.0f}", flush=True)
    return overall


def _setup(cfg, tables=None, splits=None):
    tables = tables if tables is not None else load_processed(_path(cfg, "processed"))
    splits = splits if splits is not None else load_splits(_path(cfg, "splits"))
    eligible = lolo_lineages(tables["samples"])
    ev_lin = cfg["eval_lineages"] or eligible
    bad = set(ev_lin) - set(eligible)
    if bad:
        raise ValueError(f"eval_lineages not eligible (>=20 lines): {sorted(bad)}")
    return tables, select_splits(cfg, splits, ev_lin), list(ev_lin)


def run(cfg: dict, tables=None, splits=None) -> pd.DataFrame:
    """Run every split of the config in-process and aggregate. Returns seeds summary."""
    tables, todo, ev_lin = _setup(cfg, tables, splits)
    overall = {}
    for seed in cfg["seeds"]:
        parts = [run_split(cfg, tables, s) for s in todo if s.seed == seed]
        long = pd.concat([p[0] for p in parts], ignore_index=True)
        info = pd.DataFrame([p[1] for p in parts])
        overall[seed] = aggregate_seed(cfg, seed, long, info, ev_lin)
    summary = ev.summarize_seeds(overall)
    print(summary.round(4).to_string())
    return summary


def _parts_dir(cfg) -> Path:
    return _path(cfg, "results_dir") / "predictions" / "parts" / run_name(cfg, "X")


def run_task(cfg: dict, task_id: int, tables=None, splits=None) -> None:
    tables, todo, _ = _setup(cfg, tables, splits)
    if not 0 <= task_id < len(todo):
        raise IndexError(f"task {task_id} out of range (n_tasks={len(todo)})")
    split = todo[task_id]
    long, info = run_split(cfg, tables, split)
    d = _parts_dir(cfg)
    d.mkdir(parents=True, exist_ok=True)
    long.to_parquet(d / f"{split.name}.parquet", index=False)
    with open(d / f"{split.name}.json", "w") as f:
        json.dump(info, f)


def aggregate_tasks(cfg: dict, tables=None, splits=None) -> pd.DataFrame:
    tables, todo, ev_lin = _setup(cfg, tables, splits)
    d = _parts_dir(cfg)
    missing = [s.name for s in todo if not (d / f"{s.name}.parquet").exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} split results missing in {d}: {missing[:5]}")
    overall = {}
    for seed in cfg["seeds"]:
        names = [s.name for s in todo if s.seed == seed]
        long = pd.concat([pd.read_parquet(d / f"{n}.parquet") for n in names],
                         ignore_index=True)
        info = pd.DataFrame([json.load(open(d / f"{n}.json")) for n in names])
        overall[seed] = aggregate_seed(cfg, seed, long, info, ev_lin)
    summary = ev.summarize_seeds(overall)
    print(summary.round(4).to_string())
    return summary


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Run one experiment config.")
    ap.add_argument("config", type=Path)
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--n-tasks", action="store_true", help="print number of splits and exit")
    g.add_argument("--task-id", type=int, help="run a single split (job-array index)")
    g.add_argument("--aggregate", action="store_true", help="combine job-array outputs")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    if args.n_tasks:
        splits = load_splits(_path(cfg, "splits"))
        samples = load_processed(_path(cfg, "processed"))["samples"]
        ev_lin = cfg["eval_lineages"] or lolo_lineages(samples)
        print(len(select_splits(cfg, splits, ev_lin)))
    elif args.task_id is not None:
        run_task(cfg, args.task_id)
    elif args.aggregate:
        aggregate_tasks(cfg)
    else:
        print(f"config {args.config}: {cfg['model']} / {cfg['features']} / {cfg['scheme']} / "
              f"seeds {cfg['seeds']}", flush=True)
        run(cfg)


if __name__ == "__main__":
    sys.exit(main())
