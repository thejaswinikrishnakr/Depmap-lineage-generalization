"""Fixed train / val / test splits over ModelIDs.

Schemes
  random : 5-fold CV over all matched lines, one partition per seed (0, 1, 2).
  lolo   : leave-one-lineage-out; each lineage with >= MIN_LINEAGE_SIZE lines is a test set.
           Smaller lineages always stay in training. The held-out lineage is the same for
           every seed; the seed only changes the validation subset.
Validation (HANDOVER decision #3): a seeded random `val_frac` subset of the non-test lines,
in both schemes. Models fit preprocessing on `train` (which excludes `val`), tune on `val`.

Splits are written once to data/processed/splits.json so every model/feature set uses the
identical splits:
    python -m src.splits                 # writes data/processed/splits.json
    splits = load_splits()               # list[Split]
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.data import DEFAULT_OUT, LINEAGE_COL, MIN_LINEAGE_SIZE

SEEDS = (0, 1, 2)
N_FOLDS = 5
VAL_FRAC = 0.15
DEFAULT_SPLITS = DEFAULT_OUT / "splits.json"


@dataclass(frozen=True)
class Split:
    scheme: str            # "random" | "lolo"
    seed: int
    fold: str              # "0".."4" for random, lineage name for lolo
    train: tuple[str, ...]
    val: tuple[str, ...]
    test: tuple[str, ...]

    @property
    def name(self) -> str:
        fold = self.fold.replace("/", "-").replace(" ", "_")
        return f"{self.scheme}_seed{self.seed}_{fold}"

    @property
    def sizes(self) -> dict:
        return {"n_train": len(self.train), "n_val": len(self.val), "n_test": len(self.test)}


def _carve_val(pool: np.ndarray, rng: np.random.Generator, val_frac: float):
    """Split `pool` (sorted ids) into (train, val) with a random val subset."""
    n_val = int(round(val_frac * len(pool)))
    perm = rng.permutation(len(pool))
    val = np.sort(pool[perm[:n_val]])
    train = np.sort(pool[perm[n_val:]])
    return tuple(train), tuple(val)


def random_cv_splits(samples: pd.DataFrame, seed: int, n_folds: int = N_FOLDS,
                     val_frac: float = VAL_FRAC) -> list[Split]:
    ids = np.sort(samples.index.to_numpy(dtype=str))
    rng = np.random.default_rng([seed, 0])
    folds = np.array_split(rng.permutation(len(ids)), n_folds)
    out = []
    for k, test_pos in enumerate(folds):
        test = np.sort(ids[test_pos])
        pool = np.setdiff1d(ids, test)
        train, val = _carve_val(pool, np.random.default_rng([seed, 1, k]), val_frac)
        out.append(Split("random", seed, str(k), train, val, tuple(test)))
    return out


def lolo_lineages(samples: pd.DataFrame, min_size: int = MIN_LINEAGE_SIZE) -> list[str]:
    counts = samples[LINEAGE_COL].value_counts()
    return sorted(counts[counts >= min_size].index)


def lolo_splits(samples: pd.DataFrame, seed: int, min_size: int = MIN_LINEAGE_SIZE,
                val_frac: float = VAL_FRAC) -> list[Split]:
    ids = np.sort(samples.index.to_numpy(dtype=str))
    lin = samples.loc[ids, LINEAGE_COL].to_numpy()
    out = []
    for j, lineage in enumerate(lolo_lineages(samples, min_size)):
        test = ids[lin == lineage]
        pool = ids[lin != lineage]
        train, val = _carve_val(pool, np.random.default_rng([seed, 2, j]), val_frac)
        out.append(Split("lolo", seed, lineage, train, val, tuple(test)))
    return out


def make_splits(samples: pd.DataFrame, seeds=SEEDS, n_folds: int = N_FOLDS,
                val_frac: float = VAL_FRAC, min_size: int = MIN_LINEAGE_SIZE) -> list[Split]:
    out = []
    for s in seeds:
        out += random_cv_splits(samples, s, n_folds, val_frac)
        out += lolo_splits(samples, s, min_size, val_frac)
    return out


def save_splits(splits: list[Split], path: Path = DEFAULT_SPLITS, meta: dict | None = None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"meta": meta or {},
               "splits": [{"scheme": s.scheme, "seed": s.seed, "fold": s.fold,
                           "train": list(s.train), "val": list(s.val), "test": list(s.test)}
                          for s in splits]}
    with open(path, "w") as f:
        json.dump(payload, f)


def load_splits(path: Path = DEFAULT_SPLITS, scheme: str | None = None,
                seed: int | None = None) -> list[Split]:
    with open(path) as f:
        payload = json.load(f)
    splits = [Split(d["scheme"], d["seed"], d["fold"], tuple(d["train"]), tuple(d["val"]),
                    tuple(d["test"])) for d in payload["splits"]]
    return [s for s in splits if (scheme is None or s.scheme == scheme)
            and (seed is None or s.seed == seed)]


def main(argv=None) -> None:
    from src.data import load_processed
    ap = argparse.ArgumentParser(description="Write fixed splits to JSON.")
    ap.add_argument("--processed", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--out", type=Path, default=DEFAULT_SPLITS)
    args = ap.parse_args(argv)

    samples = load_processed(args.processed)["samples"]
    splits = make_splits(samples)
    meta = {"seeds": list(SEEDS), "n_folds": N_FOLDS, "val_frac": VAL_FRAC,
            "min_lineage_size": MIN_LINEAGE_SIZE, "n_lines": len(samples),
            "lolo_lineages": lolo_lineages(samples)}
    save_splits(splits, args.out, meta)
    rows = pd.DataFrame([{"name": s.name, **s.sizes} for s in splits])
    print(rows.groupby(rows["name"].str.split("_").str[0])[["n_train", "n_val", "n_test"]]
          .describe().loc[:, (slice(None), ["min", "max"])])
    print(f"wrote {len(splits)} splits -> {args.out}")


if __name__ == "__main__":
    sys.exit(main())
