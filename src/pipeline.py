"""Run the whole pipeline: raw DepMap CSVs -> Elastic Net, MLP and baselines -> comparison tables.

    python -m src.pipeline status                  # what is done, what would run
    python -m src.pipeline run                     # run all remaining steps on this machine
    python -m src.pipeline run --slurm [options]   # submit them as Slurm jobs instead
    python -m src.pipeline check                   # 5-minute install check (tests + tiny MLP run)

Run with the project environment's Python, from anywhere inside the repository. Steps:

    preprocess  data/raw/*.csv -> data/processed/*.parquet                     CPU, ~1 min
    splits      -> data/processed/splits.json, then the test suite             CPU, ~2 min
    elastic     Elastic Net + baselines, validation, paired analysis, figures  GPU ~5 h (CPU: days)
    mlp_*       4 MLP configs (expr / expr+mut x random / lolo)                GPU ~1 h total
    compare     MLP vs Elastic Net vs baselines -> combined_table.csv          CPU, ~10-30 min

A step is skipped when its output exists. `elastic` and the `mlp_*` steps checkpoint every split,
so rerunning `run` after an interruption continues where it stopped. On a CUDA GPU the models
use it automatically (Elastic Net via CuPy, MLP via PyTorch); otherwise they run on CPU.
With --slurm, every remaining step becomes one job that waits for the jobs it needs
(afterok); partitions, GPU requests, account and time limits are options, not assumptions.
Logs go to logs/.
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RAW_FILES = ["CRISPRGeneEffect.csv", "OmicsExpressionTPMLogp1HumanProteinCodingGenes.csv",
             "OmicsSomaticMutationsMatrixDamaging.csv", "Model.csv"]
PROCESSED = ["crispr", "expression", "mutation", "samples"]
MLP_CONFIGS = ["mlp_expr_random", "mlp_expr_lolo", "mlp_expr+mut_random", "mlp_expr+mut_lolo"]
LOGS = REPO / "logs"


@dataclass
class Paths:
    raw: Path = REPO / "data" / "raw"
    processed: Path = REPO / "data" / "processed"
    elastic: Path = REPO / "results" / "elastic_net"
    mlp: Path = REPO / "results" / "mlp_complete"        # results_dir of configs/mlp_*.yaml

    @property
    def compare(self) -> Path:
        return self.mlp / "compare"


@dataclass
class Step:
    name: str
    needs: list[str]
    gpu: bool
    time: str            # Slurm time limit
    mem: str
    cpus: int
    done: bool = False
    detail: str = ""
    extra: dict = field(default_factory=dict)


# ----------------------------------------------------------------------------- status
def _elastic_status(paths: Paths) -> str:
    m = paths.elastic / "experiment_manifest.json"
    if not m.exists():
        return "not started"
    try:
        d = json.loads(m.read_text(encoding="utf-8"))
        return f"{d.get('status')} ({d.get('completed_splits', 0)}/75 splits)"
    except (OSError, ValueError):
        return "unreadable manifest"


def _mlp_done(paths: Paths, config: str) -> tuple[bool, str]:
    pred = paths.mlp / "predictions"
    done = all((pred / f"{config}_seed{s}_complete.parquet").exists() for s in (0, 1, 2))
    parts = pred / "parts" / f"{config}_seedX_complete"
    n_parts = len(list(parts.glob("*.parquet"))) if parts.exists() else 0
    return done, ("aggregated" if done else f"{n_parts} splits done")


def plan(paths: Paths, args) -> list[Step]:
    steps = [
        Step("preprocess", [], False, "01:00:00", "32G", 2),
        Step("splits", ["preprocess"], False, "01:00:00", "16G", 2),
        Step("elastic", ["splits"], True, args.time_elastic, "32G", 4),
        *[Step(c, ["splits"], True, args.time_mlp, "32G", 4) for c in MLP_CONFIGS],
        Step("compare", ["elastic", *MLP_CONFIGS], False, "02:00:00", "16G", 4),
    ]
    by = {s.name: s for s in steps}
    p = by["preprocess"]
    p.done = all((paths.processed / f"{n}.parquet").exists() for n in PROCESSED)
    p.detail = "parquet files exist" if p.done else "to run"
    s = by["splits"]
    s.done = (paths.processed / "splits.json").exists()
    s.detail = "splits.json exists" if s.done else "to run"
    e = by["elastic"]
    st = _elastic_status(paths)
    e.done, e.detail = st.startswith("complete"), st
    for c in MLP_CONFIGS:
        by[c].done, by[c].detail = _mlp_done(paths, c)
    c = by["compare"]
    upstream_rerun = any(not by[n].done for n in c.needs)
    c.done = (paths.compare / "combined_table.csv").exists() and not upstream_rerun
    c.detail = "combined_table.csv exists" if c.done else "to run"
    # A step must rerun when something it needs reruns (except resumable model steps,
    # which only need their inputs, and those are unchanged once written).
    if not p.done:
        s.done = False
    selected = set(args.steps) if args.steps else None
    for step in steps:
        if selected is not None and step.name not in selected:
            step.done, step.detail = True, "not selected"
    return steps


def print_status(steps: list[Step]) -> None:
    for s in steps:
        mark = "done" if s.done else "TODO"
        print(f"  {mark:4}  {s.name:22} {'GPU' if s.gpu else 'CPU'}  {s.detail}")


# ----------------------------------------------------------------------------- step bodies
def _py(*args: str) -> list[str]:
    return [sys.executable, *args]


def step_commands(name: str, paths: Paths) -> list[list[str]]:
    if name == "preprocess":
        return [_py("-m", "pytest", "-q", "-p", "no:cacheprovider", "tests/test_data.py"),
                _py("-m", "src.data", "--raw", str(paths.raw), "--out", str(paths.processed))]
    if name == "splits":
        return [_py("-m", "src.splits", "--processed", str(paths.processed),
                    "--out", str(paths.processed / "splits.json")),
                _py("-m", "pytest", "-q", "-p", "no:cacheprovider", "tests/")]
    if name == "elastic":
        out = str(paths.elastic)
        return [_py("-m", "src.run_elastic_complete", "--output", out,
                    "--processed", str(paths.processed)),
                _py("-m", "src.validate_elastic_complete", out),
                _py("-m", "src.compare_elastic_complete", out),
                _py("-m", "src.validate_elastic_metrics", out),
                _py("-m", "src.report_elastic_complete", out)]
    if name in MLP_CONFIGS:
        return [_py("-m", "src.pipeline", *_path_args(paths), "_mlp", name)]
    if name == "compare":
        return [_py("-m", "src.compare_mlp", "--en", str(paths.elastic), "--mlp", str(paths.mlp),
                    "--out", str(paths.compare), "--processed", str(paths.processed))]
    raise ValueError(f"unknown step {name!r}")


def run_mlp_config(config: str, paths: Paths) -> None:
    """All splits of one MLP config, skipping splits already done, then aggregate."""
    from src import run_experiment as rx
    from src.data import load_processed
    from src.splits import load_splits
    cfg = rx.load_config(REPO / "configs" / f"{config}.yaml")
    cfg |= {"processed": str(paths.processed), "splits": str(paths.processed / "splits.json")}
    tables = load_processed(paths.processed)
    splits = load_splits(paths.processed / "splits.json")
    _, todo, _ = rx._setup(cfg, tables, splits)
    parts = rx._parts_dir(cfg)
    for i, split in enumerate(todo):
        if (parts / f"{split.name}.parquet").exists() and (parts / f"{split.name}.json").exists():
            continue
        print(f"[{config}] split {i + 1}/{len(todo)}: {split.name}", flush=True)
        rx.run_task(cfg, i, tables=tables, splits=splits)
    rx.aggregate_tasks(cfg, tables=tables, splits=splits)


def run_step(name: str, paths: Paths) -> None:
    for cmd in step_commands(name, paths):
        print(f"$ {' '.join(shlex.quote(c) for c in cmd)}", flush=True)
        subprocess.run(cmd, cwd=REPO, check=True)


# ----------------------------------------------------------------------------- runners
def check_raw(paths: Paths, steps: list[Step]) -> None:
    if all(s.done for s in steps if s.name in ("preprocess", "splits")):
        return
    missing = [f for f in RAW_FILES if not (paths.raw / f).is_file()
               or (paths.raw / f).stat().st_size == 0]
    if missing:
        sys.exit(f"missing in {paths.raw}: {', '.join(missing)}\n"
                 "Download DepMap Public 26Q3 in a browser (README.md, 'Data').")


REQUIRED = ["numpy", "pandas", "scipy", "sklearn", "pyarrow", "yaml", "torch", "pytest"]


def check_python() -> None:
    """Stop before anything runs if this Python lacks the project packages. Every step and
    Slurm job runs with this same interpreter, so a wrong one would fail later, step by step."""
    import importlib.util
    missing = [m for m in REQUIRED if importlib.util.find_spec(m) is None]
    if missing:
        sys.exit(f"this Python ({sys.executable}) lacks: {', '.join(missing)}.\n"
                 "Activate the project environment first (conda activate depmap, or the path you "
                 "created it at), check that `which python` points into it, and rerun; or call that "
                 "environment's python directly, e.g. /path/to/env/bin/python -m src.pipeline ...")


def gpu_note() -> str:
    try:
        import torch
        if torch.cuda.is_available():
            return f"CUDA GPU: {torch.cuda.get_device_name(0)}"
    except Exception:
        pass
    return "no CUDA GPU found: models run on CPU (Elastic Net takes days)"


def run_local(steps: list[Step], paths: Paths, dry: bool) -> None:
    todo = [s for s in steps if not s.done]
    if not todo:
        print("nothing to do")
        return
    print(f"running on this machine ({gpu_note()})")
    LOGS.mkdir(exist_ok=True)
    for s in todo:
        log = LOGS / f"{s.name}.log"
        if dry:
            print(f"  [dry-run] {s.name}: " + " && ".join(" ".join(c[1:]) for c in step_commands(s.name, paths)))
            continue
        print(f"== {s.name} (log: {log.relative_to(REPO)})", flush=True)
        t0 = time.time()
        with open(log, "a") as f:
            cmd = _py("-m", "src.pipeline", *_path_args(paths), "_step", s.name)
            proc = subprocess.Popen(cmd, cwd=REPO, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    text=True, bufsize=1)
            for line in proc.stdout:
                sys.stdout.write(line)
                f.write(line)
            if proc.wait():
                sys.exit(f"step {s.name} failed (exit {proc.returncode}); see {log}. "
                         "Fix the cause and rerun: finished steps are skipped.")
        print(f"== {s.name} done in {(time.time() - t0) / 60:.1f} min", flush=True)


def run_slurm(steps: list[Step], paths: Paths, args, dry: bool) -> None:
    todo = [s for s in steps if not s.done]
    if not todo:
        print("nothing to do")
        return
    LOGS.mkdir(exist_ok=True)
    ids: dict[str, str] = {}
    for s in todo:
        deps = [ids[n] for n in s.needs if n in ids]
        cmd = ["sbatch", "--parsable", "-J", f"depmap-{s.name}", "-o", str(LOGS / "%x-%j.out"),
               "-c", str(s.cpus), f"--mem={s.mem}", "-t", s.time, "--chdir", str(REPO)]
        part = args.gpu_partition if s.gpu else args.cpu_partition
        if part:
            cmd += ["-p", part]
        if s.gpu:
            cmd += shlex.split(args.gpu_args)
        if args.account:
            cmd += ["-A", args.account]
        cmd += shlex.split(args.sbatch_args)
        if deps:
            cmd += [f"--dependency=afterok:{':'.join(deps)}", "--kill-on-invalid-dep=yes"]
        inner = _py("-m", "src.pipeline", *_path_args(paths), "_step", s.name)
        cmd += ["--wrap", " ".join(shlex.quote(c) for c in inner)]
        if dry:
            ids[s.name] = f"<{s.name}>"
            print(f"  [dry-run] {' '.join(shlex.quote(c) for c in cmd)}")
            continue
        out = subprocess.run(cmd, check=True, capture_output=True, text=True).stdout.strip()
        ids[s.name] = out.split(";")[0]
        print(f"  submitted {s.name}: job {ids[s.name]}" + (f" (after {', '.join(deps)})" if deps else ""))
    if not dry:
        print("watch with: squeue -u $USER   |   logs in logs/   |   rerun this command after a "
              "failure or time limit: finished steps are skipped, model steps resume")


def quick_check(paths: Paths) -> None:
    print(f"== tests ({gpu_note()})", flush=True)
    subprocess.run(_py("-m", "pytest", "-q", "-p", "no:cacheprovider", "tests/"), cwd=REPO, check=True)
    if not (paths.processed / "splits.json").exists():
        print("data not prepared yet: run the pipeline's preprocess and splits steps, then "
              "rerun `check` for the tiny MLP run")
        return
    print("== tiny MLP run (configs/debug_mlp_lolo.yaml)", flush=True)
    subprocess.run(_py("-m", "src.run_experiment", "configs/debug_mlp_lolo.yaml"), cwd=REPO, check=True)
    print("install check passed")


# ----------------------------------------------------------------------------- CLI
def _path_args(paths: Paths) -> list[str]:
    return ["--raw", str(paths.raw), "--processed", str(paths.processed),
            "--elastic-out", str(paths.elastic)]


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, default=Paths.raw)
    ap.add_argument("--processed", type=Path, default=Paths.processed)
    ap.add_argument("--elastic-out", type=Path, default=Paths.elastic)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("status", "run"):
        p = sub.add_parser(name)
        p.add_argument("--steps", nargs="+", choices=["preprocess", "splits", "elastic", *MLP_CONFIGS, "compare"],
                       help="only these steps (default: all that are not done)")
        p.add_argument("--time-elastic", default="24:00:00", help="Slurm time limit (resumes if hit)")
        p.add_argument("--time-mlp", default="08:00:00", help="Slurm time limit per MLP config")
    run = sub.choices["run"]
    run.add_argument("--dry-run", action="store_true", help="print what would run")
    run.add_argument("--slurm", action="store_true", help="submit Slurm jobs instead of running here")
    run.add_argument("--cpu-partition", default="", help="Slurm partition for CPU steps")
    run.add_argument("--gpu-partition", default="", help="Slurm partition for GPU steps")
    run.add_argument("--gpu-args", default="--gres=gpu:1",
                     help="extra sbatch options for GPU steps, e.g. '--gres=gpu:1 -C nvidia-gpu'")
    run.add_argument("--account", default="", help="Slurm account (-A)")
    run.add_argument("--sbatch-args", default="", help="extra sbatch options for every job")
    sub.add_parser("check")
    s = sub.add_parser("_step")       # internal: one step in this process (used by run/Slurm)
    s.add_argument("name")
    m = sub.add_parser("_mlp")        # internal: one MLP config, resumable
    m.add_argument("config")
    args = ap.parse_args(argv)
    paths = Paths(raw=args.raw.resolve(), processed=args.processed.resolve(),
                  elastic=args.elastic_out.resolve())
    os.chdir(REPO)

    if args.cmd == "_step":
        run_step(args.name, paths)
    elif args.cmd == "_mlp":
        run_mlp_config(args.config, paths)
    elif args.cmd == "check":
        check_python()
        quick_check(paths)
    else:
        if args.cmd == "run":
            check_python()
        steps = plan(paths, args)
        print("pipeline status:")
        print_status(steps)
        if args.cmd == "run":
            check_raw(paths, steps)
            (run_slurm(steps, paths, args, args.dry_run) if args.slurm
             else run_local(steps, paths, args.dry_run))


if __name__ == "__main__":
    main()
