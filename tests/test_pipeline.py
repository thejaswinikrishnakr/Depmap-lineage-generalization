"""Pipeline launcher: step status detection and Slurm job wiring (nothing is executed)."""
import json
from types import SimpleNamespace

import pytest

from src import pipeline as P


def _args(**kw):
    return SimpleNamespace(**({"steps": None, "time_elastic": "24:00:00", "time_mlp": "08:00:00",
                               "cpu_partition": "", "gpu_partition": "", "gpu_args": "--gres=gpu:1",
                               "account": "", "sbatch_args": ""} | kw))


@pytest.fixture
def paths(tmp_path):
    return P.Paths(raw=tmp_path / "raw", processed=tmp_path / "processed",
                   elastic=tmp_path / "elastic", mlp=tmp_path / "mlp")


def _status(paths, **kw):
    return {s.name: s.done for s in P.plan(paths, _args(**kw))}


def test_fresh_everything_todo(paths):
    assert not any(_status(paths).values())


def test_finished_outputs_detected(paths):
    paths.processed.mkdir(parents=True)
    for n in P.PROCESSED:
        (paths.processed / f"{n}.parquet").write_text("x")
    (paths.processed / "splits.json").write_text("{}")
    paths.elastic.mkdir()
    (paths.elastic / "experiment_manifest.json").write_text(
        json.dumps({"status": "complete", "completed_splits": 75}))
    pred = paths.mlp / "predictions"
    pred.mkdir(parents=True)
    for c in P.MLP_CONFIGS:
        for s in (0, 1, 2):
            (pred / f"{c}_seed{s}_complete.parquet").write_text("x")
    (paths.compare).mkdir(parents=True)
    (paths.compare / "combined_table.csv").write_text("x")
    assert all(_status(paths).values())
    # an unfinished upstream step forces the comparison to rerun
    (pred / "mlp_expr_lolo_seed2_complete.parquet").unlink()
    st = _status(paths)
    assert not st["mlp_expr_lolo"] and not st["compare"] and st["elastic"]
    # a partial Elastic Net run is not done
    (paths.elastic / "experiment_manifest.json").write_text(
        json.dumps({"status": "partial", "completed_splits": 30}))
    assert not _status(paths)["elastic"]


def test_steps_option_restricts(paths):
    st = _status(paths, steps=["compare"])
    assert not st["compare"] and all(v for k, v in st.items() if k != "compare")


def test_slurm_dry_run_dependencies(paths, capsys):
    steps = P.plan(paths, _args())
    P.run_slurm(steps, paths, _args(gpu_partition="gpu", cpu_partition="cpu",
                                    gpu_args="--gres=gpu:1 -C nvidia"), dry=True)
    out = {line.split("-J depmap-")[1].split()[0]: line
           for line in capsys.readouterr().out.splitlines() if "-J depmap-" in line}
    assert set(out) == {"preprocess", "splits", "elastic", *P.MLP_CONFIGS, "compare"}
    assert "--dependency" not in out["preprocess"]
    assert "afterok:<preprocess>" in out["splits"]
    for gpu_step in ["elastic", *P.MLP_CONFIGS]:
        assert "afterok:<splits>" in out[gpu_step] and "-p gpu" in out[gpu_step]
        assert "-C nvidia" in out[gpu_step]
    assert "-p cpu" in out["compare"] and "--gres" not in out["compare"]
    for need in ["elastic", *P.MLP_CONFIGS]:
        assert f"<{need}>" in out["compare"]
    assert all("--kill-on-invalid-dep=yes" in out[k] for k in out if k != "preprocess")


def test_missing_raw_data_stops(paths):
    with pytest.raises(SystemExit, match="Model.csv"):
        paths.raw.mkdir()
        for f in P.RAW_FILES[:-1]:
            (paths.raw / f).write_text("x")
        P.check_raw(paths, P.plan(paths, _args()))
