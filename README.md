# Depmap-lineage-generalization

**Do Gene Dependency Predictions Generalize? Evaluating Omics-Based Models on Unseen Cancer Lineages**

CSE 6301 graduate project, Georgia Tech. Team: Lauren Sabo, Xiaoyi Huang, Thejaswini Krishna.

## Summary
Models that predict CRISPR gene dependencies from omics data score well under random
cross-validation. But are they learning gene-level biology, or just recognising a cell
line's lineage (tissue of origin) and returning that lineage's average profile?

We test this by comparing **random 5-fold CV** with **leave-one-lineage-out (LOLO)**
evaluation on the *same test cell lines and target genes*, for:
- baselines: global mean, lineage mean
- per-gene elastic net
- a multi-task MLP

with `expr` (expression) and `expr+mut` (expression + damaging mutations) feature sets.
All feature selection, target selection, imputation, scaling and tuning are fitted inside
each training split to avoid leakage.

## Results at a glance
DepMap Public 26Q3, 1,292 cell lines, 20 LOLO lineages, 1,000 target genes per split, seeds 0–2.
Pearson r and MSE are computed per gene *within* each lineage, averaged over genes, then over
lineages with equal weight; mean ± SD over the 3 seeds.

| Model | Features | r Random | r LOLO | MSE Random | MSE LOLO |
|---|---|---|---|---|---|
| Global mean | – | – | – | 0.1101 | 0.1136 |
| Lineage mean | – | – | n/a | 0.1042 | n/a |
| Elastic Net | expr | 0.196 ± 0.002 | 0.215 ± 0.001 | 0.0980 | 0.1014 |
| Elastic Net | expr+mut | 0.196 ± 0.002 | 0.215 ± 0.001 | 0.0980 | 0.1014 |
| MLP | expr | 0.190 ± 0.001 | 0.185 ± 0.001 | 0.0994 | 0.1039 |
| MLP | expr+mut | 0.192 ± 0.001 | 0.189 ± 0.002 | 0.0991 | 0.1035 |

- Both models beat the mean baselines on MSE under both schemes.
- MSE rises under LOLO for every model: an unseen lineage's baseline dependency level is not learned.
- Within-lineage r holds up under LOLO for Elastic Net (+0.019) but drops slightly for the MLP
  (−0.003 to −0.004). Compared directly on identical pairs, MLP and Elastic Net are tied under
  Random CV (r 0.190 each) and the MLP is lower under LOLO (−0.022 to −0.025).
- Damaging mutations add little (Δr ≤ +0.003).

Reruns on the same GPU type reproduce these numbers exactly. On other GPU types (or CPU) the
MLP's training path differs slightly in floating point: seed-level means agree within ~0.002 r,
single lineages within a few hundredths; Elastic Net agrees within ~1e-4.

Each comparison is computed on the observations both sides share, so the same model can show
slightly different values in different tables; every table reports its coverage. Full tables:
`results/mlp_complete/compare/` (`combined_table.csv`, `model_summary.csv` = MLP vs Elastic Net)
and [Elastic Net reference results](results/elastic_complete/README.md) (with figures).
Method details: [Elastic Net methods and reproduction](docs/elastic_net.md),
and the docstrings of `src/models/mlp.py` and `src/compare_mlp.py`.

## Repository layout
```
data/{raw,processed}/        # git-ignored; the four DepMap CSVs go in data/raw/
src/
  pipeline.py                # runs every step, on this machine or as Slurm jobs
  data.py, splits.py         # raw CSVs -> aligned parquet; fixed Random/LOLO splits
  preprocess.py              # per-split feature/target selection, imputation, scaling
  models/                    # baselines.py, elastic_net.py (sklearn), elastic_gpu.py (CuPy/NumPy), mlp.py (PyTorch)
  run_experiment.py          # generic per-config runner (baselines, MLP)
  run_elastic_complete.py    # Elastic Net + baselines, all 75 splits, checkpointed
  compare_*.py, validate_*.py, report_elastic_complete.py   # paired analysis, checks, figures
  compare_mlp.py             # MLP vs Elastic Net vs baselines; final combined table
configs/                     # one YAML per model x features x scheme (mlp_*, debug_*, ...)
docs/                        # experiment methods and reproduction details
tests/                       # pytest, incl. leakage tests (test_splits.py, test_preprocess.py)
slurm/                       # optional PACE ICE examples from development (not needed)
results/
  elastic_complete/          # committed reference Elastic Net results and figures
  elastic_net/               # Elastic Net output of your run (git-ignored)
  mlp_complete/              # MLP output; compare/ holds the final comparison tables
logs/                        # step logs (git-ignored)
```

## Requirements
- Linux, about 20 GB free disk (environment ~7 GB plus package caches, data 1.4 GB, Elastic Net
  output 6.7 GB, mostly checkpoints, MLP output 0.5 GB) and 16 GB RAM (the comparison peaks near 3 GB).
- **Recommended: an NVIDIA GPU** (driver for CUDA 12). Both models use it automatically and fall
  back to CPU without one. No CUDA toolkit is needed: the pip packages bring their CUDA libraries.

| Step | NVIDIA GPU | CPU only (16 cores) |
|---|---|---|
| preprocess + splits + tests | ~3 min | ~3 min |
| Elastic Net + baselines (75 splits) | ~4.5 h (RTX 6000) | ~3–5 days (15–25× slower) |
| MLP (4 configs, 150 splits) | ~1–2 h | ~8–11 h |
| comparison | ~5 min | ~5 min |

## Setup
```bash
git clone <repo-url> && cd Depmap-lineage-generalization
conda env create -f environment.yml && conda activate depmap
# or, without conda (Python 3.11):
#   python3.11 -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt
```
Then put the four data files in `data/raw/` (next section).

## Data (DepMap Public 26Q3)
Download from <https://depmap.org/portal/data_page/?tab=allData>, release **DepMap Public 26Q3**,
into `data/raw/`. Four files are needed (about 1.2 GB):

| Content | File name (DepMap Public 26Q3) |
|---|---|
| CRISPR gene effect (Chronos) | `CRISPRGeneEffect.csv` |
| Expression, protein-coding, log2(TPM+1) | `OmicsExpressionTPMLogp1HumanProteinCodingGenes.csv` |
| Damaging somatic mutation matrix | `OmicsSomaticMutationsMatrixDamaging.csv` |
| Model metadata | `Model.csv` |

The portal blocks scripted downloads with a verification page, so download these in a browser,
then copy them to the server (for example `scp *.csv <user>@<server>:<repo>/data/raw/`), or copy
the file link from the browser's download list and `wget -O data/raw/<name> "<link>"` on the
server (links expire quickly). File names change between releases; keep this table and
`src/data.py` in sync. `data/` is git-ignored: **never commit data.**

## Running the pipeline
From the repository root, with the environment active:
```bash
python -m src.pipeline check             # ~5 min install check: tests (+ a tiny MLP run once data is prepared)
python -m src.pipeline status            # which steps are done
python -m src.pipeline run --dry-run     # what would run
python -m src.pipeline run               # run everything that is not done, on this machine
```
Steps, in order: `preprocess` → `splits` (+ test suite) → `elastic` and the four `mlp_*`
configs → `compare`. Each step writes a log to `logs/`. A step is skipped when its output exists;
the model steps checkpoint every split, so after an interruption just run the same command again.
`--steps NAME ...` restricts a run to some steps. Use `nohup ... &` or `tmux` for long runs over SSH.

The main result is `results/mlp_complete/compare/combined_table.csv`.

### On a Slurm cluster
The same steps can be submitted as jobs, each starting when the jobs it needs have succeeded
(a failed job cancels its dependants). Partitions, GPU request, account and time limits are
options; nothing is cluster-specific by default:
```bash
python -m src.pipeline run --slurm --dry-run                 # show the sbatch commands
python -m src.pipeline run --slurm \
    --cpu-partition <cpu-part> --gpu-partition <gpu-part> \
    --gpu-args "--gres=gpu:1" [--account <acct>] [--sbatch-args "..."] \
    [--time-elastic 24:00:00] [--time-mlp 08:00:00]
squeue -u $USER
```
Jobs run `src.pipeline` with the Python that submitted them, so the repository and environment
must be on a filesystem shared with the compute nodes. If a job hits its time limit, run the
same command again: finished steps are skipped and model steps resume.

Example (Georgia Tech PACE ICE, whose GPU partition also contains AMD GPUs):
`--cpu-partition ice-cpu --gpu-partition ice-gpu --gpu-args "--gres=gpu:1 -C nvidia-gpu"`.

### Running steps individually
```bash
python -m src.data --raw data/raw --out data/processed           # preprocess
python -m src.splits                                              # splits.json
python -m src.run_elastic_complete --output results/elastic_net   # Elastic Net (+ validate_elastic_complete,
                                                                  #   compare_elastic_complete, validate_elastic_metrics,
                                                                  #   report_elastic_complete with the same folder)
python -m src.run_experiment configs/mlp_expr_lolo.yaml           # one MLP config in one process
python -m src.compare_mlp --en results/elastic_net --mlp results/mlp_complete \
    --out results/mlp_complete/compare
```
Any config in `configs/` runs with `python -m src.run_experiment CONFIG`; `--n-tasks` and
`--task-id i` run it one split at a time, `--aggregate` combines the splits.

### Troubleshooting
- **"this Python ... lacks: ..."** The launcher was started with a Python outside the project
  environment (every step and Slurm job reuses it). Check `which python`; on clusters,
  `conda activate` may need a `module load` of the cluster's conda first. Calling the
  environment's interpreter directly always works: `<env>/bin/python -m src.pipeline ...`.
- **GPU not used.** `python -c "from src.models.elastic_gpu import backend_name; print(backend_name())"`
  prints `cupy` when Elastic Net can use the GPU, and the pipeline prints the GPU it found.
  The check runs a real CUDA computation, so a non-NVIDIA GPU or a too-old driver falls back to
  CPU with a warning. Set `ELASTIC_BACKEND=gpu` to fail instead, or `cpu` to force CPU.
- **A step failed.** Read `logs/<step>.log` (or `logs/depmap-<step>-<jobid>.out` under Slurm),
  fix the cause, rerun. Finished steps are skipped.
- **Elastic Net refuses to resume** ("cannot resume changed data/source/environment/config"):
  its checkpoints belong to different inputs or code. Use a new `--elastic-out` folder.
- **Different data release.** The Elastic Net runner expects this release's 20 LOLO lineages
  and 75 splits; other releases need its checks in `src/run_elastic_complete.py` adjusted.

## What is committed
Code, configs, tests, and small result summaries (CSV tables, JSON checks, figures).
Predictions, checkpoints, per-gene detail tables, logs and processed data are large and
git-ignored; regenerate them with the pipeline.

## Workflow
Branch per task, open a PR into `main`, and have a teammate review it. Don't push to `main` directly.
Run `pytest tests/` after changing split, preprocessing or evaluation code.

## Contributions
- Thejaswini Krishna: data loading, splits, preprocessing, evaluation, baselines.
- Xiaoyi Huang: Elastic Net (CPU/GPU), paired Random/LOLO analysis, validation, figures.
- Lauren Sabo: MLP, MLP vs Elastic Net comparison, end-to-end pipeline, CPU/GPU portability.
