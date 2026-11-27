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

See `CLAUDE.md` for the full spec and `HANDOVER.md` for status and the task plan.

## Repository layout
```
data/{raw,processed}/        # git-ignored; DepMap files go in data/raw/
src/                         # data loading, splits, preprocessing, models, evaluation
src/run_experiment.py        # entry point
configs/                     # one YAML per experiment
results/                     # metrics CSVs (committed); predictions/ git-ignored
figures/
slurm/                       # sbatch scripts for PACE ICE
tests/                       # incl. leakage tests (tests/test_splits.py)
notebooks/                   # exploration only
```

## Data (DepMap Public 26Q3)
Download from <https://depmap.org/portal/data_page/?tab=allData>, release **DepMap Public 26Q3**,
into `data/raw/`. Four files are needed:

| Content | File name (DepMap Public 26Q3) |
|---|---|
| CRISPR gene effect (Chronos) | `CRISPRGeneEffect.csv` |
| Expression, protein-coding, log2(TPM+1) | `OmicsExpressionTPMLogp1HumanProteinCodingGenes.csv` |
| Damaging somatic mutation matrix | `OmicsSomaticMutationsMatrixDamaging.csv` |
| Model metadata | `Model.csv` |

The portal blocks scripted downloads with a verification page, so download these in a browser
(see "Getting the files onto ICE" below).

File names change between releases; keep this table and `src/data.py` in sync. `data/` is git-ignored: **never commit data.**

### Getting the files onto ICE
Either download on your laptop and copy over:
```bash
scp CRISPRGeneEffect.csv OmicsExpressionTPMLogp1HumanProteinCodingGenes.csv \
    OmicsSomaticMutationsMatrixDamaging.csv Model.csv \
    <gt-username>@login-ice.pace.gatech.edu:~/scratch/Depmap-lineage-generalization/data/raw/
```
or start the download in a browser, copy the actual file link from the browser's download list,
and run `wget -O data/raw/<name> "<link>"` on ICE (the links expire, so use them quickly).

## Environment setup on PACE ICE
```bash

pace-quota                                   # check storage first
module load anaconda3
conda env create -f environment.yml -p ~/scratch/conda-envs/depmap
conda activate ~/scratch/conda-envs/depmap
python -c "import torch, sklearn; print(torch.__version__, torch.cuda.is_available())"
```
Do heavy work through Slurm (`sbatch slurm/<script>.sbatch`), not on the login node.
Partitions seen on ICE: `ice-cpu` (default) and `ice-gpu`. Check `sinfo -s` for the current list.

## Running an experiment
```bash
python src/run_experiment.py configs/<name>.yaml
pytest tests/                                # run after changing split/preprocessing code
```
Results are written to `results/{model}_{features}_{scheme}_seed{s}.csv`.
Start with the debug config (about 50 targets, 2 lineages) before full sweeps.

## Workflow
Branch per task, open a PR into `main`, and have a teammate review it. Don't push to `main` directly.
