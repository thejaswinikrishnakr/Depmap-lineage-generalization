# Elastic Net pilot

A small expression-only run for checking training and paired Random/LOLO analysis.
The full experiment is described in `ELASTIC_NET_COMPLETE.txt`.

## Setup

- Seed 0; five Random folds and LOLO folds for Lung and Breast.
- 500 expression features and up to 50 targets selected per training fold.
- Independent sklearn Elastic Net models, tuned by observed validation MSE.
- `alpha=[0.001, 0.01, 0.1]`, `l1_ratio=[0.1, 0.5, 0.9]`.
- Training-only preprocessing; missing labels are masked.

The model uses the observed training mean for constant targets or too few training/
validation observations. Candidates that do not converge are excluded.

## Run

Use the repository environment and prepare `expression.parquet`, `crispr.parquet`,
`mutation.parquet`, `samples.parquet` and `splits.json` in `data/processed/`.
The loader requires the mutation table, although this run uses expression only.

From the repository root, choose a new output directory:

```bash
python -m src.run_elastic_net_pilot --output results/elastic_net_pilot_01
```

Use `--seed` or `--lineages` to change the defaults. Each evaluated lineage needs
at least 20 samples. Paired analysis runs automatically after training.

For a synthetic workflow check:

```bash
python -m src.run_elastic_net_pilot --synthetic --output results/elastic_net_synthetic_check
```

On ICE:

```bash
sbatch slurm/elastic_net_pilot.sbatch
```

The Slurm script uses `ice-cpu` and `~/scratch/conda-envs/depmap`; set `DEPMAP_ENV`
if the environment is elsewhere.

## Results

`pilot_manifest.json` records inputs, versions, configuration and run status.
The `paired/` directory contains:

| File | Contents |
| --- | --- |
| `paired_genes.csv` | Matched per-gene Pearson, MSE and differences |
| `paired_lineages.csv` | Per-lineage metrics and evaluable gene counts |
| `coverage.csv` | Input and matched observations |
| `paired_seeds.csv` | Lineage-averaged metrics for each seed |
| `paired_seed_summary.csv` | Mean and SD across seeds |

Differences are LOLO minus Random: lower Pearson or higher MSE indicates worse
LOLO performance. Pearson uses genes with defined correlations in both settings;
MSE uses all matched genes. A one-seed run has no between-seed SD.
