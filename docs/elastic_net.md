# Elastic Net methods and reproduction

The experiment compares Random CV and leave-one-lineage-out (LOLO) prediction
using expression alone or expression plus damaging mutations. See the
[README](../README.md) for the full pipeline, environment setup and data downloads.

## Experimental setup

- DepMap Public 26Q3: 1,292 aligned cell lines and 20 eligible lineages.
- Seeds 0, 1 and 2; five Random folds and twenty LOLO folds per seed (75 splits).
- 5,000 expression features and 1,000 target genes selected per training fold.
- Global Mean under both schemes; Lineage Mean under Random CV.

## Preprocessing

All preprocessing is fitted on the training partition. Expression genes must have
mean log2(TPM+1) >= 1; the 5,000 highest-variance genes are retained. Missing values
are imputed with training medians, and expression is standardized using training
means and standard deviations. Mutation features remain binary and require at
least 10 mutated training lines.

Targets require at least 90% observed labels. Genes with effect < -0.5 in more
than 90% of observed training lines are excluded, then the 1,000 most variable
targets are selected. Both feature sets share the same splits, expression
transformations and targets. Missing dependency labels are masked during fitting
and evaluation.

## Model and tuning

One Elastic Net is fitted per target. Parameters are selected by observed
validation MSE from `alpha = [1, 0.1, 0.01, 0.001]` and
`l1_ratio = [0.1, 0.5, 0.9]`. Ties prefer larger alpha, then smaller l1_ratio.
The selected training-only fit is retained without refitting on validation data.

The solver batches independent fits with an unpenalized intercept:

```text
||y-Xw-b||^2 / (2*n_observed) + alpha*l1_ratio*||w||_1
    + alpha*(1-l1_ratio)*||w||_2^2 / 2
```

It uses FP32 updates and FP64 convergence checks, with at most 20,000 iterations.
Accepted fits require a dual gap <= 1e-4 times the observed training variance.
Validation reconstructs predictions and compares selected fits with sklearn.
The current implementation uses CuPy on a CUDA GPU and NumPy otherwise.

## Reproduction

Prepare `expression.parquet`, `crispr.parquet`, `mutation.parquet`,
`samples.parquet` and `splits.json` in `data/processed/` using the README commands.
The pipeline runs training, validation, analysis and figures together:

```bash
python -m src.pipeline run --steps elastic
```

The equivalent individual commands, run from the repository root, are:

```bash
python -m src.run_elastic_complete --output results/elastic_net
python -m src.validate_elastic_complete results/elastic_net
python -m src.compare_elastic_complete results/elastic_net
python -m src.validate_elastic_metrics results/elastic_net
python -m src.report_elastic_complete results/elastic_net
```

Add `--limit-splits 1` to the training command for a first-fold check. Rerun without
it to finish the sweep. Completed checkpoints are reused when data, source,
environment and settings match; use a new output directory after changing these.
The exported YAML files record the configuration, while the commands above run it.

The committed Elastic Net reference results were produced with Python 3.12 and
the packages pinned in [requirements-elastic-complete.txt](../requirements-elastic-complete.txt).
Use the README environment for the current combined pipeline. On Windows,
`ELASTIC_CUDA_WHEELS` can point to an isolated NVIDIA package directory.

## Paired evaluation and model comparison

Predictions contain one row per observed test label:

```text
ModelID,lineage,gene,y,pred,seed,split
```

Within each model, scheme and feature setting, `(seed, ModelID, gene)` is unique.
The MLP uses the same processed data, splits and preprocessing settings. Comparisons
align observed keys and labels and check split provenance; per-fold metadata records
feature names, target names and sample IDs.

Random/LOLO metrics are calculated per gene within lineage on matched observations,
then averaged over genes and equally over lineages within each seed. Pearson uses
genes with defined correlations on both sides; MSE uses all matched genes. Mean
baselines are compared by MSE. Summaries report mean and SD across three seeds,
coverage and counts. Sensitivity tables require at least 20 paired observations
per gene. Target intersections can differ between comparisons.

Run the combined comparison after Elastic Net and MLP predictions are available:

```bash
python -m src.compare_mlp --en results/elastic_net --mlp results/mlp_complete \
    --out results/mlp_complete/compare
```

The [combined table](../results/mlp_complete/compare/combined_table.csv) includes
both models and the baselines. The
[model summary](../results/mlp_complete/compare/model_summary.csv) compares MLP
and Elastic Net on shared observations. See
[src/compare_mlp.py](../src/compare_mlp.py) for the output definitions.

## Results and interpretation

The [Elastic Net results index](../results/elastic_complete/README.md) describes
the committed tables, figures and validation records. `experiment_manifest.json`
in a generated run records configuration, package versions and input hashes.
Full predictions and model checkpoints are generated locally and are not committed.

Seed SD describes split variation on the same dataset. Random and LOLO also have
different training sizes. The mutation input contains damaging variants and does
not cover all activating hotspots: KRAS has one positive line and fails the
mutation-feature filter; BRAF has 14. Gene rankings and KRAS/BRAF cases are
exploratory results.

## References

- [DepMap Public data](https://depmap.org/portal/data_page/?tab=allData)
- [sklearn ElasticNet](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.ElasticNet.html)
- [DepMap mutation categories](https://storage.googleapis.com/shared-portal-files/Tools/24Q4_Mutation_Pipeline_Documentation.pdf)
