# Elastic Net reference results

DepMap Public 26Q3; seeds 0, 1 and 2; 20 LOLO lineages and five Random folds.
Each fold uses 5,000 expression features and 1,000 targets, with expression-only
and expression plus damaging-mutation configurations.

| Files | Contents |
| --- | --- |
| `paired_scheme_*` | Random versus LOLO |
| `paired_feature_*` | Expression versus expression plus mutations |
| `baseline_*` | Elastic Net versus mean baselines |
| `paired_coverage.csv` | Retained observations and targets |
| `sensitivity_*_min20_*` | Comparisons requiring at least 20 paired observations per gene |
| `four_way_*` | Mutation effects on the Random/LOLO gap, using shared observations |
| `top_transferable_*`, `top_degraded_*`, `exploratory_gene_ranking.csv` | Exploratory gene rankings |
| `biomarker_*` | KRAS/BRAF coverage and prediction results |
| `*.json` | Numerical, metric and baseline reproduction checks |

Metrics are averaged over genes within lineage, then equally across lineages within
each seed. Differences are LOLO minus Random, or expression plus mutations minus
expression. Target intersections can differ between comparisons.

[Figures](figures/) and a [detailed Chinese summary](RESULTS_zh.txt) accompany the
tables. The [combined model results](../mlp_complete/compare/combined_table.csv)
include MLP and baselines; [model_summary.csv](../mlp_complete/compare/model_summary.csv)
compares MLP and Elastic Net on shared observations.

See [methods and reproduction](../../docs/elastic_net.md) for the protocol and
commands. Raw data, full predictions and model checkpoints are not committed;
the pipeline regenerates them.
