Elastic Net results

DepMap Public 26Q3; seeds 0, 1, 2; 20 LOLO lineages and five Random folds.
5,000 expression features and 1,000 targets per fold; expr and expr+mut.

Start with RESULTS_zh.txt and figures/. paired_scheme_* compares Random with
LOLO; paired_feature_* compares feature sets; baseline_* compares mean baselines.
The sensitivity tables require at least 20 paired observations per gene.
Differences are LOLO minus Random, or expr+mut minus expr, respectively.
Values are averaged within lineage, then equally across lineages within seed.

The JSON files contain numerical, metric and baseline reproduction checks.
Raw data, full predictions and model checkpoints are stored separately.
See ../../ELASTIC_NET_COMPLETE.txt for reproduction commands and
../../ELASTIC_NET_HANDOVER.txt for the MLP comparison setup.

These results come from the completed training run. Subsequent source edits
shortened comments and documentation without changing computational logic.
The complete repository test suite passed all 100 tests after the comment edits.
