import numpy as np
import pandas as pd
import pytest
from src.compare_experiments import compare_predictions, write_comparison


def predictions(seeds=(0,)):
    a, b = [], []
    for seed in seeds:
        for i in range(12):
            for gene in ('g0', 'g1'):
                row = dict(ModelID=f'cell-{i}', lineage='L', gene=gene, seed=seed, y=float(i))
                a.append(row | dict(pred=float(i), split=f'random_seed{seed}_{i % 2}'))
                b.append(row | dict(pred=float(i + 1), split=f'lolo_seed{seed}_L'))
    return pd.DataFrame(a), pd.DataFrame(b)


def test_exact_pairs_and_deltas():
    a, b = predictions()
    a = a[~((a.ModelID == 'cell-0') & (a.gene == 'g0'))]
    genes, summary, coverage = compare_predictions(a, b)
    assert genes.set_index('gene').loc['g0', 'n_test'] == 11
    assert coverage.n_matched_pairs.iloc[0] == 23
    np.testing.assert_allclose(genes.delta_mse, 1)
    np.testing.assert_allclose(genes.delta_pearson, 0, atol=1e-12)
    assert summary.n_r_paired.iloc[0] == 2


def test_seeds_do_not_cross_join():
    a, b = predictions((0, 1))
    b.loc[b.seed == 1, 'pred'] = b.loc[b.seed == 1, 'y'] + 2
    genes, _, coverage = compare_predictions(a, b)
    assert len(genes) == 4
    assert list(coverage.n_matched_pairs) == [24, 24]
    assert genes.loc[genes.seed == 0, 'delta_mse'].eq(1).all()
    assert genes.loc[genes.seed == 1, 'delta_mse'].eq(4).all()


@pytest.mark.parametrize('fault', ['duplicate', 'label', 'lineage', 'seed', 'nonfinite', 'no_common'])
def test_bad_inputs_rejected(fault):
    a, b = predictions()
    if fault == 'duplicate':
        b = pd.concat([b, b.iloc[:1]], ignore_index=True)
    elif fault == 'label':
        b.loc[0, 'y'] += 1
    elif fault == 'lineage':
        b['lineage'] = 'different'
    elif fault == 'seed':
        b['seed'] = 1
    elif fault == 'nonfinite':
        b.loc[0, 'pred'] = np.inf
    else:
        b['gene'] = 'missing'
        b = b.drop_duplicates(['ModelID', 'gene'])
    with pytest.raises(ValueError):
        compare_predictions(a, b)


def test_undefined_r_not_zero_and_common_defined_denominator():
    a, b = predictions()
    b.loc[b.gene == 'g1', 'pred'] = 0
    genes, summaries, _ = compare_predictions(a, b)
    assert np.isnan(genes.set_index('gene').loc['g1', 'pearson_lolo'])
    assert summaries.n_genes.iloc[0] == 2
    assert summaries.n_r_paired.iloc[0] == 1
    assert summaries.n_r_undefined_lolo.iloc[0] == 1
    assert summaries.mean_pearson_random.iloc[0] == pytest.approx(1)
    assert summaries.mean_pearson_lolo.iloc[0] == pytest.approx(1)


def test_constant_within_each_fold_stays_undefined():
    a, b = predictions()
    a['pred'] = np.arange(len(a)) // 2 % 2
    genes, _, _ = compare_predictions(a, b)
    assert genes.pearson_random.isna().all()


def test_written_outputs_and_single_seed_sd(tmp_path):
    a, b = predictions()
    overall = write_comparison(a, b, tmp_path)
    assert overall.n_lineages.iloc[0] == 1
    sd = pd.read_csv(tmp_path / 'paired_seed_summary.csv')
    assert sd.sd.isna().all()
    assert sd.n_seeds.eq(1).all()
    assert (tmp_path / 'coverage.csv').exists()


def test_equal_lineage_weight_not_gene_weight(tmp_path):
    a, b = predictions()
    a2 = a[a.gene == 'g0'].assign(lineage='L2', ModelID=lambda d: 'other-' + d.ModelID)
    b2 = b[b.gene == 'g0'].assign(lineage='L2', ModelID=lambda d: 'other-' + d.ModelID,
                                pred=lambda d: d.y + 2)
    overall = write_comparison(pd.concat([a, a2]), pd.concat([b, b2]), tmp_path)
    assert overall.delta_mse.iloc[0] == pytest.approx(2.5)


def test_no_common_pairs_in_requested_lineage_fails():
    a, b = predictions()
    with pytest.raises(ValueError, match='missing lineages'):
        compare_predictions(a, b, ['Missing'])
