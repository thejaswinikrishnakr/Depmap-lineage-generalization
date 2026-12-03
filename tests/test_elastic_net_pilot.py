from dataclasses import replace
import json
import pandas as pd
import pytest
from src.run_elastic_net_pilot import main, synthetic_tables, validate_splits
from src.splits import make_splits


def test_synthetic_end_to_end(tmp_path):
    out = tmp_path / 'pilot'
    main(['--synthetic', '--output', str(out)])
    manifest = json.loads((out / 'pilot_manifest.json').read_text())
    assert manifest['status'] == 'complete'
    assert manifest['data_kind'] == 'SYNTHETIC_INTEGRATION_ONLY'
    assert manifest['n_samples'] == 160
    r = pd.read_csv(out / 'summary/elastic_net_expr_random_seed0_synthetic_pilot_splits.csv')
    l = pd.read_csv(out / 'summary/elastic_net_expr_lolo_seed0_synthetic_pilot_splits.csv')
    assert len(r) == 5 and len(l) == 2
    assert r.n_mut_features.eq(0).all() and l.n_mut_features.eq(0).all()
    assert r.n_targets.eq(12).all() and l.n_targets.eq(12).all()
    coverage = pd.read_csv(out / 'paired/coverage.csv')
    assert len(coverage) == 2 and coverage.n_matched_pairs.gt(0).all()
    assert coverage.n_matched_lines.eq(40).all()
    with pytest.raises(ValueError, match='overwrite'):
        main(['--synthetic', '--output', str(out)])


@pytest.mark.parametrize('fault', ['overlap', 'missing_fold', 'wrong_lineage'])
def test_split_contract(fault):
    samples = synthetic_tables()['samples']
    splits = make_splits(samples, seeds=[0])
    if fault == 'overlap':
        splits[0] = replace(splits[0], train=splits[0].train + splits[0].test[:1])
    elif fault == 'missing_fold':
        splits = splits[1:]
    else:
        index = next(i for i, s in enumerate(splits) if s.scheme == 'lolo' and s.fold == 'Synthetic-A')
        s = splits[index]
        splits[index] = replace(s, train=s.train[1:] + s.test[:1], test=s.test[1:] + s.train[:1])
    with pytest.raises(ValueError):
        validate_splits(splits, samples, 0, ['Synthetic-A', 'Synthetic-B'])
