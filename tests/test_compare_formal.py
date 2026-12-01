import numpy as np
import pandas as pd
import pytest
from src.compare_formal import compare_model_predictions


def predictions():
    a = pd.DataFrame(dict(seed=0,ModelID=list('abcdefgh'),gene='G',
                         lineage=['A']*4+['B']*4,y=[1.,2.,3.,4.,2.,3.,4.,5.],
                         split=['random_0','random_0','random_1','random_1']*2))
    a['pred'] = a.y
    b = a.copy()
    b['pred'] = [2.,2.,3.,3.]*2
    return a,b


def test_model_comparison_exact_pairs_and_undefined_baseline_r():
    a,b = predictions()
    genes, summary = compare_model_predictions(a,b,'global_mean','random',['A','B'])
    assert not genes.baseline_r_defined.any()
    assert (genes.mse_elastic_net == 0).all()
    assert (summary.relative_mse_improvement == 1).all()
    np.testing.assert_allclose(genes.mse_baseline, [.5,1.5])
    assert (summary.n_pairs == 4).all()


def test_comparison_rejects_different_target_population():
    a,b = predictions()
    with pytest.raises(ValueError,match='identical observed evaluation keys'):
        compare_model_predictions(a,b.iloc[:-1],'global_mean','random',['A','B'])


def test_comparison_rejects_mismatched_labels_and_split():
    a,b = predictions()
    b.loc[0,'y'] += 1
    with pytest.raises(ValueError,match='true labels differ'):
        compare_model_predictions(a,b,'global_mean','random',['A','B'])
    a,b = predictions()
    b.loc[0,'split'] = 'random_other'
    with pytest.raises(ValueError,match='split provenance'):
        compare_model_predictions(a,b,'global_mean','random',['A','B'])
