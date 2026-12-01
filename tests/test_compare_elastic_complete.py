import numpy as np
import pandas as pd
import pytest
from src.compare_elastic_complete import feature_comparison,summarize_pairs,write_summary


def predictions():
    return pd.DataFrame(dict(seed=[0]*6,ModelID=list('abcdef'),gene=['g']*6,
                             lineage=['L']*6,split=['random_0']*6,
                             y=[1.,2.,3.,4.,5.,6.],pred=[1.,2.,3.,4.,5.,6.]))


def test_feature_delta_and_threshold_counts_use_matched_population():
    a=predictions();b=a.copy();b['pred']=b.pred+1
    g=feature_comparison(a,b,['L'])
    assert g.iloc[0].delta_mse==1
    s=summarize_pairs(g,['seed','lineage'],'expr','expr_mut').iloc[0]
    assert s.n_r_paired==1 and s.n_r_gt04_expr==1 and s.prop_r_gt04_expr_mut==1
    assert s.delta_pearson==pytest.approx(0)


@pytest.mark.parametrize('change',['keys','label','split'])
def test_feature_mismatches_rejected(change):
    a=predictions();b=a.copy()
    if change=='keys':b=b.iloc[:-1]
    elif change=='label':b.loc[0,'y']=9
    else:b.loc[0,'split']='different'
    with pytest.raises(ValueError,match='identical'):
        feature_comparison(a,b,['L'])


def test_undefined_correlations_not_replaced_with_zero():
    a=predictions();b=a.copy();b['pred']=2.
    g=feature_comparison(a,b,['L'])
    s=summarize_pairs(g,['seed','lineage'],'expr','expr_mut').iloc[0]
    assert s.n_r_paired==0 and s.n_r_undefined_expr_mut==1
    assert np.isnan(s.delta_pearson) and np.isnan(s.prop_r_gt04_expr_mut)
    assert np.isfinite(s.delta_mse)


def test_seed_summary_reports_missing_pearson_lineages(tmp_path):
    frame=pd.DataFrame(dict(features=['expr','expr'],seed=[0,0],lineage=['A','B'],
                            n_r_paired=[1,0],delta_pearson=[.2,np.nan],delta_mse=[1.,3.]))
    result=write_summary(frame,tmp_path/'summary',['features']).iloc[0]
    assert result.n_lineages==2 and result.n_lineages_r_eligible==1
    assert result.delta_pearson==.2 and result.delta_mse==2.
