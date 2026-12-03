"""Recheck paired MSE and defined Pearson values with NumPy."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def validate(output):
    output=Path(output)
    expected=pd.read_csv(output/'paired_scheme_genes.csv').set_index(['features','seed','lineage','gene'])
    checked=0;correlations=0;max_mse_error=0.;max_r_error=0.
    for mode in ['expr','expr+mut']:
        for seed in [0,1,2]:
            frames=[pd.read_parquet(output/'predictions'/f'elastic_net_{mode}_{scheme}_seed{seed}_complete.parquet')
                    for scheme in ['random','lolo']]
            paired=frames[0].merge(frames[1],on=['seed','ModelID','gene'],suffixes=('_random','_lolo'),validate='one_to_one')
            assert np.array_equal(paired.y_random,paired.y_lolo)
            assert np.array_equal(paired.lineage_random,paired.lineage_lolo)
            subset=expected.loc[(mode,seed)]
            local=0
            for (lineage,gene),d in paired.groupby(['lineage_random','gene'],sort=False,observed=True):
                row=subset.loc[(lineage,gene)]
                assert len(d)==row.n_test
                y=d.y_random.to_numpy(float)
                for scheme in ['random','lolo']:
                    p=d['pred_'+scheme].to_numpy(float)
                    mse=np.mean(np.square(y-p))
                    max_mse_error=max(max_mse_error,abs(mse-row['mse_'+scheme]))
                    np.testing.assert_allclose(mse,row['mse_'+scheme],rtol=1e-10,atol=1e-12)
                    if row['r_defined_'+scheme]:
                        r=np.corrcoef(y,p)[0,1]
                        max_r_error=max(max_r_error,abs(r-row['pearson_'+scheme]))
                        np.testing.assert_allclose(r,row['pearson_'+scheme],rtol=1e-10,atol=1e-12)
                        correlations+=1
                    else:
                        assert np.isnan(row['pearson_'+scheme])
                checked+=1;local+=1
            assert local==len(subset)
            print(f'Independent paired metrics: {mode}, seed {seed}, {local} gene/lineage rows',flush=True)
    assert checked==len(expected)
    result=dict(paired_gene_rows=checked,mse_checks=checked*2,defined_pearson_checks=correlations,
                max_absolute_mse_difference=max_mse_error,max_absolute_pearson_difference=max_r_error,
                method='Direct NumPy mean squared error and corrcoef on exact raw-prediction intersections; production metric functions not imported.')
    (output/'independent_metric_validation.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2),flush=True)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('output',type=Path)
    validate(parser.parse_args().output)
