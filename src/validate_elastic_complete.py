"""Check predictions and certificates against NumPy and sklearn."""
from __future__ import annotations
import argparse,json,time
from pathlib import Path
import numpy as np
from sklearn.linear_model import ElasticNet
from src.data import load_processed
from src.preprocess import Preprocessor,PreprocessConfig
from src.run_formal import split_key,atomic_json
from src.splits import load_splits


def validate(output,first_only=False):
    output=Path(output)
    manifest=json.loads((output/'experiment_manifest.json').read_text(encoding='utf-8'))
    protocol=manifest['protocol']
    tables=load_processed(Path(protocol['processed']))
    rows=[];refs=[]
    splits=load_splits(Path(protocol['splits']))
    if first_only:splits=splits[:1]
    for split in splits:
        folder=output/'folds'/split_key(split)
        if not (folder/'done.json').exists():raise ValueError('required split incomplete')
        pre=Preprocessor(PreprocessConfig(use_mutations=True)).fit(tables,split.train)
        tr,va,te=[pre.transform(tables,ids) for ids in [split.train,split.val,split.test]]
        for mode in ['expr','expr_mut']:
            p=tr.n_expr_features if mode=='expr' else tr.X.shape[1]
            with np.load(folder/mode/'selected.npz',allow_pickle=False) as z:
                np.testing.assert_array_equal(z['target_names'],tr.target_names)
                np.testing.assert_array_equal(z['feature_names'],tr.feature_names[:p])
                # Reconstruct test predictions in FP64.
                recomputed=te.X[:,:p].astype(float)@z['coef'].astype(float)+z['intercept']
                np.testing.assert_allclose(recomputed,z['prediction'],rtol=1e-6,atol=1e-6)
                worst_prediction=float(np.max(np.abs(recomputed-z['prediction'])))
                rng=np.random.default_rng(split.seed+len(str(split.fold)))
                chosen=sorted(set([0,999,*rng.choice(1000,8,replace=False).tolist()]))
                for j in chosen:
                    mask=tr.M[:,j]
                    X=tr.X[mask,:p].astype(float);y=tr.Y[mask,j].astype(float)
                    w=z['coef'][:,j].astype(float);b=float(z['intercept'][j])
                    k=int(z['choice'][j]);alpha=float(z['candidate_alpha'][k]);ratio=float(z['candidate_l1_ratio'][k])
                    residual=y-X@w-b;n=len(y)
                    theta=(residual-residual.mean())/n
                    v=X.T@theta;soft=np.maximum(np.abs(v)-alpha*ratio,0)
                    primal=np.mean(residual**2)/2+alpha*ratio*np.abs(w).sum()+alpha*(1-ratio)*(w@w)/2
                    dual=y@theta-n*(theta@theta)/2-(soft@soft)/(2*alpha*(1-ratio))
                    gap=primal-dual;limit=protocol['model_params']['tol']*np.var(y)
                    if not -1e-9<=gap<=limit*1.001+1e-10:raise ValueError('independent CPU gap certificate failed')
                    np.testing.assert_allclose(gap,z['dual_gap'][k,j],atol=1e-9,rtol=1e-4)
                    val=va.M[:,j];vp=va.X[val,:p].astype(float)@w+b
                    loss=float(np.mean((vp-va.Y[val,j])**2))
                    np.testing.assert_allclose(loss,z['validation_mse'][j],atol=1e-9,rtol=1e-7)
                    row=dict(split=split.name,features=mode,gene=tr.target_names[j],alpha=alpha,l1_ratio=ratio,
                             cpu_dual_gap=gap,gap_limit=limit,validation_mse=loss,max_prediction_difference=worst_prediction)
                    rows.append(row)
                    # Check sklearn references on the first split.
                    if split.name==splits[0].name:
                        ref=ElasticNet(alpha=alpha,l1_ratio=ratio,tol=1e-9,max_iter=100000).fit(X,y)
                        rp=ref.predict(X)
                        ref_obj=np.mean((rp-y)**2)/2+alpha*ratio*np.abs(ref.coef_).sum()+alpha*(1-ratio)*(ref.coef_@ref.coef_)/2
                        excess=primal-ref_obj
                        if not -1e-8<=excess<=limit*1.001+1e-9:raise ValueError('reference objective discrepancy')
                        refs.append(row|dict(objective_excess_over_reference=excess,
                                max_test_prediction_difference=float(np.max(np.abs(ref.predict(te.X[:,:p])-recomputed[:,j])))))
        print(f'Independently verified {split.name}',flush=True)
    result=dict(n_splits=len(splits),n_cpu_certificates=len(rows),n_sklearn_references=len(refs),
                all_saved_test_predictions_recomputed=True,checks=rows,sklearn_reference_checks=refs,
                note='GPU tolerance bounds optimization objective; coefficients/predictions need not be bit-identical to a tighter sklearn solution.')
    atomic_json(output/('first_fold_numeric_validation.json' if first_only else 'independent_numeric_validation.json'),result)
    return result


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('output',type=Path);ap.add_argument('--first-only',action='store_true')
    a=ap.parse_args();validate(a.output,a.first_only)
