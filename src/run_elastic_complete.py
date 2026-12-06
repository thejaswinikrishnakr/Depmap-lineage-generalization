"""Run the full Elastic Net experiment with checkpoints."""
from __future__ import annotations
import argparse
from dataclasses import asdict, replace
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import time
import numpy as np
import pandas as pd
import yaml
from src import evaluate as ev
from src.data import REPO, load_processed
from src.models.baselines import GlobalMean, LineageMean
from src.models.elastic_gpu import GPUProblem, backend_name
from src.preprocess import Preprocessor, PreprocessConfig
from src.run_formal import atomic_json, sha256, split_key
from src.run_elastic_net_pilot import validate_splits
from src.run_experiment import aggregate_seed
from src.splits import load_splits, lolo_lineages

PARAMS = dict(alphas=[1.0,.1,.01,.001], l1_ratios=[.1,.5,.9], tol=1e-4,
              max_iter=20000, check_every=100)
MODES = {'expr':False,'expr_mut':True}


def package_version(name):
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return 'not installed'


def atomic_npz(path, **arrays):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.tmp')
    with tmp.open('wb') as f:
        np.savez_compressed(f,**arrays)
    os.replace(tmp,path)


def save_checked(path, fingerprint, **arrays):
    atomic_npz(path, **arrays)
    atomic_json(Path(path).with_suffix('.json'),dict(fingerprint=fingerprint,sha256=sha256(path)))


def checked(path, fingerprint):
    path=Path(path);marker=path.with_suffix('.json')
    if not marker.exists():
        return False
    d=json.loads(marker.read_text())
    if d['fingerprint']!=fingerprint or not path.exists() or sha256(path)!=d['sha256']:
        raise ValueError(f'corrupt or incompatible checkpoint: {path}')
    return True


def fit_grid(train,val,test,folder,fingerprint,progress):
    folder=Path(folder);folder.mkdir(exist_ok=True,parents=True)
    if checked(folder/'selected.npz',fingerprint):
        return
    if (train.M.sum(0)<3).any() or (val.M.sum(0)<3).any():
        raise ValueError('not enough observed training/validation labels')
    problem=GPUProblem(train.X,train.Y,train.M)
    cp=problem.cp
    xv=cp.asarray(val.X,dtype=cp.float64)
    yv=cp.asarray(val.Y,dtype=cp.float64)
    mv=cp.asarray(val.M,dtype=cp.float64)
    target_count=train.Y.shape[1]
    best_loss=np.full(target_count,np.inf)
    best_coef=np.zeros((train.X.shape[1],target_count),np.float32)
    best_intercept=np.zeros(target_count)
    best_choice=np.full(target_count,-1,dtype=np.int32)
    best_key=[(np.inf,np.inf,np.inf)]*target_count
    diagnostics=[]
    try:
        for ratio in PARAMS['l1_ratios']:
            initial=None
            for alpha in PARAMS['alphas']:
                name=f'alpha{alpha:g}_ratio{ratio:g}'
                path=folder/f'{name}.npz'
                if checked(path,fingerprint):
                    with np.load(path,allow_pickle=False) as z:
                        result={k:z[k] for k in z.files}
                else:
                    result=problem.solve(alpha,ratio,initial=initial,tol=PARAMS['tol'],
                                         max_iter=PARAMS['max_iter'],check_every=PARAMS['check_every'])
                    prediction=xv@cp.asarray(result['coef'],dtype=cp.float64)+cp.asarray(result['intercept'])
                    result['validation_mse']=cp.asnumpy(((prediction-yv)**2*mv).sum(0)/mv.sum(0))
                    save_checked(path,fingerprint,**result)
                initial=result['coef']
                good=result['converged'] & np.isfinite(result['validation_mse'])
                if np.any(good & ((result['dual_gap'] < -1e-9) |
                                  (result['dual_gap'] > result['gap_limit']*1.00001+1e-12))):
                    raise ValueError('candidate certificate is inconsistent')
                k=len(diagnostics)
                diagnostics.append(dict(alpha=alpha,l1_ratio=ratio,
                                        validation_mse=result['validation_mse'],
                                        dual_gap=result['dual_gap'],gap_limit=result['gap_limit'],
                                        converged=result['converged'],iterations=result['iterations']))
                for j in range(target_count):
                    key=(float(result['validation_mse'][j]),-alpha,ratio)
                    if good[j] and key<best_key[j]:
                        best_key[j]=key;best_loss[j]=key[0];best_choice[j]=k
                        best_coef[:,j]=result['coef'][:,j]
                        best_intercept[j]=result['intercept'][j]
                progress(dict(candidate=name,converged=int(good.sum()),targets=target_count,
                              seconds=round(float(result['seconds']),2)))
        if (best_choice<0).any():
            raise ValueError('some targets have no converged finite candidate')
        prediction=cp.asnumpy(cp.asarray(test.X,dtype=cp.float64)@
                              cp.asarray(best_coef,dtype=cp.float64)+cp.asarray(best_intercept)).astype(np.float32)
        save_checked(folder/'selected.npz',fingerprint,coef=best_coef,intercept=best_intercept,
                     validation_mse=best_loss,choice=best_choice,prediction=prediction,
                     target_names=np.asarray(train.target_names),feature_names=np.asarray(train.feature_names),
                     **{key:np.stack([d[key] for d in diagnostics]) for key in
                        ['dual_gap','gap_limit','converged','iterations']},
                     candidate_validation_mse=np.stack([d['validation_mse'] for d in diagnostics]),
                     candidate_alpha=np.asarray([d['alpha'] for d in diagnostics]),
                     candidate_l1_ratio=np.asarray([d['l1_ratio'] for d in diagnostics]))
    finally:
        del xv,yv,mv
        problem.close()


def config(protocol,output,model,features,scheme):
    return dict(model=model,features=features,scheme=scheme,seeds=protocol['seeds'],
                preprocess=protocol['preprocess']|{'use_mutations':features=='expr+mut'},
                model_params=PARAMS if model=='elastic_net' else {},
                eval_lineages=protocol['lineages'],tag='complete',processed=protocol['processed'],
                splits=protocol['splits'],results_dir=str(output))


def aggregate(output,protocol,splits):
    summaries=[]
    for scheme in ['random','lolo']:
        combinations=[('elastic_net','expr'),('elastic_net','expr+mut'),('global_mean','expr')]
        if scheme=='random':combinations.append(('lineage_mean','expr'))
        for model,features in combinations:
            cfg=config(protocol,output,model,features,scheme)
            for seed in protocol['seeds']:
                parts=[];infos=[]
                for split in splits:
                    if split.seed!=seed or split.scheme!=scheme:continue
                    d=output/'folds'/split_key(split)
                    file=d/('elastic_'+('expr_mut' if features=='expr+mut' else 'expr')+'.parquet' if model=='elastic_net' else model+'.parquet')
                    parts.append(pd.read_parquet(file))
                    info=json.loads((d/'metadata.json').read_text(encoding='utf-8'))
                    nmut=info['n_mut_features'] if features=='expr+mut' else 0
                    infos.append({k:v for k,v in info.items() if k in ['split','scheme','seed','fold','n_train','n_val','n_test','n_targets','n_expr_features']}|
                                 dict(n_mut_features=nmut,n_features=info['n_expr_features']+nmut))
                summary=aggregate_seed(cfg,seed,pd.concat(parts,ignore_index=True),pd.DataFrame(infos),protocol['lineages'])
                summaries.append(dict(model=model,features=features,scheme=scheme,seed=seed,**summary.to_dict()))
    pd.DataFrame(summaries).to_csv(output/'unpaired_seed_summary.csv',index=False)


def run(args):
    output=args.output.resolve();output.mkdir(exist_ok=True,parents=True)
    processed=args.processed.resolve();split_path=processed/'splits.json'
    tables=load_processed(processed);splits=load_splits(split_path)
    lineages=lolo_lineages(tables['samples'])
    if len(lineages)!=20 or len(splits)!=75:raise ValueError('expected 20 lineages / 75 splits')
    for seed in [0,1,2]:validate_splits(splits,tables['samples'],seed,lineages)
    sources=['data.py','preprocess.py','splits.py','evaluate.py','run_elastic_complete.py',
             'models/elastic_gpu.py','models/baselines.py','run_formal.py','run_experiment.py','run_elastic_net_pilot.py']
    protocol=dict(seeds=[0,1,2],lineages=lineages,preprocess=asdict(PreprocessConfig(use_mutations=True)),
                  solver='batched independent Elastic Net; FP32 updates / FP64 dual-gap certificate',
                  model_params=PARAMS,processed=str(processed),splits=str(split_path),
                  python=platform.python_version(),
                  packages={p:package_version(p) for p in ['numpy','pandas','scipy','scikit-learn','pyarrow','cupy-cuda12x']},
                  backend=backend_name(),
                  input_sha256={str(p):sha256(p) for p in [split_path,*[processed/f'{n}.parquet' for n in ['crispr','expression','mutation','samples']]]},
                  training_source_sha256={s:sha256(REPO/'src'/s) for s in sources})
    fingerprint=hashlib.sha256(json.dumps(protocol,sort_keys=True).encode()).hexdigest()
    manifest_path=output/'experiment_manifest.json'
    if manifest_path.exists():
        manifest=json.loads(manifest_path.read_text(encoding='utf-8'))
        if manifest['fingerprint']!=fingerprint:raise ValueError('cannot resume changed data/source/environment/config')
    else:
        manifest=dict(fingerprint=fingerprint,protocol=protocol,total_splits=75,total_elastic_fits=150000,
                      completed_splits=0,status='prepared',run_history=[])
        snap=output/'source_snapshot'
        for src in sources:
            dest=snap/src;dest.parent.mkdir(exist_ok=True,parents=True);dest.write_bytes((REPO/'src'/src).read_bytes())
    for features in ['expr','expr+mut']:
        for scheme in ['random','lolo']:
            cfg=config(protocol,output,'elastic_net',features,scheme)
            name=f"config_elastic_{'expr_mut' if features=='expr+mut' else 'expr'}_{scheme}.yaml"
            (output/name).write_text(yaml.safe_dump(cfg,sort_keys=False),encoding='utf-8')
    atomic_json(manifest_path,manifest)
    started=time.monotonic();completed_now=0
    try:
        manifest['status']='running';atomic_json(manifest_path,manifest)
        for split in splits:
            folder=output/'folds'/split_key(split)
            marker=folder/'done.json'
            if marker.exists():
                done=json.loads(marker.read_text())
                if done['fingerprint']!=fingerprint or any(sha256(folder/n)!=h for n,h in done['sha256'].items()):
                    raise ValueError(f'corrupt completed split {split.name}')
                continue
            if args.limit_splits is not None and completed_now>=args.limit_splits:break
            folder.mkdir(exist_ok=True,parents=True)
            print(f'PREPARE {split.name}',flush=True)
            pre=Preprocessor(PreprocessConfig(use_mutations=True)).fit(tables,split.train)
            train,val,test=[pre.transform(tables,ids) for ids in (split.train,split.val,split.test)]
            if train.n_expr_features!=5000 or train.Y.shape[1]!=1000:raise ValueError('unexpected proposal-sized dimensions')
            metadata=dict(split=split.name,scheme=split.scheme,seed=split.seed,fold=split.fold,
                          **split.sizes,n_targets=train.Y.shape[1],n_expr_features=train.n_expr_features,
                          n_mut_features=train.X.shape[1]-train.n_expr_features,
                          train_ids=list(train.ids),val_ids=list(val.ids),test_ids=list(test.ids),
                          target_names=train.target_names,feature_names=train.feature_names,
                          preprocessing=pre.summary())
            atomic_json(folder/'metadata.json',metadata)
            state=pre.state();atomic_npz(folder/'preprocessing.npz',**{k:np.asarray(v) for k,v in state.items()})
            outputs=['metadata.json','preprocessing.npz']
            for name,model in [('global_mean',GlobalMean()),*([('lineage_mean',LineageMean())] if split.scheme=='random' else [])]:
                model.fit(train,val)
                ev.to_long(test,model.predict(test),seed=split.seed,split=split.name).to_parquet(folder/f'{name}.parquet',index=False)
                outputs.append(name+'.parquet')
            for name,use_mut in MODES.items():
                p=train.X.shape[1] if use_mut else train.n_expr_features
                datasets=[replace(d,X=d.X[:,:p],feature_names=d.feature_names[:p]) for d in [train,val,test]]
                model_folder=folder/name
                def progress(item):
                    print(json.dumps(dict(split=split.name,features=name,**item)),flush=True)
                    manifest['last_progress']=dict(split=split.name,features=name,**item)
                    atomic_json(manifest_path,manifest)
                fit_grid(*datasets,model_folder,fingerprint,progress)
                with np.load(model_folder/'selected.npz',allow_pickle=False) as z:
                    pred=z['prediction']
                    if pred.shape!=test.Y.shape or not np.isfinite(pred).all():raise ValueError('invalid prediction')
                ev.to_long(test,pred,seed=split.seed,split=split.name).to_parquet(folder/f'elastic_{name}.parquet',index=False)
                outputs += [f'elastic_{name}.parquet',f'{name}/selected.npz',f'{name}/selected.json']
            atomic_json(marker,dict(fingerprint=fingerprint,sha256={n:sha256(folder/n) for n in outputs}))
            completed_now+=1
            manifest['completed_splits']=sum((output/'folds'/split_key(s)/'done.json').exists() for s in splits)
            atomic_json(manifest_path,manifest)
            print(f"COMPLETE {manifest['completed_splits']}/75 {split.name}",flush=True)
        if manifest['completed_splits']==75:
            aggregate(output,protocol,splits)
            manifest['status']='training_complete'
        else:manifest['status']='partial'
    except Exception as exc:
        manifest.update(status='failed',error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        manifest['run_history'].append(dict(elapsed_seconds=round(time.monotonic()-started,2),completed_splits=manifest['completed_splits']))
        atomic_json(manifest_path,manifest)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--processed',type=Path,default=REPO/'data/processed')
    ap.add_argument('--limit-splits',type=int)
    run(ap.parse_args())
