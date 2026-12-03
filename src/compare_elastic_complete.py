"""Elastic Net comparisons."""
from __future__ import annotations
import argparse
import gc
import json
from pathlib import Path
import numpy as np
import pandas as pd
from src import evaluate as ev
from src.compare_experiments import compare_predictions, _validate_predictions
from src.compare_formal import compare_model_predictions
from src.run_formal import atomic_json,sha256,split_key
from src.splits import load_splits


def feature_comparison(expr,mut,lineages):
    """Compare features on identical samples, labels and splits."""
    for name,frame in [('expr',expr),('expr_mut',mut)]:_validate_predictions(frame,name)
    keys=['seed','ModelID','gene']
    a=expr[expr.lineage.isin(lineages)].sort_values(keys).reset_index(drop=True)
    b=mut[mut.lineage.isin(lineages)].sort_values(keys).reset_index(drop=True)
    if not a[keys+['lineage','split','y']].equals(b[keys+['lineage','split','y']]):
        raise ValueError('feature modes must have identical observed labels/keys/splits')
    rows=[]
    for seed in sorted(a.seed.unique()):
        d=ev.matched_comparison(a[a.seed==seed],b[b.seed==seed],labels=('expr','expr_mut'),lineages=lineages)
        rows.append(d.assign(seed=seed))
    return pd.concat(rows,ignore_index=True)


def summarize_pairs(genes,group_keys,left,right):
    rows=[]
    for key,d in genes.groupby(group_keys,sort=True):
        key=key if isinstance(key,tuple) else (key,)
        r=d[d[f'r_defined_{left}'] & d[f'r_defined_{right}']]
        row=dict(zip(group_keys,key))|dict(n_genes=len(d),n_r_paired=len(r),
                n_pairs=int(d.n_test.sum()),n_test_lt20=int((d.n_test<20).sum()),
                delta_mse=float(d.delta_mse.mean()),delta_pearson=float(r.delta_pearson.mean()))
        for label in [left,right]:
            row.update({f'mean_mse_{label}':float(d[f'mse_{label}'].mean()),
                        f'mean_pearson_{label}':float(r[f'pearson_{label}'].mean()),
                        f'n_r_undefined_{label}':int((~d[f'r_defined_{label}']).sum()),
                        f'n_r_gt04_{label}':int((r[f'pearson_{label}']>.4).sum()),
                        f'prop_r_gt04_{label}':float((r[f'pearson_{label}']>.4).mean()) if len(r) else np.nan})
        rows.append(row)
    return pd.DataFrame(rows)


def write_summary(lineages,path,groups):
    metric=[c for c in lineages if c.startswith(('mean_','delta_','prop_','difference_'))]
    seeds=lineages.groupby(groups+['seed'])[metric].mean().reset_index()
    counts=lineages.groupby(groups+['seed']).size().rename('n_lineages').reset_index()
    counts_r=lineages.assign(r_eligible=lineages.n_r_paired>0).groupby(groups+['seed']).r_eligible.sum().rename('n_lineages_r_eligible').reset_index()
    seeds=seeds.merge(counts,on=groups+['seed']).merge(counts_r,on=groups+['seed'])
    seeds.to_csv(path.with_name(path.name+'_seeds.csv'),index=False)
    summary=seeds.groupby(groups)[metric].agg(['mean','std','count'])
    summary.to_csv(path.with_name(path.name+'_summary.csv'))
    return seeds


def audit_checkpoints(output, manifest):
    rows = [];
    diagnostics = [];
    coverage = []
    fingerprint = manifest['fingerprint'];
    protocol = manifest['protocol']
    for file, expected in protocol['input_sha256'].items():
        if sha256(file) != expected: raise ValueError(f'input changed: {file}')
    for s in load_splits(Path(protocol['splits'])):
        folder = output / 'folds' / split_key(s)
        done = json.loads((folder / 'done.json').read_text())
        if done['fingerprint'] != fingerprint or any(sha256(folder / n) != h for n, h in done['sha256'].items()):
            raise ValueError(f'bad split checkpoint: {s.name}')
        meta = json.loads((folder / 'metadata.json').read_text(encoding='utf-8'))
        rows.append({k: meta[k] for k in
                     ['split', 'scheme', 'seed', 'fold', 'n_train', 'n_val', 'n_test', 'n_targets', 'n_expr_features',
                      'n_mut_features']})
        for symbol in ['KRAS', 'BRAF']:
            coverage.append(dict(split=s.name, seed=s.seed, scheme=s.scheme, gene=symbol,
                                 target_selected=any(g.split(' (')[0] == symbol for g in meta['target_names']),
                                 damaging_mutation_selected=any(
                                     g.split(' (')[0] == 'MUT_' + symbol for g in meta['feature_names'])))
        for mode in ['expr', 'expr_mut']:
            with np.load(folder / mode / 'selected.npz', allow_pickle=False) as z:
                ch = z['choice'];
                j = np.arange(len(ch));
                good = z['converged']
                losses = z['candidate_validation_mse'];
                aa = z['candidate_alpha'];
                rr = z['candidate_l1_ratio']
                if not good[ch, j].all(): raise ValueError('selected unconverged model')
                if not np.all(np.isfinite(losses[ch, j])): raise ValueError('selected nonfinite validation loss')
                for target in j:
                    choices = [k for k in range(len(aa)) if good[k, target] and np.isfinite(losses[k, target])]
                    best = min(choices, key=lambda k: (losses[k, target], -aa[k], rr[k]))
                    if ch[target] != best: raise ValueError('selected model is not validation optimum')
                gap = z['dual_gap'][ch, j];
                limit = z['gap_limit'][ch, j]
                if not np.all((gap >= -1e-9) & (gap <= limit * 1.00001 + 1e-12)): raise ValueError(
                    'bad selected certificate')
                diagnostics.append(pd.DataFrame(dict(gene=z['target_names'], seed=s.seed, scheme=s.scheme,
                                                     split=s.name, features=mode, alpha=aa[ch], l1_ratio=rr[ch],
                                                     validation_mse=z['validation_mse'], dual_gap=gap,
                                                     dual_gap_limit=limit,
                                                     iterations=z['iterations'][ch, j],
                                                     n_nonzero=np.count_nonzero(z['coef'], axis=0),
                                                     n_nonzero_mut=np.count_nonzero(z['coef'][meta['n_expr_features']:],
                                                                                    axis=0),
                                                     n_candidates=len(aa), n_nonconverged=(~good).sum(axis=0))))
    pd.DataFrame(rows).to_csv(output / 'training_sizes.csv', index=False)
    pd.DataFrame(coverage).to_csv(output / 'biomarker_selection_coverage.csv', index=False)
    diagnostics = pd.concat(diagnostics, ignore_index=True)
    diagnostics.to_csv(output/'selected_models.csv',index=False)
    return dict(n_splits=len(rows),n_elastic_target_models=len(diagnostics),
                n_candidate_fits=int(diagnostics.n_candidates.sum()),
                n_discarded_nonconverged=int(diagnostics.n_nonconverged.sum()),
                max_selected_gap_ratio=float((diagnostics.dual_gap/diagnostics.dual_gap_limit).max()))


def analyze(output):
    output=Path(output).resolve()
    manifest=json.loads((output/'experiment_manifest.json').read_text(encoding='utf-8'))
    if manifest['status'] not in ['training_complete','complete'] or manifest['completed_splits']!=75:
        raise ValueError('all 75 splits / both feature modes must complete')
    audit=audit_checkpoints(output,manifest)
    if audit['n_splits']!=manifest['total_splits'] or audit['n_elastic_target_models']!=manifest['total_elastic_fits']:
        raise ValueError('checkpoint coverage does not match the manifest')
    lineages=manifest['protocol']['lineages']
    scheme_genes=[];scheme_lineages=[];coverages=[];feature_genes=[];baseline_genes=[];baseline_lineages=[]
    for seed in manifest['protocol']['seeds']:
        def load(model,features,scheme):
            return pd.read_parquet(output/'predictions'/f'{model}_{features}_{scheme}_seed{seed}_complete.parquet')
        for features in ['expr','expr+mut']:
            a,b=load('elastic_net',features,'random'),load('elastic_net',features,'lolo')
            g,l,c=compare_predictions(a,b,lineages)
            scheme_genes.append(g.assign(features=features));scheme_lineages.append(l.assign(features=features));coverages.append(c.assign(features=features))
            for scheme,frame in [('random',a),('lolo',b)]:
                names=['global_mean','lineage_mean'] if scheme=='random' else ['global_mean']
                for name in names:
                    base=load(name,'expr',scheme)
                    bg,bl=compare_model_predictions(frame,base,name,scheme,lineages)
                    if bg.baseline_r_defined.any():raise ValueError('baseline Pearson must be undefined')
                    baseline_genes.append(bg.assign(features=features));baseline_lineages.append(bl.assign(features=features))
                    del base
            del a,b
        for scheme in ['random','lolo']:
            a,b=load('elastic_net','expr',scheme),load('elastic_net','expr+mut',scheme)
            feature_genes.append(feature_comparison(a,b,lineages).assign(scheme=scheme))
            del a,b
        gc.collect()
        print(f'Analyzed seed {seed}',flush=True)
    paired=pd.concat(scheme_genes,ignore_index=True)
    # Use the paired Pearson denominator.
    pl=summarize_pairs(paired,['features','seed','lineage'],'random','lolo')
    paired.to_csv(output/'paired_scheme_genes.csv',index=False)
    pl.to_csv(output/'paired_scheme_lineages.csv',index=False)
    pd.concat(coverages,ignore_index=True).to_csv(output/'paired_coverage.csv',index=False)
    write_summary(pl,output/'paired_scheme',['features'])
    fg=pd.concat(feature_genes,ignore_index=True)
    fl=summarize_pairs(fg,['scheme','seed','lineage'],'expr','expr_mut')
    fg.to_csv(output/'paired_feature_genes.csv',index=False)
    fl.to_csv(output/'paired_feature_lineages.csv',index=False)
    write_summary(fl,output/'paired_feature',['scheme'])
    bg=pd.concat(baseline_genes,ignore_index=True);bl=pd.concat(baseline_lineages,ignore_index=True)
    bg.to_csv(output/'baseline_genes.csv',index=False);bl.to_csv(output/'baseline_lineages.csv',index=False)
    bs=bl.groupby(['features','scheme','baseline','seed'])[['mse_elastic_net','mse_baseline','delta_mse']].mean().reset_index()
    bs['relative_mse_improvement']=(bs.mse_baseline-bs.mse_elastic_net)/bs.mse_baseline
    bs.to_csv(output/'baseline_seeds.csv',index=False)
    bs.groupby(['features','scheme','baseline']).agg({c:['mean','std','count'] for c in ['mse_elastic_net','mse_baseline','delta_mse','relative_mse_improvement']}).to_csv(output/'baseline_summary.csv')
    keys=['seed','lineage','gene','n_test']
    a=paired[paired.features=='expr'];b=paired[paired.features=='expr+mut']
    four=a.merge(b,on=keys,suffixes=('_expr','_expr_mut'),validate='one_to_one')
    if len(four)!=len(a) or len(four)!=len(b):raise ValueError('four-way cohorts differ')
    four['difference_in_mse_gap']=four.delta_mse_expr_mut-four.delta_mse_expr
    four['all_four_r_defined']=np.logical_and.reduce([four[f'r_defined_{s}_{f}'] for s in ['random','lolo'] for f in ['expr','expr_mut']])
    four['difference_in_pearson_gap']=(four.delta_pearson_expr_mut-four.delta_pearson_expr).where(four.all_four_r_defined)
    four.to_csv(output/'four_way_genes.csv',index=False)
    four_lineage=four.groupby(['seed','lineage'])[['difference_in_mse_gap','difference_in_pearson_gap']].mean().reset_index()
    four_lineage.to_csv(output/'four_way_lineages.csv',index=False)
    four_seeds=four_lineage.groupby('seed')[['difference_in_mse_gap','difference_in_pearson_gap']].mean()
    four_seeds.to_csv(output/'four_way_seeds.csv')
    # Repeat with at least 20 paired cells.
    for name,genes,groups,left,right in [('scheme',paired,['features','seed','lineage'],'random','lolo'),
                                       ('feature',fg,['scheme','seed','lineage'],'expr','expr_mut')]:
        sensitivity=summarize_pairs(genes[genes.n_test>=20],groups,left,right)
        sensitivity.to_csv(output/f'sensitivity_{name}_min20_lineages.csv',index=False)
        write_summary(sensitivity,output/f'sensitivity_{name}_min20',[groups[0]])
    # Rank genes covered by all three seeds.
    sufficient=paired[(paired.n_test>=20)&paired.r_defined_random&paired.r_defined_lolo]
    gene_lineages=sufficient.groupby(['features','gene','lineage']).agg(n_seeds=('seed','nunique'),
                    random_r=('pearson_random','mean'),lolo_r=('pearson_lolo','mean'),
                    delta_r=('delta_pearson','mean'),delta_mse=('delta_mse','mean'),min_n_test=('n_test','min')).reset_index()
    gene_lineages.to_csv(output/'gene_lineage_interpretation.csv',index=False)
    robust=gene_lineages[gene_lineages.n_seeds==3]
    ranking=robust.groupby(['features','gene']).agg(n_lineages=('lineage','nunique'),random_r=('random_r','mean'),
                    lolo_r=('lolo_r','mean'),delta_r=('delta_r','mean'),delta_mse=('delta_mse','mean')).reset_index()
    ranking.to_csv(output/'exploratory_gene_ranking.csv',index=False)
    for features in ['expr','expr+mut']:
        ranked=ranking[(ranking.features==features)&(ranking.n_lineages>=5)]
        for label,field,ascending in [('transferable','lolo_r',False),('degraded','delta_r',True)]:
            ranked.sort_values(field,ascending=ascending).head(20).to_csv(output/f"top_{label}_{features.replace('+','_')}.csv",index=False)
    symbols=paired.gene.str.split(' (',regex=False).str[0]
    paired[symbols.isin(['KRAS','BRAF'])].to_csv(output/'biomarker_paired_metrics.csv',index=False)
    f_symbols=fg.gene.str.split(' (',regex=False).str[0]
    fg[f_symbols.isin(['KRAS','BRAF'])].to_csv(output/'biomarker_mutation_gain.csv',index=False)
    audit.update(n_seeds=3,n_lineages=20,n_scheme_gene_rows=len(paired),n_feature_gene_rows=len(fg),
                 n_baseline_gene_rows=len(bg),n_four_way_gene_rows=len(four),
                 baseline_pearson='undefined; MSE used',
                 uncertainty='3-seed SD describes split variation; not a confidence interval or independent biological replication',
                 rankings='exploratory; >=20 paired observations, all 3 seeds, >=5 lineages for displayed top lists')
    atomic_json(output/'analysis_verification.json',audit)
    manifest['status']='complete';atomic_json(output/'experiment_manifest.json',manifest)
    print(json.dumps(audit,indent=2),flush=True)
    return audit


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('output',type=Path)
    analyze(ap.parse_args().output)
