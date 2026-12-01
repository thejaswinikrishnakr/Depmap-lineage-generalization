"""Compare saved Elastic Net and baseline predictions."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

from src import evaluate as ev
from src.compare_experiments import _validate_predictions, compare_configs
from src.run_experiment import run_name
from src.run_formal import atomic_json, checkpoint_valid, configs, models_for, sha256, split_key
from src.splits import load_splits


def compare_model_predictions(elastic, baseline, baseline_name, scheme, lineages):
    """Compare MSE on identical observations."""
    for label, frame in [('elastic_net', elastic), (baseline_name, baseline)]:
        _validate_predictions(frame, label)
    if set(elastic.seed) != set(baseline.seed):
        raise ValueError('model seed sets differ')
    a = elastic[elastic.lineage.isin(lineages)]
    b = baseline[baseline.lineage.isin(lineages)]
    keys = ['seed','ModelID','gene']
    matched = a.merge(b, on=keys, suffixes=('_elastic','_baseline'), validate='one_to_one')
    if len(matched) != len(a) or len(matched) != len(b):
        raise ValueError('models must have identical observed evaluation keys')
    if not np.array_equal(matched.y_elastic, matched.y_baseline):
        raise ValueError('true labels differ between models')
    if not (matched.lineage_elastic == matched.lineage_baseline).all():
        raise ValueError('lineages differ between models')
    if not (matched.split_elastic == matched.split_baseline).all():
        raise ValueError('split provenance differs between models')
    genes = []
    for seed in sorted(a.seed.unique()):
        if set(a[a.seed == seed].lineage) != set(lineages):
            raise ValueError('missing requested lineage')
        ga = ev.gene_metrics(a[a.seed == seed]).set_index(['lineage','gene'])
        gb = ev.gene_metrics(b[b.seed == seed]).set_index(['lineage','gene'])
        if not ga.index.equals(gb.index) or not ga.n_test.equals(gb.n_test):
            raise ValueError('gene populations differ between models')
        d = ga[['n_test','mse']].rename(columns={'mse':'mse_elastic_net'})
        d['mse_baseline'] = gb.mse
        d['delta_mse'] = d.mse_elastic_net - d.mse_baseline
        d['baseline_r_defined'] = gb.r_defined
        d = d.reset_index().assign(seed=seed, scheme=scheme, baseline=baseline_name)
        genes.append(d)
    genes = pd.concat(genes, ignore_index=True)
    grouped = genes.groupby(['seed','scheme','baseline','lineage'], sort=True)
    summary = grouped.agg(mse_elastic_net=('mse_elastic_net','mean'), mse_baseline=('mse_baseline','mean'),
                          delta_mse=('delta_mse','mean'), n_genes=('gene','size'), n_pairs=('n_test','sum')).reset_index()
    summary['relative_mse_improvement'] = (summary.mse_baseline-summary.mse_elastic_net) / summary.mse_baseline.where(summary.mse_baseline > 0)
    return genes, summary


def analyze(output):
    output = Path(output).resolve()
    manifest = json.loads((output/'experiment_manifest.json').read_text(encoding='utf-8'))
    if manifest['status'] not in ['training_complete','complete'] or manifest['completed_bundles'] != 75:
        raise ValueError('all 75 bundles must complete before formal comparison')
    protocol = manifest['protocol']
    for path, expected in protocol['input_sha256'].items():
        if sha256(path) != expected:
            raise ValueError(f'input changed: {path}')
    splits = load_splits(Path(protocol['splits']))
    diagnostics = []
    for split in splits:
        folder = output/'checkpoints'/split_key(split)
        if not checkpoint_valid(folder, manifest['fingerprint'], models_for(split.scheme)):
            raise ValueError(f'invalid checkpoint: {split.name}')
        info = json.loads((folder/'elastic_net.json').read_text())
        model = json.loads(info['model_summary'])
        diagnostics.extend(dict(split=split.name, scheme=split.scheme, seed=split.seed, **d) for d in model['targets'])
    pd.DataFrame(diagnostics).to_csv(output/'selected_models.csv', index=False)
    frames = {}
    for cfg in configs(protocol, output):
        frames[(cfg['model'],cfg['scheme'])] = pd.concat([pd.read_parquet(output/'predictions'/f'{run_name(cfg, seed)}.parquet')
                                                        for seed in protocol['seeds']], ignore_index=True)
    for model in ['elastic_net','global_mean']:
        compare_configs(output/f'config_{model}_random.yaml', output/f'config_{model}_lolo.yaml', output/'paired'/model)
    comparison_genes, comparison_lineages = [], []
    for scheme, baseline in [('random','global_mean'), ('random','lineage_mean'), ('lolo','global_mean')]:
        gene, lineage = compare_model_predictions(frames[('elastic_net',scheme)], frames[(baseline,scheme)], baseline, scheme, protocol['lineages'])
        if gene.baseline_r_defined.any():
            raise ValueError('within-lineage baseline Pearson must be undefined')
        comparison_genes.append(gene)
        comparison_lineages.append(lineage)
    genes = pd.concat(comparison_genes, ignore_index=True)
    lineages = pd.concat(comparison_lineages, ignore_index=True)
    genes.to_csv(output/'model_comparison_genes.csv', index=False)
    lineages.to_csv(output/'model_comparison_lineages.csv', index=False)
    # Aggregate lineages before calculating relative improvement.
    seeds = lineages.groupby(['scheme','baseline','seed'])[['mse_elastic_net','mse_baseline','delta_mse']].mean().reset_index()
    seeds['relative_mse_improvement'] = (seeds.mse_baseline-seeds.mse_elastic_net)/seeds.mse_baseline.where(seeds.mse_baseline > 0)
    seeds.to_csv(output/'model_comparison_seeds.csv', index=False)
    seeds.groupby(['scheme','baseline']).agg({c:['mean','std','count'] for c in
                  ['mse_elastic_net','mse_baseline','delta_mse','relative_mse_improvement']}).to_csv(output/'model_comparison_summary.csv')
    ep = pd.read_csv(output/'paired/elastic_net/paired_genes.csv')
    gp = pd.read_csv(output/'paired/global_mean/paired_genes.csv')
    aligned = ep.merge(gp, on=['seed','lineage','gene','n_test'], suffixes=('_elastic','_global'), validate='one_to_one')
    if len(aligned) != len(ep) or len(aligned) != len(gp):
        raise ValueError('scheme comparisons do not share the same gene/sample population')
    aligned['difference_in_mse_gap'] = aligned.delta_mse_elastic - aligned.delta_mse_global
    aligned.to_csv(output/'paired/matched_model_scheme_genes.csv', index=False)
    aligned.groupby(['seed','lineage'])[['delta_mse_elastic','delta_mse_global','difference_in_mse_gap']].mean().to_csv(output/'paired/matched_model_scheme_lineages.csv')
    paired_lineages = pd.read_csv(output/'paired/elastic_net/paired_lineages.csv')
    paired_lineages.groupby('lineage').agg({c:['mean','std','count'] for c in
                ['delta_pearson','delta_mse','mean_pearson_random','mean_pearson_lolo','mean_mse_random','mean_mse_lolo']}).to_csv(output/'paired/elastic_net/lineage_seed_summary.csv')
    # Require at least 20 paired cells.
    rows = []
    for (seed,lineage), group in ep.groupby(['seed','lineage']):
        mse_usable = group[group.n_test >= 20]
        usable = group[(group.n_test >= 20) & group.r_defined_random & group.r_defined_lolo]
        rows.append(dict(seed=seed,lineage=lineage,n_genes=len(group),n_usable=len(usable),
                         mean_pearson_random=usable.pearson_random.mean(),mean_pearson_lolo=usable.pearson_lolo.mean(),
                         delta_pearson=usable.delta_pearson.mean(),n_usable_mse=len(mse_usable),
                         mean_mse_random=mse_usable.mse_random.mean(),mean_mse_lolo=mse_usable.mse_lolo.mean(),
                         delta_mse=mse_usable.delta_mse.mean()))
    sensitivity = pd.DataFrame(rows)
    sensitivity.to_csv(output/'paired/elastic_net/sensitivity_min20.csv', index=False)
    sensitivity.groupby('seed').agg(delta_pearson=('delta_pearson','mean'),delta_mse=('delta_mse','mean'),
                                   n_lineages=('delta_pearson','count'),n_lineages_mse=('delta_mse','count')).to_csv(output/'paired/elastic_net/sensitivity_min20_seeds.csv')
    # Recheck metrics directly from predictions.
    raw_a, raw_b = frames[('elastic_net','random')], frames[('elastic_net','lolo')]
    matched = raw_a.merge(raw_b,on=['seed','ModelID','gene'],suffixes=('_random','_lolo'),validate='one_to_one')
    if not np.array_equal(matched.y_random,matched.y_lolo):
        raise ValueError('matched true labels differ')
    indexed = ep.set_index(['seed','lineage','gene'])
    checked = 0
    for (seed,lineage,gene), group in matched.groupby(['seed','lineage_random','gene']):
        r = indexed.loc[(seed,lineage,gene)]
        assert len(group) == r.n_test
        y = group.y_random.to_numpy(float)
        for scheme in ['random','lolo']:
            p = group['pred_'+scheme].to_numpy(float)
            np.testing.assert_allclose(np.mean((y-p)**2),r['mse_'+scheme],rtol=1e-10,atol=1e-12)
            if r['r_defined_'+scheme]:
                np.testing.assert_allclose(np.corrcoef(y,p)[0,1],r['pearson_'+scheme],rtol=1e-10,atol=1e-12)
        checked += 1
    assert checked == len(ep)
    audit = dict(n_bundles=75,n_seeds=3,n_lineages=20,n_model_split_runs=165,
                 n_elastic_target_models=len(diagnostics),
                 status_counts=pd.Series([d['status'] for d in diagnostics]).value_counts().to_dict(),
                 n_candidate_fits=sum(d['n_candidates'] for d in diagnostics),
                 n_discarded_nonconverged=sum(d['n_nonconverged'] for d in diagnostics),
                 independently_recomputed_paired_gene_metrics=checked,
                 model_comparison_gene_rows=len(genes),
                 baseline_pearson='undefined by construction; never interpreted as zero',
                 uncertainty='sample SD across 3 seeds is descriptive, not a confidence interval or an independence-based significance test')
    atomic_json(output/'analysis_verification.json',audit)
    manifest.update(status='complete',analysis_completed_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
    atomic_json(output/'experiment_manifest.json',manifest)
    print(seeds.to_string(index=False))
    print(pd.read_csv(output/'paired/elastic_net/paired_seed_summary.csv').to_string(index=False))
    print(json.dumps(audit,indent=2))
    return audit


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    analyze(parser.parse_args().output)
