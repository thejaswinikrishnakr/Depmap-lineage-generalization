"""Run Elastic Net and baselines with shared preprocessing."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import time

import numpy as np
import pandas as pd
import pyarrow as pa
import yaml

from src import evaluate as ev
from src.data import REPO, load_processed
from src.models import get_model
from src.preprocess import PreprocessConfig, Preprocessor
from src.run_elastic_net_pilot import validate_splits
from src.run_experiment import aggregate_seed
from src.splits import load_splits, lolo_lineages

MODEL_PARAMS = {'alphas': [0.001, 0.01, 0.1], 'l1_ratios': [0.1, 0.5, 0.9],
                'max_iter': 10000, 'tol': 0.0001, 'precompute': True}
_TABLES = None


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    os.replace(temporary, path)


def split_key(split):
    return f'{split.scheme}_seed{split.seed}_{hashlib.sha256(str(split.fold).encode()).hexdigest()[:12]}'


def models_for(scheme):
    return ['global_mean', 'lineage_mean', 'elastic_net'] if scheme == 'random' else ['global_mean', 'elastic_net']


def checkpoint_valid(directory, fingerprint, expected_models):
    directory = Path(directory)
    marker = directory / 'done.json'
    if not marker.exists():
        return False
    done = json.loads(marker.read_text(encoding='utf-8'))
    if done['fingerprint'] != fingerprint or set(done['models']) != set(expected_models):
        return False
    expected_files = {f'{m}.{ext}' for m in expected_models for ext in ['parquet', 'json']}
    if set(done['sha256']) != expected_files:
        return False
    return all((directory / n).exists() and sha256(directory / n) == h for n, h in done['sha256'].items())


def _initialize(processed):
    global _TABLES
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    _TABLES = load_processed(Path(processed))


def _bundle(split, output, fingerprint):
    start = time.monotonic()
    directory = Path(output) / 'checkpoints' / split_key(split)
    directory.mkdir(parents=True, exist_ok=True)
    pre = Preprocessor(PreprocessConfig(n_features=500, n_targets=50)).fit(_TABLES, split.train)
    train, val, test = [pre.transform(_TABLES, ids) for ids in (split.train, split.val, split.test)]
    preprocess_seconds = time.monotonic() - start
    reference = None
    for name in models_for(split.scheme):
        began = time.monotonic()
        model = get_model(name, MODEL_PARAMS if name == 'elastic_net' else {}, seed=split.seed)
        model.fit(train, val)
        pred = model.predict(test)
        if pred.shape != test.Y.shape or not np.isfinite(pred).all():
            raise ValueError(f'{split.name}: invalid {name} predictions')
        long = ev.to_long(test, pred, split=split.name, seed=split.seed)
        keys = long[['ModelID', 'gene', 'lineage', 'y']]
        if reference is not None and not reference.equals(keys):
            raise ValueError('models do not share exactly the same evaluation entries')
        reference = keys
        path = directory / f'{name}.parquet'
        temporary = path.with_name(path.name + '.tmp')
        long.to_parquet(temporary, index=False)
        os.replace(temporary, path)
        info = dict(split=split.name, scheme=split.scheme, seed=split.seed, fold=split.fold,
                    **split.sizes, n_features=train.X.shape[1], n_expr_features=train.n_expr_features,
                    n_mut_features=0, n_targets=len(test.target_names),
                    preprocess_s=round(preprocess_seconds, 3), model_s=round(time.monotonic()-began, 3))
        if hasattr(model, 'summary'):
            info['model_summary'] = json.dumps(model.summary(), allow_nan=False)
        atomic_json(directory / f'{name}.json', info)
    files = {f'{m}.{ext}': sha256(directory / f'{m}.{ext}') for m in models_for(split.scheme)
             for ext in ['parquet', 'json']}
    done = dict(fingerprint=fingerprint, split=split.name, models=models_for(split.scheme),
                sha256=files, elapsed_seconds=round(time.monotonic()-start, 3))
    atomic_json(directory / 'done.json', done)
    return done


def configs(protocol, output):
    base = dict(features='expr', seeds=protocol['seeds'], preprocess=protocol['preprocess'],
                eval_lineages=protocol['lineages'], tag='formal', processed=protocol['processed'],
                splits=protocol['splits'], results_dir=str(output))
    return [base | dict(model=m, scheme=s, model_params=MODEL_PARAMS if m == 'elastic_net' else {})
            for s in ['random', 'lolo'] for m in models_for(s)]


def aggregate(protocol, output, splits):
    output = Path(output)
    results = []
    for cfg in configs(protocol, output):
        for seed in protocol['seeds']:
            selected = [s for s in splits if s.seed == seed and s.scheme == cfg['scheme']]
            folders = [output / 'checkpoints' / split_key(s) for s in selected]
            pred = pd.concat([pd.read_parquet(p / f"{cfg['model']}.parquet") for p in folders], ignore_index=True)
            info = pd.DataFrame([json.loads((p / f"{cfg['model']}.json").read_text()) for p in folders])
            summary = aggregate_seed(cfg, seed, pred, info, protocol['lineages'])
            results.append(dict(model=cfg['model'], scheme=cfg['scheme'], seed=seed, **summary.to_dict()))
    pd.DataFrame(results).to_csv(output / 'unpaired_model_seed_summary.csv', index=False)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--processed', type=Path, default=REPO / 'data/processed')
    ap.add_argument('--splits', type=Path, default=REPO / 'data/processed/splits.json')
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--limit', type=int, help='Run only this many pending bundles, for a resumable smoke check')
    ap.add_argument('--prepare-only', action='store_true')
    args = ap.parse_args(argv)
    if args.workers < 1 or (args.limit is not None and args.limit < 1):
        raise ValueError('workers and limit must be positive')
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    samples = pd.read_parquet(args.processed / 'samples.parquet')
    all_splits = load_splits(args.splits)
    lineages = lolo_lineages(samples)
    if len(lineages) != 20:
        raise ValueError(f'Expected 20 eligible lineages, got {len(lineages)}')
    for seed in [0, 1, 2]:
        validate_splits(all_splits, samples, seed, lineages)
    selected = [s for s in all_splits if s.seed in [0, 1, 2]]
    if len(selected) != 75 or len({split_key(s) for s in selected}) != 75:
        raise ValueError('Expected 75 unique splits')
    source_files = ['data.py', 'preprocess.py', 'splits.py', 'evaluate.py', 'run_formal.py',
                    'models/elastic_net.py', 'models/baselines.py', 'models/__init__.py']
    protocol = dict(seeds=[0, 1, 2], lineages=lineages, preprocess=dict(n_features=500, n_targets=50),
                    model_params=MODEL_PARAMS, processed=str(args.processed.resolve()),
                    splits=str(args.splits.resolve()), python=platform.python_version(),
                    packages={p: importlib.metadata.version(p) for p in ['numpy','pandas','scipy','scikit-learn','pyarrow','PyYAML']},
                    input_sha256={str(p.resolve()): sha256(p) for p in
                                  [args.splits, *(args.processed / f'{n}.parquet' for n in ['crispr','expression','mutation','samples'])]},
                    training_source_sha256={name: sha256(REPO/'src'/name) for name in source_files})
    fingerprint = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
    manifest_path = output / 'experiment_manifest.json'
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text(encoding='utf-8'))
        if previous['fingerprint'] != fingerprint:
            raise ValueError('Cannot resume: data, source, environment or configuration changed')
    else:
        previous = dict(created_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), run_history=[])
    for cfg in configs(protocol, output):
        (output / f"config_{cfg['model']}_{cfg['scheme']}.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding='utf-8')
    pending = []
    for s in selected:
        folder = output / 'checkpoints' / split_key(s)
        if not checkpoint_valid(folder, fingerprint, models_for(s.scheme)):
            if (folder / 'done.json').exists():
                raise ValueError(f'Corrupt or incompatible completed checkpoint: {folder}')
            pending.append(s)
    manifest = previous | dict(fingerprint=fingerprint, protocol=protocol, total_bundles=75,
                               total_model_fits=165, completed_bundles=75-len(pending), status='prepared')
    atomic_json(manifest_path, manifest)
    print(f'{75-len(pending)}/75 verified bundles; {len(pending)} pending; workers={args.workers}', flush=True)
    if args.prepare_only:
        return
    start = time.monotonic()
    manifest['status'] = 'running'
    atomic_json(manifest_path, manifest)
    # Limit threads in worker processes.
    for variable in ['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS']:
        os.environ[variable] = '1'
    try:
        if pending:
            with ProcessPoolExecutor(max_workers=args.workers, initializer=_initialize,
                                     initargs=(str(args.processed.resolve()),)) as pool:
                futures = {pool.submit(_bundle, s, str(output), fingerprint): s for s in pending[:args.limit]}
                for future in as_completed(futures):
                    done = future.result()
                    manifest['completed_bundles'] += 1
                    manifest['last_completed_split'] = done['split']
                    atomic_json(manifest_path, manifest)
                    print(f"[{manifest['completed_bundles']}/75] {done['split']} complete ({done['elapsed_seconds']:.1f}s)", flush=True)
        if manifest['completed_bundles'] == 75:
            aggregate(protocol, output, selected)
            manifest['status'] = 'training_complete'
        else:
            manifest['status'] = 'partial'
    except Exception as exc:
        manifest.update(status='failed', error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        manifest['run_history'].append(dict(elapsed_seconds=round(time.monotonic()-start, 3),
                                             completed_bundles=manifest['completed_bundles'], workers=args.workers))
        atomic_json(manifest_path, manifest)


if __name__ == '__main__':
    main()
