import json
from types import SimpleNamespace

from src.run_formal import atomic_json, checkpoint_valid, models_for, sha256, split_key


def test_checkpoint_requires_complete_matching_files(tmp_path):
    names = models_for('lolo')
    assert not checkpoint_valid(tmp_path, 'protocol', names)
    files = {}
    for name in names:
        for ext in ['parquet', 'json']:
            path = tmp_path / f'{name}.{ext}'
            path.write_bytes(b'complete payload')
            files[path.name] = sha256(path)
    atomic_json(tmp_path / 'done.json', dict(fingerprint='protocol', models=names, sha256=files))
    assert checkpoint_valid(tmp_path, 'protocol', names)
    assert not checkpoint_valid(tmp_path, 'other protocol', names)
    assert not checkpoint_valid(tmp_path, 'protocol', models_for('random'))
    (tmp_path / 'elastic_net.parquet').write_bytes(b'truncated')
    assert not checkpoint_valid(tmp_path, 'protocol', names)


def test_split_keys_safe_for_lineages_containing_slashes():
    a = SimpleNamespace(scheme='lolo', seed=0, fold='CNS/Brain')
    b = SimpleNamespace(scheme='lolo', seed=0, fold='CNS_Brain')
    assert '/' not in split_key(a)
    assert split_key(a) != split_key(b)


def test_checkpoint_rejects_missing_expected_file(tmp_path):
    atomic_json(tmp_path / 'done.json', dict(fingerprint='x', models=['global_mean'], sha256={}))
    assert not checkpoint_valid(tmp_path, 'x', ['global_mean'])
