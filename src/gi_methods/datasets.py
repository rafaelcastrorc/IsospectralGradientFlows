"""Frozen reference-format data and separate signed OOD pairs."""
import hashlib
import json
from pathlib import Path
import pickle

import numpy as np

from . import _reference as ref
from .matching import verify


def pair_fingerprint(cases):
    digest = hashlib.sha256()
    for c in cases:
        digest.update(json.dumps([c['case_id'], c['family'], c['n'], c['label'], c.get('unique', False), c.get('graph_A'), c.get('graph_B')]).encode())
        for key in ('A_raw', 'B_raw', 'T0', 'P'):
            value = c[key]
            digest.update(key.encode())
            digest.update(b'none' if value is None else np.ascontiguousarray(value, dtype='<f4').tobytes())
    return digest.hexdigest()


def validate_pair(c):
    a, b = (ref.validate_adjacency(c[k]) for k in ('A_raw', 'B_raw'))
    n = c['n']
    if a.shape != b.shape or len(a) != n or np.asarray(c['T0']).shape != (n, n):
        raise ValueError('Invalid pair dimensions.')
    if c['label']:
        p = c['P']
        if p is None or np.asarray(p).shape != (n, n) or not np.isin(p, [0, 1]).all() or not np.all(np.asarray(p).sum(0) == 1) or not np.all(np.asarray(p).sum(1) == 1):
            raise ValueError('Positive pair requires a planted permutation.')
        if not verify(a, b, np.asarray(p).argmax(-1)):
            raise ValueError('Invalid positive certificate.')
    elif c['P'] is not None:
        raise ValueError('Negative pair must have P=None.')
    if not np.isfinite(c['T0']).all():
        raise ValueError('Invalid T0.')
    return c


def signed_case(case, family=None):
    c = dict(case)
    c.setdefault('label', True)
    c.setdefault('graph_A', c.get('graph_id'))
    c.setdefault('graph_B', c.get('graph_id'))
    c.setdefault('family', family or 'molecular_nci')
    c.setdefault('unique', False)
    c.setdefault('name', c['case_id'])
    if 'P' not in c:
        planted = c.get('planted_p')
        c['P'] = None if planted is None else np.eye(c['n'], dtype=np.float32)[np.asarray(planted, dtype=int)]
    c.setdefault('A', ref.normalize_adjacency(c['A_raw']))
    c.setdefault('B', ref.normalize_adjacency(c['B_raw']))
    return validate_pair(c)


def load_pairs(path):
    path = Path(path)
    manifest = json.loads(path.with_suffix('.json').read_text(encoding='utf-8'))
    if hashlib.sha256(path.read_bytes()).hexdigest() != manifest['sha256']:
        raise ValueError('Pair artifact checksum mismatch.')
    with path.open('rb') as handle:
        bundle = pickle.load(handle)
    if pair_fingerprint(bundle['cases']) != manifest['pair_fingerprint']:
        raise ValueError('Pair fingerprint mismatch.')
    return bundle['cases'], manifest


def save_pairs(path, cases, **metadata):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cases = [signed_case(c) for c in cases]
    payload = pickle.dumps(dict(schema_version=1, cases=cases), protocol=pickle.HIGHEST_PROTOCOL)
    if path.exists() and path.read_bytes() != payload:
        raise FileExistsError('Frozen pair data changed; choose a new output path.')
    fingerprint = pair_fingerprint(cases)
    manifest = dict(schema_version=1, pair_fingerprint=fingerprint, sha256=hashlib.sha256(payload).hexdigest(),
        positive_pairs=sum(c['label'] for c in cases), negative_pairs=sum(not c['label'] for c in cases), **metadata)
    path.write_bytes(payload)
    path.with_suffix('.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    return manifest


def load_training(folder):
    folder = Path(folder)
    manifest = json.loads((folder / 'manifest.json').read_text(encoding='utf-8'))
    path = folder / 'train_validation.pkl'
    if hashlib.sha256(path.read_bytes()).hexdigest() != manifest['artifacts']['train_validation.pkl']:
        raise ValueError('Training data checksum mismatch.')
    with path.open('rb') as handle:
        bundle = pickle.load(handle)
    train, val = bundle['train_mixed'], bundle['validation_cases']
    if ref._data_fingerprint(train, val) != manifest['train_fingerprints']['mixed']:
        raise ValueError('Training fingerprint mismatch.')
    return train, val, manifest
