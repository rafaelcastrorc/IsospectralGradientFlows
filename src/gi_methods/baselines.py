"""Frozen Ronghan baselines for the research notebook's existing comparisons."""
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import zipfile

import pandas as pd
import torch

from . import _reference as ref
from .evaluation import IsolatedSolver, implementation_identity, metrics
from .solvers import METHODS, Result, make_model


PLAIN_NETWORKS = frozenset(('learned_flow', 'score_only', 'spectral_nn', 'anchor_nn'))
BASELINE_ARCHIVE_SHA256 = 'c0280f009f3fdf2dc3ac84ab958d2df078e9b18d121ef26d0712f4ff7808fb2b'
DEFAULT_METHODS = tuple(m for m in METHODS if m not in ('nauty', 'fixed_flow', 'nonnegative_flow'))
_LABELS = {
    'nauty': 'Ronghan / Nauty', 'bliss': 'Bliss',
    'spectral_reference': 'Ronghan / reference spectral',
    'spectral': 'Ronghan / spectral', 'spectral_deep32': 'Ronghan / spectral + anchor search',
    'klus_32': 'Klus (32 states)', 'klus_4096': 'Klus (4096 states)', 'grampa': 'GRAMPA',
    'faq_j': 'FAQ (uniform)', 'faq_dcx': 'FAQ (convex initialization)',
    'faq_spectral': 'FAQ (spectral initialization)',
    'fixed_flow': 'Ronghan / fixed flow', 'nonnegative_flow': 'Ronghan / nonnegative flow',
    'learned_flow': 'Ronghan / learned flow + recovery (common20k)',
    'score_only': 'Ronghan / recovery only (common20k)',
    'spectral_nn': 'Ronghan / spectral network (common20k)',
    'anchor_nn': 'Ronghan / anchor network (common20k)',
    'spectral_nn_deep32': 'Ronghan / spectral network + anchor search (common20k)',
    'anchor_nn_deep32': 'Ronghan / anchor network + anchor search (common20k)',
}
METHOD_NAMES = {'ronghan_' + method: label for method, label in _LABELS.items()}


def _sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


def _inside(folder, filename):
    if not isinstance(filename, str) or not filename:
        raise ValueError('Checkpoint manifest requires a relative filename.')
    relative = Path(filename)
    path = (folder / relative).resolve()
    if (relative.is_absolute() or '..' in relative.parts or '\\' in filename or ':' in filename
            or not path.is_relative_to(folder)):
        raise ValueError('Checkpoint path must remain inside its weights folder.')
    return path


def resolve_weights(source, destination):
    """Use an existing weights folder or restore the pinned, weights-only ZIP."""
    source = Path(source).expanduser().resolve()
    if source.is_dir():
        return source
    if not source.is_file():
        raise FileNotFoundError(f'Ronghan baseline input missing: {source}')
    if _sha256(source) != BASELINE_ARCHIVE_SHA256:
        raise ValueError('Ronghan baseline archive checksum mismatch.')
    destination = Path(destination).expanduser().resolve()
    with zipfile.ZipFile(source) as archive:
        manifest = json.loads(archive.read('manifest.json'))
        records = manifest.get('models', {})
        if set(records) != PLAIN_NETWORKS:
            raise ValueError('Baseline archive must contain the four original Ronghan checkpoints.')
        expected = {'manifest.json', *(record['file'] for record in records.values()),
            *(name + '/protocol.json' for name in records)}
        names = archive.namelist()
        if set(names) != expected or len(names) != len(expected):
            raise ValueError('Unexpected or duplicate files in the weights-only archive.')
        payloads = {name: archive.read(name) for name in names}
        for record in records.values():
            if hashlib.sha256(payloads[record['file']]).hexdigest() != record['sha256']:
                raise ValueError('Checkpoint inside baseline archive has the wrong checksum.')
        targets = {name: _inside(destination, name) for name in payloads}
        for name, path in targets.items():
            if path.exists() and (not path.is_file() or path.read_bytes() != payloads[name]):
                raise FileExistsError(f'Changed local baseline asset: {path}')
        for name, path in targets.items():
            if not path.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open('xb') as handle:
                    handle.write(payloads[name])
    return destination


class FrozenRonghanBaselines:
    """Load published weights once; return rows to main's existing report pipeline.

    ``models`` contains the plain networks for main's batched evaluator.
    ``evaluate_solvers`` covers the remaining methods with their native decoder.
    Missing inputs are explicit in ``unavailable``; no training is started.
    """
    def __init__(self, weights, *, methods=DEFAULT_METHODS, device='cpu', max_states=32, timeout=10.):
        self.methods = tuple(methods)
        if len(set(self.methods)) != len(self.methods) or any(m not in METHODS for m in self.methods):
            raise ValueError('Choose distinct registered Ronghan methods.')
        if not isinstance(max_states, int) or not 1 <= max_states <= 4096:
            raise ValueError('Anchor state budget must be an integer from 1 to 4096.')
        if not math.isfinite(float(timeout)) or float(timeout) <= 0:
            raise ValueError('Use a positive finite per-pair timeout.')
        self.weights = Path(weights).expanduser().resolve()
        self.device, self.max_states, self.timeout = str(torch.device(device)), max_states, float(timeout)
        self.models, self.checkpoints, self.unavailable = {}, {}, {}
        self._loaded, self._states, self._files = {}, {}, {}
        self._source = implementation_identity()
        required = tuple(dict.fromkeys(m.removesuffix('_deep32') for m in self.methods
            if m.removesuffix('_deep32') in PLAIN_NETWORKS))
        manifest_path = self.weights / 'manifest.json'
        manifest = {}
        if required:
            self._files[manifest_path] = _sha256(manifest_path)
            if self._files[manifest_path] is not None:
                manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
                if not isinstance(manifest, dict) or not isinstance(manifest.get('models'), dict):
                    raise ValueError('Malformed Ronghan checkpoint manifest.')
        self._cohort = {k: manifest[k] for k in ('training_dataset_id', 'train_bases',
            'validation_pairs', 'updates', 'seed', 'selection') if k in manifest}
        missing, metadata = {}, {}
        state = ref._random_states()
        try:
            for name in required:
                record = manifest.get('models', {}).get(name)
                if record is None:
                    missing[name] = f'Missing checkpoint record for {name}: {manifest_path}'
                    continue
                if not isinstance(record, dict):
                    raise ValueError(f'Malformed checkpoint record: {name}')
                path = _inside(self.weights, record.get('file'))
                digest = _sha256(path)
                self._files[path] = digest
                if digest is None:
                    missing[name] = f'Checkpoint unavailable: {path}'
                    continue
                if digest != record.get('sha256'):
                    raise ValueError(f'Checkpoint checksum mismatch: {name}')
                saved = torch.load(path, map_location='cpu', weights_only=True)
                if not isinstance(saved, dict) or 'model' not in saved:
                    raise ValueError(f'Checkpoint has no model state: {path}')
                if saved.get('step') != record.get('best_step') or saved.get('step') is None:
                    raise ValueError(f'Checkpoint update differs from its manifest: {name}')
                seed = int(manifest.get('seed', 0))
                model, _ = make_model(name, seed=seed)
                model.load_state_dict(saved['model'], strict=True)
                if any(not torch.isfinite(p).all() for p in model.parameters()):
                    raise ValueError(f'Nonfinite checkpoint weights: {name}')
                model.to(self.device).eval().requires_grad_(False)
                self._loaded[name] = model
                self._states[name] = ref._fingerprint(model.state_dict())
                metadata[name] = dict(checkpoint=str(path), sha256=digest,
                    experiment_id=saved.get('experiment_id'), best_step=saved['step'],
                    best_validation=saved.get('score'), seed=seed,
                    parameters=sum(p.numel() for p in model.parameters()), training_cohort=self._cohort)
        finally:
            ref._restore_random_states(state)
        for method in self.methods:
            method_id, base = 'ronghan_' + method, method.removesuffix('_deep32')
            if base in missing:
                self.unavailable[method_id] = missing[base]
            elif base in metadata:
                self.checkpoints[method_id] = metadata[base]
                if method in PLAIN_NETWORKS:
                    self.models[method_id] = self._loaded[base]
            if method == 'bliss' and importlib.util.find_spec('igraph') is None:
                self.unavailable[method_id] = 'Bliss requires the optional igraph package.'
        self._published_models = dict(self.models)
        self._registration = json.dumps(self._configuration(), sort_keys=True)

    def _configuration(self):
        return dict(methods=list(self.methods), weights=str(self.weights), device=self.device,
            max_states=self.max_states, timeout=self.timeout, checkpoints=self.checkpoints,
            training_cohort=self._cohort, unavailable=self.unavailable)

    def identity(self):
        """Reject stale inputs before reusing cached baseline comparison rows."""
        if (json.dumps(self._configuration(), sort_keys=True) != self._registration
                or self.models.keys() != self._published_models.keys()
                or any(self.models[name] is not model for name, model in self._published_models.items())):
            raise RuntimeError('Ronghan baseline registration changed; rerun Section 8 before comparing.')
        for path, digest in self._files.items():
            if _sha256(path) != digest:
                raise RuntimeError('Ronghan baseline inputs changed; rerun Section 8 before comparing.')
        for name, model in self._loaded.items():
            if (model.training or any(p.requires_grad for p in model.parameters())
                    or ref._fingerprint(model.state_dict()) != self._states[name]):
                raise RuntimeError('Frozen Ronghan model changed; rerun Section 8 before comparing.')
        source = implementation_identity()
        if source != self._source:
            raise RuntimeError('Ronghan implementation changed; restart and rerun Section 8.')
        result = dict(origin='ronghan/opc-anchor@87e1be1de749a2235b8cda38ea0edb3c4035da2d',
            methods=list(self.methods), device=self.device, max_states=self.max_states, timeout=self.timeout,
            checkpoints=self.checkpoints, training_cohort=self._cohort,
            unavailable=self.unavailable, implementation=source,
            inputs={str(path): digest for path, digest in self._files.items()})
        return json.loads(json.dumps(result))

    def evaluate_solvers(self, cases):
        """Use the supplied frozen pairs; leave aggregation/reporting to main."""
        self.identity()
        rows = []
        for method in self.methods:
            if method in PLAIN_NETWORKS:
                continue
            method_id = 'ronghan_' + method
            record = self.checkpoints.get(method_id)
            checkpoint = record['checkpoint'] if record else None
            parameters = record['parameters'] if record else 0
            seed = record['seed'] if record else 0
            with IsolatedSolver(method, checkpoint=checkpoint, device=self.device,
                    max_states=self.max_states, timeout=self.timeout) as solver:
                for case in cases:
                    try:
                        if method_id in self.unavailable:
                            raise FileNotFoundError(self.unavailable[method_id])
                        result = solver.solve(case['A_raw'], case['B_raw'], case['T0'])
                    except Exception as error:
                        solver.close()
                        result = Result(None, 'ERROR', 0., {'error': f'{type(error).__name__}: {error}'})
                    row = metrics(case, result, method=method_id, seed=seed, parameters=parameters)
                    row.update(recovery='native_' + method,
                        timing='single_pair; solver/preprocessing/decoding/verification; load/IPC excluded')
                    rows.append(row)
        return pd.DataFrame(rows)
