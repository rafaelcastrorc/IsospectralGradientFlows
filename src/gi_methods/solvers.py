"""One inference interface for learned and classical graph matchers."""
from dataclasses import dataclass, field
from pathlib import Path
import json
import time

import numpy as np
from scipy.optimize import quadratic_assignment
import torch

from . import _reference as ref
from .anchors import deep_solve
from .matching import round_scores, verify
from .spectral import SpectralScoreNetwork, spectral_seed
from .models import AnchorTrainingNetwork, training_loss
from .optimized_solver import OPTIMIZED_METHODS, solve_optimized, validate_optimized_model
from .optimized_flow_reference import make_optimized_model, make_optimized_loss

METHODS = ('nauty', 'bliss', 'spectral_reference', 'spectral', 'spectral_deep32',
    'klus_32', 'klus_4096', 'grampa', 'faq_j', 'faq_dcx', 'faq_spectral',
    'fixed_flow', 'nonnegative_flow', 'learned_flow', 'score_only',
    'spectral_nn', 'anchor_nn', 'spectral_nn_deep32', 'anchor_nn_deep32') + OPTIMIZED_METHODS


@dataclass
class Result:
    permutation: np.ndarray | None
    status: str
    seconds: float
    stats: dict = field(default_factory=dict)


def make_model(name, seed=0):
    if name in ('optimized_flow_sr', 'optimized_flow_sre'):
        return make_optimized_model(name, seed=seed), make_optimized_loss(name)
    if name == 'learned_flow':
        return ref.ReferenceLearnedFlow(seed=seed), ref.reference_flow_loss
    if name == 'score_only':
        return ref.ReferenceScoreNetwork(seed=seed), ref.reference_score_loss
    if name == 'spectral_nn':
        return SpectralScoreNetwork(seed=seed), ref.reference_score_loss
    if name == 'anchor_nn':
        return AnchorTrainingNetwork(seed=seed), training_loss
    raise ValueError(name)


def load_model(name, checkpoint, device='cpu'):
    model, _ = make_model(name)
    saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
    model.load_state_dict(saved['model'], strict=True)
    return model.to(device).eval()


def saved_models(folder, device='cpu'):
    folder = Path(folder)
    manifest = json.loads((folder / 'manifest.json').read_text(encoding='utf-8'))
    import hashlib
    models = {}
    for name, record in manifest['models'].items():
        path = folder / record['file']
        if hashlib.sha256(path.read_bytes()).hexdigest() != record['sha256']:
            raise ValueError(f'Checkpoint checksum mismatch: {name}')
        models[name] = load_model(name, path, device)
    return models


def _grampa(a, b, eta):
    la, u = np.linalg.eigh(a)
    lb, v = np.linalg.eigh(b)
    la, lb = la / max(abs(la)), lb / max(abs(lb))
    coeff = 1. / ((la[:, None] - lb[None]) ** 2 + eta ** 2)
    return round_scores(u @ (coeff * np.outer(u.sum(0), v.sum(0))) @ v.T)


class Solver:
    def __init__(self, method, *, model=None, device='cpu', max_states=32, eta=.01):
        if method not in METHODS:
            raise ValueError(method)
        if not 1 <= max_states <= 4096 or eta <= 0:
            raise ValueError('Invalid state budget or eta.')
        self.method, self.model = method, model
        self.device, self.max_states, self.eta = device, max_states, eta
        if method in ('fixed_flow', 'nonnegative_flow'):
            self.model = ref.FixedFlow(steps=30, step_size=.25,
                penalty=.1 if method == 'nonnegative_flow' else 0.).to(device).eval()
        if method == 'bliss':
            import igraph
        if method == 'faq_dcx':
            from ._third_party import frank_wolfe
        if method.startswith('klus_'):
            from . import klass
        if method == 'nauty':
            from .nauty import backend, NativeNauty
            if isinstance(backend, NativeNauty):
                backend._load()
        if (method.endswith('_nn') or method.endswith('_nn_deep32')
                or method in ('learned_flow', 'score_only') or method in OPTIMIZED_METHODS):
            if model is None:
                raise ValueError('Pass a validation-selected model checkpoint.')
            if method in OPTIMIZED_METHODS:
                validate_optimized_model(method, model)
            self.model.eval()

    @torch.inference_mode()
    def solve(self, A_raw, B_raw, T0=None):
        a, b = (ref.validate_adjacency(x) for x in (A_raw, B_raw))
        if a.shape != b.shape:
            raise ValueError('Expected equal-sized graphs.')
        n = len(a)
        if T0 is None:
            T0 = ref.haar_orthogonal(n, np.random.default_rng(0))
        if np.asarray(T0).shape != a.shape or not np.isfinite(T0).all():
            raise ValueError('Invalid T0.')
        cuda = self.model is not None and next(self.model.parameters(), torch.empty(0, device=self.device)).is_cuda
        if cuda:
            torch.cuda.synchronize()
        start = time.perf_counter()
        p, stats, exact_noniso = None, {}, False
        method = self.method
        if method == 'nauty':
            from .nauty import match, backend
            p, iso = match(a, b)
            exact_noniso = not iso
            stats['backend'] = 'nauty/' + str(backend.__version__)
        elif method == 'bliss':
            import igraph as ig
            graphs = [ig.Graph(n=n, edges=list(zip(*np.where(np.triu(x, 1) != 0)))) for x in (a, b)]
            iso, mapping, _ = graphs[0].isomorphic_bliss(graphs[1], return_mapping_12=True, sh1='fl')
            p, exact_noniso = np.asarray(mapping) if iso else None, not iso
            stats['backend'] = 'igraph/' + ig.__version__ + '/bliss'
        elif method.startswith('klus_'):
            from .klass import solve
            p, stats = solve(a, b, max_states=int(method.split('_')[1]))
            stats.pop('trace', None)
        elif method == 'grampa':
            p, stats = _grampa(a, b, self.eta), {'eta': self.eta}
        elif method.startswith('faq_'):
            initial = np.full((n, n), 1. / n)
            if method == 'faq_dcx':
                from ._third_party.frank_wolfe import relaxed_normAPPB_FW_seeds
                transposed, _, iterations = relaxed_normAPPB_FW_seeds(a, b, verbose=True)
                initial = transposed.T
                stats['convex_iterations'] = int(iterations)
            elif method == 'faq_spectral':
                initial = np.eye(n)[round_scores(spectral_seed(ref.normalize_adjacency(a), ref.normalize_adjacency(b)))]
            out = quadratic_assignment(a, b, method='faq', options=dict(maximize=True,
                P0=initial, maxiter=30, rng=np.random.default_rng(0)))
            p, stats['faq_iterations'] = out.col_ind, int(out.nit)
        elif method in OPTIMIZED_METHODS:
            p, stats = solve_optimized(a, b, T0, self.model,
                paired_anchors=method.endswith('_deep32'), max_states=self.max_states)
        elif method.endswith('_deep32'):
            p, stats = deep_solve(a, b, T0, self.model, ref.normalize_adjacency,
                neural=method != 'spectral_deep32', max_states=self.max_states)
            stats.pop('trace', None)
            stats['state_budget'] = self.max_states
        elif method == 'spectral_reference':
            p = ref.spectral_match(ref.normalize_adjacency(a), ref.normalize_adjacency(b))
            if p is not None and np.asarray(p).ndim == 2:
                p = np.asarray(p).argmax(-1)
        elif method == 'spectral':
            p = round_scores(spectral_seed(ref.normalize_adjacency(a), ref.normalize_adjacency(b)))
        else:
            device = next(self.model.parameters(), torch.empty(0, device=self.device)).device
            tensors = [torch.as_tensor(x, device=device, dtype=torch.float32)[None]
                for x in (ref.normalize_adjacency(a), ref.normalize_adjacency(b), T0)]
            output = ref._forward_with_path(self.model, *tensors, return_path=False)
            p = round_scores(ref.output_scores(output)[0].cpu().numpy())
        if cuda:
            torch.cuda.synchronize()
        if p is not None:
            p = np.asarray(p, dtype=int)
            if p.shape != (n,) or not np.array_equal(np.sort(p), np.arange(n)):
                raise ValueError('Solver returned an invalid permutation.')
        certified = verify(a, b, p)
        if exact_noniso and certified:
            raise RuntimeError('Contradictory exact result.')
        if method in ('nauty', 'bliss') and not exact_noniso and not certified:
            raise RuntimeError('Exact solver witness verification failed.')
        return Result(p, 'ISO' if certified else ('NONISO' if exact_noniso else 'UNKNOWN'),
            time.perf_counter() - start, stats)
