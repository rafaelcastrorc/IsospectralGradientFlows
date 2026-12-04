"""Klus--Sahai (arXiv:1411.0969v3), Defs 3.7/4.5 and Algorithm 2.

Independent Python reimplementation, not author-supplied code. No WL, NN,
planted permutation, family metadata or external isomorphism solver.
"""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

TOLERANCE = 1e-6  # Paper Section 5: absolute eigenvalue and total LAP tolerance.
FULL_STATES = 4096  # Resource guard, not claimed to be in the paper.
MATCHED_STATES = 8


def certificate(a, b, p):
    p = np.asarray(p)
    return bool(p.shape == (len(a),) and np.array_equal(np.sort(p), np.arange(len(a)))
                and np.array_equal(a, b[np.ix_(p, p)]))


@dataclass
class Features:
    values: np.ndarray
    groups: tuple
    data: tuple


def canonical_simple(v, tolerance=TOLERANCE):
    """Paper Alg1 step2, extended to unambiguous vectors as Section3.3 says.

    Friendly: positive sum. Unfriendly but unambiguous: compare sorted v/-v.
    Ambiguous: absolute entries, explicitly allowed in the paper.
    """
    v = np.asarray(v, dtype=np.float64)
    total = float(v.sum())
    if abs(total) > tolerance:
        return v if total > 0 else -v
    delta = np.sort(v) - np.sort(-v)
    different = np.flatnonzero(np.abs(delta) > tolerance)
    if not len(different):
        return np.abs(v)
    return v if delta[different[0]] > 0 else -v


def features(matrix, tolerance=TOLERANCE):
    values, vectors = np.linalg.eigh(np.asarray(matrix, dtype=np.float64))
    groups, data = [], []
    start = 0
    while start < len(values):
        end = start + 1
        while end < len(values) and abs(values[end] - values[start]) < tolerance:
            end += 1
        groups.append((start, end))
        if end - start == 1:
            data.append(canonical_simple(vectors[:, start], tolerance))
        else:
            block = vectors[:, start:end]
            data.append(np.sort(block @ block.T, axis=1))
        start = end
    return Features(values, tuple(groups), tuple(data))


def cost_from_features(fa, fb, tolerance=TOLERANCE):
    """Def3.7: simple eigenvector L1; Def4.5: sorted projector row L2."""
    gap = float(np.max(np.abs(fa.values - fb.values)))
    if gap >= tolerance or fa.groups != fb.groups:
        return None, gap
    n = len(fa.values)
    cost = np.zeros((n, n), dtype=np.float64)
    for (start, end), xa, xb in zip(fa.groups, fa.data, fb.data):
        if end - start == 1:
            cost += np.abs(xa[:, None] - xb[None, :])
        else:
            cost += cdist(xa, xb, metric='euclidean')
    return cost, gap


def solve(a_raw, b_raw, max_states=FULL_STATES, tolerance=TOLERANCE):
    """Numeric A order, numeric unused B order, depth-first chronological BT.

    Original raw adjacency and marker weights 1,2,... follow the paper. Cache
    A features by depth (independent of the chosen B correspondence). At each
    admissible LAP, a raw-graph certificate allows safe early success; no zero
    spectral cost alone can certify GI. On failure return the initial LAP
    incumbent for the common NodeAcc/residual evaluation, status UNKNOWN.
    """
    a = np.asarray(a_raw, dtype=np.float64)
    b = np.asarray(b_raw, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 2 or a.shape[0] != a.shape[1]:
        raise ValueError('Expected same-size square adjacency matrices')
    if not np.array_equal(a, a.T) or not np.array_equal(b, b.T):
        raise ValueError('Expected symmetric matrices')
    if max_states < 0:
        raise ValueError('Negative state budget')
    n = len(a)
    stats = dict(states=0, max_depth=0, eig_a=0, eig_b=0, lap_calls=0,
                 spectral_rejects=0, cost_rejects=0, backtracks=0,
                 budget_hit=False, trace=[], status='unknown')
    cache = {}

    def a_features(depth):
        if depth not in cache:
            marked = a.copy()
            idx = np.arange(depth)
            marked[idx, idx] += idx + 1
            cache[depth] = features(marked, tolerance)
            stats['eig_a'] += 1
        return cache[depth]

    def compare(marked_b, depth):
        fb = features(marked_b, tolerance)
        stats['eig_b'] += 1
        cost, gap = cost_from_features(a_features(depth), fb, tolerance)
        if cost is None:
            stats['spectral_rejects'] += 1
            return None, None, gap
        ii, p = linear_sum_assignment(cost)
        assert np.array_equal(ii, np.arange(n))
        stats['lap_calls'] += 1
        return p, float(cost[ii, p].sum()), gap

    p0, value, gap = compare(b, 0)
    incumbent = np.arange(n) if p0 is None else p0.copy()
    stats['initial_cost'] = value
    stats['initial_spectral_gap'] = gap
    if certificate(a, b, incumbent):
        stats['status'] = 'initial_certificate'
        return incumbent, stats
    if value is None or value >= tolerance:
        stats['status'] = 'initial_numerical_or_cost_reject_unknown'
        return incumbent, stats

    def visit(marked_b, assignments):
        depth = len(assignments)
        if depth == n:
            return None
        for j in range(n):
            if j in assignments:
                continue
            if stats['states'] >= max_states:
                stats['budget_hit'] = True
                return None
            child = marked_b.copy()
            child[j, j] += depth + 1
            stats['states'] += 1
            stats['max_depth'] = max(stats['max_depth'], depth + 1)
            p, value, gap = compare(child, depth + 1)
            accepted = value is not None and value < tolerance
            valid = bool(p is not None and certificate(a, b, p))
            trace = dict(anchors=list(enumerate(assignments + (j,))),
                         spectral_gap=gap, lap_cost=value, admissible=accepted,
                         certified=valid,
                         permutation=None if p is None else p.tolist())
            stats['trace'].append(trace)
            if valid:
                return p
            if accepted:
                found = visit(child, assignments + (j,))
                if found is not None:
                    return found
                stats['backtracks'] += 1
                if stats['budget_hit']:
                    return None
            elif value is not None:
                stats['cost_rejects'] += 1
        return None

    found = visit(b, ())
    if found is not None:
        stats['status'] = 'perturbed_certificate'
        return found, stats
    stats['status'] = 'budget_unknown' if stats['budget_hit'] else 'search_exhausted_unknown'
    return incumbent, stats
