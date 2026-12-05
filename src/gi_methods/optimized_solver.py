"""Adapters for the completed spectral single-network flows.

The legacy decoder preserves the original WL -> four single-anchor guesses
for each determinant start. The optional deep search is a NEW frozen-weight
inference experiment: ordered paired anchors change only the spectral hint.
It never changes the graph used by the flow or its exact certificate.
"""
import numpy as np
import torch

from . import _reference as ref
from .anchors import deep_search
from .matching import verify, round_scores as round_vector
from .optimized_flow_reference import (
    SpectralSingleNetworkFlow, SpectralSignTrainingFlow,
    optimized_native_outputs, spectral_matching_scores,
)

OPTIMIZED_METHODS = (
    'optimized_flow_sr', 'optimized_flow_sre',
    'optimized_flow_sr_deep32', 'optimized_flow_sre_deep32',
)


def validate_optimized_model(method, model):
    """Prevent a correctly shaped but differently configured model being relabelled."""
    name = method.removesuffix('_deep32')
    expected = {'optimized_flow_sr': (SpectralSingleNetworkFlow, .25),
                'optimized_flow_sre': (SpectralSignTrainingFlow, .5)}
    cls, step_size = expected[name]
    if (not isinstance(model, cls) or model.steps != 45 or model.step_size != step_size
            or (name == 'optimized_flow_sre' and model.method != 'B')):
        raise ValueError(f'{name} requires its exact completed architecture and settings.')


def legacy_blocks(a, b, anchor=None):
    """Original colour enumeration, including first-occurrence tie order."""
    n = len(a)
    neighbors = [np.flatnonzero(row) for row in a]
    neighbors.extend(n + np.flatnonzero(row) for row in b)
    colors = [0] * len(neighbors)
    color_count = 1
    if anchor is not None:
        left_vertex, right_vertex = anchor
        colors[left_vertex] = colors[n + right_vertex] = 1
        color_count += 1
    while True:
        palette, refined = {}, []
        for vertex, adjacent in enumerate(neighbors):
            signature = (colors[vertex], tuple(sorted(colors[j] for j in adjacent)))
            refined.append(palette.setdefault(signature, len(palette)))
        colors = refined
        if len(palette) == color_count:
            break
        color_count = len(palette)
    left, right = np.asarray(colors[:n]), np.asarray(colors[n:])
    if not np.array_equal(np.bincount(left, minlength=color_count),
                          np.bincount(right, minlength=color_count)):
        return None
    return [(np.flatnonzero(left == c), np.flatnonzero(right == c))
            for c in range(color_count)]


def legacy_round(scores, blocks):
    """Original float32 matrix decoder, returned in the common vector convention."""
    if blocks is None:
        return None
    permutation = np.zeros_like(scores, dtype=np.float32)
    for rows, columns in blocks:
        block = np.ix_(rows, columns)
        permutation[block] = 1 if len(rows) == 1 else ref.round_scores(scores[block])
    return permutation.argmax(-1)


def legacy_decode(a, b, candidates, max_guesses=4):
    """Return the first certified native candidate and count actual anchor guesses.

    Like the completed evaluation, this tries WL and then anchors on the first
    start before decoding the second start. No plain/spectral fallback is added.
    """
    blocks = legacy_blocks(a, b)
    attempts = [0] * len(candidates)
    for start, scores in enumerate(candidates):
        if not np.isfinite(scores).all():
            continue
        p = legacy_round(scores, blocks)
        if verify(a, b, p):
            return p, {'stage': 'legacy_wl', 'chosen_start': start,
                       'legacy_anchor_attempts': attempts}
        ambiguous = [] if blocks is None else [x for x in blocks if len(x[0]) > 1]
        if not ambiguous:
            continue
        rows, columns = min(ambiguous, key=lambda x: (len(x[0]), x[0][0]))
        vertex = rows[0]
        ranked = np.argsort(-scores[vertex, columns], kind='stable')[:max_guesses]
        for candidate in columns[ranked]:
            attempts[start] += 1
            refined = legacy_blocks(a, b, anchor=(vertex, candidate))
            p = legacy_round(scores, refined)
            if verify(a, b, p):
                return p, {'stage': 'legacy_anchor', 'chosen_start': start,
                           'legacy_anchor_attempts': attempts}
    return None, {'stage': 'unknown', 'chosen_start': None,
                  'legacy_anchor_attempts': attempts}


def marked_spectral_scores(a, b, anchors):
    """Mark normalized copies; preserve the completed model's GPU spectral rule."""
    marked_a, marked_b = a.clone(), b.clone()
    for depth, (i, j) in enumerate(anchors, 1):
        marked_a[:, i, i] += .25 * depth
        marked_b[:, j, j] += .25 * depth
    return spectral_matching_scores(marked_a, marked_b)


@torch.inference_mode()
def solve_optimized(a_raw, b_raw, t0, model, *, paired_anchors=False, max_states=32):
    if not isinstance(model, (SpectralSingleNetworkFlow, SpectralSignTrainingFlow)):
        raise TypeError('Use the completed optimized spectral single-network model.')
    validate_optimized_model('optimized_flow_sre' if isinstance(model, SpectralSignTrainingFlow)
                             else 'optimized_flow_sr', model)
    device = next(model.parameters()).device
    a, b, t = (torch.as_tensor(x, dtype=torch.float32, device=device)[None]
               for x in (ref.normalize_adjacency(a_raw), ref.normalize_adjacency(b_raw), t0))
    outputs = optimized_native_outputs(model, a, b, t)
    candidates = [outputs[key][0].cpu().numpy() for key in ('scores', 'opposite_scores')]
    # SRE keeps its concatenated batch. SR keeps two separate forward calls.
    forwards_per_pair = 1 if isinstance(model, SpectralSignTrainingFlow) else 2
    info = dict(base_nn_calls=forwards_per_pair, base_flow_trajectories=2,
                anchor_states=0, anchor_nn_calls=0, anchor_flow_trajectories=0,
                anchor_pair_evaluations=0, anchor_cache_hits=0, incompatible_states=0,
                max_depth=0, per_start_anchor_states=[0, 0],
                additional_state_budget=max_states if paired_anchors else 0,
                legacy_max_anchor_guesses_per_start=4,
                inference_batching='concatenated' if forwards_per_pair == 1 else 'separate',
                spectral_anchor_policy='marked_hint_only; original_spectral_routine',
                anchor_training=False, flow_steps=45)
    found, legacy_info = legacy_decode(a_raw, b_raw, candidates)
    info.update(legacy_info)
    if found is not None:
        info['network_step_evaluations'] = 90
        return found, info
    # The legacy protocol records only success. For UNKNOWN, the common solver
    # can still return a finite candidate for residual/planted-node diagnostics.
    fallback = round_vector(candidates[0]) if np.isfinite(candidates[0]).all() else None
    if not paired_anchors:
        info['network_step_evaluations'] = 90
        return fallback, info

    # Keep order in this key: the kth pair gets marker strength 0.25*k.
    cache = {}

    def scores_for(anchors, start):
        if anchors not in cache:
            hint = marked_spectral_scores(a, b, anchors)
            conditioned = optimized_native_outputs(model, a, b, t, spectral_scores=hint)
            cache[anchors] = tuple(conditioned[key][0].cpu().numpy()
                                   for key in ('scores', 'opposite_scores'))
            info['anchor_pair_evaluations'] += 1
            info['anchor_nn_calls'] += forwards_per_pair
            info['anchor_flow_trajectories'] += 2
        else:
            info['anchor_cache_hits'] += 1
        return cache[anchors][start]

    # One total budget, not 32 for each start. Reserve half for the second start;
    # any unused first-start allocation is also available to the second.
    for start in range(2):
        budget = ((max_states + 1) // 2 if start == 0
                  else max_states - info['anchor_states'])
        if budget <= 0 or not np.isfinite(candidates[start]).all():
            continue
        candidate, search = deep_search(
            a_raw, b_raw, a, b, t, None, candidates[start], neural=True,
            max_states=budget, score_callback=lambda anchors: scores_for(anchors, start))
        info['anchor_states'] += search['anchor_states']
        info['per_start_anchor_states'][start] = search['anchor_states']
        info['incompatible_states'] += search['incompatible_states']
        info['max_depth'] = max(info['max_depth'], search['max_depth'])
        if verify(a_raw, b_raw, candidate):
            info.update(stage='paired_anchor_flow', chosen_start=start)
            found = candidate
            break
    assert info['anchor_states'] <= max_states
    info['network_step_evaluations'] = 45 * (2 + info['anchor_flow_trajectories'])
    return found if found is not None else fallback, info
