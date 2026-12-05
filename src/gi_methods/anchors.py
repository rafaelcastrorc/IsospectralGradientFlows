"""Budgeted paired-anchor inference without planted labels."""
import math

import numpy as np
import torch

from .models import conditioned_scores, seeds_for_anchors, scores_from_seeds, depth_limit
from .matching import joint_blocks, constrained_round, round_scores, verify, _ambiguous, _rank
from .spectral import spectral_seed

TOTAL_STATES = 32
BRANCH_WIDTH = 3


def deep_search(a_raw, b_raw, a, b, t, model, initial_scores, *, neural,
                max_states=TOTAL_STATES, score_callback=None):
    """Search ordered anchor lists; a callback can supply a different scorer.

    The callback receives only proposed anchors, never a target permutation.
    Without it, the original spectral/scoring-network path is unchanged.
    """
    stats = {'anchor_states':0, 'anchor_nn_calls':0, 'incompatible_states':0,
             'max_depth':0, 'trace':[]}
    cache = {}
    aa = a[0].cpu().numpy() if torch.is_tensor(a) else a
    bb = b[0].cpu().numpy() if torch.is_tensor(b) else b
    limit = depth_limit(len(a_raw))

    def attempt(anchors):
        if anchors in cache:
            return cache[anchors]
        if stats['anchor_states'] >= max_states:
            return None, None, None
        stats['anchor_states'] += 1
        stats['max_depth'] = max(stats['max_depth'], len(anchors))
        blocks = joint_blocks(a_raw, b_raw, anchors)
        if blocks is None:
            stats['incompatible_states'] += 1
            trace = {'anchors':anchors, 'incompatible':True, 'correct':False,
                     'permutation':None}
            result = None, None, None
        else:
            if neural:
                scores = (score_callback(anchors) if score_callback is not None
                          else conditioned_scores(model, a, b, t, anchors).cpu().numpy())
                stats['anchor_nn_calls'] += 1
            else:
                scores = seeds_for_anchors(aa, bb, anchors)
            p = constrained_round(scores, blocks)
            trace = {'anchors':anchors, 'incompatible':False,
                     'correct':bool(verify(a_raw, b_raw, p)),
                     'permutation':p.tolist()}
            result = p, blocks, scores
        stats['trace'].append(trace)
        cache[anchors] = result
        return result

    blocks = joint_blocks(a_raw, b_raw)
    if blocks is None:
        return None, stats
    cell = _ambiguous(blocks)
    if cell is None:
        return constrained_round(initial_scores, blocks), stats
    ii, jj = cell
    root_a = int(ii[0])
    frontier = []
    # Exact original v1 prefix: two root choices, three children per root.
    for root_b in _rank(jj, initial_scores, root_a, None)[:2]:
        first = ((root_a, int(root_b)),)
        p, refined, scores = attempt(first)
        if verify(a_raw, b_raw, p):
            return p, stats
        if refined is None:
            continue
        child_cell = _ambiguous(refined)
        if child_cell is None:
            continue
        ci, cj = child_cell
        row = int(ci[0])
        for col in _rank(cj, scores, row, None)[:3]:
            anchors = first + ((row, int(col)),)
            p, child_blocks, child_scores = attempt(anchors)
            if verify(a_raw, b_raw, p):
                return p, stats
            if child_blocks is not None:
                frontier.append(anchors)

    def descend(anchors):
        p, refined, scores = cache[anchors]
        if refined is None or len(anchors) >= limit:
            return None
        cell = _ambiguous(refined)
        if cell is None:
            return None
        ii, jj = cell
        row = int(ii[0])
        for col in _rank(jj, scores, row, None)[:BRANCH_WIDTH]:
            if stats['anchor_states'] >= max_states:
                break
            child = anchors + ((row, int(col)),)
            p, blocks, _ = attempt(child)
            if verify(a_raw, b_raw, p):
                return p
            if blocks is not None:
                found = descend(child)
                if found is not None:
                    return found
        return None

    for anchors in frontier:
        found = descend(anchors)
        if found is not None:
            return found, stats
        if stats['anchor_states'] >= max_states:
            break
    assert stats['anchor_states'] <= max_states and stats['max_depth'] <= limit
    return None, stats


@torch.inference_mode()
def deep_solve(a_raw, b_raw, t0, model, normalize, *, neural=True, max_states=TOTAL_STATES):
    aa, bb = normalize(a_raw), normalize(b_raw)
    info = {'anchor_states':0,'anchor_nn_calls':0,'incompatible_states':0,
            'max_depth':0,'trace':[],'base_nn_calls':int(neural),'stage':'base'}
    if neural:
        device = next(model.parameters()).device
        a, b, t = (torch.as_tensor(x, dtype=torch.float32, device=device)[None] for x in (aa, bb, t0))
        seed = spectral_seed(a[0].cpu().numpy(), b[0].cpu().numpy())
        scores = scores_from_seeds(model, a, b, t, seed[None])[0].cpu().numpy()
    else:
        a, b, t = aa, bb, None
        seed = scores = spectral_seed(aa, bb)
    p = round_scores(scores)
    if verify(a_raw, b_raw, p):
        return p, info
    if neural:
        candidate = round_scores(seed)
        if verify(a_raw, b_raw, candidate):
            info['stage'] = 'seed_guard'
            return candidate, info
    candidate = constrained_round(scores, joint_blocks(a_raw, b_raw))
    if verify(a_raw, b_raw, candidate):
        info['stage'] = 'wl'
        return candidate, info
    found, search_info = deep_search(a_raw, b_raw, a, b, t, model, scores, neural=neural, max_states=max_states)
    info.update(search_info)
    if found is not None and verify(a_raw, b_raw, found):
        info['stage'] = 'anchor'
        return found, info
    info['stage'] = 'unknown'
    return p, info
