"""Harder non-isomorphic partners for real molecule and polymer graphs.

The negatives in the transfer pair sets only share the vertex count with their base
graph, so a degree count already rejects most of them (polymers: 96% differ in degree
sequence). This module builds partners of a base graph G that are harder to reject:

- "degree": a connected graph with G's degree sequence, made by random double-edge
  swaps, that color refinement (1-WL) still distinguishes from G.
- "wl": a connected graph that 1-WL cannot distinguish from G. Each swap exchanges the
  partners of two edges whose ends have the same stable colors in G, (a, b), (c, d) ->
  (a, d), (c, b) with color(a) = color(c) and color(b) = color(d). Every vertex keeps
  the same multiset of neighbor colors, so G's stable coloring stays equitable with the
  same cell sizes and quotient: the two graphs get the same 1-WL histogram.

Every partner is checked: connected, same n and edge count, not isomorphic to G
(nauty canonical certificates), and in the intended tier (1-WL on the disjoint union).
Whether it is also cospectral with G is recorded, not required.
"""
import numpy as np

from .invariants import (
    color_refinement, cospectral, is_connected, is_isomorphic, same_degree_sequence,
    wl_equivalent,
)


def _edges(raw):
    rows, cols = np.nonzero(np.triu(raw, 1))
    return list(zip(rows.tolist(), cols.tolist()))


def _swap(raw, a, b, c, d):
    """(a, b), (c, d) -> (a, d), (c, b), or None when that makes a loop or multi-edge."""
    if len({a, b, c, d}) < 4 or raw[a, d] or raw[c, b]:
        return None
    out = raw.copy()
    out[a, b] = out[b, a] = out[c, d] = out[d, c] = 0
    out[a, d] = out[d, a] = out[c, b] = out[b, c] = 1
    return out


def degree_partner(raw, rng, swaps=(1, 2, 3), attempts=400):
    """Connected, degree-preserving, non-isomorphic, 1-WL-distinguishable partner, or None."""
    for _ in range(attempts):
        graph = raw
        for _ in range(int(rng.choice(swaps))):
            edges = _edges(graph)
            i, j = rng.choice(len(edges), size=2, replace=False)
            (a, b), (c, d) = edges[i], edges[j]
            if rng.random() < 0.5:
                c, d = d, c
            swapped = _swap(graph, a, b, c, d)
            if swapped is not None and is_connected(swapped):
                graph = swapped
        if graph is raw or not same_degree_sequence(raw, graph):
            continue
        if is_isomorphic(raw, graph) or wl_equivalent(raw, graph):
            continue
        return graph
    return None


def _color_swaps(raw, colors):
    """All color-respecting swaps of G, as (a, b, c, d) with (a,b),(c,d) -> (a,d),(c,b)."""
    oriented = [(a, b) for a, b in _edges(raw)] + [(b, a) for a, b in _edges(raw)]
    by_colors = {}
    for a, b in oriented:
        by_colors.setdefault((colors[a], colors[b]), []).append((a, b))
    moves = []
    for group in by_colors.values():
        for i in range(len(group)):
            for j in range(i + 1, len(group)):
                (a, b), (c, d) = group[i], group[j]
                if len({a, b, c, d}) == 4 and not raw[a, d] and not raw[c, b]:
                    moves.append((a, b, c, d))
    return moves


def _accept_wl(raw, graph):
    if graph is None or not is_connected(graph) or is_isomorphic(raw, graph):
        return None
    if not wl_equivalent(raw, graph):  # guards the argument in the module docstring
        raise RuntimeError("A color-respecting swap changed the 1-WL histogram.")
    return graph


def wl_partner(raw, rng, max_single=600, double_attempts=120):
    """Connected, 1-WL-equivalent, non-isomorphic partner, or None when none was found.

    First tries every single color-respecting swap of G in random order. A swap inside an
    automorphism orbit often gives back a graph isomorphic to G, and a single swap can
    disconnect the molecule, so it then tries random sequences of two swaps whose middle
    graph may be disconnected. The stable coloring is recomputed before the second swap
    (the middle graph is 1-WL-equivalent to G, so the argument still applies).
    """
    colors, _ = color_refinement(raw)
    moves = _color_swaps(raw, colors)
    if not moves:
        return None
    for k in rng.permutation(len(moves))[:max_single]:
        found = _accept_wl(raw, _swap(raw, *moves[k]))
        if found is not None:
            return found
    for _ in range(double_attempts):
        middle = _swap(raw, *moves[int(rng.integers(len(moves)))])
        if middle is None:
            continue
        second = _color_swaps(middle, color_refinement(middle)[0])
        if not second:
            continue
        found = _accept_wl(raw, _swap(middle, *second[int(rng.integers(len(second)))]))
        if found is not None:
            return found
    return None


def partner_record(raw, partner):
    return dict(same_degree_sequence=same_degree_sequence(raw, partner),
                wl_equivalent=wl_equivalent(raw, partner),
                cospectral=cospectral(raw, partner),
                edges_equal=int(raw.sum()) == int(partner.sum()))
