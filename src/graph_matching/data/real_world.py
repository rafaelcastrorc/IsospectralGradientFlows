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
import gzip
import hashlib
import json
import math

import numpy as np
import pynauty

from .datasets import check_pair
from .graphs import _nauty_graph, canonical_graph_id, normalize_adjacency
from .pairs import haar_orthogonal


# Partner generation and joint refinement adapted from PR #8 (9d3212b).
def is_isomorphic(A, B):
    return canonical_graph_id(A) == canonical_graph_id(B)


def is_connected(raw):
    n = len(raw)
    seen, stack = np.zeros(n, bool), [0]
    seen[0] = True
    while stack:
        v = stack.pop()
        for u in np.flatnonzero(raw[v]):
            if not seen[u]:
                seen[u] = True
                stack.append(u)
    return bool(seen.all())


def color_refinement(raw, colors=None):
    """Stable 1-WL coloring of one graph.

    Returns (colors, rounds): integer colors 0..k-1 in a canonical order (so equal colors
    across graphs mean the same refined color only when refined together; see
    `wl_equivalent`), and the number of rounds until the partition stopped splitting.
    """
    n = len(raw)
    neighbors = [np.flatnonzero(raw[i]) for i in range(n)]
    colors = np.zeros(n, dtype=np.int64) if colors is None else np.asarray(colors, dtype=np.int64)
    classes, rounds = len(set(colors.tolist())), 0
    while True:
        signatures = [(int(colors[i]), tuple(sorted(colors[neighbors[i]].tolist()))) for i in range(n)]
        table = {s: k for k, s in enumerate(sorted(set(signatures)))}
        new = np.array([table[s] for s in signatures], dtype=np.int64)
        rounds += 1
        if len(table) == classes:
            return new, rounds
        colors, classes = new, len(table)


def wl_equivalent(A, B):
    """True when 1-WL (color refinement) cannot tell A and B apart.

    Refines the disjoint union, so the colors of the two graphs are comparable, and
    compares the color histograms of the two halves.
    """
    if len(A) != len(B):
        return False
    n = len(A)
    union = np.zeros((2 * n, 2 * n), dtype=A.dtype)
    union[:n, :n], union[n:, n:] = A, B
    colors, _ = color_refinement(union)
    return sorted(colors[:n].tolist()) == sorted(colors[n:].tolist())


def same_degree_sequence(A, B):
    return len(A) == len(B) and np.array_equal(np.sort(A.sum(0)), np.sort(B.sum(0)))


def symmetry_stats(raw):
    """How symmetric a graph is, and how much 1-WL alone resolves it.

    log10_aut: log10 of the automorphism group order.
    orbits: number of vertex orbits; orbit_fraction = orbits / n (1 = asymmetric vertices).
    nontrivial_vertices: fraction of vertices in an orbit of size > 1.
    wl_classes: number of 1-WL color classes; wl_discrete: every vertex has its own color,
        so color refinement alone finds the correspondence.
    wl_gap: orbits - wl_classes (>= 0, since every color class is a union of orbits);
        > 0 means 1-WL merges vertices that no automorphism exchanges, the hard case
        for refinement-based and spectral methods.
    """
    n = len(raw)
    _, size, exponent, orbits, n_orbits = pynauty.autgrp(_nauty_graph(raw))
    orbit_sizes = np.bincount(np.unique(orbits, return_inverse=True)[1])
    wl, rounds = color_refinement(raw)
    wl_classes = int(wl.max()) + 1
    values = np.linalg.eigvalsh(np.asarray(raw, np.float64))
    distinct = int(np.sum(np.diff(values) > 1e-8)) + 1
    m = int(raw.sum() // 2)
    return dict(
        n=n, edges=m, cycle_rank=m - n + 1, max_degree=int(raw.sum(0).max()),
        log10_aut=float(math.log10(size) + exponent), asymmetric=bool(size == 1 and exponent == 0),
        orbits=int(n_orbits), orbit_fraction=n_orbits / n,
        nontrivial_vertices=float(np.sum(orbit_sizes[orbit_sizes > 1]) / n),
        wl_classes=wl_classes, wl_rounds=rounds, wl_discrete=wl_classes == n,
        wl_gap=int(n_orbits) - wl_classes,
        distinct_eigenvalues=distinct, simple_spectrum=distinct == n,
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
    if raw.sum() < 4:
        return None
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

    First tries up to max_single color-respecting swaps of G in random order. A swap inside an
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


def generate_partners(key, positives, seed=20261205):
    """Reproduce the PR's partner edge lists in transfer order without changing the archive."""
    for index, base in enumerate(positives):
        rng = np.random.default_rng([seed, index, {"polymer": 0, "nci": 1}[key]])
        for tier, build in (("wl", wl_partner), ("degree", degree_partner)):
            partner = build(base["A_raw"], rng)
            if partner is not None:
                yield dict(set=key, tier=tier, base_case_id=base["case_id"],
                           case_id=f"{key}-{tier}-{base['case_id']}", n=base["n"],
                           partner_edges=[list(edge) for edge in _edges(partner)])


def negative_case(base, record):
    """Validate the raw partner before constructing a deterministic evaluation-only pair."""
    n = base["n"]
    raw = base["A_raw"]
    tier = record["tier"]
    case_id = record["case_id"]
    if (tier not in ("degree", "wl") or n != record["n"] or base["P"] is None
            or record["base_case_id"] != base["case_id"]
            or case_id != f"{record['set']}-{tier}-{base['case_id']}"):
        raise ValueError(f"Inconsistent hard-negative metadata for {case_id}")
    partner = np.zeros((n, n), dtype=np.float32)
    for a, b in record["partner_edges"]:
        if not (0 <= a < b < n) or partner[a, b]:
            raise ValueError(f"Invalid or repeated edge for {case_id}")
        partner[a, b] = partner[b, a] = 1
    other = canonical_graph_id(partner)
    if (other == canonical_graph_id(raw)
            or not is_connected(partner) or not same_degree_sequence(raw, partner)
            or wl_equivalent(raw, partner) != (tier == "wl")):
        raise ValueError(f"Invalid {tier} partner for {case_id}")
    seed = int.from_bytes(hashlib.sha256(case_id.encode()).digest()[:8], "little")
    rng = np.random.default_rng(seed)
    order = rng.permutation(n)
    B = partner[np.ix_(order, order)]
    case = dict(case_id=case_id, family=base["family"], name=f"{tier}-{base['name']}", n=n,
                unique=False, graph_id=base["graph_id"], other_graph_id=other,
                A=base["A"], B=normalize_adjacency(B), A_raw=raw, B_raw=B,
                P=None, T0=haar_orthogonal(n, rng))
    check_pair(case)
    return case


def hard_negatives(path, key, positives):
    """Yield (tier, case) after checking each stored partner against its frozen base."""
    bases = {case["case_id"]: case for case in positives}
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        records = json.load(handle)["records"]
    seen = set()
    for record in records:
        if record["set"] != key:
            continue
        if record["case_id"] in seen:
            raise ValueError(f"Repeated partner {record['case_id']}")
        seen.add(record["case_id"])
        yield record["tier"], negative_case(bases[record["base_case_id"]], record)
