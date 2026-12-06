"""Graph invariants for the real-world pair sets: symmetry, color refinement, spectra.

Everything here reads binary adjacency matrices (numpy, 0/1, symmetric, no loops),
the `A_raw` / `B_raw` fields of a pair.
"""
import hashlib
import math

import numpy as np
import pynauty


def nauty_graph(raw):
    return pynauty.Graph(number_of_vertices=len(raw), directed=False,
                         adjacency_dict={i: np.flatnonzero(raw[i]).tolist() for i in range(len(raw))})


def certificate(raw):
    """Canonical certificate: equal for two graphs exactly when they are isomorphic."""
    return len(raw), pynauty.certificate(nauty_graph(raw))


def graph_id(raw):
    n, cert = certificate(raw)
    return hashlib.sha256(n.to_bytes(8, "little") + cert).hexdigest()


def is_isomorphic(A, B):
    return len(A) == len(B) and certificate(A) == certificate(B)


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


def cospectral(A, B, tolerance=1e-6):
    if len(A) != len(B):
        return False
    a = np.linalg.eigvalsh(np.asarray(A, np.float64))
    b = np.linalg.eigvalsh(np.asarray(B, np.float64))
    return bool(np.allclose(a, b, atol=tolerance * max(1.0, np.abs(a).max())))


def same_degree_sequence(A, B):
    return len(A) == len(B) and sorted(A.sum(0).tolist()) == sorted(B.sum(0).tolist())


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
    _, size, exponent, orbits, n_orbits = pynauty.autgrp(nauty_graph(raw))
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
