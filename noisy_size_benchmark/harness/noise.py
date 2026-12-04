"""Edge-swap noise on the original graph B of each evaluation case."""
import hashlib
import math

import networkx as nx
import numpy as np
import pynauty

LEVELS = ("clean", "1 swap", "2%", "5%", "10%", "20%")


def swaps(level, edges):
    """Number of removed edges (and added non-edges) for a noise level."""
    if level == "clean":
        return 0
    if level.endswith(" swap"):
        return int(level.split()[0])
    return max(1, int(round(float(level.rstrip("%")) / 100 * edges)))


def case_seed(case_id, level, draw, base_seed):
    digest = int.from_bytes(hashlib.sha256(f"{case_id}|{level}".encode()).digest()[:8], "little")
    return np.random.SeedSequence([base_seed, draw, digest])


def perturb(B_raw, level, rng):
    """Remove r edges and add r non-edges of B, chosen uniformly at random."""
    B = np.asarray(B_raw, dtype=np.float32)
    rows, cols = np.triu_indices(len(B), 1)
    present = B[rows, cols] == 1
    edges, non_edges = np.flatnonzero(present), np.flatnonzero(~present)
    r = swaps(level, len(edges))
    removed = rng.choice(edges, size=min(r, len(edges)), replace=False)
    added = rng.choice(non_edges, size=min(r, len(non_edges)), replace=False)
    noisy = B.copy()
    noisy[rows[removed], cols[removed]] = noisy[cols[removed], rows[removed]] = 0
    noisy[rows[added], cols[added]] = noisy[cols[added], rows[added]] = 1
    return noisy, len(removed), len(added)


def fully_symmetric(raw):
    """True if every vertex permutation is an automorphism (complete or empty graph)."""
    graph = pynauty.Graph(len(raw), adjacency_dict={i: np.flatnonzero(row).tolist() for i, row in enumerate(raw)})
    _, size, exponent, _, _ = pynauty.autgrp(graph)
    return math.isclose(math.log10(size) + exponent, math.lgamma(len(raw) + 1) / math.log(10), abs_tol=1e-6)


def make_noisy_cases(cases, ns, levels=LEVELS, draws=3, base_seed=20261203):
    """One noisy copy of B per case, level and draw; A, P and T0 are unchanged. Skips fully symmetric graphs."""
    kept = [case for case in cases if not fully_symmetric(case["B_raw"])]
    out = []
    for level in levels:
        for draw in range(1 if level == "clean" else draws):
            for case in kept:
                rng = np.random.default_rng(case_seed(case["case_id"], level, draw, base_seed))
                noisy, removed, added = perturb(case["B_raw"], level, rng)
                out.append(dict(
                    case, B_clean_raw=case["B_raw"], B_raw=noisy, B=ns["normalize_adjacency"](noisy),
                    level=level, draw=draw, removed=removed, added=added,
                    edges=int(case["B_raw"].sum() // 2),
                    noisy_isomorphic=ns["_canonical_key"](noisy) == ns["_canonical_key"](case["A_raw"]),
                    noisy_connected=bool(nx.is_connected(nx.from_numpy_array(noisy))),
                    noisy_case_id=f"{case['case_id']}|{level}|{draw}",
                ))
    return out
