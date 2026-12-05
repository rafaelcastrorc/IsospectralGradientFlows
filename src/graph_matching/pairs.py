"""Matching pairs: a graph, a relabeled copy, the planted permutation, and a start.

The planted permutation `P` is a training label. Models receive only `A`, `B`,
and the random orthogonal starting matrix `T0`.
"""
from collections import defaultdict

import numpy as np


def haar_orthogonal(n, rng):
    """Sample a Haar-distributed orthogonal matrix, with either determinant sign."""
    q, r = np.linalg.qr(rng.standard_normal((n, n)))
    signs = np.where(np.diag(r) < 0, -1.0, 1.0)
    return (q * signs[None, :]).astype(np.float32)


def make_case(record, rng, case_id=None):
    n = record["n"]
    order = rng.permutation(n)
    p = np.eye(n, dtype=np.float32)[order]
    return dict(A=record["adj"][np.ix_(order, order)].copy(), B=record["adj"].copy(),
                A_raw=record["raw"][np.ix_(order, order)].copy(), B_raw=record["raw"].copy(),
                P=p, T0=haar_orthogonal(n, rng), unique=record["unique"], n=n,
                family=record["family"], name=record["name"], graph_id=record["graph_id"],
                case_id=case_id or record["graph_id"])


def sample_training_batch(records, batch_size, rng, balanced=True):
    """Sample new relabelings and starts; all records in a batch have the same size."""
    if not records or batch_size < 1 or len({r["n"] for r in records}) != 1:
        raise ValueError("Use a nonempty pool of one graph size and a positive batch size.")
    groups = defaultdict(list)
    for record in records:
        groups[record["family"]].append(record)
    families = sorted(groups)
    cases = []
    for _ in range(batch_size):
        source = groups[families[int(rng.integers(len(families)))]] if balanced else records
        cases.append(make_case(source[int(rng.integers(len(source)))], rng))
    return {key: np.stack([case[key] for case in cases]).astype(np.float32)
            for key in ("A", "B", "T0", "P", "unique")}


def make_evaluation_cases(split_pools, seed=3401):
    """Freeze one relabeling and one starting matrix per graph, shared by all methods."""
    rng = np.random.default_rng(seed)
    return [make_case(record, rng, case_id=f"n{n}-{record['family']}-{record['graph_id'][:16]}")
            for n in sorted(split_pools) for record in split_pools[n]]
