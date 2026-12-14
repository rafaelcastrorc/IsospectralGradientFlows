"""Cases for the external alignment benchmark and for user-supplied graph pairs."""

import hashlib
import json
from pathlib import Path

import numpy as np

from .graphs import normalize_adjacency
from .pairs import haar_orthogonal


def adjacency(x):
    x = np.asarray(x)
    if (
        x.ndim != 2
        or len(x) < 2
        or x.shape[1] != len(x)
        or not np.array_equal(x, x.T)
        or x.diagonal().any()
        or not x.any()
        or not np.isin(x, (0, 1)).all()
    ):
        raise ValueError(
            "Use a simple undirected binary adjacency matrix with at least one edge."
        )
    return x.astype(np.float32)


def alignment_case(
    source, observed, order, *, case_id=None, condition="custom", seed=811, unique=False
):
    """order[i] is the planted target index. It is used for scoring, never prediction."""
    a, b = adjacency(source), adjacency(observed)
    p = np.asarray(order)
    n = len(a)
    if (
        a.shape != b.shape
        or p.shape != (n,)
        or p.dtype.kind not in "iu"
        or not np.array_equal(np.sort(p), np.arange(n))
    ):
        raise ValueError("Expected equal graph sizes and a permutation of 0..n-1.")
    inverse = np.argsort(p)
    gid = hashlib.sha256(a.tobytes()).hexdigest()
    identity = (
        case_id or hashlib.sha256(a.tobytes() + b.tobytes() + p.tobytes()).hexdigest()
    )
    return dict(
        case_id=identity,
        graph_id=gid,
        family=condition,
        name=condition,
        n=n,
        A=normalize_adjacency(a),
        B=normalize_adjacency(b),
        A_raw=a,
        B_raw=b,
        P=np.eye(n, dtype=np.float32)[p],
        B_clean_raw=a[np.ix_(inverse, inverse)],
        T0=haar_orthogonal(n, np.random.default_rng(seed)),
        unique=unique,
        alignment_seed=seed,
    )


def external_pairs(path=Path("datasets/external_pairs.npz"), *, conditions=None):
    """Stream the frozen 859 observed pairs, checking the original input digests."""
    with np.load(path, allow_pickle=False) as data:
        records = json.loads(str(data["index"]))
        selected = (
            set(conditions)
            if conditions is not None
            else {r["condition"] for r in records}
        )
        missing = selected - {r["condition"] for r in records}
        if missing:
            raise ValueError(f"Unknown external conditions: {sorted(missing)}")
        for r in records:
            if r["condition"] not in selected:
                continue
            uid, n = r["uid"], r["n"]
            packed = data[str(uid)]
            size = (n * n + 7) // 8
            a, b = [
                np.unpackbits(packed[i : i + size], count=n * n).reshape(n, n)
                for i in (0, size)
            ]
            order = packed[2 * size :].view(np.int64)
            if (
                hashlib.sha256(a.tobytes() + b.tobytes() + order.tobytes()).hexdigest()
                != r["sha256"]
            ):
                raise ValueError(f"External pair {uid} failed its checksum")
            case = alignment_case(
                a,
                b,
                order,
                case_id=f"external-{uid:04}",
                condition=r["condition"],
                seed=720043 + uid,
            )
            case["external_uid"] = uid
            yield case
