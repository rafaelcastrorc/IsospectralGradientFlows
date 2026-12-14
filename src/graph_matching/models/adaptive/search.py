import ctypes as c

import numpy as np

from .runtime import kernel

proc = c.CDLL(kernel("temper")).temper
proc.argtypes = [
    c.c_int,
    c.c_void_p,
    c.c_void_p,
    c.c_void_p,
    c.c_int,
    c.c_int,
    c.c_uint64,
    c.c_void_p,
    c.c_int,
]


def temper(a, b, p, steps=1500, seed=8107, replicas=12, stop=-1):
    n = len(a)
    a, b = [np.ascontiguousarray(z, np.uint8) for z in (a, b)]
    p = np.ascontiguousarray(p, np.int32)
    assert np.array_equal(np.sort(p), np.arange(n)) and b.shape == a.shape == (n, n)
    q = p.copy()
    count = proc(
        n,
        a.ctypes.data,
        b.ctypes.data,
        p.ctypes.data,
        steps,
        replicas,
        seed,
        q.ctypes.data,
        stop,
    )
    assert count * 4 == np.count_nonzero(a != b[q][:, q]) and np.array_equal(
        np.sort(q), np.arange(n)
    )
    return q, count


def dense_gate(a, b, p):
    n = len(a)
    d = a.mean() * n / (n - 1)
    if n < 32 or n > 256 or d < 0.27 or d > 0.76 or a.sum() != b.sum():
        return False
    if a.sum(1).std() < 0.8:
        return False
    return (np.count_nonzero(a != b[p][:, p]) // 2) > 0.21 * a.sum()


def gate(a, b, p):
    n = len(a)
    if not 8 <= n <= 64 or a.sum() != b.sum():
        return False
    deg = a.sum(1)
    e = np.count_nonzero(a != b[p][:, p]) // 2
    return bool(deg.min() == deg.max() and deg[0] >= 6 and e > a.sum() * 0.125)


def active(a, b, p):
    n = len(a)
    if not (12 <= n <= 64 and b.sum() == a.sum()):
        return False
    d = a.sum(1)
    if d.min() == d.max() and d.min() >= 6:
        return False
    if d.mean() < 2.5:
        return False
    return np.count_nonzero(a != b[p][:, p]) // 4 > round(0.1 * int(a.sum()))


def long_run(a, b, p, budget=12):
    first, loss = temper(
        a, b, p, steps=24000, replicas=16, stop=int(0.115 * a.sum() / 2)
    )
    best = first
    m = int(a.sum()) // 2
    n = len(a)
    # Stop when the attained overlap is unlikely under an independent permutation.
    import math

    proportion = m / (n * (n - 1) / 2)

    def surprise(k):
        def entropy(x):
            return -x * math.log(max(1e-12, x)) - (1 - x) * math.log(max(1e-12, 1 - x))

        N = n * (n - 1) // 2
        return (
            N * entropy(proportion)
            - m * entropy(k / m)
            - (N - m) * entropy(k / (N - m))
            - math.lgamma(n + 1)
        )

    used = 1
    for j in range(1, budget):
        if surprise(loss) > 18 and loss <= 0.21 * m:
            break
        q, e = temper(a, b, best, steps=24000, seed=811915 + j * 708, replicas=16)
        used += 1
        if e < loss:
            best, loss = q, e
    return best, loss, used


from .cycles import err, sparse_gate
from .cycles import run as sparse
from .dense import run as dense
from .patch import patchgate
from .patch import solve as patch


def refine(a, b, p, control="full"):
    a, b = [np.ascontiguousarray(x, np.uint8) for x in (a, b)]
    p = np.array(p, int)
    if control not in ("full", "flow", "sampling"):
        raise ValueError("Use full, flow or sampling.")
    n = len(a)
    if p.shape != (n,) or not np.array_equal(np.sort(p), np.arange(n)):
        raise ValueError("Bad permutation")
    if n > 256 or a.sum() != b.sum() or err(a, b, p) == 0:
        return p, "prior"
    best = p
    cost = err(a, b, p)
    label = "prior"

    def update(q, method):
        nonlocal best, cost, label
        if not np.array_equal(np.sort(q), np.arange(n)):
            raise ValueError("Bad candidate")
        c = err(a, b, q)
        if c < cost:
            cost, best, label = c, q, method

    if control != "sampling":
        if sparse_gate(a, b, p):
            update(sparse(a, b, p, "699", 152)[0], "sparse")
        elif dense_gate(a, b, p):
            update(dense(a, b, p, "500", 80)[0], "dense")
    before_patch = best
    if control != "sampling" and patchgate(a, b, p):
        update(patch(a, b, p, "799", 40)[0], "patch")
    if control != "flow":
        if gate(a, b, p):
            update(long_run(a, b, p, 20)[0], "regular sampling")
        if active(a, b, p) and active(a, b, before_patch):
            m = int(a.sum()) // 2
            q, _ = temper(
                a,
                b,
                before_patch,
                steps=5200 if n <= 36 else 3200,
                replicas=12,
                stop=round(0.2 * m),
            )
            update(q, "sampling")
    return best, label
