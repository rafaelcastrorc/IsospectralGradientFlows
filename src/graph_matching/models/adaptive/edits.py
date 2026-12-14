import ctypes
import ctypes as C

import numpy as np
from scipy.optimize import linear_sum_assignment as lap

from .runtime import kernel

proc = ctypes.CDLL(kernel("embedding")).posterior
ui = np.ctypeslib.ndpointer(dtype=np.uint8, flags="C_CONTIGUOUS")
ii = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
proc.argtypes = [ctypes.c_int, ctypes.c_int, ui, ui, ii, ii, ii]
proc.restype = ctypes.c_int


def posterior(a, b, p, cap=250000):
    n = len(a)
    assert a.shape == b.shape == (n, n) and p.shape == (n,)
    if n > 63:
        return p, p, None, -2
    c = np.zeros((n, n), dtype=np.int32)
    q = np.zeros(n, np.int32)
    count = proc(
        n,
        cap,
        *[np.ascontiguousarray(w, dtype="uint8") for w in [a, b]],
        np.ascontiguousarray(p, dtype="int32"),
        c,
        q,
    )
    if count <= 0:
        return p, p, None, count
    assert np.all(c.sum(0) == count) and np.all(c.sum(1) == count)
    r = lap(-c.astype(float) - np.eye(n)[p] / (n + 1))[1]
    assert (a <= b[q][:, q]).all()
    return q, r, c / count, count


def project(a, b, p):
    if len(a) > 63 or a.sum() >= b.sum():
        return p, None, -2
    q, _, v, k = posterior(a, b, p)
    # Among equal expected recoveries keep the earlier answer if feasible.
    if (
        k > 0
        and (a <= b[p][:, p]).all()
        and v[np.arange(len(a)), q].sum() <= v[np.arange(len(a)), p].sum() + 1.0e-10
    ):
        q = p
    return q, v, k


backend = C.CDLL(kernel("repair")).restore
backend.argtypes = [
    C.c_int,
    C.c_void_p,
    C.c_void_p,
    C.c_void_p,
    C.c_int,
    C.c_int,
    C.c_void_p,
]
backend.restype = C.c_int


def repair(a, b, p, width=8, lim=6):
    for m in (a, b):
        if (
            m.ndim != 2
            or m.shape != (len(a), len(a))
            or not np.array_equal(m, m.T)
            or np.any(m.diagonal())
            or not np.isin(m, (0, 1)).all()
        ):
            raise ValueError(
                "Expected two equally sized, simple, undirected binary graphs."
            )
    a, b = [np.ascontiguousarray(x, np.uint8) for x in (a, b)]
    n = len(a)
    p = np.ascontiguousarray(p, np.int32)
    if p.shape != (n,) or not np.array_equal(np.sort(p), np.arange(n)):
        raise ValueError("Invalid incoming correspondence.")
    out = np.zeros(24, np.int32)
    count = backend(
        n, a.ctypes.data, b.ctypes.data, p.ctypes.data, width, lim, out.ctypes.data
    )
    if count <= 0:
        return None, 0
    c = b.copy()
    for x in out[:count]:
        i, j = divmod(int(x), n)
        c[i, j] = c[j, i] = 1 - c[i, j]
    assert c.sum() == a.sum()
    return c, count // 2


def match(a, c, p, limit=640):
    # Individualize an unresolved color class. Every returned witness must be exact.
    n = len(a)
    i, j = np.where(a)
    u, v = np.where(c)
    src = np.r_[i, u + n]
    dst = np.r_[j, v + n]
    w = np.random.default_rng(811).integers(1, 2**62, (2, 2 * n + 1), dtype="int64")
    budget = [limit]

    def step(z):
        if budget[0] <= 0:
            return
        budget[0] -= 1
        while True:
            code = w[0, z] + np.bincount(src, weights=None, minlength=2 * n).astype(
                "int64"
            )
            np.add.at(code, src, w[1, z[dst]])
            prev = z.max()
            _, z = np.unique(code, return_inverse=True)
            k = z.max() + 1
            sizes = np.bincount(z[:n], minlength=k)
            if not np.array_equal(sizes, np.bincount(z[n:], minlength=k)):
                return
            if k == prev + 1:
                break
        order = np.argsort(z[n:], kind="stable")
        q = order[np.argsort(np.argsort(z[:n], kind="stable"))]
        if np.array_equal(a, c[q][:, q]):
            return q
        if k == n:
            return
        row = np.flatnonzero(sizes[z[:n]] == min(sizes[sizes > 1]))[0]
        opts = np.flatnonzero(z[n:] == z[row])
        for b in sorted(opts, key=lambda l: l != p[row]):
            if budget[0] <= 0:
                return
            nxt = z.copy()
            nxt[row] = nxt[n + b] = k
            ans = step(nxt)
            if ans is not None:
                return ans

    return step(np.zeros(2 * n, dtype="int64"))


def refine(a, b, p):
    n = len(a)
    if n > 256 or n < 8:
        return p, 0
    da = a.sum(1).astype(int)
    if da.max() > 5 or da.min() == da.max() or da.min() < 1 or da.sum() > 3 * n:
        return p, 0
    db = b.sum(1).astype(int)
    if db.sum() != da.sum() or db.max() > 10:
        return p, 0
    e = np.count_nonzero(a != b[p][:, p]) // 4
    if e <= 1:
        return p, 0
    lim = min(8, e - 1, max(2, int(np.ceil(0.035 * (da.sum() / 2)))))
    if np.abs(np.sort(da) - np.sort(db)).sum() > 4 * lim:
        return p, 0
    # Two unmatched endpoints per flip and at most two flips per swap.
    # Discount edits when the observed degree histogram is very far from the source.
    width = 48
    c, r = repair(a, b, p, width, lim)
    if c is None:
        return p, 1
    q = match(a, c, p)
    if q is None:
        return p, 2
    if r >= e or np.count_nonzero(a != b[q][:, q]) != 4 * r:
        raise RuntimeError("The proposed edit trace failed verification.")
    return q, 3
