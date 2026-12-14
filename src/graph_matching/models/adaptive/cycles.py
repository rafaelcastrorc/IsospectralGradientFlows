import ctypes as C
import math

import numpy as np
from scipy.optimize import linear_sum_assignment as lap

from .runtime import kernel, state
from .structural import evolve, polish


def cycles(a, L=5):
    adj = [np.where(r)[0].tolist() for r in a]
    ans = [[] for i in range(L + 1)]

    def walk(x, i, p):
        for v in adj[x]:
            if v == i:
                if len(p) >= 3 and p[1] < p[-1]:
                    ans[len(p)].append(p)
            elif len(p) < L and v > i and v not in p:
                walk(v, i, p + [v])

    for i in range(len(a)):
        walk(i, i, [i])
    return [np.asarray(w, dtype=int) for w in ans]


def profiles(a):
    len(a)
    x = a.astype("f")
    d = x.sum(1)
    y = x @ x
    np.fill_diagonal(y, 0)
    z = x @ y - (d - 1)[:, None] * x
    u = x @ z - (d - 1)[:, None] * y
    v = x @ u - (d - 1)[:, None] * z
    return [y, z.clip(min=0), u.clip(min=0), v.clip(min=0)]


def roots(a, b, p=None, L=4):
    ca, cb = cycles(a, L), cycles(b, L)
    n = len(a)
    d = a.sum() / n
    pa, pb = profiles(a), profiles(b)
    out = []
    for k in range(3, L + 1):
        s = ca[k]
        t = cb[k]
        if not s.size or not t.size:
            continue
        t = np.concatenate(
            [np.roll(x, j, axis=1) for j in range(k) for x in (t, t[:, ::-1])]
        )
        # For every possible alignment of two cycles estimate consistency with additional short paths.
        i, j = np.triu_indices(k)
        val = np.zeros((len(s), len(t)), "f")
        for h, (x, y) in enumerate(zip(pa, pb)):
            u = x[s[:, i], s[:, j]].astype("f")
            v = y[t[:, i], t[:, j]].astype("f")
            u -= u.mean(0)
            v -= v.mean(0)
            scale = (d - 1) ** (h + 1) * d / n
            w = (0.78 ** (h + 2)) / (scale + 0.12)
            val += w * (
                (u @ v.T)
                - 0.5 * (0.78 ** (h + 2)) * ((u * u).sum(1)[:, None] + (v * v).sum(1))
            )
        # Excess connectivity is more likely around a false observation than a surviving cycle.
        val -= 0.16 * ((b.sum(1)[t] - d - 0.4) ** 2).sum(1)[None, :]
        if p is not None:
            val += 0.6 * (p[s][:, None, :] == t[None, :, :]).sum(2)
        val -= np.log(max(1, (d - 1) ** (k - 3))) * 0.6
        count = min(4000, val.size)
        idx = np.argpartition(-val.ravel(), count - 1)[:count]
        xi, yj = np.unravel_index(idx, val.shape)
        out.extend(zip(val[xi, yj], s[xi], t[yj]))
    return sorted(out, key=lambda v: -v[0])


F = C.CDLL(kernel("transport")).run
mat = np.ctypeslib.ndpointer(dtype=np.float32, ndim=2, flags="C_CONTIGUOUS")
F.argtypes = [C.c_int, C.c_int, C.c_float, mat, mat, mat, mat, mat]


def load(path):
    return state(path)["w"].contiguous().numpy()


def err(a, b, p):
    return int(np.count_nonzero(a != b[p][:, p]) // 2)


def apply(a, b, s, t, w, steps):
    n = len(a)
    keep = np.ones(n, bool)
    keep[s] = 0
    u = np.flatnonzero(keep)
    keep[:] = 1
    keep[t] = 0
    v = np.flatnonzero(keep)
    x = a[u]
    y = b[v]
    m = len(u)
    d = float(a[0].sum())
    feat = (x[:, s] @ y[:, t].T) * np.float32(math.log(m / d * 4))
    out = np.empty((m, m), "f")
    F(
        m,
        steps,
        d,
        np.ascontiguousarray(x[:, u]),
        np.ascontiguousarray(y[:, v]),
        feat,
        w,
        out,
    )
    return u, v, out


def decode(a, b, s, t, w):
    u, v, out = apply(a, b, s, t, w, len(w))
    q = np.empty(len(a), int)
    q[s] = t
    q[u] = v[lap(-out)[1]]
    if err(a, b, q) > 0.73 * a.sum() / 2:
        return q
    return polish(a, b, q, 24)[0]


def complete(a, b, q, w):
    best = q
    e = err(a, b, q)
    for j in range(3):
        agree = (a * b[best][:, best]).sum(1)
        strength = agree + 0.18 * a @ agree
        s = np.argsort(-strength)[: int(len(a) * [0.42, 0.62, 0.23][j])]
        v = decode(a, b, s, best[s], w)
        if err(a, b, v) < e:
            best = v
            e = err(a, b, best)
    for seed in (65103, 37461):
        v = evolve(a, b, best, np.zeros_like(a), strength=0.0, iters=140, seed=seed)
        if err(a, b, v) < e:
            best = v
            e = err(a, b, best)
    return best, e


def params(d, stage):
    if stage == "prior":
        w = state("cycle7341_1100.pt")["w"].numpy()
        return np.concatenate([w[:12], np.tile(w[9:14], (3, 1)), w[12:]])
    return state((("tri" if d == 3 else "quad") + f"_{stage}.pt"))["w"].numpy()


def sparse_gate(a, b, p):
    n = len(a)
    if n < 24 or n > 256:
        return False
    deg = a.sum(1)
    if deg.min() != deg.max() or deg[0] not in [3, 4, 5] or b.sum() != a.sum():
        return False
    m = a.sum() / 2
    e = err(a, b, p)
    if e < 0.265 * m:
        return False
    x = a.astype("f")
    h = x @ x
    np.fill_diagonal(h, 0)
    return (h * (h - 1)).sum() / 8 < n * 1.2


def run(a, b, p, stage="699", cap=288, short=12, width=18):
    a, b = [np.ascontiguousarray(z, "f") for z in (a, b)]
    n = len(a)
    d = int(a[0].sum())
    m = a.sum() / 2
    w = params(d, stage)
    bank = roots(a, b, p, L=(7 if d == 3 else 5))
    # Favor longer surviving motifs when short loops cannot disambiguate neighborhoods.
    parts = {k: [] for k in range(3, 8)}
    for val, s, t in bank:
        parts[len(s)].append((val, s, t))
    if d == 3:
        pref = [6, 5, 7, 4, 3, 7, 6]
    else:
        pref = [5, 4, 5, 3]
    bank = []
    for x in range(cap):
        k = pref[x % len(pref)]
        if not parts[k]:
            if not any(parts.values()):
                break
            k = max(parts, key=lambda k: parts[k][0][0] if parts[k] else -1e9)
        bank.append(parts[k].pop(0))
    best = p
    be = err(a, b, p)
    count = 0
    for block in (bank[:64], bank[64:]):
        if not block:
            continue
        keep = []
        for _, s, t in block:
            u, v, z = apply(a, b, s, t, w, short)
            strength = (z * z).sum() / len(u)
            keep.append((strength, s, t))
        count += len(block)
        for st, s, t in sorted(keep, key=lambda item: -item[0])[:width]:
            u, v, z = apply(a, b, s, t, w, len(w))
            q = np.empty(n, int)
            q[s] = t
            q[u] = v[lap(-z)[1]]
            e = err(a, b, q)
            if e < 1.13 * m:
                q = polish(a, b, q, 32)[0]
                e = err(a, b, q)
                if 0.415 * m < e < 0.85 * m:
                    q, e = complete(a, b, q, w)
            if e < be:
                best, be = q, e
                if be < 0.26 * m:
                    break
        if be < 0.26 * m:
            break
    return best, count
