import math
from collections import defaultdict

import numpy as np

from .cycles import F, cycles, err, lap, params, polish
from .runtime import state
from .structural import evolve


def faces(g):
    sq = cycles(g, 4)[4]
    table = defaultdict(list)
    for f in sq.tolist():
        for w in (f, f[::-1]):
            t = w + w
            for k in range(4):
                u, v, r, s = t[k : k + 4]
                table[u, v].append((r, s))
    return sq, table


def candidates(a, b, p):
    len(a)
    left, ls = faces(a)
    right, rs = faces(b)
    if not len(left) or not len(right):
        return []
    if max(map(len, ls.values())) > 2:
        return []
    # Remove false squares by preferring edges backed by a second square.
    seeds = []
    for face in right.tolist():
        h = face + face
        val = sum(len(rs[h[i], h[i + 1]]) == 2 for i in range(4))
        seeds.append((val, face))
    deg = (a.sum(1)).astype(int)
    obs = b.sum(1).astype(int)
    # In vertex-transitive square tilings, one reference face suffices.
    if deg.min() == deg.max() and deg[0] == 4:
        first = left[0]
        sources = [list(first), list(np.roll(first, 1))]
    else:
        sources = [[u, v, r, s] for (u, v), ad in ls.items() for r, s in ad]
    used = set()
    answers = []
    for val, face in sorted(seeds, reverse=True, key=lambda t: t[0]):
        if tuple(sorted(face)) in used:
            continue
        bc = [face]
        seen = {tuple(sorted(face))}
        hist = []
        for z in bc:
            h = z + z
            for l in range(4):
                u, v, w, r = h[l : l + 4]
                pairs = rs[u, v]
                if len(pairs) != 2:
                    continue
                for j, k in pairs:
                    z2 = [u, v, j, k]
                    id = tuple(sorted(z2))
                    if id not in seen:
                        seen.add(id)
                        bc.append(z2)
                        hist.append((u, v, w, r, j, k))
        used.update(seen)
        if len(bc) < 2:
            continue
        for src in sources:
            q = dict(zip(face, src))
            taken = set(src)
            for u, v, w, r, j, k in hist:
                if u not in q or v not in q or w not in q:
                    continue
                for g, h in ls[q[u], q[v]]:
                    if g == q[w]:
                        continue
                    if (
                        (g in taken and q.get(j) != g)
                        or (h in taken and q.get(k) != h)
                        or (j in q and q[j] != g)
                        or (k in q and q[k] != h)
                    ):
                        continue
                    q[j] = g
                    q[k] = h
                    taken.update([g, h])
            if len(q) < 6:
                continue
            t = np.fromiter(q.keys(), int)
            s = np.fromiter(q.values(), int)
            ea = a[s[:, None], s]
            eb = b[t[:, None], t]
            good = (ea * eb).sum() * 0.5
            extra = eb.sum() * 0.5 - good
            missing = ea.sum() * 0.5 - good
            score = (
                good
                - 1.5 * extra
                - 0.35 * missing
                - 0.12 * ((obs[t] - deg[s]) ** 2).sum()
                + 0.14 * (p[s] == t).sum()
            )
            answers.append((score, s, t))
    return sorted(answers, key=lambda z: -z[0])


def applymesh(a, b, s, t, w):
    n = len(a)
    u = np.setdiff1d(np.arange(n), s)
    v = np.setdiff1d(np.arange(n), t)
    x = a[u]
    y = b[v]
    m = len(u)
    d = float(a.sum() / n)
    if m < 1:
        return u, v, np.empty((0, 0), "f")
    feat = (x[:, s] @ y[:, t].T) * np.float32(math.log(m / d * 4))
    out = np.empty((m, m), "f")
    F(
        m,
        len(w),
        d,
        np.ascontiguousarray(x[:, u]),
        np.ascontiguousarray(y[:, v]),
        feat,
        w,
        out,
    )
    return u, v, out


def patchgate(a, b, p):
    n = len(a)
    if n < 20 or n > 256 or a.sum() != b.sum():
        return False
    deg = a.sum(1)
    if deg.min() < 2 or deg.max() > 4 or deg.mean() < 2.75 or b.sum(1).max() > 10:
        return False
    if err(a, b, p) <= 0.105 * a.sum():
        return False
    x = a.astype("f")
    common = x @ x
    if (common * x).sum() > 0:
        return False
    np.fill_diagonal(common, 0)
    squares = (common * (common - 1)).sum() / 8
    return n * 0.38 <= squares <= n * 1.1


def load(mode):
    if mode == "prior":
        return params(4, "699")
    return state(f"mesh_{mode}.pt")["w"].numpy()


def solve(a, b, p, mode, cap):
    w = load(mode)
    a, b = [np.ascontiguousarray(z, "f") for z in (a, b)]
    n = len(a)
    be = err(a, b, p)
    best = p
    bank = candidates(a, b, p)
    answers = []
    for _, s, t in bank[:cap]:
        u, v, x = applymesh(a, b, s, t, w)
        q = np.empty(n, int)
        q[s] = t
        q[u] = v[lap(-x)[1]]
        q = polish(a, b, q, 32)[0]
        e = err(a, b, q)
        answers.append((e, q))
        if e < be:
            best, be = q, e
    seen = set()
    for e, q in sorted(answers, key=lambda t: t[0]):
        k = q.tobytes()
        if k in seen:
            continue
        seen.add(k)
        if len(seen) > 8:
            break
        r = evolve(a, b, q, np.zeros_like(a), strength=0.0, iters=3 * n, seed=71829)
        e = err(a, b, r)
        if e < be:
            best, be = r, e
    return best, min(cap, len(bank))
