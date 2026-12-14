import ctypes
from functools import lru_cache

import numpy as np
from scipy.optimize import linear_sum_assignment as lap
from scipy.special import expit

from .runtime import kernel, state


def polish(A, B, p, limit=32):
    p = np.array(p, copy=True)
    A = np.asarray(A, dtype=np.float32)
    C = np.asarray(B, dtype=np.float32)[np.ix_(p, p)]
    H = A @ C
    gains = []
    for step in range(limit):
        d = H.diagonal()
        gain = H + H.T - d[:, None] - d[None, :] + 2 * A * C
        i, j = divmod(int(gain.argmax()), len(A))
        if gain[i, j] <= 0:
            break
        gains.append(int(gain[i, j]))
        p[i], p[j] = p[j], p[i]
        # Swapping two columns of C swaps columns of H. Update the changed rows by rank one.
        C[:, [i, j]] = C[:, [j, i]]
        H[:, [i, j]] = H[:, [j, i]]
        H += (A[:, i] - A[:, j])[:, None] * (C[j] - C[i])[None, :]
        C[[i, j]] = C[[j, i]]
    return p, gains


if __name__ == "__main__":
    rng = np.random.default_rng(89)
    for n in [8, 16, 32, 64, 128]:
        for _ in range(10):
            A, B = [
                (lambda x: x + x.T)(np.triu(rng.integers(0, 2, (n, n)), 1))
                for i in range(2)
            ]
            f = lambda p: (A * B[np.ix_(p, p)]).sum() // 2
            p = rng.permutation(n)
            q, g = polish(A, B, p)
            assert f(q) - f(p) == sum(g) and sorted(q) == list(range(n))
    print("Passed 50 objective and permutation checks")


def rooted(a):
    # For each root count triangles and edges among its neighbors shared with a second vertex.
    t = a @ a
    c = np.zeros_like(a)
    for i, r in enumerate(a):
        k = np.flatnonzero(r)
        v = a[k][:, k]
        c[i, k] = np.sum((v @ v) * v, axis=1) / 2
    return t, c


def profile(x):
    x = np.sort(x, axis=1)
    return x


def dist(x, y):
    from scipy.spatial.distance import cdist

    return (
        (-cdist(profile(x), profile(y), "cityblock") / np.maximum(1, np.sqrt(len(x))))
        .astype(np.float32)
        .clip(-4, 0)
    )


def descriptors(a, b, vote, root=None, pre=None):
    (ta, ca), (tb, cb) = pre if pre is not None else (rooted(a), rooted(b))

    def center(x):
        y = x - x.mean(axis=1, keepdims=True)
        return y / np.maximum(1, np.linalg.norm(y, axis=1, keepdims=True))

    # A candidate's agreement with mapped neighbors and 2-hop signatures.
    return np.stack(
        [
            vote,
            center(a) @ vote @ center(b).T,
            center(ta) @ vote @ center(tb).T,
            dist(ta, tb),
            dist(ca, cb),
            center(ca) @ vote @ center(cb).T,
        ],
        -1,
    ).astype(np.float32)


def weights():
    return state("anchor.npy").numpy()


def srg(a, d):
    if d < 2 or d >= len(a) - 1:
        return
    t = a @ a
    edge = t[a == 1]
    other = t[(a == 0) & ~np.eye(len(a), dtype=bool)]
    if len(other) and edge.min() == edge.max() and other.min() == other.max():
        return float(edge[0] - other[0]), float(other[0])


def restore(b, d, k, mu, penalty):
    # Project toward C^2 = (lambda - mu) C + mu J + (d - mu) I by
    # the best binary edge change under squared residual and degree costs.
    c = b.copy()
    n = len(c)
    eye = np.eye(n, dtype=np.float32)
    for iteration in range(1 + min(160, n * n // 3)):
        ds = c.sum(1)
        r = c @ c - k * c - mu - (d - mu) * eye
        if not r.any():
            return c
        sign = 1 - 2 * c
        diag = r.diagonal()
        h = c @ r
        gain = 4 * sign * (h + h.T - k * r) + 2 * (diag[:, None] + diag)
        gain += 2 * (ds[:, None] + ds) + 4 * c + 2 * k * k + 8 * sign * c + 2
        gain += penalty * (2 * sign * (diag[:, None] + diag) + 2)
        np.fill_diagonal(gain, np.inf)
        i, j = divmod(int(gain.argmin()), n)
        if gain[i, j] >= 0:
            break
        c[i, j] = c[j, i] = 1 - c[i, j]
    return None


def repairs(a, b, d):
    delta = b.sum(1) - d
    spec = srg(a, d) if len(a) <= 100 else None
    if not delta.any():
        yield b
        return
    if b.sum() != a.sum():
        return
    if spec:
        for w in (1.0, d / 2, 0.0):
            z = restore(b, d, *spec, w)
            if z is not None:
                yield z
                return
    lo = np.flatnonzero(delta < 0)
    hi = np.flatnonzero(delta > 0)
    if (
        len(hi) == len(lo) == 2
        and delta[hi].sum() == 2
        and b[tuple(hi)]
        and not b[tuple(lo)]
    ):
        z = b.copy()
        z[tuple(hi)] = z[tuple(hi[::-1])] = 0
        z[tuple(lo)] = z[tuple(lo[::-1])] = 1
        yield z
    if len(hi) == len(lo) == 1 and delta[hi[0]] == 1:
        l, h = lo[0], hi[0]
        target = np.sort((a @ a).ravel())
        for j in np.flatnonzero((b[h] > 0) & (b[l] == 0)):
            if j == l:
                continue
            z = b.copy()
            z[h, j] = z[j, h] = 0
            z[l, j] = z[j, l] = 1
            if np.array_equal(np.sort((z @ z).ravel()), target):
                yield z


@lru_cache(None)
def hashbank(n):
    return np.random.default_rng(64012).integers(
        1, 2**63 - 1, (3, 2 * n + 5), dtype=np.int64
    )


def aligned(a, b, vote, limit=192, learn=True, attempt=0):
    n = len(a)
    u, v = rooted(a), rooted(b)
    # Edge labels made from local triangles and four-cliques improve symmetry resolution.
    if not all(
        np.array_equal(np.sort(x.ravel()), np.sort(y.ravel())) for x, y in zip(u, v)
    ):
        return None, 0
    scores = (
        descriptors(a, b, vote, pre=(u, v)) @ weights() if learn else np.zeros_like(a)
    )
    if attempt:
        scores = scores + np.random.default_rng(901 + attempt).gumbel(size=(n, n)) * (
            1.0 + 0.25 * attempt
        )
    w = hashbank(n)
    d = int(a[0].sum())
    nb = np.stack([np.nonzero(g)[1].reshape(n, d) for g in [a, b]])
    edge = np.stack(
        [
            (i * 10007 + j).astype("int64")[np.arange(n)[:, None], m]
            for (i, j), m in zip([u, v], nb)
        ]
    )
    attrs = (edge + 27) * np.int64(2349345780937)
    ix = np.arange(2)[:, None, None]

    def propagate(z):
        count = int(z.max()) + 1
        for _ in range(n):
            nei = z[ix, nb]
            code = w[0, z] + (w[1, nei] * (attrs + 1) + w[2, nei]).sum(2)
            if not np.array_equal(np.sort(code[0]), np.sort(code[1])):
                return
            _, inv = np.unique(code, return_inverse=True)
            z = inv.reshape(2, n)
            num = z.max() + 1
            if num == count:
                return z
            count = num

    init = propagate(np.zeros((2, n), dtype=int))
    if init is None:
        return None, 0
    # Capped beam. No exhaustive search and no non-isomorphism certificates.
    beam = [(0.0, init)]
    used = 0
    while beam:
        candidates = []
        for value, z in beam:
            x, y = z
            sizes = np.bincount(x)
            if sizes.max() == 1:
                p = np.argsort(y)[x]
                if np.array_equal(a, b[p][:, p]):
                    return p, used
                continue
            minimum = sizes[sizes > 1].min()
            rows = np.flatnonzero(sizes[x] == minimum)
            # Learn which vertex pair to anchor within a small ambiguous class.
            jblock = np.argsort(y, kind="stable")[
                (sizes.cumsum() - sizes)[x[rows], None] + np.arange(minimum)
            ]
            block = scores[rows[:, None], jblock]
            best = block.max(1)
            i = int(np.argmax(best - block.mean(1)))
            r = rows[i]
            for j in np.argsort(-block[i], kind="stable")[:32]:
                candidates.append(
                    (value + float(block[i, j] - best[i]), z, r, jblock[i, j])
                )
        if not candidates:
            break
        beam = []
        for val, z, r, c in sorted(candidates, key=lambda row: -row[0]):
            if used >= limit:
                break
            nxt = z.copy()
            nxt[0, r] = nxt[1, c] = int(nxt.max() + 1)
            used += 1
            out = propagate(nxt)
            if out is None:
                continue
            if out[0].max() == n - 1:
                p = np.argsort(out[1])[out[0]]
                if np.array_equal(a, b[p][:, p]):
                    return p, used
            else:
                beam.append((val, out))
            if len(beam) >= (12 if n <= 64 else 6):
                break
    return None, used


def propose(a, b, vote, learn=True):
    degree = a.sum(1)
    if degree.min() != degree.max() or not 1 < degree[0] < len(a) - 1:
        return None, 0
    d = int(degree[0])
    if np.abs(b.sum(1) - d).sum() > 4 and (len(a) > 100 or srg(a, d) is None):
        return None, 0
    states = 0
    for z in repairs(a, b, d):
        for attempt in range(6 if (len(a) <= 100 and srg(a, d)) else 2):
            p, used = aligned(a, z, vote, 1024 - states, learn, attempt)
            states += used
            if p is not None:
                return p, states
            if states >= 1024:
                return None, states
            if used == 0:
                break
    return None, states


def net(tuned=False):
    params = [k.numpy() for k in state("tuned.npz" if tuned else "update.npz")]
    fn = ctypes.CDLL(kernel("point")).apply_net
    fn.restype = None
    fn.argtypes = [ctypes.c_int] + [
        np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
    ] * 11
    return fn, *params


def logits(*xs, tuned=False):
    fn, w, b, v, c = net(tuned)
    if fn:
        out = np.empty_like(xs[0], order="C")
        fn(out.size, *[np.ascontiguousarray(z) for z in xs], w, b, v, out)
        return out + c[0]
    z = np.stack(xs, -1) @ w.T + b
    return ((z * expit(z)) @ v.T)[..., 0] + c[0]


def flow(a, b, x, steps=4, temperature=1.0, learn=True, tuned=False):
    n = len(a)
    da = a.sum(1)[:, None]
    db = b.sum(1)[None, :]
    scale = np.sqrt(np.maximum(1, da * db))
    base = da * db / n
    features = [
        np.log(np.maximum(1, da + db)) / 4,
        np.abs(da - db) / (1 + np.sqrt(da)),
        (da + db) / (2 * n),
    ]
    for _ in range(steps):
        h = a @ x @ b
        r = (h - base) / np.sqrt(scale)
        margin = r - 0.5 * (r.max(1, keepdims=True) + r.max(0, keepdims=True))
        y = (
            logits(x, r, h / scale, margin, *features, tuned=tuned)
            if learn
            else 2 * x + 5 * r
        )
        x = np.exp(np.maximum(-30, (y - y.max(1, keepdims=True)) / temperature))
        for _ in range(3):
            x /= x.sum(0, keepdims=True).clip(1.0e-12)
            x /= x.sum(1, keepdims=True).clip(1.0e-12)
    p = lap(-x)[1]
    return polish(a, b, p)[0], x


def vote(pp):
    n = pp.shape[-1]
    m = np.zeros((n, n), dtype=np.float32)
    for p in pp:
        m[np.arange(n), p] += 1
    return m / len(pp)


def err(a, b, p):
    return np.count_nonzero(a != b[p][:, p]) // 2


def infer(a, b, pp, control=False):
    n = len(a)
    p0 = pp[0]
    start = err(a, b, p0)
    if start == 0:
        return [p0] * 5, [0, 0, 0]
    m = vote(pp)
    anchor, states = propose(a, b, m, learn=not control)
    first = anchor if anchor is not None and err(a, b, anchor) < start else p0
    errs = [err(a, b, p) for p in pp]
    best = pp[np.argmin(errs)]
    count = 0
    refined = restart = p0
    uncertainty = float(1 - m.max(1).mean())
    if start > 2:
        refined, soft = flow(
            a,
            b,
            np.eye(n, dtype=np.float32)[p0],
            steps=6,
            learn=not control,
            tuned=True,
        )
        count += 1
        if uncertainty > 0.015 and min(errs) > 2:
            # Retain reliable seed assignments and reopen uncertain rows using the
            # full soft state and an aggregate of independent learned trajectories.
            keep = m.max(1)[:, None]
            x = keep * m + (1 - keep) * soft
            restart, x = flow(
                a, b, x, steps=7, temperature=1.0, learn=not control, tuned=True
            )
            count += 1
    return [first, refined, best, restart, anchor if anchor is not None else p0], [
        states,
        count,
        uncertainty,
    ]


def choose(a, b, pp, q, bank):
    p0 = pp[0]
    base = p0 if err(a, b, p0) <= err(a, b, q) else q
    init, step, seeds, other, raw = bank

    def best(*ps):
        return min(ps, key=lambda p: err(a, b, p))

    sym = best(base, init)
    update = best(base, step)
    consensus = best(base, seeds)
    restart = best(update, seeds, other)
    full = best(sym, step, seeds, other)
    return [base, sym, update, consensus, restart, full]


def standardized(g):
    n = len(g)
    deg = g.sum(1)
    center = deg / (n - 1)
    x = g - center[:, None]
    np.fill_diagonal(x, 0)
    return x / np.sqrt(np.maximum(0.75, deg * (1 - center)))[:, None]


def propagate(a, b, x, y, prior, iterations=8, memory=0.25):
    n = len(a)

    def unit(z):
        return z * np.float32(np.sqrt(n) / max(1.0e-5, np.linalg.norm(z)))

    p = unit(prior)
    m = p.copy()
    for t in range(iterations):
        agreement = (x @ m @ y.T) * np.sqrt(np.float32(n))
        scale = np.sqrt(np.float32(2 * np.log(n))) * (0.65 + 0.5 * t / (iterations - 1))
        z = (agreement - agreement.max(axis=1, keepdims=True)) * scale
        s = np.exp(z.clip(-35, 0))
        for _ in range(4):
            s /= s.sum(0, keepdims=True).clip(1.0e-15)
            s /= s.sum(1, keepdims=True).clip(1.0e-15)
        # Sharpen consistent assignments, while keeping bounded initial evidence.
        m = (1 - memory) * unit(s * s) + memory * p
    return polish(a, b, lap(-s)[1])[0]


@lru_cache(None)
def backend():
    f = ctypes.CDLL(kernel("exchange")).exchanges
    mat = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
    f.argtypes = [
        ctypes.c_int,
        mat,
        mat,
        mat,
        np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS"),
        ctypes.c_float,
        ctypes.c_int,
        ctypes.c_uint,
    ]
    f.restype = ctypes.c_int
    return f


def evolve(a, b, p, r, strength=1.0, iters=None, seed=13827):
    n = len(a)
    p = np.asarray(p, dtype=np.int32).copy()
    assert (
        b.shape == r.shape == a.shape == (n, n)
        and p.shape == (n,)
        and np.all(np.sort(p) == np.arange(n))
    )
    weight = (
        max(1.0, np.sqrt(a.mean() * (1.0 - a.mean())) * np.sqrt(n) * 0.5) * strength
    )
    score = backend()(
        n,
        np.ascontiguousarray(a),
        np.ascontiguousarray(b),
        np.ascontiguousarray(r),
        p,
        weight,
        iters or min(300, 3 * n),
        seed,
    )
    assert int((a * b[p][:, p]).sum()) == 2 * score
    return p


@lru_cache(None)
def projector():
    f = ctypes.CDLL(kernel("local")).project
    x = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
    f.argtypes = [ctypes.c_int] * 6 + [x, x, ctypes.c_int, ctypes.c_uint]
    f.restype = ctypes.c_int
    return f


def local(a, b, pp):
    n = len(a)
    d = int(a[0].sum())
    if not 2 <= d <= 10 or not np.all(a.sum(1) == d):
        return None
    t = a @ a
    s = t @ a - (2 * d - 1) * a
    mask = a > 0
    limits = (
        int(t[mask].min()),
        int(t[mask].max()),
        int(s[mask].min()),
        int(s[mask].max()),
    )
    if limits[0] + limits[2] == 0:
        return None
    obs = np.ascontiguousarray(b, dtype=np.int32)
    c = np.empty_like(obs)
    for k in range(3):
        changes = projector()(n, d, *limits, obs, c, min(2 * n, 180), 2026 + k)
        if changes < 0:
            continue
        z = c.astype("f")
        assert np.all(z.sum(1) == d)
        tri = z @ z
        sq = tri @ z - (2 * d - 1) * z
        assert np.all(
            (tri[z > 0] >= limits[0])
            & (tri[z > 0] <= limits[1])
            & (sq[z > 0] >= limits[2])
            & (sq[z > 0] <= limits[3])
        )
        p, _ = aligned(a, z, vote(pp), 512)
        if p is not None:
            return p
    return None
