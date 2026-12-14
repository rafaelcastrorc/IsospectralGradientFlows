"""Structure-only classical matchers. Rows are source vertices. No side information."""

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from scipy.spatial.distance import cdist

from graph_matching.data.graphs import normalize_adjacency
from graph_matching.solvers.anchor_search import anchor_guess_match
from graph_matching.solvers.spectral import pair_spectral_scores

"""Simultaneously evaluate three roundings of the same relaxed alignment."""
from scipy.optimize import linear_sum_assignment as lap
from scipy.optimize import quadratic_assignment

from graph_matching.solvers.quadratic_assignment import convex_relaxation

METHODS = [
    "isorank",
    "final",
    "degreeprofile",
    "cone_align",
    "anchor4",
    "fugal",
    "bapg",
    "sgwl",
]
METHODS += ["faq_convex_reversed", "qp_ds", "faq_convex_replay"]


def project(logits, it=100):
    z = np.exp(np.maximum(-200, logits - logits.max(1, keepdims=True)))
    v = np.ones(len(z))
    for j in range(it):
        u = 1 / (z @ v)
        w = 1 / (z.T @ u)
        if j % 5 == 4 and np.max(abs(w / v - 1)) < 1e-4:
            v = w
            break
        v = w
    return (u[:, None] * z) * v


def prior(x, y):
    r = x.sum(1)[:, None]
    s = y.sum(1)[None, :]
    return (np.minimum(r, s) + 1) / (np.maximum(r, s) + 1)


def diffuse(a, b, final):
    def prop(a):
        d = 1 / a.sum(1).clip(1)
        if final:
            return csr_matrix(a * np.sqrt(d[:, None] * d))
        return csr_matrix(a * d)

    A, B = prop(a), prop(b)
    x = h = prior(a, b)
    for _ in range(100):
        p = 0.8 * (B @ (A @ x).T).T + 0.2 * h
        if np.linalg.norm(p - x) < 1e-7:
            return p
        x = p
    return x


def profile(a, b):
    # L1 distance of empirical CDFs equals Wasserstein-1 for integer-valued degrees.
    def cdf(g, m):
        d = g.sum(1).astype(int)
        count = csr_matrix(g) @ np.eye(m + 1)[d]
        return count.cumsum(1) / d[:, None].clip(1)

    m = int(max(a.sum(1).max(), b.sum(1).max()))
    return -cdist(cdf(a, m), cdf(b, m), metric="cityblock")


def cone(a, b):
    def embed(g):
        d = g.sum(1).clip(1)
        P = csr_matrix(g / d[:, None])
        z = np.eye(len(g))
        M = 0
        for _ in range(10):
            z = P @ z
            M = M + z
        mat = np.log(np.maximum(1, M * g.sum() / 10 / d))
        e, u = np.linalg.eigh((mat + mat.T) * 0.5)
        i = np.argsort(-abs(e))[:128]
        X = u[:, i] * np.sqrt(abs(e[i]))
        return X / np.linalg.norm(X, axis=1, keepdims=True).clip(1e-12)

    def polar(M):
        u, _, v = np.linalg.svd(M, full_matrices=False)
        return u @ v

    x = embed(a)
    y = embed(b)
    A, B = csr_matrix(a), csr_matrix(b)

    def diff(p):
        return A @ p - (B @ p.T).T

    p = np.full_like(a, 1 / len(a))
    for j in range(1, 11):
        p += 2 / (j + 2) * (project(-diff(diff(p)), 50) - p)
    R = polar(x.T @ (p @ y))
    for j in range(10):
        q = project((x @ R) @ y.T / 0.05, 30)
        R = polar(R + x.T @ (q @ y) / len(x))
    return (x @ R) @ y.T


def netsim(g):
    d = g.sum(1)
    h = csr_matrix(g)
    r = h @ g
    c = (g * r).sum(1)
    cc = c / (d * (d - 1)).clip(1)
    t = h @ d
    return np.stack(
        [
            d,
            cc,
            t / d.clip(1),
            (h @ cc) / d.clip(1),
            d + c / 2,
            t - d - c,
            ((r > 0) * (1 - g)).sum(1) - (d > 0),
        ],
        1,
    )


def fugal(a, b):
    A, B = csr_matrix(a), csr_matrix(b)
    cost = 0.5 * cdist(netsim(a), netsim(b))
    p = np.full_like(a, 1 / len(a))
    for i in range(5):
        for j in range(1, 11):
            score = 2 * (B @ (A @ p).T).T - cost + 2 * i * p
            p += 2 / (2 + j) * (project(score, 500) - p)
    return p


def gw(a, b, prox):
    n = len(a)
    A, B = csr_matrix(a), csr_matrix(b)

    def grad(x):
        return (B @ (A @ x).T).T

    if not prox:
        p = np.full_like(a, 1 / n**2)
        for i in range(2000):
            p += 1e-10
            for k in (1, 0):
                p *= np.exp(np.minimum(grad(p) * 10, 650))
                p /= n * p.sum(k, keepdims=True)
        return p
    x = a.sum(1).clip(1)
    x /= x.sum()
    y = b.sum(1).clip(1)
    y /= y.sum()
    p = x[:, None] * y
    fixed = (A @ x)[:, None] + (B @ y)[None, :]
    u = np.ones(n) / n
    for j in range(n):
        w = p * np.exp((2 * grad(p) - fixed) / 0.025)
        for _ in range(2):
            v = y / (w.T @ u).clip(1e-100)
            u = x / (w @ v).clip(1e-100)
        q = u[:, None] * w * v
        if np.linalg.norm(q - p) <= 1e-10 * np.linalg.norm(p):
            return q
        p = q
    return p


def solve(m, a, b, seed=0):
    a, b = a.astype(float), b.astype(float)
    if m in ("faq_convex_reversed", "qp_ds", "faq_convex_replay"):
        return convex(a, b, m)
    if m == "anchor4":
        scores = pair_spectral_scores(normalize_adjacency(a), normalize_adjacency(b))
        return anchor_guess_match(a, b, scores, guesses=4)[0]
    if m in ["isorank", "final"]:
        s = diffuse(a, b, m == "final")
    elif m == "degreeprofile":
        s = profile(a, b)
    elif m == "cone_align":
        s = cone(a, b)
    elif m == "fugal":
        s = fugal(a, b)
    elif m in ["sgwl", "bapg"]:
        s = gw(a, b, m == "sgwl")
    else:
        raise ValueError(m)
    assert np.isfinite(s).all()
    return linear_sum_assignment(-s)[1]


def relaxed(a, b):
    if len(a) <= 256:
        return convex_relaxation(a, b)[0]
    n = len(a)
    p = np.full((n, n), 1.0 / n)
    A, B = csr_matrix(a, dtype=float), csr_matrix(b, dtype=float)

    def diff(x):
        return A @ x - (B @ x.T).T

    r = diff(p)
    loss = (r * r).sum()
    for _ in range(1000):
        if loss < 0.05:
            break
        q = lap(diff(r))[1]
        w = np.zeros_like(p)
        w[np.arange(n), q] = 1
        d = diff(w) - r
        t = np.clip(-(d * r).sum() / max((d * d).sum(), 1e-25), 0.0, 1.0)
        p += t * (w - p)
        r += t * d
        nxt = (r * r).sum()
        if abs(loss - nxt) <= 1e-4:
            break
        loss = nxt
    return p


def convex(a, b, k):
    p = relaxed(a, b)
    assert p.min() > -1e-8 and np.allclose(p.sum(1), 1.0) and np.allclose(p.sum(0), 1.0)

    if k == "qp_ds":
        return lap(-p)[1]
    if k == "faq_convex_replay":
        return quadratic_assignment(
            a, b, method="faq", options=dict(maximize=True, P0=p.copy())
        ).col_ind
    return quadratic_assignment(
        b, -a, method="faq", options=dict(P0=p.T.copy())
    ).col_ind.argsort()
