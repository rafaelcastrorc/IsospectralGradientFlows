"""CONE-Align: matching by aligned proximity-preserving node embeddings.

Chen, Heimann, Vahedian and Koutra, "CONE-Align: Consistent Network Alignment with Proximity-
Preserving Node Embedding" (CIKM 2020). Each graph gets NetMF embeddings: the truncated SVD of
log(max(M, 1)), with M = vol / (b T) D^(-1/2) (sum_{r=1..T} (D^(-1/2) A D^(-1/2))^r) D^(-1/2),
rows normalized. An orthogonal map R between the two embedding spaces starts from Procrustes
on a doubly stochastic correspondence that Frank-Wolfe with Sinkhorn directions finds for the
adjacency matrices (`convex_init_sparse` of the authors' code), and is refined by stochastic
Wasserstein-Procrustes steps on mini-batches. Vertices are matched by the Hungarian algorithm
on the Euclidean distances between the mapped embeddings of A and the embeddings of B.

This module is written from the paper and the authors' code (github.com/GemsLab/CONE-Align),
which has no license; none of it is copied. The settings are those of Skitsas et al.'s
comparison (github.com/constantinosskitsas/Framework_GraphAlignment), which FUGAL's
comparison uses: embedding dimension 512, clipped to n - 1, window 10, one negative sample,
10 initial Frank-Wolfe steps with entropic regularization 1, and 5 epochs of 10, 2, 0, 0, 0
Procrustes steps (the code divides the step count by 4 after each epoch) with batch size 10,
learning rate 1 and regularization 0.05, as is the Hungarian rounding of the distances (the
authors' code instead takes each vertex's nearest neighbor, which is not a permutation). As
in the authors' code, every batch draws its rows among the first 10 vertices; the draws come
from a NumPy RandomState seeded by the pair, so a pair always gets the same matching; a graph
of fewer than 10 vertices, on which the authors' code fails, draws its batches among all of
its vertices. The
embeddings take the full SVD rather than ARPACK's iterative one, which starts from a random
vector; the matching does not change under the sign and order of the singular vectors.

`sinkhorn_knopp` is adapted from `ot.bregman.sinkhorn_knopp` of the POT library (MIT License,
`third_party_licenses/POT_LICENSE`), which the authors' code calls.
`tests/test_new_baselines.py` compares the matchings with the authors' code.
"""
import hashlib

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csgraph

from ..data.permutations import permutation_matrix

CONE_SETTINGS = dict(dim=512, window=10, negative=1.0, init_iterations=10, init_regularization=1.0,
                     epochs=5, align_iterations=10, align_regularization=0.05, batch=10,
                     learning_rate=1.0, rows=10)


def sinkhorn_knopp(a, b, M, reg, max_iter=1000, stop=1e-9):
    """Entropic transport plan between histograms a and b, as POT's `sinkhorn_knopp` computes it."""
    u, v = np.ones(len(a)) / len(a), np.ones(len(b)) / len(b)
    K = np.exp(M / -reg)
    Kp = (1 / a).reshape(-1, 1) * K
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        for step in range(max_iter):
            previous_u, previous_v = u, v
            Ktu = K.T @ u
            v = b / Ktu
            u = 1.0 / (Kp @ v)
            if (Ktu == 0).any() or not (np.isfinite(u).all() and np.isfinite(v).all()):
                u, v = previous_u, previous_v
                break
            if step % 10 == 0 and np.linalg.norm(np.einsum("i,ij,j->j", u, K, v) - b) < stop:
                break
    return u.reshape(-1, 1) * K * v.reshape(1, -1)


def netmf_embedding(A, dim, window=10, negative=1.0):
    """Row-normalized NetMF embeddings of the vertices of A."""
    A = np.asarray(A, dtype=np.float64)
    n = len(A)
    laplacian, root_degrees = csgraph.laplacian(A, normed=True, return_diag=True)
    X = np.eye(n) - laplacian
    S, power = np.zeros((n, n)), np.eye(n)
    for _ in range(window):
        power = power @ X
        S += power
    S *= A.sum() / window / negative
    inverse = np.diag(root_degrees ** -1)
    M = inverse @ (inverse @ S).T
    U, s, _ = np.linalg.svd(np.log(np.maximum(M, 1)))
    embedding = U[:, :dim] * np.sqrt(s[:dim])
    norms = np.linalg.norm(embedding, axis=1, keepdims=True)
    norms[norms == 0] = 1
    return embedding / norms


def _procrustes(X, Y):
    """The orthogonal R minimizing ||X R - Y||, as the authors' code computes its transpose."""
    U, _, V = np.linalg.svd(Y.T @ X)
    return (U @ V).T


def _initial_map(X, Y, A, B, iterations, regularization):
    """Procrustes on the Frank-Wolfe correspondence between the adjacency matrices."""
    n = len(X)
    K_X, K_Y = np.asarray(A, dtype=np.float64), np.asarray(B, dtype=np.float64).copy()
    K_Y *= np.linalg.norm(K_X) / np.linalg.norm(K_Y)
    K2_X, K2_Y = K_X @ K_X, K_Y @ K_Y
    P = np.ones((n, n)) / n
    for step in range(1, iterations + 1):
        G = P @ K2_X + K2_Y @ P - 2 * K_Y @ (P @ K_X)
        q = sinkhorn_knopp(np.ones(n), np.ones(n), G, regularization, stop=1e-3)
        alpha = 2.0 / (2.0 + step)
        P = alpha * q + (1.0 - alpha) * P
    return _procrustes(P @ X, Y)


def _refine(X, Y, R, rng, settings):
    """Stochastic Wasserstein-Procrustes steps on mini-batches of the first rows."""
    rows = min(settings["rows"], len(X))
    iterations, size = settings["align_iterations"], min(settings["batch"], rows)
    for _ in range(settings["epochs"]):
        for _ in range(iterations):
            xt = X[rng.permutation(rows)[:size]]
            yt = Y[rng.permutation(rows)[:size]]
            P = sinkhorn_knopp(np.ones(size), np.ones(size), -(xt @ R) @ yt.T,
                               settings["align_regularization"], stop=1e-3)
            R = R + settings["learning_rate"] / size * (xt.T @ (P @ yt))
            U, _, VT = np.linalg.svd(R)
            R = U @ VT
        iterations //= 4
    return R


def cone_distances(A, B, seed=None, **settings):
    """Euclidean distances between the mapped embeddings of A's vertices and B's."""
    settings = {**CONE_SETTINGS, **settings}
    dim = min(settings["dim"], len(A) - 1)
    X = netmf_embedding(A, dim, settings["window"], settings["negative"])
    Y = netmf_embedding(B, dim, settings["window"], settings["negative"])
    if seed is None:
        digest = hashlib.sha256(np.ascontiguousarray(A, dtype=np.float64).tobytes()
                                + np.ascontiguousarray(B, dtype=np.float64).tobytes()).digest()
        seed = int.from_bytes(digest[:4], "little")
    R = _initial_map(X, Y, A, B, settings["init_iterations"], settings["init_regularization"])
    R = _refine(X, Y, R, np.random.RandomState(seed), settings)
    mapped = X @ R
    return np.sqrt(np.maximum((mapped ** 2).sum(1)[:, None] + (Y ** 2).sum(1)[None]
                              - 2 * mapped @ Y.T, 0))


def cone_match(A, B, **settings):
    """CONE-Align distances, minimized by Hungarian."""
    return permutation_matrix(linear_sum_assignment(cone_distances(A, B, **settings))[1])
