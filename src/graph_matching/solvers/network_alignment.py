"""Network-alignment baselines that score vertex pairs and round with the Hungarian algorithm.

- QP-DS: the convex relaxation min ||A P - P B||_F^2 over doubly stochastic P
  (`convex_relaxation`, the start of `faq_convex`), rounded directly. Fan, Mao, Wu and Xu
  ("Spectral graph matching and regularized quadratic relaxations", ICML 2020) compare it
  under this name; Lyzinski et al. ("Graph matching: relax at your own risk", TPAMI 2016)
  study the same rounding.
- IsoRank (Singh, Xu and Berger, PNAS 2008): R = alpha W_A^T R W_B + (1 - alpha) L with the
  row-normalized adjacency matrices W, iterated from the uniform matrix. Without sequence
  similarities, L is the degree similarity 1 - |d_i - d_j| / max(d_i, d_j), and alpha, the
  tolerance and the iteration count are the settings of Skitsas et al.'s comparison
  ("Comprehensive evaluation of algorithms for unrestricted graph alignment", EDBT 2023,
  github.com/constantinosskitsas/Framework_GraphAlignment), from which FUGAL's comparison
  takes them.
- FINAL (Zhang and Tong, KDD 2016) without node or edge attributes:
  s = (1 - alpha) h + alpha D^(-1/2) (A_B kron A_A) D^(-1/2) s with D the products of the
  degrees and h the uniform prior: IsoRank with symmetric normalization. alpha, the tolerance
  and the iteration count are those of the Python port by Huynh et al.
  (github.com/thanhtrunghuynh93/networkAlignment).
- Degree profiles (Ding, Ma, Wu and Xu, "Efficient random graph matching via degree
  profiles", PTRF 2021): each vertex is described by the empirical distribution of its
  neighbors' degrees outside it, standardized with the graph's edge density; vertices are
  compared by the Wasserstein-1 distance of these distributions. The paper matches by a
  threshold and a clean-up stage tuned to correlated Erdős–Rényi graphs; here, as in other
  comparisons, the Hungarian algorithm minimizes the summed distances.

Everything here is written from the papers. The cited code has no license, so none of it is
copied; `tests/test_new_baselines.py` compares the scores of IsoRank and FINAL with it where
it is available.
"""
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from ..data.permutations import permutation_matrix
from .quadratic_assignment import convex_relaxation


def _hungarian(scores, maximize=True):
    return permutation_matrix(linear_sum_assignment(scores, maximize=maximize)[1])


def qpds_match(A, B):
    """QP-DS: the convex relaxation's doubly stochastic solution, rounded by Hungarian."""
    relaxed, _ = convex_relaxation(np.asarray(A, dtype=np.float64), np.asarray(B, dtype=np.float64))
    return _hungarian(relaxed)


def _inverse(values):
    with np.errstate(divide="ignore"):
        inverse = 1.0 / values
    inverse[~np.isfinite(inverse)] = 0.0
    return inverse


def degree_similarity(A, B):
    """1 - |d_i - d_j| / max(d_i, d_j) for vertex i of A and j of B, clipped at 0; 0 if both are isolated."""
    a, b = np.asarray(A, dtype=np.float64).sum(1), np.asarray(B, dtype=np.float64).sum(1)
    largest = np.maximum(a[:, None], b[None])
    with np.errstate(divide="ignore", invalid="ignore"):
        similarity = 1 - np.abs(a[:, None] - b[None]) / largest
    similarity[largest == 0] = 0.0
    return np.maximum(similarity, 0.0)


def isorank_scores(A, B, alpha=0.9, max_iter=100, tolerance=1e-12):
    """IsoRank scores R, entry (i, j) for vertex i of A and vertex j of B."""
    A, B = np.asarray(A, dtype=np.float64), np.asarray(B, dtype=np.float64)
    walk_a = _inverse(A.sum(1))[:, None] * A
    walk_b = _inverse(B.sum(1))[:, None] * B
    prior = (1 - alpha) * degree_similarity(A, B)
    scores = np.full(A.shape, 1.0 / A.size)
    for _ in range(max_iter):
        previous = scores
        scores = alpha * walk_a.T @ scores @ walk_b + prior
        if np.linalg.norm(scores - previous) < tolerance:
            break
    return scores


def isorank_match(A, B, **settings):
    """IsoRank scores rounded by Hungarian."""
    return _hungarian(isorank_scores(A, B, **settings))


def final_scores(A, B, alpha=0.82, max_iter=30, tolerance=1e-4):
    """FINAL scores without attributes, entry (i, j) for vertex i of A and vertex j of B."""
    A, B = np.asarray(A, dtype=np.float64), np.asarray(B, dtype=np.float64)
    scale = np.sqrt(_inverse(np.outer(A.sum(1), B.sum(1))))
    prior = np.full(A.shape, 1.0 / len(A))
    scores = prior
    for _ in range(max_iter):
        previous = scores
        scores = (1 - alpha) * prior + alpha * scale * (A @ (scale * scores) @ B)
        if np.linalg.norm(scores - previous) < tolerance:
            break
    return scores


def final_match(A, B, **settings):
    """FINAL scores rounded by Hungarian."""
    return _hungarian(final_scores(A, B, **settings))


def _standardized_outdegrees(A):
    """Each vertex's neighbors' degrees outside it, standardized: (d_j - 1 - (n - 2) q) / sqrt((n - 2) q (1 - q))."""
    n = len(A)
    q = A.sum() / (n * (n - 1)) if n > 1 else 0.0
    spread = np.sqrt((n - 2) * q * (1 - q)) if 0 < q < 1 and n > 2 else 1.0
    return (np.arange(n) - (n - 2) * q) / spread  # value of each raw outdegree 0, ..., n - 1


def degree_profile_distances(A, B):
    """Wasserstein-1 distance between the degree profiles of vertex i of A and vertex j of B.

    The distributions of both graphs sit on the standardized values of the outdegrees
    0, ..., n - 1, so the distance is the integral of |F_i - G_j| over the merged grid of both
    graphs' values. A vertex without neighbors has its mass at outdegree 0.
    """
    A, B = (np.asarray(X) > 0 for X in (A, B))
    values, cdfs = [], []
    for X in (A, B):
        n = len(X)
        outdegree = X.sum(1) - 1
        counts = np.zeros((n, n))
        for i in range(n):
            neighbors = outdegree[X[i]]
            counts[i] = np.bincount(neighbors, minlength=n)[:n] if len(neighbors) else np.eye(n)[0]
        values.append(_standardized_outdegrees(X))
        cdfs.append(np.cumsum(counts / counts.sum(1, keepdims=True), axis=1))
    grid = np.unique(np.concatenate(values))
    widths = np.diff(grid)
    # CDF of each vertex on the intervals [grid[k], grid[k + 1]).
    on_grid = [cdf[:, np.clip(np.searchsorted(value, grid[:-1], side="right") - 1, 0, None)]
               * (grid[:-1] >= value[0])[None] for value, cdf in zip(values, cdfs)]
    return cdist(on_grid[0] * widths, on_grid[1] * widths, "cityblock")


def degree_profile_match(A, B):
    """Degree-profile distances, minimized by Hungarian."""
    return _hungarian(degree_profile_distances(A, B), maximize=False)
