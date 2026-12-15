"""FUGAL: feature-fortified unrestricted graph alignment.

Bommakanti, Vonteri, Skitsas, Ranu, Mottin and Karras, "FUGAL: Feature-fortified
Unrestricted Graph Alignment" (NeurIPS 2024). FUGAL minimizes, over doubly stochastic P,

    -trace(A P B^T P^T) + mu * trace(P^T D) + lambda * trace(P^T (J - P)),

where D holds the Euclidean distances between four structural features of the vertices of A
and of B (degree, clustering coefficient, and the mean degree and mean clustering coefficient
of the neighbors), and the last term, zero exactly at permutation matrices, pushes P toward
one. Starting from the uniform matrix, it runs T rounds with lambda = 0, 1, ..., T - 1; each
round takes 10 Frank-Wolfe steps of size 2 / (2 + it), with directions from the
Sinkhorn-Knopp algorithm on the gradient. The Hungarian algorithm rounds the result.

This module is written from the paper (its Algorithms 1 and 2). The authors' code
(github.com/idea-iitd/Fugal) has no license, so none of it is copied; the settings it uses
and the paper does not state are taken from it: entropic regularization 1 and at most 500
iterations of the Sinkhorn-Knopp algorithm, stopped once the squared error of the column
sums, checked every 10 iterations, falls below 1e-3; the features as NetworkX computes them;
the Euclidean distances as scikit-learn computes them; and computation in float64.
`tests/test_new_baselines.py` checks that the permutations equal the authors' code's.
"""
import networkx as nx
import numpy as np
from scipy.optimize import linear_sum_assignment
import torch

from ..data.permutations import permutation_matrix

# Shift of the Sinkhorn-Knopp divisions, as in the authors' code.
_SINKHORN_SHIFT = 1e-16


def structural_features(A):
    """The four structural features of FUGAL for every vertex.

    Args:
        A: Binary adjacency matrix.

    Returns:
        [n, 4] array: degree, clustering coefficient, mean degree of the neighbors and mean
        clustering coefficient of the neighbors (0 for an isolated vertex).
    """
    graph = nx.from_numpy_array(np.asarray(A))
    vertices = sorted(graph.nodes())
    degree, clustering = dict(graph.degree()), nx.clustering(graph)
    features = np.zeros((len(vertices), 4))
    for row, vertex in enumerate(vertices):
        neighbors = list(graph.neighbors(vertex))
        features[row, 0] = degree[vertex]
        features[row, 1] = clustering[vertex]
        if neighbors:
            features[row, 2] = np.mean([degree[u] for u in neighbors])
            features[row, 3] = np.mean([clustering[u] for u in neighbors])
    return np.nan_to_num(features)


def feature_distances(F1, F2):
    """Euclidean distances between the rows of F1 and F2, as scikit-learn computes them."""
    squared = -2 * (F1 @ F2.T)
    squared += np.einsum("ij,ij->i", F1, F1)[:, None]
    squared += np.einsum("ij,ij->i", F2, F2)[None, :]
    return np.sqrt(np.maximum(squared, 0))


def _sinkhorn(cost, regularization, max_iter, threshold):
    """Doubly stochastic matrix minimizing <cost, P> with entropic regularization."""
    n = len(cost)
    ones = torch.ones(n, dtype=cost.dtype)
    u, v = ones / n, ones / n
    K = torch.exp(cost / -regularization)
    iteration, error = 1, 1.0
    while error > threshold and iteration <= max_iter:
        previous_u, previous_v = u, v
        v = ones / (u @ K + _SINKHORN_SHIFT)
        u = ones / (K @ v + _SINKHORN_SHIFT)
        if not (torch.isfinite(u).all() and torch.isfinite(v).all()):
            u, v = previous_u, previous_v
            break
        if iteration % 10 == 0:
            error = (ones - (u @ K) * v).pow(2).sum().item()
        iteration += 1
    return u.reshape(-1, 1) * K * v.reshape(1, -1)


def quasi_permutation(A, B, D, mu, rounds=15, steps=10, regularization=1.0,
                      sinkhorn_iterations=500, sinkhorn_threshold=1e-3):
    """Doubly stochastic matrix close to a permutation (Algorithm 1 of the paper).

    Args:
        A: Adjacency matrix of the first graph, as a float64 tensor.
        B: Adjacency matrix of the second graph, as a float64 tensor.
        D: Distances between the vertex features of A (rows) and B (columns).
        mu: Weight of the feature term.
        rounds: Number of rounds T; round t weights the permutation term with lambda = t.
        steps: Frank-Wolfe steps per round.
        regularization: Entropic regularization of the Sinkhorn-Knopp directions.
        sinkhorn_iterations: Largest number of Sinkhorn-Knopp iterations per direction.
        sinkhorn_threshold: Sinkhorn-Knopp stopping threshold on the squared error of
            the column sums.
    """
    n = len(A)
    P = torch.ones((n, n), dtype=torch.float64) / n
    J = torch.ones((n, n), dtype=torch.float64)
    K = mu * D
    for weight in range(rounds):
        for step in range(1, steps + 1):
            gradient = (-torch.mm(torch.mm(A.T, P), B) - torch.mm(torch.mm(A, P), B.T) + K
                        + weight * (J - 2 * P))
            direction = _sinkhorn(gradient, regularization, sinkhorn_iterations,
                                  sinkhorn_threshold)
            P = P + 2.0 / (2.0 + step) * (direction - P)
    return P


def fugal_match(A, B, mu=1.0, rounds=15):
    """FUGAL permutation of two graphs of the same size (Algorithm 2 of the paper).

    Args:
        A: Binary adjacency matrix of the first graph.
        B: Binary adjacency matrix of the second graph.
        mu: Weight of the structural features; the paper uses 0.1 to 2 depending on the
            dataset, larger for sparser graphs.
        rounds: Number of rounds T; the paper uses 15 for every dataset.
    """
    A, B = (np.asarray(M, dtype=np.float64) for M in (A, B))
    D = feature_distances(structural_features(A), structural_features(B))
    P = quasi_permutation(torch.from_numpy(A), torch.from_numpy(B), torch.from_numpy(D), mu,
                          rounds=rounds)
    _, columns = linear_sum_assignment(P.numpy(), maximize=True)
    return permutation_matrix(columns)
