"""Relaxation methods for graph matching: FAQ, its convex start, and GRAMPA.

FAQ (Vogelstein et al., "Fast approximate quadratic programming for graph
matching") maximizes trace(A P B^T P^T) over doubly stochastic matrices with
Frank-Wolfe steps, starting from a given matrix, then projects onto a permutation;
SciPy's `quadratic_assignment` implements it. Three starts are compared: the
uniform matrix, the solution of the convex relaxation min ||A P - P B||_F^2, and
the rounded spectral scores.

GRAMPA (Fan, Mao, Wu and Xu, "Spectral graph matching and regularized quadratic
relaxations") scores correspondences with all pairs of eigenvectors of A and B,
weighted by 1 / ((lambda_i - mu_j)^2 + eta^2).

`convex_relaxation` is adapted from code under the Apache License 2.0 and
`grampa_match` from code under the MIT License; their texts are in
`third_party_licenses/`.
"""
import numpy as np
from scipy.optimize import linear_sum_assignment, quadratic_assignment

from ..graphs import normalize_adjacency
from ..permutations import permutation_matrix
from .spectral import spectral_scores

FAQ_STARTS = ("uniform", "convex", "spectral")


def convex_relaxation(A, B, max_iter=1000, objective_tolerance=5e-2, stall_tolerance=1e-4):
    """Minimize ||A P - P B||_F^2 over doubly stochastic P with Frank-Wolfe steps.

    Adapted from the MATLAB code accompanying Vogelstein et al.
    (github.com/jovo/FastApproximateQAP, relaxed_normAPPB_FW_seeds.m), through the
    Python port in CHFGNN (`third_party_licenses/CHFGNN_LICENSE`, Apache License
    2.0), without seeded vertices. The three stopping values are that port's defaults,
    documented there as the values used for its paper's results.

    Args:
        A: Adjacency matrix of the first graph.
        B: Adjacency matrix of the second graph.
        max_iter: Largest number of Frank-Wolfe iterations.
        objective_tolerance: Stop once the objective falls below this value.
        stall_tolerance: Stop once one iteration changes the objective by less than this.

    Returns:
        (doubly stochastic matrix, number of iterations). Entry (i, j) weights vertex i
        of A against vertex j of B.
    """
    # np.dot keeps the reference implementation's floating-point summation order, which
    # decides ties in the assignment steps; the matmul operator can change it.
    AtA, BBt = np.dot(A.T, A), np.dot(B, B.T)
    n = len(A)

    def objective(P):
        return np.linalg.norm(np.dot(A, P) - np.dot(P, B), ord="fro") ** 2

    P = np.ones((n, n)) / n
    value, change, iterations = objective(P), 1, 0
    while not abs(value) < objective_tolerance and change > stall_tolerance and iterations < max_iter:
        previous = value
        gradient = 2 * (np.dot(AtA, P) - np.dot(np.dot(A.T, P), B)
                        - np.dot(np.dot(A, P), B.T) + np.dot(P, BBt))
        rows, columns = linear_sum_assignment(gradient)
        vertex = np.zeros((n, n))
        vertex[rows, columns] = 1.0
        # Exact line search along P + t (vertex - P) for the quadratic objective.
        C = np.dot(A, P - vertex) + np.dot(vertex - P, B)
        D = np.dot(A, vertex) - np.dot(vertex, B)
        a = np.trace(np.dot(C, C.T))
        b = np.trace(np.dot(C, D.T) + np.dot(D, C.T))
        step = -b / (2 * a)
        P = step * P + (1 - step) * vertex
        value = objective(P)
        change = abs(value - previous)
        iterations += 1
    return P, iterations


def faq_match(A, B, start, max_iter=30):
    """FAQ from the chosen start; returns a permutation matrix.

    Args:
        A: Binary adjacency matrix of the first graph.
        B: Binary adjacency matrix of the second graph.
        start: "uniform" for the barycenter, "convex" for the convex relaxation's
            solution, or "spectral" for the rounded spectral scores.
        max_iter: Largest number of FAQ iterations; 30 is SciPy's default for FAQ.
    """
    n = len(A)
    if start == "uniform":
        initial = np.full((n, n), 1.0 / n)
    elif start == "convex":
        initial, _ = convex_relaxation(A, B)
    elif start == "spectral":
        scores = spectral_scores(normalize_adjacency(A), normalize_adjacency(B))
        initial = np.eye(n)[linear_sum_assignment(-scores)[1]]
    else:
        raise ValueError(f"Unknown FAQ start {start!r}; use one of {FAQ_STARTS}.")
    result = quadratic_assignment(A, B, method="faq", options=dict(
        maximize=True, P0=initial, maxiter=max_iter, rng=np.random.default_rng(0)))
    return permutation_matrix(result.col_ind)


def grampa_match(A, B, eta=0.01):
    """GRAMPA correspondence scores rounded with the Hungarian algorithm.

    Adapted from the authors' code (`third_party_licenses/GRAMPA_LICENSE`, MIT License).

    Args:
        A: Adjacency matrix of the first graph.
        B: Adjacency matrix of the second graph.
        eta: Regularization; smaller values weight nearly equal eigenvalues more. 0.01
            is the value the comparison was first run with; it was not tuned here.
    """
    values_a, U = np.linalg.eigh(A)
    values_b, V = np.linalg.eigh(B)
    values_a, values_b = values_a / max(abs(values_a)), values_b / max(abs(values_b))
    weights = 1.0 / ((values_a[:, None] - values_b[None]) ** 2 + eta ** 2)
    scores = U @ (weights * np.outer(U.sum(0), V.sum(0))) @ V.T
    return permutation_matrix(linear_sum_assignment(-scores)[1])
