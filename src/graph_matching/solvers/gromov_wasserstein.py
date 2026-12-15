"""BAPG: Gromov-Wasserstein graph matching with Bregman alternating projected gradients.

Li, Tang, Kong, Liu, Li, So and Blanchet, "A Convergent Single-Loop Algorithm for Relaxation
of Gromov-Wasserstein in Graph Data" (ICLR 2023). The method looks for a transport plan T
between the vertices of A and B, with uniform marginals, that minimizes the square-loss
Gromov-Wasserstein objective sum_ijkl (A_ik - B_jl)^2 T_ij T_kl. Each iteration takes one
multiplicative gradient step and rescales the rows to their marginal, then takes another
step and rescales the columns; the plan therefore satisfies only one marginal at a time.

`bapg_plan` is adapted from `ot.gromov.BAPG_gromov_wasserstein` of the POT library (MIT
License, `third_party_licenses/POT_LICENSE`), for symmetric graphs and the square loss.
`bapg_match` follows the protocol of the CHFGNN repository's BAPG baseline
(`toolbox/bapg.py`, Apache License 2.0, `third_party_licenses/CHFGNN_LICENSE`), which
reproduces the paper's graph-alignment setting: raw binary adjacency matrices, step size
0.1, at most 2,000 iterations, stopping tolerance 1e-6, a Hungarian rounding of the plan,
and one retry with ten times the step size when the plan is not finite. When the retry fails
too, that baseline scores the identity permutation; here the pair gets no permutation.
"""
import numpy as np

from ..data.permutations import best_assignment, permutation_matrix


def bapg_plan(A, B, epsilon=0.1, max_iter=2000, tol=1e-6):
    """Transport plan of BAPG between two symmetric graphs, with the square loss.

    Args:
        A: Symmetric adjacency matrix of the first graph.
        B: Symmetric adjacency matrix of the second graph.
        epsilon: Step size of the Bregman steps (the paper's rho); smaller values can
            overflow the multiplicative update.
        max_iter: Largest number of iterations.
        tol: Stop once the Frobenius norm of the change of the plan over one iteration,
            checked every 10 iterations as in POT, falls below this value.

    Returns:
        (plan, iterations). Entry (i, j) weights vertex i of A against vertex j of B; the
        plan is not finite when the steps overflowed.
    """
    A, B = (np.asarray(M, dtype=np.float64) for M in (A, B))
    if not (np.allclose(A, A.T, atol=1e-10) and np.allclose(B, B.T, atol=1e-10)):
        raise ValueError("BAPG is ported for symmetric graphs only.")
    p, q = np.ones(len(A)) / len(A), np.ones(len(B)) / len(B)
    # The square loss splits as (a - b)^2 = a^2 + b^2 - a * 2b; only the product term
    # depends on the plan, and its gradient for symmetric matrices is -2 A T (2B)^T.
    hA, hB = A, 2 * B

    def gradient(T):
        return 2 * -np.dot(np.dot(hA, T), hB.T)

    T = np.outer(p, q)
    iterations, change = 0, 1e15
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        while change > tol and iterations < max_iter:
            previous = T
            T = T * np.exp(-gradient(T) / epsilon)
            T = (p / np.sum(T, 1)).reshape(-1, 1) * T
            T = T * np.exp(-gradient(T) / epsilon)
            T = (q / np.sum(T, 0)).reshape(1, -1) * T
            if iterations % 10 == 0:
                change = np.linalg.norm(T - previous)
            iterations += 1
    return T, iterations


def bapg_match(A, B, epsilon=0.1, max_iter=2000, tol=1e-6):
    """BAPG plan of two graphs rounded with the Hungarian algorithm.

    Args:
        A: Binary adjacency matrix of the first graph.
        B: Binary adjacency matrix of the second graph.
        epsilon: Step size; a plan that is not finite is computed again with 10 * epsilon.
        max_iter: Largest number of iterations.
        tol: Stopping tolerance on the change of the plan.

    Returns:
        A permutation matrix, or None when the plan is not finite at either step size.
    """
    for step in (epsilon, 10 * epsilon):
        T, _ = bapg_plan(A, B, epsilon=step, max_iter=max_iter, tol=tol)
        if np.isfinite(T).all():
            return permutation_matrix(best_assignment(T))
    return None
