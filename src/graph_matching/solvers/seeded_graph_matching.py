"""Seeded graph matching without seeds, started from the convex relaxation.

A port of the authors' MATLAB code (github.com/jovo/FastApproximateQAP, `code/SGM`, Apache
License 2.0): `relaxed_normAPPB_FW_seeds.m`, written by Marcelo Fiori in 2013 and used in
Lyzinski et al., "Graph Matching: Relax at Your Own Risk", and `SGM.m`, the FAQ iterations
that follow it. The gradient rounding, the stopping rules and the step rules are theirs;
SciPy's FAQ, which the other FAQ methods use, differs in all three.

The rounded gradients have many optimal assignments, and which one the solver returns changes
the result: on the reference validation pairs this port matches 121 of 276 pairs with the
authors' solver, `lapjv.m` (Yi Cao, version 3.0), and 111 with SciPy's. `lapjv` is therefore
ported too.
"""
import numpy as np

from ..data.permutations import permutation_matrix


def _matlab_round(M):
    """Round halves away from zero, as MATLAB does; NumPy rounds them to even."""
    return np.sign(M) * np.floor(np.abs(M) + 0.5)


def lapjv(cost):
    """Jonker-Volgenant assignment with the choices among ties of `lapjv.m`.

    Args:
        cost: Square matrix of integer costs. Integers make the original's optional
            resolution argument irrelevant: two costs are equal or differ by at least 1.

    Returns:
        For each row, its column.
    """
    n = len(cost)
    # The original's stand-in for an excluded entry. It is not larger than every entry when
    # all costs are negative; the port keeps that.
    excluded = cost.max() * n + 1
    prices = np.zeros(n)
    column_of, row_of = np.full(n, -1), np.full(n, -1)
    matches = np.zeros(n, dtype=int)
    # Column reduction.
    for j in range(n - 1, -1, -1):
        i = int(np.argmin(cost[:, j]))
        prices[j] = cost[i, j]
        if not matches[i]:
            column_of[i], row_of[j] = j, i
        elif prices[j] < prices[column_of[i]]:
            row_of[column_of[i]] = -1
            column_of[i], row_of[j] = j, i
        matches[i] += 1
    # Reduction transfer from the rows assigned once.
    free = []
    for i in range(n):
        if not matches[i]:
            free.append(i)
        elif matches[i] == 1:
            reduced = cost[i] - prices
            reduced[column_of[i]] = excluded
            prices[column_of[i]] -= reduced.min()
    # Two rounds of augmenting row reduction.
    for _ in range(2):
        pending, free, k = free, [], 0
        while k < len(pending):
            i = pending[k]
            reduced = cost[i] - prices
            j = int(np.argmin(reduced))
            lowest = reduced[j]
            reduced[j] = excluded
            second = int(np.argmin(reduced))
            gap = reduced[second] - lowest
            displaced = row_of[j]
            if gap > 0:
                prices[j] -= gap
            elif displaced >= 0:
                j, displaced = second, row_of[second]
            column_of[i], row_of[j] = j, i
            if displaced >= 0 and gap > 0:
                pending[k] = displaced
                continue
            if displaced >= 0:
                free.append(displaced)
            k += 1
    # Shortest augmenting path from each row still free.
    for start in free:
        distance = cost[start] - prices
        previous = np.full(n, start)
        # Columns [:low] are scanned, [low:up] wait at the current minimum.
        columns, low, up, end = list(range(n)), 0, 0, -1
        while end < 0:
            if up == low:
                ready = low
                minimum = distance[columns[up]]
                up += 1
                for k in range(up, n):
                    j = columns[k]
                    if distance[j] <= minimum:
                        if distance[j] < minimum:
                            up, minimum = low, distance[j]
                        columns[k], columns[up] = columns[up], j
                        up += 1
                end = next((j for j in columns[low:up] if row_of[j] < 0), -1)
            if end >= 0:
                break
            j = columns[low]
            low += 1
            i = row_of[j]
            reduced = cost[i] - prices
            reduced = reduced - (reduced[j] - minimum)
            positions = np.arange(up, n)
            waiting = np.array(columns[up:], dtype=int)
            closer = reduced[waiting] < distance[waiting]
            positions, waiting = positions[closer], waiting[closer]
            previous[waiting] = i
            distance[waiting] = reduced[waiting]
            tied = distance[waiting] == minimum
            for position, j in zip(positions[tied], waiting[tied].tolist()):
                if row_of[j] < 0:
                    end = j
                    break
                columns[position], columns[up] = columns[up], j
                up += 1
        scanned = columns[:ready]
        prices[scanned] += distance[scanned] - minimum
        i = -1
        while i != start:
            i = previous[end]
            row_of[end] = i
            column_of[i], end = end, column_of[i]
    return column_of


def _assignment_matrix(cost):
    """Permutation matrix of a cheapest assignment."""
    return permutation_matrix(lapjv(cost))


def convex_start(A, B, objective_tolerance=5e-2, stall_tolerance=1e-5):
    """Minimize ||A P - P B||_F^2 over doubly stochastic P (`relaxed_normAPPB_FW_seeds.m`).

    Frank-Wolfe steps with a rounded gradient and an exact line search, which like the
    original's may step beyond the segment.

    Args:
        A: Adjacency matrix of the first graph.
        B: Adjacency matrix of the second graph.
        objective_tolerance: Stop once the objective falls below this value.
        stall_tolerance: Stop once one step changes the objective by no more than this.

    Returns:
        (the matrix P, number of steps).
    """
    n = len(A)
    AtA, BBt = A.T @ A, B @ B.T
    P = np.full((n, n), 1.0 / n)
    value, change, steps = np.linalg.norm(A @ P - P @ B) ** 2, 1.0, 0
    while value >= objective_tolerance and change > stall_tolerance:
        gradient = AtA @ P - A.T @ P @ B - A @ P @ B.T + P @ BBt
        vertex = _assignment_matrix(_matlab_round(gradient))
        C = A @ (P - vertex) + (vertex - P) @ B
        D = A @ vertex - vertex @ B
        curvature = np.sum(C * C)
        if curvature == 0:
            # The objective is constant along the segment. MATLAB divides by zero here.
            break
        step = -np.sum(C * D) / curvature
        P = step * P + (1 - step) * vertex
        previous, value = value, np.linalg.norm(A @ P - P @ B) ** 2
        change = abs(value - previous)
        steps += 1
    return P, steps


def sgm_match(A, B, max_iter=25, step_tolerance=0.99):
    """FAQ iterations from `convex_start`, and their final projection (`SGM.m`).

    Args:
        A: Binary adjacency matrix of the first graph.
        B: Binary adjacency matrix of the second graph.
        max_iter: Largest number of iterations (`patience` in the original).
        step_tolerance: Largest weight on the current matrix in a step (`tol`).

    Returns:
        A permutation matrix.
    """
    A, B = (np.asarray(M, dtype=np.float64) for M in (A, B))
    n = len(A)
    P, _ = convex_start(A, B)
    for _ in range(max_iter):
        y = A.T @ P @ B
        gradient = A @ P @ B.T + y
        gradient = gradient + gradient.min()
        T = _assignment_matrix(-_matlab_round(n * gradient))
        w = A.T @ T @ B
        c, d, e = np.sum(y * P), np.sum(w * P) + np.sum(y * T), np.sum(w * T)
        curvature, slope = c - d + e, d - 2 * e
        # Objective, up to a constant, at weight alpha on P and 1 - alpha on T; 0 at T.
        alpha = -slope / (2 * curvature) if curvature else np.nan
        value = curvature * alpha ** 2 + slope * alpha
        if 0 < alpha < step_tolerance and value > 0 and value > c - e:
            P = alpha * P + (1 - alpha) * T
        elif c < e:
            P = T
        else:
            break
    return _assignment_matrix(-_matlab_round(n * P))
