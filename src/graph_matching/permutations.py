"""Recover permutations from scores and verify them against the binary graphs."""
import numpy as np
from scipy.optimize import linear_sum_assignment


def best_assignment(scores):
    """Column assigned to each row by the Hungarian assignment maximizing the summed scores."""
    return linear_sum_assignment(-scores)[1]


def round_scores(scores):
    """Hungarian assignment maximizing the sum of selected scores."""
    scores = np.asarray(scores)
    if scores.ndim != 2 or scores.shape[0] != scores.shape[1] or not np.isfinite(scores).all():
        raise ValueError("Scores must be a finite square matrix.")
    rows, columns = linear_sum_assignment(-scores)
    permutation = np.zeros_like(scores, dtype=np.float32)
    permutation[rows, columns] = 1
    return permutation


def _is_index_permutation(indices, n):
    indices = np.asarray(indices)
    return indices.shape == (n,) and np.array_equal(np.sort(indices), np.arange(n))


def permutation_matrix(indices):
    """Matrix P with P @ B @ P.T == B[indices][:, indices]: row i maps vertex i of A to
    vertex indices[i] of B."""
    indices = np.asarray(indices, dtype=int)
    if indices.ndim != 1 or not _is_index_permutation(indices, len(indices)):
        raise ValueError("Expected a permutation of 0, ..., n - 1.")
    return np.eye(len(indices), dtype=np.float32)[indices]


def verify_indices(A, B, indices):
    """`verify_permutation` for a permutation given as an index vector.

    Args:
        A: Binary adjacency matrix of the first graph.
        B: Binary adjacency matrix of the second graph.
        indices: Vertex of B matched to each vertex of A, or None.
    """
    if indices is None or not _is_index_permutation(indices, len(A)):
        return False
    return verify_permutation(A, B, permutation_matrix(indices))


def is_permutation_matrix(P, n):
    """Check that P is an n x n zero-one matrix with one 1 in every row and column."""
    if P is None:
        return False
    P = np.asarray(P)
    return P.shape == (n, n) and bool(np.isin(P, [0, 1]).all() and np.all(P.sum(0) == 1)
                                      and np.all(P.sum(1) == 1))


def verify_permutation(A, B, P):
    """Check a complete one-to-one assignment and exact matching of the raw graphs."""
    if P is None:
        return False
    A, B, P = np.asarray(A), np.asarray(B), np.asarray(P)
    if A.ndim != 2 or A.shape[0] != A.shape[1] or B.shape != A.shape:
        return False
    if not is_permutation_matrix(P, len(A)):
        return False
    return bool(np.array_equal(A, P @ B @ P.T))


def adjacency_mismatches(A, B, P):
    """Count disagreeing unordered vertex pairs after applying P."""
    return int(np.count_nonzero(np.triu(np.asarray(A) != P @ np.asarray(B) @ P.T, 1)))


def sinkhorn_permutation(log_assignment):
    """Harden a Sinkhorn assignment without Hungarian; reject non-bijections."""
    scores = np.asarray(log_assignment)
    if not np.isfinite(scores).all():
        return None
    columns = scores.argmax(axis=1)
    if len(np.unique(columns)) != len(columns):
        return None
    return np.eye(len(columns), dtype=np.float32)[columns]
