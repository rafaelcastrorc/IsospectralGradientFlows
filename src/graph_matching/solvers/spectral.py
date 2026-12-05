"""Spectral alignment heuristic."""
import numpy as np

from ..permutations import round_scores


def spectral_match(A, B, tolerance=1e-7):
    """Reference heuristic: eigenvector magnitudes, block alignment, then Hungarian."""
    if np.shape(A) != np.shape(B):
        return None
    A, B = np.asarray(A, dtype=np.float64), np.asarray(B, dtype=np.float64)
    values_a, U = np.linalg.eigh(A)
    values_b, V = np.linalg.eigh(B)
    if not np.allclose(values_a, values_b, rtol=tolerance, atol=tolerance):
        return None
    left, _, right = np.linalg.svd(np.abs(U) @ np.abs(V).T)
    seed = left @ right
    coordinates = U.T @ seed @ V
    W = U.copy()
    start = 0
    threshold = tolerance * max(1.0, float(np.max(np.abs(values_b))))
    while start < len(B):
        end = start + 1
        while end < len(B) and abs(values_b[end] - values_b[start]) <= threshold:
            end += 1
        left, _, right = np.linalg.svd(coordinates[start:end, start:end])
        W[:, start:end] = U[:, start:end] @ (left @ right)
        start = end
    return round_scores(W @ V.T)
