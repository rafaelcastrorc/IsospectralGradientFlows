"""Spectral alignment: match eigenvectors of A to those of B, then recover a permutation.

The eigenvector signs and bases of repeated eigenvalues are arbitrary. A global
orthogonal alignment of the eigenvector magnitudes gives a first estimate; within
each group of equal eigenvalues a second orthogonal alignment fixes the basis.
The aligned eigenvectors give vertex-correspondence scores.
"""
import numpy as np

from ..graphs import normalize_adjacency
from ..permutations import round_scores


def aligned_spectral_scores(U, V, values_b, threshold):
    """Score vertex correspondences from the eigenvectors of two graphs.

    Args:
        U: Eigenvectors of A as columns, ordered by ascending eigenvalue.
        V: Eigenvectors of B as columns, in the same order.
        values_b: Ascending eigenvalues of B.
        threshold: Largest difference between eigenvalues treated as equal when
            grouping eigenvectors into eigenspaces.

    Returns:
        An n x n matrix whose entry (i, j) scores matching vertex i of A to vertex j of B.
    """
    left, _, right = np.linalg.svd(np.abs(U) @ np.abs(V).T)
    seed = left @ right
    coordinates = U.T @ seed @ V
    W = U.copy()
    start = 0
    while start < len(values_b):
        end = start + 1
        while end < len(values_b) and abs(values_b[end] - values_b[start]) <= threshold:
            end += 1
        left, _, right = np.linalg.svd(coordinates[start:end, start:end])
        W[:, start:end] = U[:, start:end] @ (left @ right)
        start = end
    return W @ V.T


def spectral_match(A, B, tolerance=1e-7):
    """Reference heuristic: eigenvector magnitudes, block alignment, then Hungarian."""
    if np.shape(A) != np.shape(B):
        return None
    A, B = np.asarray(A, dtype=np.float64), np.asarray(B, dtype=np.float64)
    values_a, U = np.linalg.eigh(A)
    values_b, V = np.linalg.eigh(B)
    if not np.allclose(values_a, values_b, rtol=tolerance, atol=tolerance):
        return None
    threshold = tolerance * max(1.0, float(np.max(np.abs(values_b))))
    return round_scores(aligned_spectral_scores(U, V, values_b, threshold))


def normalized_spectral_match(A, B):
    """`spectral_match` on the graphs normalized by their spectral radius.

    The learned models receive normalized graphs; this applies the spectral heuristic
    to the same inputs. Normalization changes the eigenvalue tolerance and the
    grouping of eigenspaces, so the result can differ from `spectral_match` on the
    binary graphs.

    Args:
        A: Binary adjacency matrix of the first graph.
        B: Binary adjacency matrix of the second graph.
    """
    return spectral_match(normalize_adjacency(A), normalize_adjacency(B))


def spectral_scores(A, B, tolerance=1e-5):
    """Spectral correspondence scores without first checking that the spectra agree.

    The spectral score networks and the anchor search start from these scores, so a
    pair whose spectra differ still receives scores.

    Args:
        A: Adjacency matrix of the first graph, usually normalized by its spectral radius.
        B: Adjacency matrix of the second graph, normalized the same way.
        tolerance: Largest absolute difference between eigenvalues of B treated as equal.
    """
    _, U = np.linalg.eigh(np.asarray(A, dtype=np.float64))
    values_b, V = np.linalg.eigh(np.asarray(B, dtype=np.float64))
    return aligned_spectral_scores(U, V, values_b, tolerance)


def spectral_scores_match(A, B):
    """Hungarian on the spectral scores that the spectral score networks start from.

    The scores come from the graphs normalized by their spectral radius. Unlike
    `spectral_match`, this returns an assignment even when the spectra differ.

    Args:
        A: Binary adjacency matrix of the first graph.
        B: Binary adjacency matrix of the second graph.
    """
    return round_scores(spectral_scores(normalize_adjacency(A), normalize_adjacency(B)))


def anchored_spectral_scores(A, B, anchors, marker_weight=0.25):
    """Spectral scores after marking vertex pairs assumed to correspond.

    The k-th anchor (i, j) adds k * marker_weight to diagonal entry i of A and
    diagonal entry j of B, which separates those vertices from the others in both
    spectra.

    Args:
        A: Normalized adjacency matrix of the first graph.
        B: Normalized adjacency matrix of the second graph.
        anchors: Sequence of (vertex of A, vertex of B) pairs, in the order they were chosen.
        marker_weight: Diagonal increment per anchor position. Part of the method, not a
            tuning knob: the anchor-supervised network was trained on scores marked
            with 0.25, so another value changes what its inputs mean.
    """
    marked_a = np.asarray(A, dtype=np.float64).copy()
    marked_b = np.asarray(B, dtype=np.float64).copy()
    for position, (i, j) in enumerate(anchors, 1):
        marked_a[i, i] += marker_weight * position
        marked_b[j, j] += marker_weight * position
    return spectral_scores(marked_a, marked_b)
