"""Spectral matching with backtracking over marked vertices (Klus and Sahai).

Implements Definitions 3.7 and 4.5 and Algorithm 2 of Klus and Sahai, "A spectral
assignment approach for the graph isomorphism problem" (arXiv:1411.0969v3). Each
eigenvalue contributes a cost between vertices: for a simple eigenvalue, the
difference of canonically signed eigenvector entries; for a repeated eigenvalue, the
distance between sorted rows of the eigenspace projector. A zero-cost assignment
is a candidate. The search marks vertex k of A and a vertex of B by adding k to
their diagonal entries, so that their spectra match only for a consistent choice,
and backtracks depth first.
"""
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from ..data.permutations import permutation_matrix, verify_indices

# Absolute tolerance for equal eigenvalues and for a zero assignment cost; the value
# of the paper's experiments (Section 5).
TOLERANCE = 1e-6


# A plain class: the comparison identity fingerprints the solvers and everything they
# reference, and it cannot encode the source-less __new__ of a NamedTuple or the
# __dataclass_params__ of a dataclass.
class SpectralFeatures:
    """Eigenvalues of one symmetric matrix and the vertex features of each eigenspace.

    Attributes:
        values: Ascending eigenvalues.
        eigenspaces: (start, end) index range of each eigenspace in `values`.
        vertex_features: For each eigenspace, one feature row per vertex: the
            canonically signed eigenvector entries of a simple eigenvalue, or the
            sorted rows of the projector onto a repeated eigenvalue's eigenspace.
    """

    def __init__(self, values, eigenspaces, vertex_features):
        self.values = values
        self.eigenspaces = eigenspaces
        self.vertex_features = vertex_features


def canonical_sign(vector, tolerance=TOLERANCE):
    """Choose a sign for a simple eigenvector that does not depend on vertex labels.

    A vector with a nonzero sum is signed to sum positively. Otherwise the sorted
    entries of the vector and of its negation are compared. A vector that equals its
    negation up to reordering uses absolute entries, as the paper allows.

    Args:
        vector: Eigenvector of a simple eigenvalue.
        tolerance: Largest sum or entry difference treated as zero.
    """
    vector = np.asarray(vector, dtype=np.float64)
    total = float(vector.sum())
    if abs(total) > tolerance:
        return vector if total > 0 else -vector
    difference = np.sort(vector) - np.sort(-vector)
    different = np.flatnonzero(np.abs(difference) > tolerance)
    if not len(different):
        return np.abs(vector)
    return vector if difference[different[0]] > 0 else -vector


def spectral_features(matrix, tolerance=TOLERANCE):
    """Eigenvalues and label-independent vertex features of one symmetric matrix.

    Args:
        matrix: Symmetric matrix, possibly with marked diagonal entries.
        tolerance: Largest difference between eigenvalues of one eigenspace.
    """
    values, vectors = np.linalg.eigh(np.asarray(matrix, dtype=np.float64))
    eigenspaces, features = [], []
    start = 0
    while start < len(values):
        end = start + 1
        while end < len(values) and abs(values[end] - values[start]) < tolerance:
            end += 1
        eigenspaces.append((start, end))
        if end - start == 1:
            features.append(canonical_sign(vectors[:, start], tolerance))
        else:
            basis = vectors[:, start:end]
            features.append(np.sort(basis @ basis.T, axis=1))
        start = end
    return SpectralFeatures(values, tuple(eigenspaces), tuple(features))


def assignment_cost(features_a, features_b, tolerance=TOLERANCE):
    """Vertex-to-vertex cost; None when the spectra or eigenspace sizes differ.

    Args:
        features_a: `spectral_features` of the first graph.
        features_b: `spectral_features` of the second graph.
        tolerance: Largest eigenvalue difference treated as equal.

    Returns:
        (cost matrix or None, largest eigenvalue difference).
    """
    gap = float(np.max(np.abs(features_a.values - features_b.values)))
    if gap >= tolerance or features_a.eigenspaces != features_b.eigenspaces:
        return None, gap
    n = len(features_a.values)
    cost = np.zeros((n, n), dtype=np.float64)
    for (start, end), xa, xb in zip(features_a.eigenspaces, features_a.vertex_features,
                                    features_b.vertex_features):
        if end - start == 1:
            cost += np.abs(xa[:, None] - xb[None, :])
        else:
            cost += cdist(xa, xb, metric="euclidean")
    return cost, gap


def klus_sahai_match(A, B, max_states=4096, tolerance=TOLERANCE):
    """Search for a matching permutation; return the first verified one.

    Vertex k of A is marked at depth k; candidate vertices of B are tried in index
    order. A zero-cost assignment is accepted only after exact verification on the
    binary graphs.

    Args:
        A: Binary adjacency matrix of the first graph.
        B: Binary adjacency matrix of the second graph.
        max_states: Largest number of marked vertex pairs to try. A resource bound, not
            part of the paper's algorithm, which searches until it finds a match.
        tolerance: Eigenvalue equality and zero-cost tolerance.

    Returns:
        A permutation matrix. When no verified permutation is found within the budget,
        the assignment of the unmarked graphs (or the identity when their spectra
        differ), which fails verification.
    """
    return permutation_matrix(_klus_sahai_indices(A, B, max_states, tolerance))


def _klus_sahai_indices(A, B, max_states, tolerance):
    A = np.asarray(A, dtype=np.float64)
    B = np.asarray(B, dtype=np.float64)
    if A.shape != B.shape or A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError("Expected same-size square adjacency matrices.")
    if not np.array_equal(A, A.T) or not np.array_equal(B, B.T):
        raise ValueError("Expected symmetric matrices.")
    if max_states < 0:
        raise ValueError("The state budget must be nonnegative.")
    n = len(A)
    marked_a_features = {}
    states = 0

    def features_of_a(depth):
        # Marking A depends only on the depth, not on the chosen vertices of B.
        if depth not in marked_a_features:
            marked = A.copy()
            index = np.arange(depth)
            marked[index, index] += index + 1
            marked_a_features[depth] = spectral_features(marked, tolerance)
        return marked_a_features[depth]

    def compare(marked_b, depth):
        cost, _ = assignment_cost(features_of_a(depth), spectral_features(marked_b, tolerance),
                                  tolerance)
        if cost is None:
            return None, None
        rows, permutation = linear_sum_assignment(cost)
        return permutation, float(cost[rows, permutation].sum())

    initial, value = compare(B, 0)
    incumbent = np.arange(n) if initial is None else initial.copy()
    if verify_indices(A, B, incumbent) or value is None or value >= tolerance:
        return incumbent

    def visit(marked_b, assigned):
        nonlocal states
        depth = len(assigned)
        if depth == n:
            return None
        for j in range(n):
            if j in assigned:
                continue
            if states >= max_states:
                return None
            child = marked_b.copy()
            child[j, j] += depth + 1
            states += 1
            permutation, value = compare(child, depth + 1)
            if permutation is not None and verify_indices(A, B, permutation):
                return permutation
            if value is not None and value < tolerance:
                found = visit(child, assigned + (j,))
                if found is not None:
                    return found
                if states >= max_states:
                    return None
        return None

    found = visit(B, ())
    return incumbent if found is None else found
