"""Exact isomorphism solvers that return verified permutations."""
import numpy as np
import pynauty

from ..graphs import _nauty_graph, validate_adjacency
from ..permutations import verify_permutation


def nauty_match(A, B):
    """Use canonical vertex orderings and verify the resulting permutation."""
    if np.shape(A) != np.shape(B):
        return None
    A, B = validate_adjacency(A, require_edge=False), validate_adjacency(B, require_edge=False)
    order_a = np.asarray(pynauty.canon_label(_nauty_graph(A)), dtype=int)
    order_b = np.asarray(pynauty.canon_label(_nauty_graph(B)), dtype=int)
    permutation = np.zeros_like(A, dtype=np.float32)
    permutation[order_a, order_b] = 1
    return permutation if verify_permutation(A, B, permutation) else None
