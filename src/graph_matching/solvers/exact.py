"""Exact isomorphism solvers. They return a verified permutation, or None when the graphs
are not isomorphic."""
import numpy as np
import pynauty

from ..data.graphs import _nauty_graph, validate_adjacency
from ..data.permutations import permutation_matrix, verify_permutation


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


def bliss_match(A, B):
    """Bliss canonical search through igraph; returns a verified permutation or None.

    None means the graphs are not isomorphic. A mapping that bliss reports but that
    fails verification raises an error instead of counting as a failed match.
    """
    import igraph

    if np.shape(A) != np.shape(B):
        return None
    A, B = validate_adjacency(A, require_edge=False), validate_adjacency(B, require_edge=False)
    graphs = [igraph.Graph(n=len(A), edges=list(zip(*np.nonzero(np.triu(matrix, 1)))))
              for matrix in (A, B)]
    isomorphic, mapping, _ = graphs[0].isomorphic_bliss(graphs[1], return_mapping_12=True, sh1="fl")
    if not isomorphic:
        return None
    permutation = permutation_matrix(mapping)
    if not verify_permutation(A, B, permutation):
        raise RuntimeError("Bliss reported an isomorphism that fails verification.")
    return permutation
