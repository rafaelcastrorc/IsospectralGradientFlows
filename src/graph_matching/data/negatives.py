"""Non-isomorphic graphs for training the Schrödinger bridge's gate.

A negative replaces the graph B of a training pair by a graph on the same vertices that
is not isomorphic to it, checked with nauty certificates, so the planted permutation P of
the pair stays a near-isomorphism. A hard negative keeps B's degrees: one double-edge
swap, or for a tree, the tree of a reshuffled Prüfer sequence. Another negative is a
different graph of the same size from the batch, relabeled. The construction follows
`negative_graph` of the model notebook (`schrodinger_bridge/model/Schrodinger_Bridge_On.ipynb`
on the branch `feature/schrodinger-bridge`); random choices come from torch's global
generator, which `fit` saves and restores.
"""
import numpy as np
import torch

from .graphs import canonical_graph_id


def _choice(count):
    """A uniform index below `count` from torch's global generator."""
    return int(torch.randint(count, ()))


def double_edge_swap(A, tries=300):
    """Degree-preserving rewiring of one edge pair, (a, b), (c, d) -> (a, d), (c, b).

    Args:
        A: Binary adjacency matrix.
        tries: Number of edge pairs to try before giving up.

    Returns:
        The rewired graph, or None when no try gives a valid swap.
    """
    edges = np.argwhere(np.triu(A, 1) > 0)
    if len(edges) < 2:
        return None
    for _ in range(tries):
        first, second = torch.randperm(len(edges))[:2].tolist()
        (a, b), (c, d) = edges[first], edges[second]
        if float(torch.rand(())) < 0.5:
            c, d = d, c
        if len({a, b, c, d}) < 4 or A[a, d] or A[c, b]:
            continue
        swapped = A.copy()
        swapped[a, b] = swapped[b, a] = swapped[c, d] = swapped[d, c] = 0
        swapped[a, d] = swapped[d, a] = swapped[c, b] = swapped[b, c] = 1
        return swapped
    return None


def is_tree(A):
    """Whether the binary graph A is a tree: connected with n - 1 edges."""
    n = len(A)
    if np.count_nonzero(np.triu(A, 1)) != n - 1:
        return False
    seen, frontier = {0}, [0]
    while frontier:
        vertex = frontier.pop()
        for neighbor in np.flatnonzero(A[vertex]).tolist():
            if neighbor not in seen:
                seen.add(neighbor)
                frontier.append(neighbor)
    return len(seen) == n


def prufer_sequence(A):
    """Prüfer sequence of a tree on n >= 2 vertices."""
    degree = A.sum(1).astype(int)
    remaining = A.astype(bool).copy()
    sequence = []
    for _ in range(len(A) - 2):
        leaf = int(np.flatnonzero(degree == 1)[0])
        parent = int(np.flatnonzero(remaining[leaf])[0])
        sequence.append(parent)
        remaining[leaf, parent] = remaining[parent, leaf] = False
        degree[leaf] -= 1
        degree[parent] -= 1
    return np.asarray(sequence, dtype=int)


def prufer_to_tree(sequence, n):
    """The tree on n vertices with this Prüfer sequence."""
    deg = np.ones(n, dtype=int)
    for x in sequence:
        deg[x] += 1
    A = np.zeros((n, n), np.float32)
    for x in sequence:
        leaf = int(np.nonzero(deg == 1)[0][0])
        A[leaf, x] = A[x, leaf] = 1
        deg[leaf] -= 1
        deg[x] -= 1
    u, v = np.nonzero(deg == 1)[0]
    A[u, v] = A[v, u] = 1
    return A


def negative_graph(B, others, hard, attempts=60, hard_attempts=20):
    """A graph on B's vertices that is not isomorphic to B, or None.

    Args:
        B: Binary adjacency matrix of the pair's second graph.
        others: Other binary graphs of the same size, for the negatives that do not keep
            B's degrees.
        hard: Whether to try degree-preserving negatives first.
        attempts: Number of candidates to try.
        hard_attempts: Candidates after which only the other graphs are tried, for graphs
            such as a path or a star, whose degrees allow no other tree or no swap.
    """
    certificate = canonical_graph_id(B)
    tree = is_tree(B)
    for attempt in range(attempts):
        candidate = None
        if hard and attempt < hard_attempts:
            if tree:
                sequence = prufer_sequence(B)
                candidate = prufer_to_tree(sequence[torch.randperm(len(sequence)).numpy()], len(B))
            else:
                candidate = double_edge_swap(B)
        if candidate is None and others:
            other = others[_choice(len(others))]
            order = torch.randperm(len(B)).numpy()
            candidate = other[np.ix_(order, order)]
        if candidate is not None and canonical_graph_id(candidate) != certificate:
            return candidate.astype(np.float32)
    return None


def negative_pairs(B, isomorphic_fraction, hard_fraction):
    """Replace the second graph of some training pairs by a non-isomorphic graph.

    Args:
        B: Binary adjacency matrices of the pairs' second graphs, [batch, n, n].
        isomorphic_fraction: Probability that a pair stays isomorphic.
        hard_fraction: Probability that a negative keeps B's degrees.

    Returns:
        The second graphs, and 1 for each pair that stays isomorphic or 0 for a negative.
        A pair chosen as a negative stays isomorphic when no candidate differs from B.
    """
    graphs = B.detach().cpu().numpy()
    negative = (torch.rand(len(graphs)) >= isomorphic_fraction).tolist()
    hard = (torch.rand(len(graphs)) < hard_fraction).tolist()
    replaced, isomorphic = graphs.copy(), np.ones(len(graphs), dtype=np.float32)
    for k in range(len(graphs)):
        if not negative[k]:
            continue
        others = [graphs[j] for j in range(len(graphs)) if j != k]
        candidate = negative_graph(graphs[k], others, hard[k])
        if candidate is not None:
            replaced[k], isomorphic[k] = candidate, 0
    return (torch.as_tensor(replaced, dtype=B.dtype, device=B.device),
            torch.as_tensor(isomorphic, dtype=B.dtype, device=B.device))
