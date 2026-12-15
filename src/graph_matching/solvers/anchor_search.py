"""Paired-anchor search: refine vertex colors of both graphs, then branch on anchors.

Color refinement (one-dimensional Weisfeiler-Leman) runs on the disjoint union of
the two graphs, so a vertex of A and a vertex of B share a color only if no number
of refinement rounds distinguishes them. A permutation that matches the graphs maps
each vertex to a vertex of the same color. When a color class contains several
vertices, the search fixes one correspondence in it (an anchor), refines again,
and scores the remaining correspondences with the anchors marked. Every proposed
permutation is verified against the binary graphs; the search never uses the
planted permutation.

Each attempted anchor list counts as one state, including lists that refinement
shows to be impossible. The state budget bounds the work per pair; the search
does not decide isomorphism when the budget runs out. The notebook sets one budget
for every anchor search in a comparison (its `ANCHOR_STATES` setting).
"""
import math

import numpy as np
import torch

from ..data.graphs import normalize_adjacency
from ..data.permutations import best_assignment, permutation_matrix, verify_indices
from .spectral import anchored_spectral_scores, isospectral_scores, spectral_scores

# The search shape of the implementation this module was ported from, which the spectral
# score networks were evaluated with: the two best vertices of B for the first anchor,
# three for the second, and three per anchor below that.
ROOT_CHOICES = 2
FIRST_LEVEL_CHOICES = 3
BRANCH_WIDTH = 3


def joint_color_classes(A, B, anchors=()):
    """Refine vertex colors of both graphs together, starting from distinct anchor colors.

    Args:
        A: Binary adjacency matrix of the first graph.
        B: Binary adjacency matrix of the second graph, with the same number of vertices.
        anchors: (vertex of A, vertex of B) pairs; the k-th pair starts with color k.

    Returns:
        A list of (vertices of A, vertices of B) arrays, one per final color. None when
        a color has different sizes in the two graphs or the anchors repeat a vertex,
        so that no matching permutation extends the anchors.
    """
    n = len(A)
    if (len({i for i, _ in anchors}) != len(anchors)
            or len({j for _, j in anchors}) != len(anchors)):
        return None
    if any(not (0 <= i < n and 0 <= j < n) for i, j in anchors):
        raise ValueError("Anchor vertex outside the graph.")
    neighbors = ([np.flatnonzero(row) for row in A]
                  + [n + np.flatnonzero(row) for row in B])
    colors = np.zeros(2 * n, dtype=int)
    for color, (i, j) in enumerate(anchors, 1):
        colors[i] = colors[n + j] = color
    count = len(set(colors))
    while True:
        signatures = [(int(colors[v]), tuple(sorted(colors[u] for u in adjacent)))
                      for v, adjacent in enumerate(neighbors)]
        vocabulary = {signature: k for k, signature in enumerate(sorted(set(signatures)))}
        colors = np.array([vocabulary[signature] for signature in signatures])
        refined = len(vocabulary)
        if refined == count:
            break
        count = refined
    colors_a, colors_b = colors[:n], colors[n:]
    if not np.array_equal(np.bincount(colors_a, minlength=count),
                          np.bincount(colors_b, minlength=count)):
        return None
    return [(np.flatnonzero(colors_a == c), np.flatnonzero(colors_b == c))
            for c in range(count)]


def assign_within_classes(scores, classes):
    """Hungarian assignment of the highest-scoring correspondences inside each color class.

    Args:
        scores: n x n correspondence scores; higher is better.
        classes: Color classes from `joint_color_classes`, as (vertices of A,
            vertices of B) arrays, or None when no matching permutation exists.

    Returns:
        An index vector mapping each vertex of A into its class in B, or None.
    """
    if classes is None:
        return None
    permutation = np.full(len(scores), -1, dtype=int)
    for rows, columns in classes:
        permutation[rows] = columns[best_assignment(scores[np.ix_(rows, columns)])]
    return permutation


def _smallest_ambiguous_class(classes):
    ambiguous = [(rows, columns) for rows, columns in classes if len(rows) > 1]
    if not ambiguous:
        return None
    return min(ambiguous, key=lambda item: (len(item[0]), int(item[0][0])))


def _ranked_columns(columns, scores, row):
    return columns[np.argsort(-scores[row, columns], kind="stable")]


def search_anchors(A, B, initial_scores, anchored_scores, *, max_states):
    """Depth-first search over anchor lists, scored by `anchored_scores`.

    The first level tries the two best-scoring vertices of B for the first vertex of
    the smallest ambiguous color class, and three choices for the next anchor below
    each. Deeper levels keep three choices per anchor, down to ceil(log2 n) anchors.

    Args:
        A: Binary adjacency matrix of the first graph.
        B: Binary adjacency matrix of the second graph.
        initial_scores: Correspondence scores without anchors; they rank the first anchors.
        anchored_scores: Function from an anchor tuple to an n x n score matrix.
        max_states: Largest number of anchor lists to attempt.

    Returns:
        A verified permutation as an index vector, or None.
    """
    depth_limit = int(math.ceil(math.log2(len(A))))
    states = 0
    attempted = {}

    def attempt(anchors):
        nonlocal states
        if anchors in attempted:
            return attempted[anchors]
        if states >= max_states:
            return None, None, None
        states += 1
        classes = joint_color_classes(A, B, anchors)
        if classes is None:
            result = None, None, None
        else:
            scores = anchored_scores(anchors)
            result = assign_within_classes(scores, classes), classes, scores
        attempted[anchors] = result
        return result

    classes = joint_color_classes(A, B)
    if classes is None:
        return None
    ambiguous = _smallest_ambiguous_class(classes)
    if ambiguous is None:
        return None
    rows, columns = ambiguous
    root = int(rows[0])
    frontier = []
    for root_match in _ranked_columns(columns, initial_scores, root)[:ROOT_CHOICES]:
        first = ((root, int(root_match)),)
        permutation, refined, scores = attempt(first)
        if verify_indices(A, B, permutation):
            return permutation
        if refined is None:
            continue
        child = _smallest_ambiguous_class(refined)
        if child is None:
            continue
        child_rows, child_columns = child
        row = int(child_rows[0])
        for column in _ranked_columns(child_columns, scores, row)[:FIRST_LEVEL_CHOICES]:
            anchors = first + ((row, int(column)),)
            permutation, child_classes, _ = attempt(anchors)
            if verify_indices(A, B, permutation):
                return permutation
            if child_classes is not None:
                frontier.append(anchors)

    def descend(anchors):
        _, refined, scores = attempted[anchors]
        if refined is None or len(anchors) >= depth_limit:
            return None
        ambiguous = _smallest_ambiguous_class(refined)
        if ambiguous is None:
            return None
        rows, columns = ambiguous
        row = int(rows[0])
        for column in _ranked_columns(columns, scores, row)[:BRANCH_WIDTH]:
            if states >= max_states:
                break
            child = anchors + ((row, int(column)),)
            permutation, child_classes, _ = attempt(child)
            if verify_indices(A, B, permutation):
                return permutation
            if child_classes is not None:
                found = descend(child)
                if found is not None:
                    return found
        return None

    for anchors in frontier:
        found = descend(anchors)
        if found is not None:
            return found
        if states >= max_states:
            break
    return None


def anchor_search_permutation(A, B, initial_scores, anchored_scores, *, max_states,
                              spectral_score_matrix=None):
    """Try direct rounding, then color-constrained rounding, then the anchor search.

    Args:
        A: Binary adjacency matrix of the first graph.
        B: Binary adjacency matrix of the second graph.
        initial_scores: Correspondence scores without anchors.
        anchored_scores: Function from an anchor tuple to an n x n score matrix.
        max_states: Largest number of anchor lists the search may attempt.
        spectral_score_matrix: Spectral scores a network refined into `initial_scores`. Their
            rounding is tried when the network's rounding fails. None skips this step.

    Returns:
        A permutation as an index vector: the first verified one found, or the
        rounding of `initial_scores` when none verifies.
    """
    rounded = best_assignment(initial_scores)
    if verify_indices(A, B, rounded):
        return rounded
    if spectral_score_matrix is not None:
        candidate = best_assignment(spectral_score_matrix)
        if verify_indices(A, B, candidate):
            return candidate
    candidate = assign_within_classes(initial_scores, joint_color_classes(A, B))
    if verify_indices(A, B, candidate):
        return candidate
    found = search_anchors(A, B, initial_scores, anchored_scores, max_states=max_states)
    return rounded if found is None else found


def anchor_guess_match(A, B, scores, *, guesses):
    """Hungarian within the joint color classes, then single anchor guesses.

    When the color-constrained rounding of `scores` does not verify, the first vertex of
    the smallest ambiguous class is matched in turn to its `guesses` best-scoring vertices
    of B in that class. Each guess refines the colors with that one anchor and rounds the
    same scores within the refined classes. Unlike `search_anchors`, a guess does not score
    the pair again and does not add a second anchor.

    Args:
        A: Binary adjacency matrix of the first graph.
        B: Binary adjacency matrix of the second graph.
        scores: n x n correspondence scores; higher is better.
        guesses: Largest number of anchors to try.

    Returns:
        (indices, verified): the first permutation that verifies, as an index vector, and
        True; otherwise the color-constrained rounding of `scores`, or its plain rounding
        when no permutation respects the colors, and False.
    """
    classes = joint_color_classes(A, B)
    if classes is None:
        return best_assignment(scores), False
    rounded = assign_within_classes(scores, classes)
    if verify_indices(A, B, rounded):
        return rounded, True
    ambiguous = _smallest_ambiguous_class(classes)
    if ambiguous is not None:
        rows, columns = ambiguous
        vertex = int(rows[0])
        for column in _ranked_columns(columns, scores, vertex)[:guesses]:
            refined = joint_color_classes(A, B, ((vertex, int(column)),))
            candidate = assign_within_classes(scores, refined)
            if verify_indices(A, B, candidate):
                return candidate, True
    return rounded, False


def spectral_anchor_guess_match(A, B, *, guesses):
    """`anchor_guess_match` on the scores the spectral two-start learned flow reads.

    This is that flow's decoder without the flow and without training, so the difference
    between the two methods is what the trained flow adds. One set of scores replaces the
    flow's two, so it makes at most half as many guesses.

    Args:
        A: Binary adjacency matrix of the first graph.
        B: Binary adjacency matrix of the second graph.
        guesses: Largest number of anchors to try.

    Returns:
        A permutation matrix; it fails verification when no guess finds a match.
    """
    a, b = (torch.as_tensor(normalize_adjacency(M), dtype=torch.float64)[None] for M in (A, B))
    indices, _ = anchor_guess_match(A, B, isospectral_scores(a, b)[0].numpy(), guesses=guesses)
    return permutation_matrix(indices)


def spectral_anchor_search_match(A, B, *, max_states):
    """Anchor search scored by the spectral scores of the normalized graphs.

    Args:
        A: Binary adjacency matrix of the first graph.
        B: Binary adjacency matrix of the second graph.
        max_states: Largest number of anchor lists the search may attempt.

    Returns:
        A permutation matrix; it fails verification when the search finds no match.
    """
    a, b = (torch.as_tensor(normalize_adjacency(M), dtype=torch.float64)[None] for M in (A, B))

    def anchored_scores(anchors):
        return anchored_spectral_scores(a, b, [anchors])[0].numpy()

    indices = anchor_search_permutation(A, B, spectral_scores(a, b)[0].numpy(), anchored_scores,
                                        max_states=max_states)
    return permutation_matrix(indices)
