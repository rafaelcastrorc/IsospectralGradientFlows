"""Individualizing coset flow: the coset-projected flow, with a decoder that breaks the
symmetries the flow cannot, one vertex pair at a time.

The coset-projected flow moves inside S(A, B), the orthogonal matrices that carry B onto
A. On a strongly regular or Latin square graph that set has dimension of order n^2, every
closed-walk count is the same at every vertex, and no step of the flow finds a permutation
in it. What shrinks the set is individualization: fix that vertex i of A maps to vertex j
of B. Color refinement then propagates the choice, and after two to four choices on the
benchmark's graphs every vertex has its own color, which is a permutation to verify.

A choice can be wrong: no isomorphism may map i to j. Then refinement either separates
the two graphs at once, or the search reaches a coloring that verifies as no isomorphism,
and the choice is undone. The search is depth first (`individualization_search`):

1. Refine the colors of both graphs together. If a color has different sizes in the two
   graphs, the choices so far are wrong.
2. If every color is one vertex, the coloring is a permutation; verify it.
3. Otherwise take the smallest color with several vertices, take in it the vertex of A
   whose best score is largest, and try its candidates in B in the order of their scores.

The model's part is step 3. The scores are the entrywise largest of the matrices the flow
returns, so a pair the flow already favors is tried first, and a flow that has found the
isomorphism up to a few vertices costs the search no wrong choice. Without scores the
candidates are tried in index order, which is the comparison `evaluate.py` reports.

The search runs only when the model's own decoder has not verified a permutation, counts
one state per refinement after a choice, and stops at `search_states`. A returned
permutation is always verified against A and B, so the hashing inside the refinement can
cost a state and never a wrong answer.

The weights are those of `CosetProjectedFlow`: the model adds no parameter, and a
checkpoint of one loads into the other.
"""
from functools import partial

import numpy as np

from graph_matching.benchmarks.methods import REFERENCE_TRAINING_SETTINGS, ReferenceModel
from graph_matching.data.permutations import permutation_matrix
from graph_matching.models.flows import _positive_integer

from coset_projected_flow import CosetProjectedFlow, make_coset_flow_loss

# Keys of the model output whose matrices score the candidates of a choice.
_SCORED_OUTPUTS = ("scores", "opposite_scores", "flow_scores", "flow_opposite_scores")
# Seed of the weights that hash a vertex's multiset of neighbor colors.
_HASH_SEED = 20261212


def _color_weights(count):
    """One odd 64-bit weight per color.

    A vertex's hash is the sum of its neighbors' weights modulo 2^64. Two different
    multisets of neighbor colors collide with probability about 2^-63 per comparison.

    Args:
        count: Number of colors to cover.
    """
    rng = np.random.default_rng(_HASH_SEED)
    return rng.integers(1, 2**63 - 1, size=count, dtype=np.int64) | 1


def refine_colors(adjacency, colors, weights):
    """The coarsest stable coloring that refines `colors` (color refinement).

    Color numbers follow the sorted order of (previous color, hash of neighbor colors), so
    two graphs refined from matching colors, or the two halves of a disjoint union, get
    matching color numbers.

    Args:
        adjacency: Binary adjacency matrix as int64, [m, m].
        colors: Starting color of each vertex, int64 in [0, m].
        weights: `_color_weights` covering every color number, at least m + 1 entries.

    Returns:
        The stable color of each vertex, numbered from 0.
    """
    count = len(np.unique(colors))
    while True:
        # int64 sums wrap modulo 2^64, which is the hash.
        hashed = adjacency @ weights[colors]
        _, refined = np.unique(np.stack((colors, hashed), axis=1), axis=0, return_inverse=True)
        refined = refined.reshape(-1)
        refined_count = int(refined.max()) + 1
        if refined_count == count:
            return refined
        colors, count = refined, refined_count


def individualization_search(A, B, scores=None, max_states=256):
    """Search for an isomorphism by individualizing vertex pairs and refining colors.

    Args:
        A: Binary adjacency matrix of the first graph, [n, n].
        B: Binary adjacency matrix of the second graph, [n, n].
        scores: [n, n] array; a larger entry (i, j) means vertex i of A is tried with
            vertex j of B earlier. None tries candidates in index order.
        max_states: Largest number of choices to refine. The refinement of the colors
            before any choice is not counted.

    Returns:
        (indices, states): vertex i of A maps to vertex indices[i] of B, verified as an
        isomorphism, or None when the search ends or the budget runs out without one; and
        the number of choices refined.
    """
    A = (np.asarray(A) != 0).astype(np.int64)
    B = (np.asarray(B) != 0).astype(np.int64)
    n = len(A)
    union = np.zeros((2 * n, 2 * n), dtype=np.int64)
    union[:n, :n], union[n:, n:] = A, B
    weights = _color_weights(2 * n + 2)
    if scores is not None:
        scores = np.where(np.isfinite(scores), scores, -np.inf)
    states = 0

    def descend(colors):
        """The isomorphism below this coloring, or None."""
        nonlocal states
        in_a, in_b = colors[:n], colors[n:]
        size = int(colors.max()) + 1
        count_a = np.bincount(in_a, minlength=size)
        if not np.array_equal(count_a, np.bincount(in_b, minlength=size)):
            return None
        if count_a.max() == 1:
            indices = np.empty(n, dtype=int)
            indices[np.argsort(in_a)] = np.argsort(in_b)
            return indices if np.array_equal(B[np.ix_(indices, indices)], A) else None
        # The smallest color with several vertices has the fewest candidates to try.
        cell = int(np.argmin(np.where(count_a > 1, count_a, n + 1)))
        rows, candidates = np.flatnonzero(in_a == cell), np.flatnonzero(in_b == cell)
        if scores is None:
            vertex = int(rows[0])
        else:
            block = scores[np.ix_(rows, candidates)]
            vertex = int(rows[int(np.argmax(block.max(axis=1)))])
            candidates = candidates[np.argsort(-scores[vertex, candidates], kind="stable")]
        for candidate in candidates:
            if states >= max_states:
                return None
            states += 1
            chosen = colors.copy()
            # One new color shared by the pair individualizes both vertices.
            chosen[vertex] = chosen[n + candidate] = size
            found = descend(refine_colors(union, chosen, weights))
            if found is not None:
                return found
        return None

    return descend(refine_colors(union, np.zeros(2 * n, dtype=np.int64), weights)), states


class IndividualizingCosetFlow(CosetProjectedFlow):
    """`CosetProjectedFlow` whose decoder ends with `individualization_search`.

    The forward pass, the outputs and the parameters are those of `CosetProjectedFlow`.
    """

    recovery_label = "two_starts_coset_color_classes_anchor_guesses_individualization"

    def __init__(self, *, search_states=256, score_candidates=True, **flow_options):
        """Build the model.

        Args:
            search_states: Largest number of choices the search refines for one pair.
            score_candidates: Whether the model's matrices order the candidates of each
                choice. False tries them in index order, which measures the search alone.
            **flow_options: Keyword arguments of `CosetProjectedFlow`.
        """
        super().__init__(**flow_options)
        self.search_states = _positive_integer(search_states, "search_states")
        self.score_candidates = bool(score_candidates)

    def candidate_scores(self, output):
        """Entrywise largest of the model's finite matrices, or None when none is finite.

        Each matrix proposes its own correspondence. The largest entry keeps a pair that
        any start favors, where a mean would cancel two starts that found different
        isomorphisms of a symmetric graph.

        Args:
            output: The model's output for one pair, as NumPy arrays.
        """
        matrices = [output[key] for key in _SCORED_OUTPUTS if np.isfinite(output[key]).all()]
        return np.maximum.reduce(matrices) if matrices else None

    def decode(self, case, output):
        """Permutation of one pair: the flow's decoder, then the individualization search.

        Args:
            case: The pair, with its binary adjacency matrices A_raw and B_raw.
            output: The model's output for this pair, as NumPy arrays.

        Returns:
            A permutation matrix: verified when the flow's decoder or the search finds an
            isomorphism, otherwise the flow decoder's unverified rounding; None when no
            matrix is finite and the search finds nothing.
        """
        indices, verified = self.matched_indices(case, output)
        if not verified:
            scores = self.candidate_scores(output) if self.score_candidates else None
            found, _ = individualization_search(case["A_raw"], case["B_raw"], scores,
                                                max_states=self.search_states)
            indices = found if found is not None else indices
        return None if indices is None else permutation_matrix(indices)


# The settings of `COSET_PROJECTED_FLOW`, whose checkpoints this model loads.
INDIVIDUALIZING_COSET_FLOW = ReferenceModel(
    partial(IndividualizingCosetFlow, steps=45, step_size=0.5, width=32, depth=3,
            anchor_guesses=4, coset_steps=12, coset_width=32, coset_depth=3, search_states=256),
    make_coset_flow_loss, REFERENCE_TRAINING_SETTINGS, flow=True)
