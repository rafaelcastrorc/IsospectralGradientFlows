"""Checks of the individualizing coset flow that run on a CPU in a few seconds."""
import itertools

import unittest

import networkx as nx
import numpy as np
import torch

from graph_matching.data.pairs import make_case

from graph_matching.models.coset_projected_flow import CosetProjectedFlow
from graph_matching.models.individualizing_coset_flow import IndividualizingCosetFlow, individualization_search


def _latin_square_graph(order):
    """Graph of the cyclic Latin square: cells adjacent when they share a row, a column
    or a symbol. Strongly regular with parameters (order^2, 3 (order - 1), order, 6)."""
    graph = nx.Graph()
    cells = list(itertools.product(range(order), repeat=2))
    graph.add_nodes_from(cells)
    for (r1, c1), (r2, c2) in itertools.combinations(cells, 2):
        if r1 == r2 or c1 == c2 or (r1 + c1) % order == (r2 + c2) % order:
            graph.add_edge((r1, c1), (r2, c2))
    return graph


def _shrikhande():
    """The Shrikhande graph, strongly regular (16, 6, 2, 2) like the 4 x 4 rook's graph."""
    graph = nx.Graph()
    for a, b in itertools.product(range(4), repeat=2):
        for da, db in ((1, 0), (0, 1), (1, 1)):
            graph.add_edge((a, b), ((a + da) % 4, (b + db) % 4))
    return graph


def _record(graph, name):
    """A dataset record of one graph, in the form `make_case` reads."""
    raw = nx.to_numpy_array(graph, dtype=np.float32)
    radius = float(np.abs(np.linalg.eigvalsh(raw)).max())
    return dict(n=len(raw), raw=raw, adj=raw / radius, unique=False, family="test", name=name,
                graph_id=name)


GRAPHS = {
    "petersen": nx.petersen_graph(),
    "paley_29": nx.paley_graph(29).to_undirected(),
    "latin_square_5": _latin_square_graph(5),
    "random_30": nx.gnp_random_graph(30, 0.3, seed=2),
    "complete_12": nx.complete_graph(12),
}


def _relabeled(graph, seed):
    """Binary matrices A and B of one graph and the hidden relabeling, A = B[order][:, order]."""
    B = nx.to_numpy_array(graph, dtype=np.int64)
    order = np.random.default_rng(seed).permutation(len(B))
    return B[np.ix_(order, order)], B, order


class IndividualizingCosetFlowTests(unittest.TestCase):
    def test_search_returns_a_verified_isomorphism(self):
        for name in sorted(GRAPHS):
            A, B, _ = _relabeled(GRAPHS[name], seed=3)
            indices, states = individualization_search(A, B, max_states=4096)
            assert indices is not None and states <= 4096
            assert sorted(indices) == list(range(len(A)))
            assert np.array_equal(B[np.ix_(indices, indices)], A)

    def test_search_rejects_graphs_that_are_not_isomorphic(self):
        # Same parameters and the same spectrum, so neither refinement nor the coset tells
        # them apart before a vertex is individualized.
        rook = nx.to_numpy_array(nx.cartesian_product(nx.complete_graph(4), nx.complete_graph(4)),
                                 dtype=np.int64)
        shrikhande = nx.to_numpy_array(_shrikhande(), dtype=np.int64)
        assert np.allclose(np.linalg.eigvalsh(rook), np.linalg.eigvalsh(shrikhande))
        indices, states = individualization_search(rook, shrikhande, max_states=100_000)
        assert indices is None and states < 100_000

    def test_search_stops_at_its_budget(self):
        A, B, _ = _relabeled(GRAPHS["complete_12"], seed=4)
        # A complete graph needs eleven choices, each right, so three states cannot finish.
        indices, states = individualization_search(A, B, max_states=3)
        assert indices is None and states == 3

    def test_scores_of_the_hidden_relabeling_leave_no_wrong_choice(self):
        A, B, order = _relabeled(GRAPHS["latin_square_5"], seed=5)
        truth = np.zeros(A.shape)
        truth[np.arange(len(order)), order] = 1.0
        unordered = individualization_search(A, B, max_states=4096)[1]
        indices, guided = individualization_search(A, B, truth, max_states=4096)
        assert np.array_equal(indices, order)
        # With every choice right, a state is spent only on each level of the search.
        assert guided <= 4 and guided <= unordered

    def test_model_shares_the_weights_of_the_coset_projected_flow(self):
        assert (IndividualizingCosetFlow(seed=0).state_dict().keys()
                == CosetProjectedFlow(seed=0).state_dict().keys())

    def test_decoder_solves_a_strongly_regular_pair(self):
        for name in ["paley_29", "latin_square_5"]:
            case = make_case(_record(GRAPHS[name], name), np.random.default_rng(6))
            model = IndividualizingCosetFlow(seed=0, steps=5, coset_steps=3).eval()
            with torch.no_grad():
                output = model(torch.as_tensor(case["A"]), torch.as_tensor(case["B"]),
                               torch.as_tensor(case["T0"]))
            P = model.decode(case, {key: value.numpy() for key, value in output.items()})
            assert np.array_equal(P @ case["B_raw"] @ P.T, case["A_raw"])
