"""DGMC, PCA-GM, the anchor flow, the authors' FAQ code, and the untrained two-start decoder."""
import contextlib
import io
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

try:
    import torch
except ImportError:
    torch = None
else:
    import networkx as nx

    from graph_matching.benchmarks.evaluation import evaluate_model
    from graph_matching.benchmarks.methods import REFERENCE_MODELS, evaluate_network_anchor_search
    from graph_matching.data.graphs import has_unique_correspondence, normalize_adjacency
    from graph_matching.data.pairs import make_case
    from graph_matching.data.permutations import verify_permutation
    from graph_matching.models.anchor_flow import AnchorFlow, anchored_start
    from graph_matching.models.dgmc import DeepGraphMatchingConsensus
    from graph_matching.models.pca_gm import PCAGM
    from graph_matching.models.spectral_scores import SpectralScoreNetwork
    from graph_matching.solvers.anchor_search import spectral_anchor_guess_match
    from graph_matching.solvers.seeded_graph_matching import convex_start, lapjv, sgm_match
    from graph_matching.training.losses import (
        dgmc_loss, make_anchor_flow_loss, permutation_loss, reference_flow_loss,
    )
    from graph_matching.training.weight_rounds import load_round, train_round


def pair(graph, seed, case_id="pair"):
    raw = nx.to_numpy_array(graph, nodelist=range(graph.number_of_nodes()), dtype=np.float32)
    record = dict(n=len(raw), adj=normalize_adjacency(raw), raw=raw,
                  unique=has_unique_correspondence(raw), family="test", name=case_id,
                  graph_id=case_id)
    return make_case(record, np.random.default_rng(seed), case_id=case_id)


def random_pairs(count, n=12):
    return [pair(nx.gnp_random_graph(n, 0.5, seed=k), seed=k, case_id=f"pair {k}")
            for k in range(count)]


def stacked(cases):
    return {key: torch.as_tensor(np.stack([case[key] for case in cases]), dtype=torch.float32)
            for key in ("A", "B", "T0", "P", "unique")}


@unittest.skipIf(torch is None, "PyTorch is required for the matching networks")
class PublishedNetworks(unittest.TestCase):
    def models(self):
        return {"dgmc": DeepGraphMatchingConsensus(seed=0, max_degree=31),
                "pca_gm": PCAGM(seed=0, width=32)}

    def test_relabeling_a_graph_relabels_its_scores(self):
        batch = stacked(random_pairs(3))
        order = torch.randperm(12, generator=torch.Generator().manual_seed(0))
        for name, model in self.models().items():
            with self.subTest(model=name), torch.no_grad():
                model.eval()
                scores = model(batch["A"], batch["B"], batch["T0"])["scores"]
                # B relabeled; DGMC draws its random functions on the vertices of A.
                relabeled = model(batch["A"], batch["B"][:, order][:, :, order], batch["T0"])
                torch.testing.assert_close(relabeled["scores"], scores[:, :, order],
                                           rtol=1e-3, atol=1e-4)

    def test_a_pair_scores_the_same_in_any_batch_and_from_weighted_edges(self):
        batch = stacked(random_pairs(3))
        for name, model in self.models().items():
            with self.subTest(model=name), torch.no_grad():
                model.eval()
                scores = model(batch["A"], batch["B"], batch["T0"])["scores"]
                alone = model(batch["A"][1], (batch["B"][1] != 0).float(), batch["T0"][1])
                torch.testing.assert_close(alone["scores"], scores[1], rtol=1e-3, atol=1e-4)

    def test_scores_are_soft_assignments(self):
        batch = stacked(random_pairs(2))
        with torch.no_grad():
            for name, model in self.models().items():
                with self.subTest(model=name):
                    output = model.eval()(batch["A"], batch["B"], batch["T0"])
                    # DGMC normalizes the rows; PCA-GM's last normalization is of the columns.
                    dim = -1 if name == "dgmc" else -2
                    torch.testing.assert_close(output["scores"].sum(dim), torch.ones(2, 12))

    def test_dgmc_runs_more_consensus_steps_in_evaluation(self):
        batch = stacked(random_pairs(1))
        model = DeepGraphMatchingConsensus(seed=0, training_steps=2, evaluation_steps=5)
        for training, steps in ((True, 2), (False, 5)):
            model.train(training)
            with patch.object(model.correction, "forward",
                              side_effect=model.correction.forward) as correction:
                model(batch["A"], batch["B"], batch["T0"])
            self.assertEqual(correction.call_count, steps)

    def test_losses_ignore_symmetric_graphs_and_prefer_the_planted_match(self):
        batch = stacked(random_pairs(2))
        batch["unique"] = torch.tensor([1.0, 0.0])
        wrong = batch["P"].roll(1, dims=-1)
        for loss_fn in (dgmc_loss, permutation_loss):
            with self.subTest(loss=loss_fn.__name__):
                def loss(scores):
                    soft = 0.9 * scores + 0.1 / 12
                    return float(loss_fn({"scores": soft, "initial_scores": soft}, batch, 0.5)[0])

                self.assertLess(loss(batch["P"]), loss(wrong))
                # Only the first pair counts.
                mixed = torch.stack((batch["P"][0], wrong[1]))
                self.assertAlmostEqual(loss(mixed), loss(batch["P"]), places=6)

    def test_a_round_is_trained_with_the_model_s_own_optimizer(self):
        cases = random_pairs(2)
        pools = {12: [dict(n=12, adj=c["B"], raw=c["B_raw"], unique=c["unique"], family="test",
                           name=c["name"], graph_id=c["graph_id"]) for c in cases]}
        entry = REFERENCE_MODELS["pca_gm"]
        training = {**entry.training, "updates": 2, "batch_max": 2, "validate_every": 1}
        optimizers = []

        def make_optimizer(parameters, lr):
            optimizers.append(entry.make_optimizer(parameters, lr=lr))
            return optimizers[-1]

        with TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
            model = PCAGM(seed=0, width=8)
            path = train_round(
                Path(folder) / "weights/pca_gm", model, permutation_loss, pools, cases,
                training=training, dataset_id="0" * 64, device=torch.device("cpu"),
                run_root=Path(folder) / "runs", seed=0, source="test",
                runtime=SimpleNamespace(name="local"), make_optimizer=make_optimizer)
            load_round(PCAGM(seed=0, width=8), path, dataset_id="0" * 24, device="cpu")
        self.assertIsInstance(optimizers[0], torch.optim.SGD)
        self.assertEqual(optimizers[0].defaults["lr"], 2e-3)
        self.assertTrue(optimizers[0].state)


@unittest.skipIf(torch is None, "PyTorch is required for the anchor flow")
class AnchorFlows(unittest.TestCase):
    def setUp(self):
        self.cases = random_pairs(2)
        self.batch = stacked(self.cases)
        planted = self.batch["P"].argmax(-1)
        # The first pair has two true anchors and the second none.
        self.anchors = [[(i, int(planted[0, i])) for i in (3, 7)], []]

    def path(self, model):
        with torch.no_grad():
            return model.flow_path(self.batch["A"], self.batch["B"], self.batch["T0"], self.anchors)

    def test_anchored_start_is_orthogonal(self):
        start, free = anchored_start(self.cases[0]["T0"], self.anchors[0])
        np.testing.assert_allclose(start @ start.T, np.eye(12), atol=1e-6)
        for i, j in self.anchors[0]:
            self.assertEqual((start[i, j], free[j]), (1.0, 0.0))
        self.assertEqual(free.sum(), 10)
        with self.assertRaisesRegex(ValueError, "repeat"):
            anchored_start(self.cases[0]["T0"], [(0, 1), (2, 1)])

    def test_the_flow_holds_its_anchors_and_stays_orthogonal(self):
        for theta in self.path(AnchorFlow(seed=0)):
            torch.testing.assert_close(theta @ theta.mT, torch.eye(12).expand(2, 12, 12),
                                       rtol=0, atol=1e-5)
            for i, j in self.anchors[0]:
                expected = torch.eye(12)[j]
                torch.testing.assert_close(theta[0, i], expected, rtol=0, atol=1e-6)

    def test_a_released_flow_only_starts_from_its_anchors(self):
        theta = self.path(AnchorFlow(seed=0, hold_anchors=False))[-1]
        i, j = self.anchors[0][0]
        self.assertGreater(float((theta[0, i] - torch.eye(12)[j]).abs().max()), 0.01)

    def test_anchors_of_one_pair_leave_the_others_unchanged(self):
        model = AnchorFlow(seed=0)
        held, unheld = (path[-1][1] for path in (self.path(model), self.path(
            AnchorFlow(seed=0, hold_anchors=False))))
        torch.testing.assert_close(held, unheld)
        with torch.no_grad():
            alone = model.eval()(self.batch["A"][1], self.batch["B"][1], self.batch["T0"][1])
        torch.testing.assert_close(alone["theta"], held, rtol=1e-4, atol=1e-5)

    def test_the_search_scores_the_same_pair_as_the_forward_pass(self):
        model = AnchorFlow(seed=0).eval()
        A, B, T0 = (self.batch[key][:1] for key in ("A", "B", "T0"))
        with torch.no_grad():
            output = model(A, B, T0)
            torch.testing.assert_close(model.anchored_scores(A, B, T0, ()), output["scores"][0])
            torch.testing.assert_close(
                model.anchored_scores(A, B, T0, tuple(self.anchors[0])),
                model.anchored_output(A, B, T0, [self.anchors[0]])["scores"][0])
        rows = evaluate_network_anchor_search(model, self.cases, name="anchor_flow",
                                              anchor_states=8)
        self.assertEqual(set(rows["method"]), {"anchor_flow_anchor_search"})

    def test_the_score_network_is_the_spectral_score_network(self):
        # The comparison with the anchor-supervised score network isolates the flow.
        spectral, flow = SpectralScoreNetwork(seed=0), AnchorFlow(seed=0)
        for name, value in spectral.state_dict().items():
            self.assertTrue(torch.equal(flow.state_dict()[name], value), name)

    def test_training_samples_anchors_and_reaches_both_networks(self):
        model = AnchorFlow(seed=0).train()
        torch.manual_seed(0)
        output = model(self.batch["A"], self.batch["B"], self.batch["T0"])
        loss, metrics = make_anchor_flow_loss(model, unmarked_probability=0.0)(
            output, self.batch, 0.5)
        loss.backward()
        self.assertGreaterEqual(float(metrics["training_anchor_depth"]), 1)
        for name, parameter in model.named_parameters():
            if not name.startswith("recovery.biases"):
                self.assertGreater(float(parameter.grad.abs().sum()), 0, name)

    def test_the_validation_objective_includes_the_path(self):
        model = AnchorFlow(seed=0)
        loss_fn = make_anchor_flow_loss(model)
        rows = evaluate_model(model, self.cases, "cpu", loss_fn=loss_fn, loss_temperature=0.5)
        with torch.no_grad():
            expected, parts = reference_flow_loss(
                model.eval()(self.batch["A"], self.batch["B"], self.batch["T0"]), self.batch, 0.5)
        self.assertAlmostEqual(rows.attrs["objective_loss"], float(expected), places=5)
        self.assertGreater(float(parts["path_reconstruction"]), 0)


@unittest.skipIf(torch is None, "PyTorch is required for the matching methods")
class AuthorsFAQ(unittest.TestCase):
    def test_lapjv_reproduces_the_example_of_its_documentation(self):
        magic = np.array([[17, 24, 1, 8, 15], [23, 5, 7, 14, 16], [4, 6, 13, 20, 22],
                          [10, 12, 19, 21, 3], [11, 18, 25, 2, 9]], dtype=float)
        np.testing.assert_array_equal(lapjv(magic) + 1, [3, 2, 1, 5, 4])

    def test_lapjv_is_optimal_among_many_ties(self):
        from scipy.optimize import linear_sum_assignment
        rng = np.random.default_rng(0)
        for _ in range(200):
            n = int(rng.integers(2, 20))
            cost = rng.integers(0, 5, (n, n)).astype(float)
            columns = lapjv(cost)
            self.assertEqual(sorted(columns), list(range(n)))
            self.assertEqual(cost[np.arange(n), columns].sum(),
                             cost[linear_sum_assignment(cost)].sum())

    def test_the_convex_start_is_doubly_stochastic_and_stops_on_regular_graphs(self):
        case = pair(nx.gnp_random_graph(16, 0.5, seed=0), seed=0)
        P, steps = convex_start(case["A_raw"].astype(float), case["B_raw"].astype(float))
        self.assertGreater(steps, 0)
        np.testing.assert_allclose(P.sum(0), 1)
        np.testing.assert_allclose(P.sum(1), 1)
        # The uniform matrix already solves the relaxation of a regular graph.
        cycle = nx.to_numpy_array(nx.cycle_graph(8))
        self.assertEqual(convex_start(cycle, cycle)[1], 0)

    def test_it_matches_dense_random_graphs(self):
        for seed in range(3):
            case = pair(nx.gnp_random_graph(24, 0.5, seed=seed), seed=seed)
            self.assertTrue(verify_permutation(case["A_raw"], case["B_raw"],
                                               sgm_match(case["A_raw"], case["B_raw"])))


@unittest.skipIf(torch is None, "PyTorch is required for the matching methods")
class UntrainedTwoStartDecoder(unittest.TestCase):
    def test_a_guess_breaks_the_mirror_symmetry_of_a_path(self):
        case = pair(nx.path_graph(9), seed=1)
        found = spectral_anchor_guess_match(case["A_raw"], case["B_raw"], guesses=4)
        self.assertTrue(verify_permutation(case["A_raw"], case["B_raw"], found))

    def test_it_returns_a_permutation_when_the_spectra_differ(self):
        path, star = (nx.to_numpy_array(g) for g in (nx.path_graph(6), nx.star_graph(5)))
        found = spectral_anchor_guess_match(path, star, guesses=4)
        np.testing.assert_array_equal(found.sum(0), np.ones(6))


if __name__ == "__main__":
    unittest.main()
