import unittest

import numpy as np

try:
    import torch
except ImportError:
    torch = None
else:
    import networkx as nx

    from graph_matching.benchmarks.evaluation import evaluate_model
    from graph_matching.benchmarks.methods import METHOD_NAMES, REFERENCE_MODELS, TRAINED_MODELS
    from graph_matching.data.graphs import has_unique_correspondence, normalize_adjacency
    from graph_matching.data.pairs import make_case
    from graph_matching.models.anchor_flow import AnchorFlow, anchored_start
    from graph_matching.models.spectral_scores import SpectralScoreNetwork
    from graph_matching.training.losses import make_anchor_flow_loss, reference_flow_loss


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


@unittest.skipIf(torch is None, "PyTorch is required for the anchor flows")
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

    def test_both_models_are_registered_as_flows_without_anchor_search(self):
        for name, held in (("anchor_flow", True), ("anchor_flow_released", False)):
            with self.subTest(name=name):
                reference = REFERENCE_MODELS[name]
                self.assertTrue(reference.flow)
                self.assertFalse(reference.anchor_search)
                self.assertIs(TRAINED_MODELS[name], reference)
                model = reference.build(seed=0)
                self.assertIsInstance(model, AnchorFlow)
                self.assertEqual((model.steps, model.hold_anchors), (5, held))
                self.assertTrue(METHOD_NAMES[name].startswith("Anchor flow"))
                self.assertNotIn(name + "_anchor_search", METHOD_NAMES)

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

    def test_anchored_scores_match_the_forward_pass(self):
        model = AnchorFlow(seed=0).eval()
        A, B, T0 = (self.batch[key][:1] for key in ("A", "B", "T0"))
        with torch.no_grad():
            output = model(A, B, T0)
            torch.testing.assert_close(model.anchored_scores(A, B, T0, ()), output["scores"][0])
            torch.testing.assert_close(
                model.anchored_scores(A, B, T0, tuple(self.anchors[0])),
                model.anchored_output(A, B, T0, [self.anchors[0]])["scores"][0])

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


if __name__ == "__main__":
    unittest.main()
