"""Double-bracket flow matching: target path, generator, sampler, objective and registration."""
import contextlib
import io
from tempfile import TemporaryDirectory
import unittest

import numpy as np

try:
    import torch
except ImportError:
    torch = None
else:
    import networkx as nx

    from graph_matching.benchmarks.methods import METHOD_NAMES, REFERENCE_MODELS, REFERENCE_TRAINING_SETTINGS
    from graph_matching.data.graphs import has_unique_correspondence, normalize_adjacency
    from graph_matching.data.pairs import make_case
    from graph_matching.identity import _fingerprint
    from graph_matching.models.double_bracket_flow_matching import (
        DoubleBracketFlow, DoubleBracketFlowMatching, geodesic_target, make_flow_matching_loss,
    )
    from graph_matching.models.flows import cayley_step
    from graph_matching.models.spectral_two_start_flow import opposite_start
    from graph_matching.solvers.spectral import isospectral_scores
    from graph_matching.training.losses import two_start_loss
    from graph_matching.training.trainer import fit

# Fingerprint of the model and its objective. A change starts unfinished training runs of
# the model again and marks its stored results as out of date.
DOUBLE_BRACKET_FLOW_MATCHING_IDENTITY = "823c8eb33e4015bedb98fa12bc1cc6258bc59ba90d3cbd1a25813cd259c6f28a"


def record(graph, name):
    raw = nx.to_numpy_array(graph, nodelist=range(graph.number_of_nodes()), dtype=np.float32)
    return dict(n=len(raw), adj=normalize_adjacency(raw), raw=raw,
                unique=has_unique_correspondence(raw), family="test", name=name, graph_id=name)


def batch_of(cases):
    return {key: torch.as_tensor(np.stack([case[key] for case in cases]), dtype=torch.float32)
            for key in ("A", "B", "T0", "P", "unique")}


def cases_in_both_components(graph_record):
    """Two pairs of one graph: T0 in the component of the planted permutation, and not."""
    found = {}
    for seed in range(40):
        case = make_case(graph_record, np.random.default_rng(seed), case_id=f"pair{seed}")
        found.setdefault(np.linalg.det(case["T0"]) * np.linalg.det(case["P"]) > 0, case)
        if len(found) == 2:
            return [found[True], found[False]]
    raise AssertionError("No pair in each component.")


def without_correction(flow):
    """Zero the last layer of the correction network, so the generator is the double bracket."""
    with torch.no_grad():
        flow.flow.weights[-1].zero_()
        flow.flow.biases[-1].zero_()
    return flow


@unittest.skipIf(torch is None, "PyTorch is required for double-bracket flow matching")
class TargetPath(unittest.TestCase):
    def test_the_geodesic_ends_at_the_planted_permutation_from_either_component(self):
        batch = batch_of(cases_in_both_components(record(nx.gnp_random_graph(12, 0.4, seed=3), "gnp")))
        Q0, target = geodesic_target(batch["T0"], batch["P"])
        torch.testing.assert_close(Q0[0], batch["T0"][0])
        torch.testing.assert_close(Q0[1], opposite_start(batch["T0"][1]))
        torch.testing.assert_close(target, -target.transpose(-2, -1))
        torch.testing.assert_close(Q0 @ torch.linalg.matrix_exp(target), batch["P"], rtol=0, atol=1e-4)


@unittest.skipIf(torch is None, "PyTorch is required for double-bracket flow matching")
class Generator(unittest.TestCase):
    def setUp(self):
        self.batch = batch_of(cases_in_both_components(record(nx.gnp_random_graph(12, 0.4, seed=3), "gnp")))
        self.spectral = isospectral_scores(self.batch["A"], self.batch["B"])

    def test_without_a_correction_it_is_the_double_bracket_times_the_gain_of_the_step(self):
        A, B, T0, P = (self.batch[key] for key in ("A", "B", "T0", "P"))
        flow = without_correction(DoubleBracketFlow(steps=5, seed=0, width=4, depth=1))
        with torch.no_grad():
            flow.gain[3] = 2.0
        rotated = T0.transpose(-2, -1) @ A @ T0
        bracket = rotated @ B - B @ rotated
        with torch.no_grad():
            torch.testing.assert_close(flow.generator(A, B, T0, 0, self.spectral), bracket / 2,
                                       rtol=0, atol=1e-5)
            torch.testing.assert_close(flow.generator(A, B, T0, 3, self.spectral), bracket,
                                       rtol=0, atol=1e-5)
            # The planted permutation maps A onto B, so the double bracket vanishes there.
            at_planted = flow.generator(A, B, P, 0, self.spectral)
        self.assertLess(at_planted.abs().max(), 1e-5)

    def test_each_pair_reads_the_gain_and_the_time_of_its_own_step(self):
        A, B, T0 = (self.batch[key] for key in ("A", "B", "T0"))
        flow = DoubleBracketFlow(steps=5, seed=0, width=4, depth=1)
        with torch.no_grad():
            flow.gain.copy_(torch.arange(1.0, 6.0))
            # The last layer starts near zero; a visible correction makes the step fraction count.
            flow.flow.weights[-1].mul_(50)
            together = flow.generator(A, B, T0, torch.tensor([1, 4]), self.spectral)
            for pair, step in enumerate((1, 4)):
                alone = flow.generator(A[pair:pair + 1], B[pair:pair + 1], T0[pair:pair + 1], step,
                                       self.spectral[pair:pair + 1])
                torch.testing.assert_close(together[pair:pair + 1], alone, rtol=0, atol=1e-5)
            self.assertGreater((together[0] - flow.generator(A, B, T0, 4, self.spectral)[0]).abs().max(),
                               1e-3)


@unittest.skipIf(torch is None, "PyTorch is required for double-bracket flow matching")
class Sampler(unittest.TestCase):
    def setUp(self):
        self.cases = cases_in_both_components(record(nx.gnp_random_graph(12, 0.4, seed=3), "gnp"))
        self.batch = batch_of(self.cases)

    def test_steps_along_the_target_generator_reach_the_planted_permutation(self):
        # The sampler's step size and the objective's path time agree: following the
        # generator the objective regresses on lands on the permutation it aims at.
        A, B, T0, P = (self.batch[key] for key in ("A", "B", "T0", "P"))
        Q0, target = geodesic_target(T0, P)
        flow = DoubleBracketFlow(steps=45, seed=0, width=4, depth=1)
        flow.proposal = lambda A, B, theta, step, spectral: theta @ target
        with torch.no_grad():
            final = flow(A, B, Q0, isospectral_scores(A, B))
        torch.testing.assert_close(final, P, rtol=0, atol=5e-3)

    def test_step_k_uses_the_gain_and_the_step_fraction_of_step_k(self):
        A, B, T0 = (self.batch[key] for key in ("A", "B", "T0"))
        spectral = isospectral_scores(A, B)
        flow = DoubleBracketFlow(steps=4, seed=0, width=4, depth=1)
        with torch.no_grad():
            flow.gain.copy_(torch.tensor([0.5, 1.0, 2.0, 4.0]))
            # The last layer starts near zero; a visible correction makes the step fraction count.
            flow.flow.weights[-1].mul_(50)
            theta = T0
            for k in range(4):
                proposal = flow.gain[k] * (A @ theta @ B) + flow.flow(A, B, theta, (k + 1) / 4, spectral)
                theta = cayley_step(theta, proposal / 4)
            torch.testing.assert_close(flow(A, B, T0, spectral), theta, rtol=0, atol=1e-5)

    def test_evaluation_runs_the_flow_from_both_starts_and_decodes_a_permutation(self):
        A, B, T0 = (self.batch[key] for key in ("A", "B", "T0"))
        model = DoubleBracketFlowMatching(steps=6, seed=0, width=4, depth=1).eval()
        with torch.no_grad():
            output = model(A, B, T0)
            spectral = isospectral_scores(A, B)
            torch.testing.assert_close(output["scores"], model.single(A, B, T0, spectral),
                                       rtol=0, atol=1e-5)
            torch.testing.assert_close(output["opposite_scores"],
                                       model.single(A, B, opposite_start(T0), spectral),
                                       rtol=0, atol=1e-5)
        identity = torch.eye(A.shape[-1]).expand_as(A)
        for key in ("scores", "opposite_scores"):
            torch.testing.assert_close(output[key].transpose(-2, -1) @ output[key], identity,
                                       rtol=0, atol=1e-4)
        self.assertTrue((torch.linalg.det(output["scores"])
                         * torch.linalg.det(output["opposite_scores"]) < 0).all())
        case = self.cases[0]
        permutation = model.decode(case, {key: value[0].numpy() for key, value in output.items()})
        self.assertEqual(sorted(permutation.argmax(axis=1)), list(range(case["n"])))


@unittest.skipIf(torch is None, "PyTorch is required for double-bracket flow matching")
class Objective(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.model = DoubleBracketFlowMatching(steps=9, seed=0, width=4, depth=1).train()
        self.loss_fn = make_flow_matching_loss(self.model)

    def test_training_states_lie_on_the_geodesic_and_the_target_generator_has_no_loss(self):
        batch = batch_of(cases_in_both_components(record(nx.gnp_random_graph(12, 0.4, seed=3), "gnp")))
        _, target = geodesic_target(batch["T0"], batch["P"])
        states = []

        def target_proposal(A, B, theta, step, spectral):
            states.append((theta, step.reshape(-1)))
            return theta @ target

        self.model.single.proposal = target_proposal
        loss, metrics = self.loss_fn(self.model(batch["A"], batch["B"], batch["T0"]), batch, 0.5)
        self.assertLess(loss.item(), 1e-10)
        self.assertGreater(metrics["target_generator_norm"].item(), 0.1)
        (theta, step), = states
        # From its step, each state reaches the planted permutation in the remaining path time.
        remaining = (1 - step / self.model.single.steps)[:, None, None]
        torch.testing.assert_close(theta @ torch.linalg.matrix_exp(remaining * target), batch["P"],
                                   rtol=0, atol=1e-4)

    def test_a_symmetric_pair_trains_the_network_and_the_gains(self):
        cycle = record(nx.cycle_graph(8), "cycle")
        self.assertFalse(cycle["unique"])
        batch = batch_of([make_case(cycle, np.random.default_rng(k)) for k in range(4)])
        loss, metrics = self.loss_fn(self.model(batch["A"], batch["B"], batch["T0"]), batch, 0.5)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(loss.item(), 0.1)
        self.assertEqual(metrics["flow_matching"].item(), loss.item())
        flow = self.model.single
        self.assertGreater(flow.gain.grad.abs().sum(), 0)
        for weight in flow.flow.weights:
            self.assertGreater(weight.grad.abs().sum(), 0)

    def test_evaluation_outputs_are_measured_with_the_two_start_loss(self):
        batch = batch_of(cases_in_both_components(record(nx.gnp_random_graph(12, 0.4, seed=3), "gnp")))
        self.model.eval()
        with torch.no_grad():
            output = self.model(batch["A"], batch["B"], batch["T0"])
            loss, metrics = self.loss_fn(output, batch, 0.5)
            expected, _ = two_start_loss(output, batch, 0.5)
        self.assertEqual(loss.item(), expected.item())
        self.assertIn("terminal_supervision", metrics)

    def test_fit_trains_with_the_objective_and_validates_with_the_decoder(self):
        class PlantedDecoder(DoubleBracketFlowMatching):
            """Decodes every pair to its planted permutation, whatever the scores."""

            def decode(self, case, output):
                return case["P"]

        graph = record(nx.gnp_random_graph(10, 0.4, seed=1), "gnp10")
        validation = [make_case(graph, np.random.default_rng(k), case_id=f"validation{k}")
                      for k in range(4)]
        model = PlantedDecoder(steps=2, width=4, depth=1, seed=0)
        with TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
            trained = fit(model, make_flow_matching_loss(model), {10: [graph]}, validation,
                          device="cpu", output_dir=folder, updates=2, validate_every=1,
                          checkpoint_every=1, log_every=1, batch_max=2)
        self.assertEqual(trained["updates"], 2)
        self.assertIn("flow_matching", trained["history"])
        # Rounding the untrained scores matches none of these pairs.
        self.assertEqual(trained["best_validation"], 1.0)


@unittest.skipIf(torch is None, "PyTorch is required for double-bracket flow matching")
class Registration(unittest.TestCase):
    def test_the_reference_model_is_the_spectral_network_with_one_gain_per_step(self):
        reference = REFERENCE_MODELS["double_bracket_flow_matching"]
        model = reference.build(seed=0)
        self.assertIsInstance(model, DoubleBracketFlowMatching)
        self.assertEqual(model.single.steps, 45)
        # The 16,225 weights of the spectral two-start learned flow and 45 gains.
        self.assertEqual(sum(p.numel() for p in model.parameters()), 16_225 + 45)
        self.assertTrue(reference.flow)
        self.assertTrue(reference.noise_benchmarks)
        self.assertEqual(reference.training, REFERENCE_TRAINING_SETTINGS)
        self.assertIn("double_bracket_flow_matching", METHOD_NAMES)

    def test_training_identity_of_the_model_is_unchanged(self):
        model = DoubleBracketFlowMatching(seed=0)
        identity = _fingerprint(model, make_flow_matching_loss(model), portable=True)
        self.assertEqual(identity, DOUBLE_BRACKET_FLOW_MATCHING_IDENTITY)


if __name__ == "__main__":
    unittest.main()
