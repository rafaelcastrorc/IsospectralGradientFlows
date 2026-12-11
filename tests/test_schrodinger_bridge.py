"""The Schrödinger bridge: port of the model notebook, sampler, decoder, negatives and objective."""
import math
from pathlib import Path
import unittest

import numpy as np

try:
    import torch
except ImportError:
    torch = None
else:
    import networkx as nx
    from scipy.optimize import linear_sum_assignment
    import torch.nn.functional as F
    from torch import nn

    from graph_matching.benchmarks.methods import (
        METHOD_NAMES, REFERENCE_MODELS, REFERENCE_VARIANTS, baseline_evaluations,
    )
    from graph_matching.data.graphs import canonical_graph_id, normalize_adjacency
    from graph_matching.data.negatives import (
        is_tree, negative_graph, negative_pairs, prufer_sequence, prufer_to_tree,
    )
    from graph_matching.data.pairs import haar_orthogonal, make_case
    from graph_matching.data.permutations import (
        permutation_matrix, round_scores, verify_permutation,
    )
    from graph_matching.identity import _fingerprint
    from graph_matching.models.schrodinger_bridge import (
        SchrodingerBridge, make_bridge_loss, pair_generator, run_bridge, so_log,
    )
    from graph_matching.solvers.quadratic_assignment import faq_refine, faq_start

NOTEBOOK_CELLS = Path(__file__).resolve().parent / "data" / "schrodinger_bridge_notebook_cells.txt"
# Portable fingerprint of the bridge and its objective. A training run resumes only while
# its model and loss fingerprints are unchanged; a change means earlier runs start over.
SCHRODINGER_BRIDGE_IDENTITY = "f47da54fa215a1c873cac78e68c78fc26ee9b8cb044d621ca8528f58fe96f04a"


def graph(seed, n=10, p=0.4):
    return nx.to_numpy_array(nx.gnp_random_graph(n, p, seed=seed), nodelist=range(n),
                             dtype=np.float32)


def relabeled(raw, seed, case_id="pair"):
    rng = np.random.default_rng(seed)
    record = dict(raw=raw, adj=normalize_adjacency(raw), n=len(raw), family="test", name=case_id,
                  graph_id=case_id, unique=False)
    return make_case(record, rng, case_id=case_id)


def notebook_namespace():
    """The notebook's settings, O(n) tools, network and sampler, executed from its text."""
    text = NOTEBOOK_CELLS.read_text(encoding="utf-8")
    namespace = dict(math=math, np=np, torch=torch, nn=nn, F=F,
                     linear_sum_assignment=linear_sum_assignment, DEVICE=torch.device("cpu"))
    exec(compile(text, str(NOTEBOOK_CELLS), "exec"), namespace)
    return namespace


@unittest.skipIf(torch is None, "PyTorch is required for the Schrödinger bridge")
class Port(unittest.TestCase):
    def test_the_sampler_reproduces_the_notebook(self):
        notebook = notebook_namespace()
        model = SchrodingerBridge(seed=3, steps=6).eval()
        original = notebook["GroupBridgeNet"]()
        original.load_state_dict(model.network.state_dict())
        original.eval()
        for n, seed in ((8, 0), (12, 1)):
            with self.subTest(n=n):
                case = relabeled(graph(seed, n), seed)
                A, B = (torch.as_tensor(case[key])[None] for key in ("A_raw", "B_raw"))
                T0 = torch.as_tensor(case["T0"], dtype=torch.float32)
                # The notebook draws from the global generator; the port from the pair's own.
                torch.manual_seed(pair_generator(T0).initial_seed())
                Q, gate, _ = notebook["run_bridge"](original, A, B, n_steps=6)
                output = model(case["A"], case["B"], T0)
                torch.testing.assert_close(output["scores"], (Q * Q)[0], atol=1e-5, rtol=0)
                torch.testing.assert_close(torch.sigmoid(output["gate"]), gate[0], atol=1e-5, rtol=0)

    def test_the_objective_reproduces_the_notebook_on_isomorphic_pairs(self):
        notebook = notebook_namespace()
        model = SchrodingerBridge(seed=0).train()
        original = notebook["GroupBridgeNet"]()
        original.load_state_dict(model.network.state_dict())
        cases = [relabeled(graph(seed), seed) for seed in range(4)]
        batch = {key: torch.as_tensor(np.stack([case[key] for case in cases]), dtype=torch.float32)
                 for key in ("A", "B", "T0", "P", "unique")}
        A, B = (torch.as_tensor(np.stack([case[key] for case in cases])) for key in ("A_raw", "B_raw"))
        # Every pair stays isomorphic, so both draw t, Q0 and the bridge noise alike.
        loss_fn = make_bridge_loss(model, isomorphic_fraction=1.0)
        torch.manual_seed(5)
        torch.rand(len(cases)), torch.rand(len(cases))   # negative_pairs draws these first
        expected, _, _ = notebook["loss_fn"](original, A, B, batch["P"], batch["P"], torch.ones(4))
        torch.manual_seed(5)
        loss, metrics = loss_fn(model(batch["A"], batch["B"], batch["T0"]), batch, 0.5)
        torch.testing.assert_close(loss, expected, atol=1e-5, rtol=1e-5)
        self.assertEqual(float(metrics["training_isomorphic_fraction"]), 1.0)


def rotations(b, n, seed):
    """Haar-random rotations (det +1) in float64."""
    generator = torch.Generator().manual_seed(seed)
    Q, R = torch.linalg.qr(torch.randn(b, n, n, generator=generator, dtype=torch.float64))
    Q = Q * torch.sign(torch.diagonal(R, dim1=1, dim2=2))[:, None, :]
    Q[torch.linalg.det(Q) < 0, :, 0] *= -1
    return Q


@unittest.skipIf(torch is None, "PyTorch is required for the Schrödinger bridge")
class Logarithm(unittest.TestCase):
    def test_it_matches_the_eigendecomposition_of_the_notebook(self):
        notebook_log = notebook_namespace()["so_log"]
        for n in (2, 3, 10, 33, 64):
            with self.subTest(n=n):
                R = rotations(4, n, seed=n)
                torch.testing.assert_close(so_log(R), notebook_log(R), atol=1e-10, rtol=0)
                R = R.float()
                torch.testing.assert_close(so_log(R), notebook_log(R), atol=1e-5, rtol=0)

    def test_it_inverts_the_exponential_near_zero_and_near_pi(self):
        angles = [0.0, 1e-9, 1e-4, 0.5, 2.0, math.pi - 1e-6]
        n = 2 * len(angles) + 1
        K = torch.zeros(n, n, dtype=torch.float64)
        for k, angle in enumerate(angles):
            K[2 * k + 1, 2 * k], K[2 * k, 2 * k + 1] = angle, -angle
        U = rotations(1, n, seed=0)[0]
        K = U @ K @ U.T
        log = so_log(torch.linalg.matrix_exp(K)[None])[0]
        torch.testing.assert_close(log, K, atol=1e-8, rtol=0)
        torch.testing.assert_close(log, -log.T)

    def test_a_half_turn_gives_a_finite_logarithm(self):
        # At an eigenvalue -1 the logarithm is not unique; the plane of the half turn is left out.
        R = torch.diag(torch.tensor([-1.0, -1.0, 1.0], dtype=torch.float64))[None]
        torch.testing.assert_close(so_log(R), torch.zeros_like(R))


@unittest.skipIf(torch is None, "PyTorch is required for the Schrödinger bridge")
class Sampler(unittest.TestCase):
    def setUp(self):
        self.model = SchrodingerBridge(seed=0, steps=3).eval()
        self.cases = [relabeled(graph(seed), seed, f"p{seed}") for seed in range(3)]

    def scores(self, cases, T0=None):
        stack = {key: torch.as_tensor(np.stack([case[key] for case in cases]), dtype=torch.float32)
                 for key in ("A", "B", "T0")}
        return self.model(stack["A"], stack["B"], stack["T0"] if T0 is None else T0)["scores"]

    def test_a_pair_gives_the_same_result_alone_in_a_batch_and_again(self):
        batch = self.scores(self.cases)
        torch.testing.assert_close(batch, self.scores(self.cases))
        for k, case in enumerate(self.cases):
            torch.testing.assert_close(self.scores([case])[0], batch[k], atol=1e-5, rtol=0)

    def test_a_new_start_is_a_new_try(self):
        case = self.cases[0]
        other = torch.as_tensor(haar_orthogonal(10, np.random.default_rng(9)), dtype=torch.float32)
        self.assertFalse(torch.allclose(self.scores([case]), self.scores([case], other[None])))

    def test_the_bridge_ends_at_an_orthogonal_matrix(self):
        case = self.cases[0]
        A, B = (torch.as_tensor(case[key])[None] for key in ("A_raw", "B_raw"))
        Q, _ = run_bridge(self.model.network, A, B, [torch.Generator().manual_seed(0)], n_steps=3)
        torch.testing.assert_close(Q[0] @ Q[0].T, torch.eye(10), atol=1e-4, rtol=0)


@unittest.skipIf(torch is None, "PyTorch is required for the Schrödinger bridge")
class Decoder(unittest.TestCase):
    def setUp(self):
        raw = graph(3)
        order = np.random.default_rng(4).permutation(10)
        self.A, self.B, self.P = raw[np.ix_(order, order)], raw, permutation_matrix(order)
        wrong = order.copy()
        wrong[[0, 1]] = wrong[[1, 0]]
        # Scores whose Hungarian rounding swaps two vertices.
        self.scores = 0.45 * self.P + 0.55 * permutation_matrix(wrong)

    def test_the_faq_start_is_doubly_stochastic(self):
        start = faq_start(self.scores)
        np.testing.assert_allclose(start.sum(0), 1, atol=1e-12)
        np.testing.assert_allclose(start.sum(1), 1, atol=1e-12)
        self.assertGreater(start.min(), 0)

    def test_faq_refinement_repairs_a_wrong_rounding(self):
        self.assertFalse(verify_permutation(self.A, self.B, round_scores(self.scores)))
        self.assertTrue(verify_permutation(self.A, self.B, faq_refine(self.A, self.B, self.scores)))

    def test_each_variant_decodes_with_its_own_rule(self):
        case = dict(A_raw=self.A, B_raw=self.B)
        output = {"scores": self.scores, "gate": np.float32(0)}
        hungarian, refined = SchrodingerBridge(seed=0), SchrodingerBridge(seed=0, faq=True)
        self.assertEqual((hungarian.recovery_label, refined.recovery_label),
                         ("bridge_hungarian", "bridge_faq"))
        np.testing.assert_array_equal(hungarian.decode(case, output), round_scores(self.scores))
        self.assertTrue(verify_permutation(self.A, self.B, refined.decode(case, output)))
        self.assertIsNone(hungarian.decode(case, {"scores": np.full((10, 10), np.nan)}))


@unittest.skipIf(torch is None, "PyTorch is required for the Schrödinger bridge")
class Negatives(unittest.TestCase):
    def test_every_negative_is_certified_non_isomorphic(self):
        torch.manual_seed(0)
        graphs = [graph(seed) for seed in range(6)]
        for k, B in enumerate(graphs):
            for hard in (True, False):
                with self.subTest(graph=k, hard=hard):
                    negative = negative_graph(B, graphs[:k] + graphs[k + 1:], hard)
                    self.assertNotEqual(canonical_graph_id(negative), canonical_graph_id(B))
                    if hard:
                        self.assertEqual(sorted(negative.sum(1)), sorted(B.sum(1)))

    def test_a_hard_negative_of_a_tree_is_a_tree_with_its_degrees(self):
        torch.manual_seed(0)
        tree = nx.to_numpy_array(nx.random_labeled_tree(12, seed=2), nodelist=range(12),
                                 dtype=np.float32)
        self.assertTrue(is_tree(tree))
        np.testing.assert_array_equal(prufer_to_tree(prufer_sequence(tree), 12), tree)
        negative = negative_graph(tree, [], hard=True)
        self.assertTrue(is_tree(negative))
        self.assertEqual(sorted(negative.sum(1)), sorted(tree.sum(1)))
        self.assertNotEqual(canonical_graph_id(negative), canonical_graph_id(tree))

    def test_a_graph_with_no_negative_stays_isomorphic(self):
        # A star has no swap and no other tree with its degrees, and the batch has no other graph.
        star = nx.to_numpy_array(nx.star_graph(5), nodelist=range(6), dtype=np.float32)
        self.assertIsNone(negative_graph(star, [], hard=True))
        torch.manual_seed(0)
        B, isomorphic = negative_pairs(torch.as_tensor(star)[None], 0.0, 1.0)
        torch.testing.assert_close(B[0], torch.as_tensor(star))
        self.assertEqual(isomorphic.tolist(), [1.0])

    def test_negative_pairs_mark_the_replaced_graphs(self):
        torch.manual_seed(1)
        graphs = torch.as_tensor(np.stack([graph(seed) for seed in range(8)]))
        B, isomorphic = negative_pairs(graphs, 0.5, 0.8)
        for k in range(8):
            same = canonical_graph_id(B[k].numpy()) == canonical_graph_id(graphs[k].numpy())
            self.assertEqual(same, bool(isomorphic[k]))
        self.assertTrue(0 < isomorphic.sum() < 8)


@unittest.skipIf(torch is None, "PyTorch is required for the Schrödinger bridge")
class Registration(unittest.TestCase):
    def test_the_objective_trains_the_network_and_the_gate(self):
        model = SchrodingerBridge(seed=0).train()
        cases = [relabeled(graph(seed), seed) for seed in range(6)]
        batch = {key: torch.as_tensor(np.stack([case[key] for case in cases]), dtype=torch.float32)
                 for key in ("A", "B", "T0", "P", "unique")}
        torch.manual_seed(0)
        loss, metrics = make_bridge_loss(model)(model(batch["A"], batch["B"], batch["T0"]), batch, 0.5)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(all(p.grad is not None for p in model.network.gate.parameters()))
        self.assertLess(float(metrics["training_isomorphic_fraction"]), 1)
        # An evaluation output measures the gate alone.
        model.eval()
        output = model(batch["A"], batch["B"], batch["T0"])
        loss, metrics = make_bridge_loss(model)(output, batch, 0.5)
        self.assertEqual(set(metrics), {"gate_bce"})

    def test_the_variants_share_the_weights_and_have_their_own_methods(self):
        reference = REFERENCE_MODELS["schrodinger_bridge"]
        names = {f"schrodinger_bridge_{suffix}" for suffix in reference.variants}
        self.assertEqual(names, {name for name, model in REFERENCE_VARIANTS.items()
                                 if model == "schrodinger_bridge"})
        self.assertLessEqual(names, set(METHOD_NAMES))
        models = {"schrodinger_bridge": reference.build(seed=0).eval(),
                  **{f"schrodinger_bridge_{suffix}": reference.build(seed=0, **options).eval()
                     for suffix, options in reference.variants.items()}}
        self.assertEqual({model.steps for model in models.values()}, {1, 50})
        evaluations = baseline_evaluations(models, [], device="cpu", seed=0, anchor_states=32,
                                           settings={})
        identities = [evaluation.identity["model"] for evaluation in evaluations]
        self.assertEqual(len(set(identities)), 4)
        # The noise benchmarks run the bridge and its variants; the starting-matrix benchmark
        # leaves them out.
        flow = REFERENCE_MODELS["learned_flow_with_recovery"].build(seed=0).eval()
        for starts, expected in ((None, [*models, "learned_flow_with_recovery"]),
                                 (3, ["learned_flow_with_recovery"])):
            with self.subTest(starts=starts):
                kept = baseline_evaluations({**models, "learned_flow_with_recovery": flow}, [],
                                            device="cpu", seed=0, anchor_states=32, settings={},
                                            starts=starts, noise=True)
                self.assertEqual([evaluation.name for evaluation in kept], expected)

    def test_training_identity_of_the_bridge_is_unchanged(self):
        model = SchrodingerBridge(seed=0)
        identity = _fingerprint(model, make_bridge_loss(model), portable=True)
        self.assertEqual(identity, SCHRODINGER_BRIDGE_IDENTITY)


if __name__ == "__main__":
    unittest.main()
