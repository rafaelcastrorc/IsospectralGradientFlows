"""Synthetic invariants and evaluation checks. No optimizer or training loop."""
from pathlib import Path
import unittest

import numpy as np
import torch

from graph_matching.benchmarks.evaluation import evaluate_model, evaluate_model_with_recovery
from graph_matching.data.graphs import normalize_adjacency
from graph_matching.data.pairs import make_case
from graph_matching.data.permutations import adjacency_mismatches, is_permutation_matrix
from graph_matching.models.assignment_flow import AssignmentFlow, center
from graph_matching.models.flows import cayley_step
from graph_matching.models.robust_cayley import (
    RobustCayleyFlow, decode_by_disagreement, robust_direction,
)
from graph_matching.models.spectral_two_start_flow import SpectralTwoStartFlow
from graph_matching.solvers.spectral import isospectral_scores, spectral_scores
from graph_matching.training.checkpoints import load_checkpoint
from graph_matching.training.losses import reference_score_loss, two_start_loss


def pair():
    raw = np.zeros((7, 7), dtype=np.float32)
    for i, j in [(0, 1), (0, 2), (2, 3), (0, 4), (4, 5), (5, 6)]:
        raw[i, j] = raw[j, i] = 1
    record = dict(n=7, raw=raw, adj=normalize_adjacency(raw), unique=True,
                  name="tree", graph_id="tree", family="synthetic")
    case = make_case(record, np.random.default_rng(4))
    case["B_clean_raw"] = case["B_raw"].copy()
    case["B_raw"][0, 1] = case["B_raw"][1, 0] = 0
    case["B_raw"][0, 5] = case["B_raw"][5, 0] = 1
    case["B"] = normalize_adjacency(case["B_raw"])
    return case


def tensors():
    case = pair()
    return [torch.as_tensor(case[key], dtype=torch.float64) for key in ("A", "B", "T0")]


class RobustTests(unittest.TestCase):
    def test_strict_checkpoint_and_reference_controls(self):
        path = Path(__file__).parent / "data/spectral_two_start_flow_original.pt"
        model, _ = load_checkpoint(RobustCayleyFlow(steps=2, cutoff=None,
                                                    strict_spectrum=True, original_decoder=True),
                                   path, device="cpu", expected_step=29000)
        baseline = SpectralTwoStartFlow(steps=2)
        baseline.load_state_dict(model.state_dict(), strict=True)
        case = pair()
        args = [case[k] for k in ("A", "B", "T0")]
        with torch.no_grad():
            expected, actual = baseline(*args), model(*args)
        for key in expected:
            torch.testing.assert_close(expected[key], actual[key], rtol=0, atol=0)
        scores = {k: v.numpy() for k, v in actual.items()}
        np.testing.assert_array_equal(model.decode(case, scores), baseline.decode(case, scores))

    def test_unequal_spectra_and_both_components(self):
        A, B, T = tensors()
        self.assertEqual(isospectral_scores(A[None], B[None]).count_nonzero(), 0)
        self.assertGreater(spectral_scores(A[None], B[None]).norm(), 0)
        model = RobustCayleyFlow(steps=3, width=5).double()
        out = model(A, B, T)
        for name, sign in [("scores", 1), ("opposite_scores", -1)]:
            Q = out[name]
            torch.testing.assert_close(Q.T @ Q, torch.eye(7, dtype=Q.dtype))
            torch.testing.assert_close(Q.det(), sign * T.det(), atol=1e-6, rtol=1e-6)

    def test_force_is_negative_half_gradient_and_has_quadratic_limit(self):
        A, B, T = tensors()
        T = torch.linalg.qr(T).Q.requires_grad_()
        delta = 0.12
        residual = A @ T - T @ B
        loss = delta**2 * ((1 + (residual / delta).square()).sqrt() - 1).sum()
        gradient, = torch.autograd.grad(loss, T)
        torch.testing.assert_close(robust_direction(A, B, T, delta), -0.5 * gradient)
        torch.testing.assert_close(cayley_step(T, robust_direction(A, B, T, 1e7)),
                                   cayley_step(T, A @ T @ B))

    def test_decode_uses_no_clean_or_planted_information(self):
        c = pair()
        observed = {k: c[k] for k in ("A_raw", "B_raw")}
        wrong, right = np.eye(7), c["P"]
        def errors(p):
            return adjacency_mismatches(c["A_raw"], c["B_raw"], p)

        self.assertGreater(errors(wrong), errors(right))
        self.assertGreater(errors(right), 0)
        invalid = np.full_like(wrong, np.nan)
        for first in (wrong, invalid):
            output = dict(scores=first, opposite_scores=right)
            np.testing.assert_array_equal(decode_by_disagreement(observed, output), right)
        self.assertIsNone(decode_by_disagreement(observed, dict(scores=invalid, opposite_scores=invalid)))


class AssignmentTests(unittest.TestCase):
    def test_velocity_relabels_with_both_graphs(self):
        A, B, T = tensors()
        model = AssignmentFlow().double()
        left, right = torch.eye(7, dtype=A.dtype).roll(2, 0), torch.eye(7, dtype=A.dtype).flip(0)
        prior = T.square()
        actual = model.velocity(left @ A @ left.T, right @ B @ right.T, left @ T @ right.T,
                                left @ prior @ right.T, 0.5)
        expected = left @ model.velocity(A, B, T, prior, 0.5) @ right.T
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(center(actual), actual)

    def test_offsets_leave_the_assignment_unchanged(self):
        A, B, T = tensors()
        model = AssignmentFlow().double()
        logits = model(A, B, T)["scores"]
        torch.testing.assert_close(center(logits), logits)
        shifted = logits + T[:1, :] + T[:, :1]
        torch.testing.assert_close(center(shifted), logits)
        np.testing.assert_array_equal(model.decode({}, {"scores": shifted.detach().numpy()}),
                                      model.decode({}, {"scores": logits.detach().numpy()}))

    def test_learned_field_changes_trajectory(self):
        model = AssignmentFlow(steps=2).double()
        args = tensors()
        scores = model(*args)["scores"]
        model.learned = False
        self.assertFalse(torch.allclose(scores, model(*args)["scores"]))


class InterfaceTests(unittest.TestCase):
    def test_batched_unbatched_and_gradients(self):
        A, B, T = tensors()
        for cls in (RobustCayleyFlow, AssignmentFlow):
            model = cls(width=5, steps=2).double()
            result = model(torch.stack((A, B)), torch.stack((B, A)), torch.stack((T, T.T)))
            one = model(A, B, T)
            for key, value in result.items():
                torch.testing.assert_close(value[0], one[key])
            gradients = torch.autograd.grad(result["scores"][0, 1, 2], tuple(model.parameters()))
            self.assertTrue(all(g.isfinite().all() for g in gradients))
            self.assertGreater(sum(g.abs().sum().item() for g in gradients), 0)

    def test_evaluation_adapter(self):
        c = pair()
        for cls, objective in [(RobustCayleyFlow, two_start_loss),
                               (AssignmentFlow, reference_score_loss)]:
            model = cls(steps=2, width=5)
            rows = evaluate_model(model, [c], "cpu", name=cls.__name__, batch_size=1,
                                  loss_fn=objective, loss_temperature=0.2)
            report = evaluate_model_with_recovery(model, [c], "cpu", name=cls.__name__)
            self.assertEqual(report["recovery"].tolist(), [model.recovery_label])
            self.assertEqual(report["mismatched_edges"].tolist(), rows["mismatched_edges"].tolist())
            self.assertTrue(np.isfinite(rows.attrs["objective_loss"]))

    def test_empty_graph_and_invalid_options(self):
        z = np.zeros((4, 4), dtype=np.float32)
        for cls in (RobustCayleyFlow, AssignmentFlow):
            model = cls(steps=1)
            with torch.no_grad():
                output = {k: v.numpy() for k, v in model(z, z, np.eye(4)).items()}
            self.assertTrue(is_permutation_matrix(model.decode(dict(A_raw=z, B_raw=z), output), 4))
        with self.assertRaises(ValueError):
            RobustCayleyFlow(cutoff=0)
        with self.assertRaises(ValueError):
            AssignmentFlow(temperature=float("nan"))


class BenchmarkIntegrationTests(unittest.TestCase):
    def test_clean_noise_and_multistart_execute_registered_methods(self):
        from graph_matching.benchmarks.methods import (
            TRIAL_MODELS, TRIAL_NAMES, add_individualizing_decoder, baseline_evaluations,
            evaluate_baselines,
        )

        models = {name: entry.build(seed=0).eval().requires_grad_(False)
                  for name, entry in TRIAL_MODELS.items()}
        add_individualizing_decoder(models, {"coset_projected_flow": {}})
        models["assignment_support"] = AssignmentFlow(learned=False).eval().requires_grad_(False)
        cases = [pair()]
        cases[0]["starts"] = [cases[0]["T0"]]
        starts = {"assignment_flow", "robust_cayley_flow", "quadratic_cayley_flow"}
        noisy = starts | {"proximal_coset_flow", "assignment_support"}
        for noise, count, expected in [(False, None, set(TRIAL_NAMES)), (True, None, noisy),
                                       (True, 2, starts)]:
            with self.subTest(noise=noise, starts=count):
                evaluations = baseline_evaluations(
                    models, ["individualization_only"], device="cpu", seed=0,
                    anchor_states=32, settings={}, noise=noise, starts=count)
                self.assertEqual({e.name for e in evaluations}, expected)
                rows, _ = evaluate_baselines(evaluations, cases)
                self.assertEqual(rows.groupby("method").size().to_dict(),
                                 {name: count or 1 for name in expected})

    def test_short_rounds_train_select_and_reload(self):
        import pickle
        import shutil
        import tempfile
        from types import SimpleNamespace
        import zipfile

        from graph_matching.benchmarks.methods import TRIAL_MODELS
        from graph_matching.data.datasets import FrozenDataset
        from graph_matching.training.weight_rounds import load_round, train_flow_round

        repo = Path(__file__).resolve().parents[1]
        dataset = FrozenDataset.REFERENCE
        with zipfile.ZipFile(repo / "datasets" / f"{dataset.archive}.zip") as archive:
            data = pickle.loads(archive.read(f"gi_experiments/datasets/{dataset}/data.pkl"))
        pools = data["pools"]["train"]
        n = min(pools)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base = Path(dataset) / "spectral_two_start_learned_flow" / "round_1"
            shutil.copytree(repo / "trained_weights" / base, root / base)
            for name, entry in TRIAL_MODELS.items():
                with self.subTest(name=name):
                    short = dict(entry.training, updates=1, validate_every=1, batch_max=2)
                    folder = train_flow_round(
                        name, entry._replace(training=short), root, data["dataset_id"],
                        {n: pools[n][:6]}, data["validation_cases"][:4],
                        noise_root=repo / "datasets" / "noise_pairs", device="cpu",
                        run_root=root / "runs" / name, runtime=SimpleNamespace(name="local"))
                    model, metadata = load_round(entry.build(seed=0), folder,
                                                 dataset_id=dataset, device="cpu")
                    self.assertIn(metadata["best_step"], (0, 1))
                    self.assertFalse(model.training)

    def test_warm_start_preserves_parameters_and_freeze_mask(self):
        from graph_matching.benchmarks.methods import TRAINED_MODELS
        from graph_matching.data.datasets import FrozenDataset
        from graph_matching.training.weight_rounds import warm_start, load_round

        weights = Path(__file__).resolve().parents[1] / "trained_weights"
        for dataset in FrozenDataset:
            for name, entry in TRAINED_MODELS.items():
                with self.subTest(dataset=dataset, name=name):
                    folder = weights / dataset / name
                    model = entry.build(seed=7)
                    mask = [p.requires_grad for p in model.parameters()]
                    parent = warm_start(model, folder, dataset)
                    frozen, meta = load_round(entry.build(seed=0), folder / f"round_{parent['round']}",
                                              dataset_id=dataset, device="cpu")
                    self.assertTrue(model.training)
                    self.assertTrue(any(mask))
                    self.assertEqual(mask, [p.requires_grad for p in model.parameters()])
                    self.assertEqual(parent["sha256"], meta["sha256"])
                    for key, value in model.state_dict().items():
                        self.assertTrue(torch.equal(value, frozen.state_dict()[key]))

    def test_ablation_checkpoints_and_decoders(self):
        from graph_matching.data.datasets import FrozenDataset
        from graph_matching.training.weight_rounds import ablation_models

        weights = Path(__file__).resolve().parents[1] / "trained_weights"
        for dataset in FrozenDataset:
            variants = ablation_models(weights, dataset, "cpu")
            self.assertEqual(len(variants), 20)
            self.assertEqual(variants["assignment_prior"].steps, 0)
            self.assertEqual(variants["assignment_one"].steps, 1)
            self.assertFalse(variants["assignment_support"].learned)
            self.assertTrue(any(not torch.equal(value, variants["proximal_last"].state_dict()[key])
                                for key, value in variants["proximal"].state_dict().items()))
            for name, model in variants.items():
                with self.subTest(dataset=dataset, name=name):
                    self.assertFalse(any(p.requires_grad for p in model.parameters()))
                    self.assertTrue(evaluate_model(model, [pair()], "cpu", name=name).finite_scores.all())
