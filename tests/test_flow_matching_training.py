"""Bounded integration checks for the real checkpoint-to-checkpoint workflow.

These tests keep the saved 16,225-parameter models and all 45 rollout steps.
Only the data (four-vertex synthetic graphs) and update count are reduced.
They do not evaluate the reference test split or claim research results.
"""

import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    import networkx as nx
    import numpy as np

    from isospectral_flow_matching.assets import ReferenceData, load_baseline
    from isospectral_flow_matching.training import (
        ExperimentConfig, FlowMatchingStage, flow_matching_loss, run_paired_loss,
    )


REPO = Path(__file__).resolve().parents[1]


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@unittest.skipIf(torch is None, "PyTorch is required for flow matching tests")
class FlowMatchingTraining(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory(prefix="model_a_training_test_")
        cls.root = Path(cls.temporary.name)
        cls.old_threads = torch.get_num_threads()
        cls.old_deterministic = torch.are_deterministic_algorithms_enabled()
        cls.old_warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
        cls.old_cudnn_deterministic = torch.backends.cudnn.deterministic
        cls.old_cudnn_benchmark = torch.backends.cudnn.benchmark
        cls.old_tf32 = torch.backends.cuda.matmul.allow_tf32
        cls.old_cudnn_tf32 = torch.backends.cudnn.allow_tf32
        cls.old_matmul_precision = torch.get_float32_matmul_precision()
        torch.set_num_threads(1)
        cls.bundles = {
            loss: load_baseline(loss, REPO, cls.root / "inputs", "cpu")
            for loss in ("sr", "sre")
        }
        cls.data = {loss: cls.synthetic_data(bundle) for loss, bundle in cls.bundles.items()}

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.old_threads)
        torch.use_deterministic_algorithms(cls.old_deterministic, warn_only=cls.old_warn_only)
        torch.backends.cudnn.deterministic = cls.old_cudnn_deterministic
        torch.backends.cudnn.benchmark = cls.old_cudnn_benchmark
        torch.set_float32_matmul_precision(cls.old_matmul_precision)
        torch.backends.cuda.matmul.allow_tf32 = cls.old_tf32
        torch.backends.cudnn.allow_tf32 = cls.old_cudnn_tf32
        cls.temporary.cleanup()

    @classmethod
    def synthetic_data(cls, bundle):
        legacy = bundle.module

        def record(graph, name, split):
            raw = nx.to_numpy_array(graph, dtype=np.float32)
            return legacy._graph_record(raw, "synthetic", name, split)

        # Path reversal has even parity; a star has odd automorphisms.
        # The two validation graph identities are absent from training.
        train = {4: [record(nx.path_graph(4), "path", "train"),
                     record(nx.star_graph(3), "star", "train")]}
        diamond = nx.complete_graph(4)
        diamond.remove_edge(0, 1)
        validation_records = [record(nx.cycle_graph(4), "cycle", "validation"),
                              record(diamond, "diamond", "validation")]
        rng = np.random.default_rng(3401)
        cases = [legacy.make_case(r, rng, case_id=f"synthetic-validation-{i}")
                 for i, r in enumerate(validation_records)]
        if bundle.loss_name == "sre":
            train, cases = legacy.prepare_sign_orbit_metadata(
                train, cases, cls.root / "synthetic_symmetry.json")
        return ReferenceData(
            train_pools=train, validation_cases=cases,
            dataset_id="bounded-synthetic-n4",
            provenance={"dataset_id": "bounded-synthetic-n4", "training_graphs": 2,
                        "validation_pairs": 2, "exposed_splits": ["train", "validation"]},
            dataset_path=cls.root / "synthetic_in_memory_only",
        )

    def assert_nested_equal(self, left, right):
        if isinstance(left, torch.Tensor):
            self.assertIsInstance(right, torch.Tensor)
            self.assertEqual(left.dtype, right.dtype)
            self.assertEqual(left.shape, right.shape)
            self.assertTrue(torch.equal(left, right))
        elif isinstance(left, dict):
            self.assertEqual(set(left), set(right))
            for key in left:
                self.assert_nested_equal(left[key], right[key])
        elif isinstance(left, (tuple, list)):
            self.assertEqual(type(left), type(right))
            self.assertEqual(len(left), len(right))
            for a, b in zip(left, right):
                self.assert_nested_equal(a, b)
        else:
            self.assertEqual(left, right)

    def test_fm_uses_one_network_call_with_finite_gradients_and_paired_sampling(self):
        for loss_name, bundle in self.bundles.items():
            with self.subTest(loss=loss_name):
                model = copy.deepcopy(bundle.model).train()
                self.assertEqual(sum(p.numel() for p in model.parameters()), 16225)
                self.assertTrue(all(p.requires_grad for p in model.parameters()))
                records = self.data[loss_name].train_pools[4]
                fm_rng, control_rng = np.random.default_rng(17), np.random.default_rng(17)
                arrays = bundle.module.sample_training_batch(records, 2, fm_rng)
                control_arrays = bundle.module.sample_training_batch(records, 2, control_rng)
                for key in arrays:
                    np.testing.assert_array_equal(arrays[key], control_arrays[key])
                batch = {key: torch.as_tensor(value) for key, value in arrays.items()}
                single = model.single if hasattr(model, "single") else model
                calls = {"correction": 0, "rollout": 0}

                def correction_hook(_module, _args, _output):
                    calls["correction"] += 1

                def rollout_hook(_module, _args, _output):
                    calls["rollout"] += 1

                correction_handle = single.flow.register_forward_hook(correction_hook)
                rollout_handle = single.register_forward_hook(rollout_hook)
                try:
                    adapter = FlowMatchingStage(model, bundle.module.spectral_matching_scores)
                    output = adapter(batch["A"], batch["B"], batch["T0"], return_path=False)
                    objective, metrics = flow_matching_loss(output, batch, 0.5)
                    self.assertEqual(calls, {"correction": 1, "rollout": 0})
                    self.assertEqual(objective.ndim, 0)
                    self.assertTrue(torch.isfinite(objective).item())
                    self.assertGreater(objective.item(), 0)
                    self.assertTrue(all(torch.isfinite(value).item() for value in metrics.values()))
                    objective.backward()
                finally:
                    correction_handle.remove()
                    rollout_handle.remove()
                gradients = [p.grad for p in model.parameters()]
                self.assertTrue(all(g is not None and torch.isfinite(g).all().item()
                                    for g in gradients))
                self.assertGreater(sum(g.abs().sum().item() for g in gradients), 0)
                # FM's torch draws must not advance the independent sampler.
                next_fm = bundle.module.sample_training_batch(records, 2, fm_rng)
                next_control = bundle.module.sample_training_batch(records, 2, control_rng)
                for key in next_fm:
                    np.testing.assert_array_equal(next_fm[key], next_control[key])

    def test_real_weights_resume_exactly_and_stage_two_uses_latest(self):
        config = ExperimentConfig(
            fm_updates=2, terminal_updates=2, validate_every=2,
            checkpoint_every=1, log_every=2, batch_max=2,
            batch_elements=32, evaluation_batch_size=2,
        )
        for loss_name, bundle in self.bundles.items():
            with self.subTest(loss=loss_name):
                protected = [bundle.asset_root / name for name in
                             ("best.pt", "completed.ipynb", "definitions.py")]
                protected_hashes = {str(p): file_hash(p) for p in protected}
                original_state = copy.deepcopy(bundle.model.state_dict())
                paused = run_paired_loss(bundle, self.data[loss_name], self.root / "resumed",
                                         config, stop_after=1, allow_cpu_smoke=True)
                self.assertEqual(paused["status"], "paused")
                self.assertEqual(paused["arm"], "flow_matching")
                self.assertEqual(paused["stages"][0]["updates"], 1)
                self.assertFalse((Path(paused["root"]) / "flow_matching" / "stage2").exists())
                resumed = run_paired_loss(bundle, self.data[loss_name], self.root / "resumed",
                                          config, allow_cpu_smoke=True)
                complete = run_paired_loss(bundle, self.data[loss_name], self.root / "complete",
                                           config, allow_cpu_smoke=True)
                self.assertEqual(resumed["status"], "completed")
                self.assertEqual(resumed["experiment_id"], complete["experiment_id"])
                self.assertFalse(resumed["test_split_used"])
                self.assert_nested_equal(bundle.model.state_dict(), original_state)
                self.assertEqual(protected_hashes, {str(p): file_hash(p) for p in protected})
                self.assertEqual(resumed["results"]["frozen_baseline"]["correct"], 2)

                for arm in ("flow_matching", "terminal_control"):
                    with self.subTest(loss=loss_name, arm=arm):
                        resumed_stages = resumed["results"][arm]["stages"]
                        full_stages = complete["results"][arm]["stages"]
                        loaded = []
                        for index, (stage, other) in enumerate(zip(resumed_stages, full_stages)):
                            self.assertEqual(stage["updates"], 2)
                            self.assertEqual(stage["parameters"], 16225)
                            saved = torch.load(stage["latest_checkpoint"], weights_only=True)
                            uninterrupted = torch.load(other["latest_checkpoint"], weights_only=True)
                            for key in ("model", "best_model", "optimizer", "sampling_rng", "random_states"):
                                self.assert_nested_equal(saved[key], uninterrupted[key])
                            self.assertEqual(saved["step"], 2)
                            self.assertEqual(saved["settings"]["seed"], config.seed + index)
                            self.assertTrue(all(torch.isfinite(tensor).all().item()
                                                for tensor in saved["model"].values()))
                            self.assertTrue(saved["optimizer"]["state"])
                            for state in saved["optimizer"]["state"].values():
                                self.assertEqual(state["step"].item(), 2)
                            loaded.append(saved)
                        self.assertEqual(resumed_stages[0]["handoff"], "latest")
                        stage_one = loaded[0]
                        first_latest = {key.removeprefix("base."): value
                                        for key, value in stage_one["model"].items()}
                        first_best = {key.removeprefix("base."): value
                                      for key, value in stage_one["best_model"].items()}
                        self.assertEqual(set(first_latest), set(original_state))
                        # These tiny symmetric validation graphs are solved at
                        # initialization. Best remains update zero, so loading
                        # best instead of latest would erase real stage-1 work.
                        self.assertEqual(stage_one["best_step"], 0)
                        self.assert_nested_equal(first_best, original_state)
                        self.assertTrue(any(not torch.equal(first_latest[key], first_best[key])
                                            for key in first_latest))
                        self.assertEqual(loaded[1]["best_step"], 0)
                        self.assert_nested_equal(loaded[1]["best_model"], first_latest)
                        self.assertEqual(resumed["results"][arm]["model_sha256"],
                                         complete["results"][arm]["model_sha256"])
                        stage_protocol = json.loads((Path(resumed["root"]) / "protocol.json").read_text())
                        self.assertFalse(stage_protocol["test_split_used"])

                # Both interventions consume the same graph batches in each
                # stage even though FM also samples times from torch's RNG.
                for index in (0, 1):
                    checkpoints = [torch.load(resumed["results"][arm]["stages"][index]["latest_checkpoint"],
                                              weights_only=True)
                                   for arm in ("flow_matching", "terminal_control")]
                    self.assert_nested_equal(checkpoints[0]["sampling_rng"], checkpoints[1]["sampling_rng"])
                    left = [(row["n"], row["batch_size"]) for row in checkpoints[0]["history"]]
                    right = [(row["n"], row["batch_size"]) for row in checkpoints[1]["history"]]
                    self.assertEqual(left, right)


if __name__ == "__main__":
    unittest.main()
