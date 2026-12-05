"""Optional parity checks against Ronghan's pinned, separate source checkout.

Run with RONGHAN_PARITY_SOURCE=/path/to/ronghan-checkout.  The source is
checked before it is used as the oracle; it is never bundled into this package.
These tests use fresh small graphs and do not score any held-out dataset.
"""
import hashlib
import importlib
import io
import json
import os
from pathlib import Path
import sys
import types
import unittest
import zipfile

import networkx as nx
import numpy as np
import pandas as pd
import torch


SOURCE_COMMIT = "87e1be1de749a2235b8cda38ea0edb3c4035da2d"
SOURCE_HASHES = {
    "_reference.py": "0d77020807ce05d7974b660fdcdd462865c4f9cff3061f441a2303ac03bd82da",
    "spectral.py": "2d4c0ddee2ae05a1cbdeaa96dc88a27f8549ec8dea2cca365ef001d1cb1395fa",
    "models.py": "68f2f7b33576436520666006f7c7ca07fea6bae94b20849ed500fab018123da8",
    "matching.py": "2fa1a261348ff931e6545ba5ee753805f45eb44fcdac755b01b9e9fd71c641b5",
    "anchors.py": "d79e2bb025a33ee81aecc2c9c3c2e9df88cef69678ee3058abb7aea733a81c22",
    "solvers.py": "0d00da0816737a51c2c77cb1d2aa9ceebbec1e239f977c1803e63f9012aaaafc",
    "evaluation.py": "714c01e6f04020225d7a248aa58c535929a50fcd8467068e37c70fea7557d586",
}


class RonghanSourceParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        source = os.environ.get("RONGHAN_PARITY_SOURCE")
        if not source:
            raise unittest.SkipTest("Set RONGHAN_PARITY_SOURCE to the pinned Ronghan checkout for source parity.")
        cls.source = Path(source).expanduser().resolve()
        package = cls.source / "src/gi_methods"
        for name, digest in SOURCE_HASHES.items():
            actual = hashlib.sha256((package / name).read_bytes()).hexdigest()
            if actual != digest:
                raise ValueError(f"Parity oracle differs from {SOURCE_COMMIT}: {name}")
        alias = "_ronghan_parity_original"
        original = types.ModuleType(alias)
        original.__path__ = [str(package)]
        original.__package__ = alias
        sys.modules[alias] = original
        cls.old = types.SimpleNamespace(**{
            name: importlib.import_module(f"{alias}.{name}")
            for name in ("_reference", "spectral", "models", "anchors", "matching", "solvers", "evaluation")
        })
        cls.new = types.SimpleNamespace(**{
            name: importlib.import_module(f"gi_methods.{name}")
            for name in ("_reference", "spectral", "models", "anchors", "matching", "solvers", "evaluation")
        })
        torch.set_num_threads(1)
        cls.audit = {
            "source_commit": SOURCE_COMMIT,
            "source_hashes": SOURCE_HASHES,
            "forward_comparisons": 0,
            "marked_score_comparisons": 0,
            "training_loss_gradient_comparisons": 0,
            "parameter_gradient_tensors_compared": 0,
            "checkpoint_models_compared": 0,
            "deep_search_comparisons": 0,
            "report_rows_compared": 0,
            "maximum_absolute_tensor_difference": 0.0,
        }

    @classmethod
    def tearDownClass(cls):
        for name in list(sys.modules):
            if name == "_ronghan_parity_original" or name.startswith("_ronghan_parity_original."):
                del sys.modules[name]

    def assert_tensor_equal(self, left, right):
        self.assertEqual(left.shape, right.shape)
        self.assertEqual(left.dtype, right.dtype)
        torch.testing.assert_close(left, right, rtol=0, atol=0)
        if left.numel():
            difference = float((left.to(torch.float64) - right.to(torch.float64)).abs().max())
            self.audit["maximum_absolute_tensor_difference"] = max(
                self.audit["maximum_absolute_tensor_difference"], difference)

    def assert_state_equal(self, left, right):
        self.assertEqual(list(left.state_dict()), list(right.state_dict()))
        for key, value in left.state_dict().items():
            self.assert_tensor_equal(value, right.state_dict()[key])

    def case(self, graph, seed=13):
        a = nx.to_numpy_array(graph, dtype=np.float32)
        rng = np.random.default_rng(seed)
        q = rng.permutation(len(a))
        b = a[np.ix_(q, q)]
        return dict(
            case_id=f"fresh-{len(a)}-{seed}", graph_id=f"fresh-{len(a)}-{seed}",
            name="fresh", family="fresh", n=len(a), label=True,
            A_raw=a, B_raw=b, A=self.old._reference.normalize_adjacency(a),
            B=self.old._reference.normalize_adjacency(b),
            T0=self.old._reference.haar_orthogonal(len(a), rng),
            P=np.eye(len(a), dtype=np.float32)[np.argsort(q)],
            unique=self.old._reference.has_unique_correspondence(a),
        )

    def batch(self, n):
        graphs = [nx.cycle_graph(n), nx.gnp_random_graph(n, .5, seed=n + 17),
                  nx.path_graph(n), nx.gnp_random_graph(n, .45, seed=n + 34)]
        cases = [self.case(graph, seed=n * 100 + k) for k, graph in enumerate(graphs)]
        return {key: torch.as_tensor(np.stack([case[key] for case in cases]), dtype=torch.float32)
                for key in ("A", "B", "T0", "P", "unique")}

    def test_seeded_models_preserve_batched_and_unbatched_outputs(self):
        for method in ("spectral_nn", "anchor_nn"):
            for seed in (0, 7):
                old, _ = self.old.solvers.make_model(method, seed)
                new, _ = self.new.solvers.make_model(method, seed)
                self.assert_state_equal(old, new)
                old.eval(); new.eval()
                for n in (8, 9):
                    batch = self.batch(n)
                    for single in (False, True):
                        inputs = [batch[k][0] if single else batch[k] for k in ("A", "B", "T0")]
                        with torch.no_grad():
                            expected, actual = old(*inputs), new(*inputs)
                        self.assertEqual(set(expected), set(actual))
                        for key in expected:
                            self.assert_tensor_equal(expected[key], actual[key])
                        self.audit["forward_comparisons"] += 1

    def test_marked_hints_preserve_conditioned_scores_and_order(self):
        case = self.case(nx.cycle_graph(8))
        p = case["P"].argmax(-1)
        inputs = [torch.as_tensor(case[k])[None] for k in ("A", "B", "T0")]
        anchor_lists = [(), ((0, int(p[0])),), ((0, int(p[0])), (2, int(p[2]))),
                        ((2, int(p[2])), (0, int(p[0]))), ((0, int(p[0])), (1, int(p[3])))]
        for method in ("spectral_nn", "anchor_nn"):
            old, _ = self.old.solvers.make_model(method)
            new, _ = self.new.solvers.make_model(method)
            old.eval(); new.eval()
            with torch.no_grad():
                for anchors in anchor_lists:
                    expected_seed = self.old.models.seeds_for_anchors(case["A"], case["B"], anchors)
                    actual_seed = self.new.models.seeds_for_anchors(case["A"], case["B"], anchors)
                    np.testing.assert_array_equal(expected_seed, actual_seed)
                    expected = self.old.models.conditioned_scores(old, *inputs, anchors)
                    actual = self.new.models.conditioned_scores(new, *inputs, anchors)
                    self.assert_tensor_equal(expected, actual)
                    self.audit["marked_score_comparisons"] += 1

    def test_training_losses_and_every_parameter_gradient_are_preserved(self):
        batch = self.batch(8)
        self.assertTrue(batch["unique"].any(), "Include supervised rigid pairs.")
        self.assertTrue((batch["unique"] == 0).any(), "Include symmetric pairs.")
        for method in ("spectral_nn", "anchor_nn"):
            for seed in (0, 7):
                old, old_loss = self.old.solvers.make_model(method, seed)
                new, new_loss = self.new.solvers.make_model(method, seed)
                records = []
                for model, loss_fn in ((old, old_loss), (new, new_loss)):
                    model.train()
                    torch.manual_seed(20261205)
                    output = model(*(batch[k] for k in ("A", "B", "T0")))
                    loss, metrics = loss_fn(output, batch, .2)
                    self.assertTrue(torch.isfinite(loss))
                    loss.backward()
                    gradients = {name: None if parameter.grad is None else parameter.grad.clone()
                                 for name, parameter in model.named_parameters()}
                    records.append((loss.detach(), metrics, gradients))
                expected, actual = records
                self.assert_tensor_equal(expected[0], actual[0])
                self.assertEqual(set(expected[1]), set(actual[1]))
                for key, value in expected[1].items():
                    self.assert_tensor_equal(torch.as_tensor(value), torch.as_tensor(actual[1][key]))
                self.assertEqual(set(expected[2]), set(actual[2]))
                nonzero = 0
                for key, gradient in expected[2].items():
                    other = actual[2][key]
                    if gradient is None:
                        self.assertIsNone(other)
                    else:
                        self.assertTrue(torch.isfinite(gradient).all())
                        self.assert_tensor_equal(gradient, other)
                        nonzero += int(torch.count_nonzero(gradient))
                        self.audit["parameter_gradient_tensors_compared"] += 1
                self.assertGreater(nonzero, 0)
                self.audit["training_loss_gradient_comparisons"] += 1

    def test_original_checkpoint_bytes_load_strictly_and_match_outputs(self):
        with zipfile.ZipFile(self.source / "gi_integrated_assets.zip") as archive:
            manifest = json.loads(archive.read("weights/common20k/manifest.json"))
            for method in ("learned_flow", "score_only", "spectral_nn", "anchor_nn"):
                record = manifest["models"][method]
                payload = archive.read("weights/common20k/" + record["file"])
                self.assertEqual(hashlib.sha256(payload).hexdigest(), record["sha256"])
                saved = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)
                old, _ = self.old.solvers.make_model(method)
                new, _ = self.new.solvers.make_model(method)
                old.load_state_dict(saved["model"], strict=True)
                new.load_state_dict(saved["model"], strict=True)
                old.eval(); new.eval()
                self.assert_state_equal(old, new)
                inputs = [self.batch(8)[key][:2] for key in ("A", "B", "T0")]
                with torch.no_grad():
                    expected, actual = old(*inputs), new(*inputs)
                for key in ("scores", "theta"):
                    if key in expected:
                        self.assert_tensor_equal(expected[key], actual[key])
                self.audit["checkpoint_models_compared"] += 1

    def test_deep_search_preserves_witness_stage_budget_and_full_trace(self):
        cases = [self.case(graph, seed=31 + i) for i, graph in enumerate((
            nx.cycle_graph(8), nx.path_graph(8), nx.hypercube_graph(3),
            nx.frucht_graph(), nx.gnp_random_graph(9, .5, seed=28)))]
        negative = self.case(nx.complete_bipartite_graph(3, 3), seed=55)
        negative.update(B_raw=nx.to_numpy_array(nx.circular_ladder_graph(3), dtype=np.float32),
                        P=None, label=False, unique=False)
        cases.append(negative)
        for method in ("spectral", "spectral_nn", "anchor_nn"):
            neural = method != "spectral"
            old = self.old.solvers.make_model(method)[0].eval() if neural else None
            new = self.new.solvers.make_model(method)[0].eval() if neural else None
            for case in cases:
                for budget in (1, 8, 32):
                    expected = self.old.anchors.deep_solve(case["A_raw"], case["B_raw"], case["T0"], old,
                        self.old._reference.normalize_adjacency, neural=neural, max_states=budget)
                    actual = self.new.anchors.deep_solve(case["A_raw"], case["B_raw"], case["T0"], new,
                        self.new._reference.normalize_adjacency, neural=neural, max_states=budget)
                    if expected[0] is None:
                        self.assertIsNone(actual[0])
                    else:
                        np.testing.assert_array_equal(expected[0], actual[0])
                    self.assertEqual(expected[1], actual[1])
                    self.assertLessEqual(actual[1]["anchor_states"], budget)
                    self.audit["deep_search_comparisons"] += 1
        self.assertGreater(self.audit["deep_search_comparisons"], 0)

    def test_reporting_preserves_existing_quantities(self):
        case = self.case(nx.cycle_graph(8))
        correct = case["P"].argmax(-1)
        wrong = np.arange(8)
        rows_old, rows_new = [], []
        examples = [(case, correct, "ISO"), (case, wrong, "UNKNOWN"),
                    (case, None, "UNKNOWN"), (case, None, "TIMEOUT")]
        negative = self.case(nx.path_graph(8), seed=77)
        negative.update(B_raw=case["A_raw"], P=None, label=False, unique=False)
        examples += [(negative, None, "NONISO"), (negative, None, "UNKNOWN")]
        for i, (original_case, permutation, status) in enumerate(examples):
            example = dict(original_case, case_id=f"report-{i}")
            expected = self.old.evaluation.metrics(example, self.old.solvers.Result(permutation, status, .125, {"anchor_states": i}))
            actual = self.new.evaluation.metrics(example, self.new.solvers.Result(permutation, status, .125, {"anchor_states": i}))
            for key, value in expected.items():
                self.assertEqual(value, actual[key], key)
            rows_old.append(dict(expected, method="same_method"))
            rows_new.append(dict(actual, method="same_method"))
            self.audit["report_rows_compared"] += 1
        expected = self.old.evaluation.summary(rows_old)
        actual = self.new.evaluation.summary(rows_new)
        pd.testing.assert_frame_equal(expected, actual[expected.columns], check_exact=True)


if __name__ == "__main__":
    unittest.main()
