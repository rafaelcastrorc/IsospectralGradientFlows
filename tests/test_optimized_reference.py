"""Preservation and execution-policy checks for the selected spectral flows."""
import ast
import hashlib
import inspect
import json
from pathlib import Path
import unittest

import torch

from gi_methods import _reference as ref
from gi_methods import optimized_flow_reference as opt


def definition_digest(node):
    """Stable for these definitions across Python 3.10+ AST field versions."""
    def stable(value):
        if isinstance(value, ast.AST):
            return [type(value).__name__, [[key, stable(child)]
                    for key, child in ast.iter_fields(value)
                    if not (key == "type_params" and child == [])]]
        if isinstance(value, list):
            return [stable(child) for child in value]
        return value
    return hashlib.sha256(json.dumps(stable(node), separators=(",", ":")).encode()).hexdigest()


class OptimizedReferenceContracts(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        generator = torch.Generator().manual_seed(83)
        raw = torch.triu((torch.rand(2, 6, 6, generator=generator) > 0.5).float(), 1)
        raw = raw + raw.transpose(-2, -1)
        self.a = raw / torch.linalg.eigvalsh(raw.double()).abs().amax(-1).float()[:, None, None]
        p = torch.tensor([3, 0, 5, 1, 4, 2])
        self.b = self.a[:, p][:, :, p]
        self.t = torch.linalg.qr(torch.randn(2, 6, 6, generator=generator)).Q

    def test_definitions_keep_the_completed_source_asts(self):
        nodes = {node.name: node for node in ast.parse(inspect.getsource(opt)).body
                 if isinstance(node, (ast.FunctionDef, ast.ClassDef))}
        for name, digest in opt.PRESERVED_DEFINITION_AST_SHA256.items():
            with self.subTest(definition=name):
                self.assertEqual(definition_digest(nodes[name]), digest)
        for name, digest in opt.SHARED_DEFINITION_AST_SHA256.items():
            with self.subTest(shared=name):
                self.assertIs(getattr(opt, name), getattr(ref, name))
                node = ast.parse(inspect.getsource(getattr(ref, name))).body[0]
                self.assertEqual(definition_digest(node), digest)

    def test_exact_architectures_and_distinct_state_dict_keys(self):
        for name, h, prefix in (("optimized_flow_sr", 0.25, "flow."),
                                ("optimized_flow_sre", 0.5, "single.flow.")):
            with self.subTest(model=name):
                model = opt.make_optimized_model(name)
                self.assertEqual(model.steps, 45)
                self.assertEqual(model.step_size, h)
                self.assertEqual(sum(p.numel() for p in model.parameters()), 16225)
                self.assertTrue(all(key.startswith(prefix) for key in model.state_dict()))
                if name.endswith("sre"):
                    self.assertEqual(model.method, "B")

    def test_bundled_completed_checkpoints_load_without_key_changes(self):
        root = Path(__file__).resolve().parents[1] / "checkpoints" / "optimized40k"
        expected = {
            "optimized_flow_sr": (7000, "236e3c223a5e35208e8a4473469e20f40de0c14fd93bd3d31eb265cd86a4c9c8"),
            "optimized_flow_sre": (29000, "57450553f583b0520e0291be4cba87a57d3089a8ec45e2f7b6625393cd006770"),
        }
        for name, (step, digest) in expected.items():
            with self.subTest(model=name):
                path = root / f"{name}.pt"
                self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), digest)
                saved = torch.load(path, map_location="cpu", weights_only=True)
                self.assertEqual(saved["step"], step)
                opt.make_optimized_model(name).load_state_dict(saved["model"], strict=True)

    def test_native_batching_policy_and_shared_spectral_override(self):
        features = opt.spectral_matching_scores(self.a, self.b)
        for name, expected in (("optimized_flow_sr", [2, 2]),
                               ("optimized_flow_sre", [4])):
            with self.subTest(model=name), torch.inference_mode():
                model = opt.make_optimized_model(name).eval()
                calls = []
                single = model.single if hasattr(model, "single") else model
                hook = single.register_forward_pre_hook(lambda module, args: calls.append(len(args[0])))
                native = opt.optimized_native_outputs(model, self.a, self.b, self.t)
                hook.remove()
                self.assertEqual(calls, expected)
                supplied = opt.optimized_native_outputs(
                    model, self.a, self.b, self.t, spectral_scores=features)
                self.assertEqual(set(native), set(supplied))
                for key in native:
                    self.assertTrue(torch.equal(native[key], supplied[key]), key)
                for scores in (native["scores"], native["opposite_scores"]):
                    torch.testing.assert_close(scores.transpose(-2, -1) @ scores,
                                               torch.eye(6).expand(2, 6, 6), rtol=2e-5, atol=2e-5)
                self.assertTrue(torch.equal(torch.linalg.slogdet(native["scores"]).sign,
                                            torch.linalg.slogdet(self.t).sign))
                self.assertTrue(torch.equal(torch.linalg.slogdet(native["opposite_scores"]).sign,
                                            -torch.linalg.slogdet(self.t).sign))

    def test_override_rejects_gradients_and_wrong_shape(self):
        for name in opt.OPTIMIZED_METHODS:
            model = opt.make_optimized_model(name).eval()
            for invalid in (self.a.clone().requires_grad_(), self.a[0]):
                with self.subTest(model=name, shape=tuple(invalid.shape)):
                    with self.assertRaisesRegex(ValueError, "Precomputed spectral inputs"):
                        opt.optimized_native_outputs(model, self.a, self.b, self.t,
                                                     spectral_scores=invalid)

    def test_inference_does_not_accept_training_targets(self):
        self.assertEqual(list(inspect.signature(opt.optimized_native_outputs).parameters),
                         ["model", "A", "B", "theta0", "spectral_scores"])


if __name__ == "__main__":
    unittest.main()
