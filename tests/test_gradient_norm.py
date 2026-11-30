"""Regression tests for the notebook's scoped gradient-norm overflow repair."""

import ast
from contextlib import contextmanager
import json
import math
from pathlib import Path
import unittest
from unittest.mock import patch

try:
    import torch
except ImportError:
    torch = None


def clipping_context():
    notebook = Path(__file__).resolve().parents[1] / "Learned_Isospectral_Flows_Research_Template.ipynb"
    cells = json.loads(notebook.read_text())["cells"]
    for cell in cells:
        source = "".join(cell["source"])
        if "def _overflow_safe_gradient_clipping():" in source:
            tree = ast.parse(source)
            function = next(node for node in tree.body
                            if isinstance(node, ast.FunctionDef)
                            and node.name == "_overflow_safe_gradient_clipping")
            namespace = dict(contextmanager=contextmanager, math=math, torch=torch)
            exec(compile(ast.Module(body=[function], type_ignores=[]), str(notebook), "exec"),
                 namespace)
            return namespace[function.name]
    raise AssertionError("Notebook is missing its gradient clipping repair")


@unittest.skipIf(torch is None, "PyTorch is required for gradient clipping tests")
class GradientNormOverflow(unittest.TestCase):
    def parameter(self, values, dtype=None, device="cpu"):
        grad = torch.tensor(values, dtype=dtype or torch.float32, device=device)
        parameter = torch.nn.Parameter(torch.zeros_like(grad))
        parameter.grad = grad
        return parameter

    def test_finite_norm_overflow(self):
        params = [self.parameter([1e20, -1e20]), self.parameter([3e19])]
        expected = math.hypot(*(float(torch.linalg.vector_norm(p.grad.double()))
                                for p in params))
        original = torch.nn.utils.clip_grad_norm_
        with self.assertRaisesRegex(RuntimeError, "non-finite"):
            original(params, 1., error_if_nonfinite=True)
        with clipping_context()():
            norm = torch.nn.utils.clip_grad_norm_(iter(params), 1., error_if_nonfinite=True)
        self.assertAlmostEqual(float(norm) / expected, 1., places=6)
        clipped = math.hypot(*(float(torch.linalg.vector_norm(p.grad.double()))
                              for p in params))
        self.assertAlmostEqual(clipped, 1., places=6)
        self.assertIs(torch.nn.utils.clip_grad_norm_, original)

    def test_finite_norm_larger_than_the_float32_range(self):
        devices = ["cpu"]
        if torch.cuda.is_available():
            devices.append("cuda")
        if torch.backends.mps.is_available():
            devices.append("mps")
        for device in devices:
            with self.subTest(device=device):
                parameter = self.parameter([3e38, -3e38], device=device)
                with (patch.object(torch.linalg, "vector_norm", wraps=torch.linalg.vector_norm) as vector_norm,
                      clipping_context()()):
                    norm = torch.nn.utils.clip_grad_norm_(parameter, 1., error_if_nonfinite=True)
                fallback_inputs = [call.args[0] for call in vector_norm.call_args_list
                                   if call.kwargs.get("dtype") == torch.float64]
                self.assertEqual([value.device.type for value in fallback_inputs],
                                 ["cuda" if device == "cuda" else "cpu"])
                self.assertGreater(float(norm), torch.finfo(torch.float32).max)
                expected = torch.tensor([math.sqrt(.5), -math.sqrt(.5)], device=device)
                torch.testing.assert_close(parameter.grad, expected)

    def test_ordinary_clipping_is_unchanged(self):
        a, b = self.parameter([3., 4.]), self.parameter([3., 4.])
        expected = torch.nn.utils.clip_grad_norm_([a], 1., error_if_nonfinite=True)
        with clipping_context()():
            actual = torch.nn.utils.clip_grad_norm_([b], 1., error_if_nonfinite=True)
        self.assertTrue(torch.equal(expected, actual))
        self.assertTrue(torch.equal(a.grad, b.grad))

    def test_rejects_genuinely_nonfinite_gradients_and_restores_clipping(self):
        original = torch.nn.utils.clip_grad_norm_
        for bad in (float("nan"), float("inf"), complex(1., float("inf"))):
            dtype = torch.complex64 if isinstance(bad, complex) else torch.float32
            first = self.parameter([1e20, -1e20])
            previous = first.grad.clone()
            with self.subTest(bad=bad), self.assertRaises(RuntimeError):
                with clipping_context()():
                    torch.nn.utils.clip_grad_norm_([first, self.parameter([1., bad], dtype)], 1.,
                                                   error_if_nonfinite=True)
            self.assertTrue(torch.equal(first.grad, previous))
            self.assertIs(torch.nn.utils.clip_grad_norm_, original)


if __name__ == "__main__":
    unittest.main()
