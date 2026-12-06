"""Geometry and legacy-integrator compatibility for the Model A stage."""

import ast
import json
import math
from pathlib import Path
import unittest

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from isospectral_flow_matching.geometry import effective_generator, sample_path, skew, so_log


def legacy_cayley():
    notebook = Path(__file__).resolve().parents[1] / "Learned_Isospectral_Flows_Research_Template.ipynb"
    for cell in json.loads(notebook.read_text())["cells"]:
        source = "".join(cell["source"])
        if "def cayley_step(" in source:
            function = next(node for node in ast.parse(source).body
                            if isinstance(node, ast.FunctionDef) and node.name == "cayley_step")
            namespace = {"torch": torch}
            exec(compile(ast.Module(body=[function], type_ignores=[]), str(notebook), "exec"), namespace)
            return namespace["cayley_step"]
    raise AssertionError("Missing original cayley_step")


@unittest.skipIf(torch is None, "PyTorch is required for flow matching tests")
class FlowMatchingGeometry(unittest.TestCase):
    def setUp(self):
        self.generator = torch.Generator().manual_seed(712)

    def haar(self, n, batch=1, device="cpu"):
        q, r = torch.linalg.qr(torch.randn(batch, n, n, generator=self.generator, dtype=torch.float64))
        signs = torch.where(r.diagonal(dim1=-2, dim2=-1) < 0, -1.0, 1.0)
        return (q * signs.unsqueeze(-2)).to(device)

    def block_rotation(self, angles, device="cpu"):
        blocks = [torch.tensor([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]],
                               dtype=torch.float64, device=device) for a in angles]
        return torch.block_diag(*blocks)

    def test_log_rejects_reflections_and_nonorthogonal_inputs(self):
        reflection = torch.diag(torch.tensor([-1.0, 1.0, 1.0], dtype=torch.float64))
        with self.assertRaisesRegex(ValueError, "determinant"):
            so_log(reflection)
        with self.assertRaisesRegex(ValueError, "orthogonal"):
            so_log(torch.eye(3, dtype=torch.float64) * 1.1)

    def test_log_pi_near_pi_repeated_and_identity_subspaces(self):
        rotations = [
            self.block_rotation([math.pi, math.pi]),
            self.block_rotation([math.pi, math.pi - 1e-8, math.pi - 1e-5, 0.3, 0.3, 0.0]),
            self.block_rotation([math.pi - 1e-12, -math.pi + 1e-9, -0.7, 1e-12]),
        ]
        for rotation in rotations:
            basis = self.haar(len(rotation))[0]
            r = basis @ rotation @ basis.T
            with self.subTest(n=len(r)):
                omega = so_log(r)
                self.assertEqual(omega.dtype, torch.float64)
                torch.testing.assert_close(omega + omega.T, torch.zeros_like(omega), atol=1e-12, rtol=0)
                torch.testing.assert_close(torch.matrix_exp(omega), r, atol=2e-8, rtol=0)

    def test_path_matches_both_determinant_components_and_endpoints(self):
        q0 = self.haar(7, 4).float()  # Mirrors the original sampler's rounded Haar draws.
        p = torch.eye(7, dtype=torch.float32).repeat(4, 1, 1)
        p[1] = p[1][torch.tensor([1, 0, 2, 3, 4, 5, 6])]
        p[3] = p[1]
        qstart, omega = sample_path(q0, p, torch.zeros(4))
        qend, omega_end = sample_path(q0, p, torch.ones(4, 1, 1))
        torch.testing.assert_close(qend, p.double(), atol=2e-8, rtol=0)
        torch.testing.assert_close(omega_end, omega)
        torch.testing.assert_close(torch.linalg.slogdet(qstart).sign, torch.linalg.slogdet(p.double()).sign)
        eye = torch.eye(7, dtype=torch.float64).expand(4, -1, -1)
        torch.testing.assert_close(qstart.transpose(-2, -1) @ qstart, eye, atol=1e-12, rtol=0)
        # Cleanup only repairs rounding; component selection is exactly a first-column flip.
        aligned = q0.double().clone()
        aligned[:, :, 0] *= (torch.linalg.slogdet(q0.double()).sign * torch.linalg.slogdet(p.double()).sign)[:, None]
        torch.testing.assert_close(qstart, aligned, atol=1e-7, rtol=0)

    def test_path_derivative_is_right_tangent(self):
        q0 = self.haar(6, 3)
        p = torch.eye(6, dtype=torch.float64).expand(3, -1, -1)
        t = torch.tensor([0.2, 0.5, 0.8], dtype=torch.float64)
        q, omega = sample_path(q0, p, t)
        eps = 1e-5
        qplus, _ = sample_path(q0, p, t + eps)
        qminus, _ = sample_path(q0, p, t - eps)
        velocity = (qplus - qminus) / (2 * eps)
        torch.testing.assert_close(velocity, q @ omega, atol=2e-9, rtol=2e-9)
        tangent_check = q.transpose(-2, -1) @ velocity + velocity.transpose(-2, -1) @ q
        torch.testing.assert_close(tangent_check, torch.zeros_like(tangent_check), atol=2e-10, rtol=0)

    def test_time_shape_and_range_validation(self):
        q = torch.eye(3).repeat(2, 1, 1)
        a, _ = sample_path(q, q, torch.tensor([0.1, 0.5]))
        b, _ = sample_path(q, q, torch.tensor([0.1, 0.5]).reshape(2, 1, 1))
        torch.testing.assert_close(a, b)
        for t in ([-0.1, 0.5], [0.1, 1.1], [float("nan"), 0.5], [0.1, 0.5, 0.9]):
            with self.subTest(t=t), self.assertRaises(ValueError):
                sample_path(q, q, t)

    def test_generator_scaling_sign_time_broadcast_and_gradients_against_legacy_cayley(self):
        class Correction(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.tensor(0.37, dtype=torch.float64))
                self.last_time = None

            def forward(self, a, b, q, fraction, *, spectral_scores):
                self.last_time = fraction
                return self.weight * (a @ q - q @ b + fraction * spectral_scores)

        class Single(torch.nn.Module):
            def __init__(self, step_size):
                super().__init__()
                self.steps, self.step_size = 45, step_size
                self.flow = Correction()

        q = self.haar(5, 2)
        a = torch.randn(2, 5, 5, generator=self.generator, dtype=torch.float64)
        b = torch.randn(2, 5, 5, generator=self.generator, dtype=torch.float64)
        a, b = a + a.transpose(-2, -1), b + b.transpose(-2, -1)
        spectral = self.haar(5, 2)
        feature_time = torch.tensor([1/45, 1.0], dtype=torch.float64)
        original_cayley = legacy_cayley()
        for h in (0.25, 0.5):
            single = Single(h)
            predicted = effective_generator(single, a, b, q, feature_time, spectral)
            self.assertEqual(single.flow.last_time.shape, (2, 1, 1))
            proposal = a @ q @ b + single.flow(a, b, q, feature_time[:, None, None], spectral_scores=spectral)
            eps = 1e-7
            next_q = original_cayley(q, eps * single.steps * h * proposal)
            previous_q = original_cayley(q, -eps * single.steps * h * proposal)
            velocity = (next_q - previous_q) / (2 * eps)
            torch.testing.assert_close(velocity, q @ predicted, atol=3e-6, rtol=2e-8)
            loss = predicted.square().sum()
            loss.backward()
            self.assertIsNotNone(single.flow.weight.grad)
            self.assertTrue(torch.isfinite(single.flow.weight.grad))
            self.assertGreater(single.flow.weight.grad.abs().item(), 1e-6)

    @unittest.skipUnless(torch is not None and torch.cuda.is_available(), "CUDA unavailable")
    def test_cuda_geometry_stays_on_device(self):
        q0 = self.haar(8, 2, device="cuda").float()
        p = torch.eye(8, dtype=torch.float32, device="cuda").repeat(2, 1, 1)
        q, omega = sample_path(q0, p, torch.tensor([0.3, 1.0], device="cuda"))
        self.assertEqual(q.device.type, "cuda")
        self.assertEqual(omega.device.type, "cuda")
        torch.testing.assert_close(q[1], p[1].double(), atol=2e-8, rtol=0)
        r = self.block_rotation([math.pi, math.pi - 1e-8], device="cuda")
        torch.testing.assert_close(torch.matrix_exp(so_log(r)), r, atol=2e-8, rtol=0)


if __name__ == "__main__":
    unittest.main()
