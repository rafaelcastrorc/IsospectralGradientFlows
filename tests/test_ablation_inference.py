"""Inference regressions for the frozen flow and the bounded WL decoder."""

import unittest
from unittest.mock import patch

import numpy as np

try:
    import torch
except ImportError:
    torch = None
else:
    from graph_matching.benchmarks.ablation_inference import (
        FLOW_MODEL, RECOVERY_MODEL, SPECTRAL_MODEL, FrozenModels, decode_scores,
    )
    from graph_matching.data.permutations import verify_permutation
    from graph_matching.models.flows import ReferenceLearnedFlow, ReferenceScoreNetwork
    from graph_matching.models.spectral_scores import SpectralScoreNetwork


@unittest.skipIf(torch is None, "PyTorch is required")
class AblationInferenceTest(unittest.TestCase):
    def setUp(self):
        models = {FLOW_MODEL: ReferenceLearnedFlow(flow_width=2, flow_depth=1,
                                                 recovery_width=2, recovery_depth=1),
                  RECOVERY_MODEL: ReferenceScoreNetwork(width=2, depth=1),
                  SPECTRAL_MODEL: SpectralScoreNetwork(width=2, depth=1)}
        for model in models.values():
            model.eval().requires_grad_(False)
        self.study = FrozenModels(models, {name: {} for name in models})
        G = np.array([[0, 1, 0, 0], [1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0]], dtype=np.float32)
        B = G.copy()
        B[2, 3] = B[3, 2] = 0
        self.clean, self.noisy = G, B
        self.batch = {"A": np.stack((G, G)), "B": np.stack((G, B)),
                      "T0": np.stack((np.eye(4, dtype=np.float32),) * 2)}

    def test_flow_endpoints_use_the_same_recovery_and_repeat_the_original_schedule(self):
        network = self.study.models[FLOW_MODEL]
        haar = self.study.initialize(self.batch, "haar")
        A, B, T0 = map(torch.as_tensor, (self.batch["A"], self.batch["B"], haar))
        native = network(A, B, T0, return_path=False)
        expected = {0: T0 + network.recovery(A, B, T0), 30: native["scores"],
                    60: network(A, B, native["theta"], return_path=False)["scores"]}
        theta = network(A, B, T0, return_path=True)["path"][:, 9]
        expected[10] = theta + network.recovery(A, B, theta)
        for depth, scores in expected.items():
            with self.subTest(depth=depth), patch.object(
                network.recovery, "forward", wraps=network.recovery.forward
            ) as recover:
                output = self.study.score(self.batch, haar, model="flow", steps=depth)
                np.testing.assert_array_equal(output, scores.numpy())
                self.assertEqual(recover.call_count, 1)

    def test_spectral_control_uses_native_model_and_noisy_pairs_get_an_orthogonal_seed(self):
        spectral = self.study.initialize(self.batch, "spectral")
        expected = torch.eye(4)[None].expand(2, -1, -1)
        torch.testing.assert_close(spectral.transpose(-1, -2) @ spectral, expected)
        network = self.study.models[SPECTRAL_MODEL]
        native = network(self.batch["A"], self.batch["B"], self.batch["T0"])["scores"]
        adapted = self.study.score(self.batch, spectral, model="spectral_score", steps=0)
        np.testing.assert_array_equal(adapted, native.numpy())

    def test_wl_decoder_uses_the_same_scores_and_counts_single_anchor_attempts(self):
        scores = np.eye(4, dtype=np.float32)
        scores[1, 2] = scores[2, 1] = 10
        graph = self.clean
        results = decode_scores(graph, graph, scores)
        self.assertFalse(verify_permutation(graph, graph, results["wl_hungarian"].permutation))
        self.assertTrue(verify_permutation(graph, graph, results["wl_anchor"].permutation))
        self.assertEqual(results["wl_anchor"].anchor_guesses, 1)
        only_wl = decode_scores(graph, self.noisy, scores, decoders=("wl_anchor",))
        self.assertEqual(only_wl["wl_anchor"].status, "incompatible_wl")
        self.assertIsNone(only_wl["wl_anchor"].permutation)
