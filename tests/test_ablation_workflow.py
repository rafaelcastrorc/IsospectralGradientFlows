"""Verify the validation selection, native report layout, and held-out gate."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

import numpy as np
import pandas as pd
from torch import nn

from graph_matching.benchmarks import ablations
from graph_matching.benchmarks.ablation_results import read_ablation_results


class IdentityScores:
    models = {name: nn.Linear(2, 2) for name in ablations.MODEL_NAMES.values()}
    metadata = {name: {"sha256": name, "round": 1} for name in models}

    def initialize(self, batch, initializer):
        return batch["T0"]

    def score(self, batch, state, *, model, steps):
        return state


def pair(name):
    raw = np.zeros((5, 5), dtype=np.float32)
    for i, j in ((0, 1), (0, 2), (0, 3), (1, 2), (3, 4)):
        raw[i, j] = raw[j, i] = 1
    eye = np.eye(len(raw), dtype=np.float32)
    return dict(case_id=name, graph_id=f"graph-{name}", n=len(raw), name=name,
                family="tree", unique=False, A=raw, B=raw, T0=eye, P=eye,
                A_raw=raw, B_raw=raw)


class AblationWorkflowTest(unittest.TestCase):
    def test_selection_and_confirmed_report(self):
        cases = [pair("validation-1"), pair("validation-2")]
        context = dict(split="validation", dataset_id="0123456789abcdef01234567",
                       dataset_sha256="frozen-bundle", cases_fingerprint="validation-cases")
        baseline = pd.DataFrame([
            dict(method=name, case_id=case["case_id"], correct=True, mismatched_edges=0)
            for case in cases for name in ablations.MODEL_NAMES.values()
        ])
        models = IdentityScores()
        settings = ablations.Settings(batch_size=2, flip_draws=1, swap_draws=1)
        with TemporaryDirectory() as tmp:
            folder = ablations.run_validation(cases, context, models, settings,
                                             root=Path(tmp), baseline=baseline, progress=None)
            bundle = read_ablation_results(folder / "benchmark_results", context["dataset_id"], "validation")
            self.assertEqual(set(bundle), {"clean", "flip", "swap"})
            self.assertEqual(bundle["clean"].method.nunique(), 27)
            self.assertTrue(bundle["clean"].loc[bundle["clean"].model.eq("flow"), "parameters"].gt(0).all())
            self.assertTrue(bundle["clean"].loc[bundle["clean"].model.eq("spectral_seed"), "parameters"].eq(0).all())

            load = Mock(return_value=([pair("test-1")], [], dict(context, split="test")))
            confirm = Mock(return_value=False)
            options = dict(load_test=load, confirm=confirm, progress=None)
            self.assertIsNone(ablations.run_test(folder, context, models, settings, **options))
            load.assert_not_called()
            with self.assertRaisesRegex(ValueError, "changed"):
                ablations.run_test(folder, dict(context, dataset_sha256="other"), models, settings, **options)
            load.assert_not_called()

            confirm.return_value = True
            held_out = ablations.run_test(folder, context, models, settings, **options)
            self.assertEqual(ablations.run_test(folder, context, models, settings, **options), held_out)
            load.assert_called_once()
            self.assertTrue((held_out / "paired.csv").is_file())
            test = read_ablation_results(held_out / "benchmark_results", context["dataset_id"], "test")
            self.assertLess(test["clean"].method.nunique(), 27)
            self.assertTrue({config.key for config in ablations.PRIMARY}.issubset(test["clean"].config))

    def test_draw_identity_includes_start_and_planted_match(self):
        case = pair("same")
        original = ablations._draw_fingerprint(case)
        self.assertNotEqual(original, ablations._draw_fingerprint(dict(case, T0=-case["T0"])))
        self.assertNotEqual(original, ablations._draw_fingerprint(dict(case, P=case["P"][::-1])))


if __name__ == "__main__":
    unittest.main()
