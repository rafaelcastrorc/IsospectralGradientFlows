"""Regression coverage for ablation draw identities and shared noise."""

import unittest

try:
    import numpy as np
    import pandas
    import torch
except ImportError as exc:
    raise unittest.SkipTest(f"Ablation dependencies unavailable: {exc}") from exc

from graph_matching.benchmarks.ablation_cases import SWAP_SEED, case_groups
from graph_matching.benchmarks.noise_benchmark import make_noisy_cases
from graph_matching.data.graphs import normalize_adjacency


def make_case(name, raw):
    return dict(case_id=name, B_raw=raw, B=normalize_adjacency(raw), P=np.eye(len(raw)),
                T0=np.eye(len(raw)), A_raw=raw, A=normalize_adjacency(raw))


class AblationCasesTest(unittest.TestCase):
    def test_flips_are_distinct_reproducible_and_counted(self):
        matrix = np.eye(6, k=1) + np.eye(6, k=-1)
        case = make_case("path", matrix)
        groups = list(case_groups(iter([case]), flip_draws=2, swap_draws=0))
        again = list(case_groups([case], flip_draws=2, swap_draws=0))
        self.assertEqual(len(groups), 9)
        clean = groups[0][3][0]
        self.assertEqual(clean["case_id"], case["case_id"])
        self.assertIs(clean["B"], case["B"])
        for (protocol, level, draw, [noisy]), repeat in zip(groups[1:], again[1:]):
            self.assertEqual(protocol, "flip")
            self.assertEqual(noisy["case_id"], f"path|flip:{level}|{draw}")
            self.assertEqual(noisy["source_case_id"], "path")
            self.assertEqual(noisy["removed_edges"] + noisy["added_edges"], int(level))
            self.assertEqual(np.count_nonzero(np.triu(matrix != noisy["B_raw"], 1)),
                             int(level))
            np.testing.assert_array_equal(noisy["B_raw"], repeat[3][0]["B_raw"])
            np.testing.assert_array_equal(noisy["B"], normalize_adjacency(noisy["B_raw"]))
            self.assertIs(noisy["B_clean_raw"], matrix)
            self.assertIs(noisy["P"], case["P"])
            self.assertIs(noisy["T0"], case["T0"])

    def test_shared_swaps_match_main_and_counts_can_be_clipped(self):
        raw = np.ones((5, 5)) - np.eye(5)
        complete = make_case("complete", raw)
        few_nonedges = raw.copy()
        few_nonedges[0, 1] = few_nonedges[1, 0] = 0
        cases = [complete, make_case("few", few_nonedges)]
        groups = case_groups(cases, flip_draws=0, swap_draws=1, include_clean=False)
        for protocol, level, draw, noisy in groups:
            expected = make_noisy_cases(cases, level, draw, SWAP_SEED)
            self.assertEqual(protocol, "swap")
            self.assertEqual(len(noisy), 1)
            self.assertEqual(noisy[0]["case_id"], expected[0]["case_id"])
            np.testing.assert_array_equal(noisy[0]["B_raw"], expected[0]["B_raw"])
            if level == "20%":
                self.assertEqual(noisy[0]["removed_edges"], 2)
                self.assertEqual(noisy[0]["added_edges"], 1)

    def test_empty_perturbation_and_impossible_flip_coverage(self):
        case = make_case("edge", np.array([[0, 1], [1, 0]], dtype=np.float32))
        groups = list(case_groups([case], flip_draws=1, swap_draws=0, include_clean=False))
        self.assertEqual([len(cases) for _, _, _, cases in groups], [1, 0, 0, 0])
        np.testing.assert_array_equal(groups[0][3][0]["B"], np.zeros((2, 2)))
        self.assertEqual(list(case_groups([case], flip_draws=0, swap_draws=0,
                                          include_clean=False)), [])


if __name__ == "__main__":
    unittest.main()
