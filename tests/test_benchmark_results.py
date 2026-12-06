import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd

from graph_matching.benchmark_results import (
    StaleBenchmarkResults, load_results, results_folder, store_results,
)

IDENTITY = {
    "pairs": {"split": "validation", "cases": "a1"},
    "trained weights": {"learned_flow": "f00", "spectral_score_network": "b42"},
    "method code": "c0de",
    "evaluation settings": {"anchor_states": 32, "budgets": (1, 3, 10)},
}


class StoredResults(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.folder = results_folder(self.root, "9624d142d7f6d6f3f1ba5aff0000", "validation")
        self.rows = pd.DataFrame({"method": ["spectral", "nauty"], "case_id": ["v0", "v0"],
                                  "correct": [True, True], "vertex_accuracy": [1.0, np.nan]})

    def test_results_load_while_every_part_matches(self):
        certificates = pd.DataFrame({"method": ["nauty"], "certified": [True]})
        store_results(self.folder, self.rows, IDENTITY, provenance={"runtime": {"device": "cuda"}},
                      certificates=certificates)
        self.assertEqual(self.folder, self.root / "9624d142d7f6d6f3f1ba5aff" / "validation")
        # Tuples come back from JSON as lists and still match.
        rows, loaded_certificates, record = load_results(self.folder, IDENTITY)
        pd.testing.assert_frame_equal(rows, self.rows)
        pd.testing.assert_frame_equal(loaded_certificates, certificates)
        self.assertEqual(record["runtime"], {"device": "cuda"})
        self.assertFalse(self.folder.with_name("validation.partial").exists())

    def test_changed_parts_are_named_and_stop_the_load(self):
        store_results(self.folder, self.rows, IDENTITY, provenance={})
        retrained = {**IDENTITY, "method code": "new",
                     "trained weights": {**IDENTITY["trained weights"], "spectral_score_network": "c43"}}
        with self.assertRaises(StaleBenchmarkResults) as raised:
            load_results(self.folder, retrained)
        self.assertEqual(raised.exception.changed,
                         ["method code", "trained weights (spectral_score_network)"])

    def test_missing_results_stop_the_load(self):
        with self.assertRaises(StaleBenchmarkResults) as raised:
            load_results(self.folder, IDENTITY)
        self.assertEqual(raised.exception.changed, [])

    def test_storing_again_replaces_the_results(self):
        store_results(self.folder, self.rows, IDENTITY, provenance={},
                      certificates=pd.DataFrame({"method": ["nauty"], "certified": [True]}))
        store_results(self.folder, self.rows.iloc[:1], {**IDENTITY, "method code": "new"},
                      provenance={})
        rows, certificates, record = load_results(self.folder, {**IDENTITY, "method code": "new"})
        self.assertEqual(len(rows), 1)
        self.assertIsNone(certificates)
        self.assertEqual(json.loads((self.folder / "comparison.json").read_text())["identity"],
                         record["identity"])
        self.assertEqual(sorted(path.name for path in self.folder.parent.iterdir()), ["validation"])


if __name__ == "__main__":
    unittest.main()
