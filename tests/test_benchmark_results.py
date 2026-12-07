import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from torch import nn

from graph_matching.benchmarks.benchmark_results import (
    PAIRS, StaleBenchmarkResults, load_results, read_results, results_folder, store_results,
)
from graph_matching.identity import _fingerprint, _public_library_module
from graph_matching.benchmarks.reports import recorded_results_markdown

REPOSITORY = Path(__file__).resolve().parents[1]

IDENTITY = {
    "pairs": {"split": "validation", "cases": "a1"},
    "trained weights": {"learned_flow_with_recovery": "f00", "spectral_score_network": "b42"},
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

    def test_each_pair_is_described_once(self):
        rows = pd.DataFrame({
            "method": ["spectral", "nauty", "spectral", "nauty"],
            "case_id": ["v0", "v0", "v1", "v1"], "family": ["cfi", "cfi", "srg", "srg"],
            "n": [16, 16, 25, 25], "correct": [True, True, False, True],
            "seconds": [0.001, 0.02, 0.0015, 0.03]})
        store_results(self.folder, rows, IDENTITY, provenance={})
        pairs = pd.read_csv(self.folder / PAIRS)
        self.assertEqual(list(pairs.columns), ["case_id", "family", "n"])
        self.assertEqual(list(pairs["case_id"]), ["v0", "v1"])
        loaded, _, _ = load_results(self.folder, IDENTITY)
        pd.testing.assert_frame_equal(loaded, rows)
        pd.testing.assert_frame_equal(read_results(self.folder)[0], rows)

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


def assign(cost):
    return linear_sum_assignment(cost)


class PublicLibraryPaths(unittest.TestCase):
    def test_library_objects_are_named_by_their_public_module(self):
        self.assertEqual(_public_library_module("scipy.optimize._lsap", "linear_sum_assignment",
                                                linear_sum_assignment), "scipy.optimize")
        self.assertEqual(_public_library_module("torch.nn.modules.module", "Module", nn.Module),
                         "torch.nn")

    def test_a_library_object_moved_internally_keeps_the_fingerprint(self):
        public = _fingerprint(assign, portable=True, public_library_paths=True)
        internal = _fingerprint(assign, portable=True)
        defined_in = linear_sum_assignment.__module__
        linear_sum_assignment.__module__ = "scipy.optimize._moved"
        try:
            self.assertEqual(_fingerprint(assign, portable=True, public_library_paths=True), public)
            self.assertNotEqual(_fingerprint(assign, portable=True), internal)
        finally:
            linear_sum_assignment.__module__ = defined_in


class RecordedNotebookTables(unittest.TestCase):
    def test_recorded_cells_show_the_stored_results(self):
        """The notebook's recorded tables are those of the committed benchmark_results, so
        storing new results without writing the tables again fails here."""
        notebook = json.loads((REPOSITORY / "Learned_Isospectral_Flows_Research_Template.ipynb")
                              .read_text(encoding="utf-8"))
        cells = {cell["id"]: "".join(cell["source"]) for cell in notebook["cells"]}
        tables = recorded_results_markdown(
            REPOSITORY / "benchmark_results",
            (("Reference dataset", "9624d142d7f6d6f3f1ba5aff"),
             ("Hard-families dataset", "9acf8ebd677608dde3fd9517")),
            ("larger_hard_graphs_and_molecules", "nci_molecule_pairs", "polymer_chain_pairs"))
        for cell_id, part in (("recorded-baseline-test", "test"), ("recorded-transfer", "transfer"),
                              ("noise-recorded-test", "noise_test")):
            with self.subTest(cell=cell_id):
                text = cells[cell_id]
                self.assertTrue(text.endswith("\n\n" + tables[part]),
                                f'Write recorded_results_markdown(...)["{part}"] into the cell.')
                # Only the heading and note precede the tables.
                self.assertNotIn("\n|", text[:-len(tables[part])])


if __name__ == "__main__":
    unittest.main()
