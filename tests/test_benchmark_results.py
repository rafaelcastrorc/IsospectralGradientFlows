import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from torch import nn

from graph_matching.benchmarks.benchmark_results import (
    PAIRS, StaleBenchmarkResults, load_method_results, read_results, results_folder,
    stale_methods, store_method_results,
)
from graph_matching.data.datasets import FrozenDataset
from graph_matching.identity import _fingerprint, _public_library_module
from graph_matching.benchmarks.reports import recorded_results_markdown

REPOSITORY = Path(__file__).resolve().parents[1]

PAIRS_IDENTITY = {"split": "validation", "dataset_id": "9624d142", "cases_fingerprint": "a1"}
SPECTRAL = {"code": "c0de", "settings": {}, "seed": 0}
NAUTY = {"code": "e1ac", "settings": {}, "seed": 0}
NETWORK = {"code": "f10e", "model": "b42", "settings": {"batch_size": 16, "budgets": (1, 3)},
           "seed": 0}


def method_rows(method, correct, seconds):
    return pd.DataFrame({
        "method": method, "case_id": ["v0", "v1"], "family": ["cfi", "srg"], "n": [16, 25],
        "correct": correct, "vertex_accuracy": [1.0, np.nan], "seconds": seconds})


class StoredResults(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.folder = results_folder(self.root, "9624d142d7f6d6f3f1ba5aff0000", "validation")
        self.spectral = method_rows("spectral", [True, False], [0.001, 0.0015])
        self.nauty = method_rows("nauty", [True, True], [0.02, 0.03])

    def store(self, name, identity, rows, pairs_identity=PAIRS_IDENTITY, **options):
        store_method_results(self.folder, pairs_identity, name, identity, rows,
                             pairs_provenance={"evaluation": {"split": "validation"}},
                             provenance={"runtime": {"device": "cuda"}}, **options)

    def test_methods_load_while_every_part_matches(self):
        certificates = pd.DataFrame({"method": ["nauty"], "case_id": ["x0"], "certified": [True]})
        self.store("spectral", SPECTRAL, self.spectral)
        self.store("nauty", NAUTY, self.nauty, certificates=certificates)
        self.assertEqual(self.folder, self.root / "9624d142d7f6d6f3f1ba5aff" / "validation")
        rows, loaded_certificates, pairs, records = load_method_results(
            self.folder, PAIRS_IDENTITY, {"nauty": NAUTY, "spectral": SPECTRAL})
        pd.testing.assert_frame_equal(
            rows, pd.concat([self.nauty, self.spectral], ignore_index=True))
        pd.testing.assert_frame_equal(loaded_certificates, certificates)
        self.assertEqual(pairs["evaluation"], {"split": "validation"})
        self.assertEqual(records["nauty"]["runtime"], {"device": "cuda"})
        self.assertFalse(any(path.name.endswith(".partial") for path in self.folder.rglob("*")))

    def test_each_pair_is_described_once(self):
        self.store("spectral", SPECTRAL, self.spectral)
        self.store("nauty", NAUTY, self.nauty)
        pairs = pd.read_csv(self.folder / PAIRS)
        self.assertEqual(list(pairs.columns), ["case_id", "family", "n"])
        self.assertEqual(list(pairs["case_id"]), ["v0", "v1"])
        rows, _, _ = read_results(self.folder, order=["spectral"])
        pd.testing.assert_frame_equal(
            rows, pd.concat([self.spectral, self.nauty], ignore_index=True))

    def test_storing_a_method_leaves_the_others_unchanged(self):
        self.store("spectral", SPECTRAL, self.spectral)
        stored = {path.name: path.read_bytes() for path in (self.folder / "spectral").iterdir()}
        self.store("nauty", NAUTY, self.nauty)
        self.store("nauty", {**NAUTY, "code": "new"}, self.nauty)
        self.assertEqual(
            {path.name: path.read_bytes() for path in (self.folder / "spectral").iterdir()}, stored)
        self.assertEqual(stale_methods(self.folder, PAIRS_IDENTITY,
                                       {"spectral": SPECTRAL, "nauty": {**NAUTY, "code": "new"}}),
                         {})

    def test_only_the_changed_method_is_stale_and_named(self):
        self.store("spectral", SPECTRAL, self.spectral)
        self.store("network", NETWORK, self.spectral.assign(method="network"))
        retrained = {**NETWORK, "model": "c43", "settings": {**NETWORK["settings"], "batch_size": 8}}
        identities = {"spectral": SPECTRAL, "network": retrained, "nauty": NAUTY}
        self.assertEqual(stale_methods(self.folder, PAIRS_IDENTITY, identities),
                         {"network": ["model", "settings (batch_size)"], "nauty": []})
        with self.assertRaises(StaleBenchmarkResults) as raised:
            load_method_results(self.folder, PAIRS_IDENTITY, identities)
        self.assertEqual(raised.exception.stale,
                         {"network": ["model", "settings (batch_size)"], "nauty": []})
        self.assertIn("no rows for nauty", str(raised.exception))
        self.assertIn("network (model, settings (batch_size))", str(raised.exception))

    def test_tuples_match_the_lists_they_read_back_as(self):
        self.store("network", NETWORK, self.spectral.assign(method="network"))
        self.assertEqual(stale_methods(self.folder, PAIRS_IDENTITY, {"network": NETWORK}), {})

    def test_other_pairs_make_every_method_stale_and_replace_the_benchmark(self):
        self.store("spectral", SPECTRAL, self.spectral)
        self.store("nauty", NAUTY, self.nauty)
        other_pairs = {**PAIRS_IDENTITY, "cases_fingerprint": "b2"}
        self.assertEqual(stale_methods(self.folder, other_pairs, {"spectral": SPECTRAL}),
                         {"spectral": ["pairs (cases_fingerprint)"]})
        self.store("spectral", SPECTRAL, self.spectral.iloc[:1], pairs_identity=other_pairs)
        self.assertEqual(sorted(path.name for path in self.folder.iterdir()),
                         ["pairs.csv.gz", "pairs.json", "spectral"])
        rows, _, _, _ = load_method_results(self.folder, other_pairs, {"spectral": SPECTRAL})
        pd.testing.assert_frame_equal(rows, self.spectral.iloc[:1])
        self.assertEqual(sorted(path.name for path in self.folder.parent.iterdir()), ["validation"])

    def test_rows_for_other_pairs_are_refused(self):
        self.store("spectral", SPECTRAL, self.spectral)
        for rows in (self.nauty.iloc[:1], self.nauty.assign(n=[16, 26]),
                     self.nauty.assign(case_id=["v0", "v2"])):
            with self.subTest(rows=rows.to_dict("list")), self.assertRaises(ValueError):
                self.store("nauty", NAUTY, rows)
        with self.assertRaises(ValueError):
            self.store("nauty", NAUTY, self.spectral)
        self.assertFalse((self.folder / "nauty").exists())

    def test_missing_results_name_every_method(self):
        with self.assertRaises(StaleBenchmarkResults) as raised:
            load_method_results(self.folder, PAIRS_IDENTITY, {"spectral": SPECTRAL})
        self.assertEqual(raised.exception.stale, {"spectral": []})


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
            (("Reference dataset", FrozenDataset.REFERENCE),
             ("Hard-families dataset", FrozenDataset.HARD_FAMILIES)),
            ("larger_hard_graphs_and_molecules", "nci_molecule_pairs", "polymer_chain_pairs"))
        for cell_id, part in (("recorded-validation", "validation"),
                              ("recorded-baseline-test", "test"), ("recorded-transfer", "transfer"),
                              ("noise-recorded-validation", "noise_validation"),
                              ("noise-recorded-test", "noise_test"),
                              ("start-sensitivity-recorded", "start_sensitivity"),
                              ("recorded-external", "external")):
            with self.subTest(cell=cell_id):
                text = cells[cell_id]
                self.assertTrue(text.endswith("\n\n" + tables[part]),
                                f'Write recorded_results_markdown(...)["{part}"] into the cell.')
                # Only the heading and note precede the tables.
                self.assertNotIn("\n|", text[:-len(tables[part])])


if __name__ == "__main__":
    unittest.main()
