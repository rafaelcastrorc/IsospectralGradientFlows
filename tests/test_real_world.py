"""Regression tests for the held-out polymer and molecule extension."""
import gzip
import hashlib
import json
from pathlib import Path
import unittest

import networkx as nx
import numpy as np
import pandas as pd

from graph_matching.benchmarks import real_world as benchmark
from graph_matching.benchmarks.benchmark_results import read_results
from graph_matching.benchmarks.methods import baseline_evaluations
from graph_matching.data.datasets import FrozenDataset
from graph_matching.data.graphs import canonical_graph_id, normalize_adjacency
from graph_matching.data.real_world import negative_case, symmetry_stats, wl_equivalent


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "benchmark_results"


def adjacency(graph):
    return nx.to_numpy_array(graph, dtype=np.float32)


def positive(raw):
    key = canonical_graph_id(raw)
    return dict(A_raw=raw, B_raw=raw, A=normalize_adjacency(raw), B=normalize_adjacency(raw),
                case_id="prism", family="test", n=len(raw), name="graph", graph_id=key,
                other_graph_id=key, unique=False, P=np.eye(len(raw), dtype=np.float32),
                T0=np.eye(len(raw), dtype=np.float32))


class TestPartners(unittest.TestCase):
    def setUp(self):
        self.base = positive(adjacency(nx.circular_ladder_graph(3)))
        self.record = dict(set="nci", tier="wl", base_case_id="prism", case_id="nci-wl-prism",
                           n=6, partner_edges=list(nx.complete_bipartite_graph(3, 3).edges()))

    def test_regular_nonisomorphic_graphs_and_seed(self):
        a, b = [negative_case(self.base, self.record) for _ in range(2)]
        self.assertIsNone(a["P"])
        self.assertNotEqual(a["graph_id"], a["other_graph_id"])
        self.assertTrue(wl_equivalent(a["A_raw"], a["B_raw"]))
        np.testing.assert_array_equal(a["T0"], b["T0"])
        np.testing.assert_array_equal(a["B_raw"], b["B_raw"])
        stats = symmetry_stats(a["A_raw"])
        self.assertEqual((stats["orbits"], stats["wl_classes"]), (1, 1))
        self.assertEqual(stats["nontrivial_vertices"], 1)
        self.assertFalse(wl_equivalent(a["A_raw"], adjacency(nx.path_graph(6))))

    def test_corrupt_or_mislabeled_record_is_rejected(self):
        edges = self.record["partner_edges"]
        for changes in [dict(n=5), dict(tier="degree", case_id="nci-degree-prism"),
                        dict(partner_edges=edges + [edges[0]]), dict(partner_edges=[(-1, 3)]),
                        dict(partner_edges=edges[:-1]),
                        dict(partner_edges=list(nx.circular_ladder_graph(3).edges()))]:
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                negative_case(self.base, dict(self.record, **changes))

    def test_noise_reuses_frozen_cases(self):
        # Use a local method to avoid creating a pool of worker processes.
        from graph_matching.models.assignment_flow import AssignmentFlow
        models = {"assignment_support": AssignmentFlow(learned=False).eval()}
        evaluations = baseline_evaluations(models, [], device="cpu", seed=0,
                                           anchor_states=32, settings={}, noise=True)
        before = self.base["B_raw"].copy()
        rows = benchmark.noise_rows("nci", [self.base], evaluations)[0]
        self.assertEqual(list(rows.level), list(benchmark.LEVELS))
        self.assertTrue(rows.draw.eq(0).all())
        self.assertTrue(rows.removed_edges.eq(rows.added_edges).all())
        self.assertTrue(rows.planted_mismatched_edges.eq(2 * rows.removed_edges).all())
        np.testing.assert_array_equal(before, self.base["B_raw"])


class TestFrozenRealWorld(unittest.TestCase):
    def test_partner_and_diagnostic_coverage(self):
        path = ROOT / "datasets" / "real_world" / "hard_negatives.json.gz"
        folder = RESULTS / "real_world"
        record = json.loads((folder / "diagnostics.json").read_text())
        self.assertEqual(record["identity"]["partners"], hashlib.sha256(path.read_bytes()).hexdigest())
        self.assertEqual(record["hashes"], [hashlib.sha256((folder / name).read_bytes()).hexdigest()
                                            for name in ("graph_symmetry.csv.gz", "negative_decisions.csv.gz")])
        with gzip.open(path, "rt") as f:
            partners = pd.DataFrame(json.load(f)["records"])
        symmetry = pd.read_csv(RESULTS / "real_world" / "graph_symmetry.csv.gz")
        decisions = pd.read_csv(RESULTS / "real_world" / "negative_decisions.csv.gz")
        self.assertEqual(symmetry.groupby("set").size().to_dict(), {"nci": 500, "polymer": 500})
        self.assertTrue((symmetry.orbits >= symmetry.wl_classes).all())
        self.assertEqual(len(decisions), 2118)
        self.assertEqual(len(partners), 1118)
        hard = decisions[decisions.tier != "transfer_negative"]
        self.assertEqual(set(partners.case_id), set(hard.case_id))
        self.assertFalse(hard.degree_rejects.any())
        self.assertTrue(hard.wl_rejects.eq(hard.tier == "degree").all())
        self.assertTrue(decisions[["nauty_seconds", "bliss_seconds"]].notna().all().all())

    def test_new_records_cover_both_datasets_and_all_noise_methods(self):
        for ds in FrozenDataset:
            expected = {p.parent.name for p in (RESULTS / ds / "noise_test").glob("*/record.json")}
            for key, name in benchmark.PAIR_SETS.items():
                clean, _, source = read_results(RESULTS / ds / ("transfer_" + name))
                rows, _, info = read_results(RESULTS / ds / ("noise_real_world_" + key))
                self.assertEqual(info["identity"]["cases_fingerprint"],
                                 source["identity"]["cases_fingerprint"])
                self.assertEqual(info["identity"]["noise benchmark"], benchmark.noise_settings())
                self.assertEqual(set(rows.method), expected)
                self.assertEqual(set(rows.source_case_id), set(clean.case_id))
                self.assertFalse(rows.duplicated(["method", "source_case_id", "level"]).any())
                self.assertEqual(set(rows.level), set(benchmark.LEVELS))
                self.assertTrue(rows.groupby(["method", "level"]).size().eq(500).all())
                self.assertTrue(rows.draw.eq(0).all())
                self.assertTrue(rows.as_good_as_planted.eq(
                    rows.mismatched_edges <= rows.planted_mismatched_edges).all())

    def test_recorded_real_world_tables(self):
        notebook = json.loads(next(ROOT.glob("Learned*.ipynb")).read_text())
        recorded = next(c for c in notebook["cells"] if c["id"] == "real-world-recorded")
        expected = benchmark.recorded_markdown(RESULTS, [
            ("Reference dataset", FrozenDataset.REFERENCE),
            ("Hard-families dataset", FrozenDataset.HARD_FAMILIES)])
        self.assertTrue("".join(recorded["source"]).endswith("\n\n" + expected))
