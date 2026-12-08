"""Ablation file layout and round trips through the native benchmark reader."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pandas as pd

from graph_matching.benchmarks.ablation_results import read_ablation_results, store_ablation_results
from graph_matching.benchmarks.benchmark_results import load_method_results
from graph_matching.benchmarks.evaluation import result_tables


class AblationResultsTests(unittest.TestCase):
    dataset_id = "9624d142d7f6d6f3f1ba5aff4eca50dd7c8da8c77eac182426960c5f3da30d3a"

    def setUp(self):
        self.options = {
            "evaluation": dict(dataset_id=self.dataset_id, split="validation",
                               cases_fingerprint="validation-pairs", backend={"device": "cpu"}),
            "checkpoints": {"learned_flow_with_recovery": {"sha256": "weights", "round": 1}},
            "settings": dict(batch_size=16, max_anchor_guesses=4, flip_draws=1, flip_seed=20261207,
                             swap_draws=1, swap_seed=20261203),
            "code": "ablation-code",
        }

    def row(self, protocol, case, steps, *, decoder="hungarian"):
        case_id = case if protocol == "clean" else f"{case}|{protocol}|0"
        row = dict(case_id=case_id, graph_id=f"{case}-graph", name=case, family="tree", n=16,
                   config=f"flow/haar/{steps}/{decoder}", model="flow", initializer="haar",
                   steps=steps, decoder=decoder, seed=0, protocol=protocol, seconds=0.01,
                   parameters=64, correct=bool(steps), observed_exact=bool(steps),
                   draw_hash=f"{case}-hash-{protocol}",
                   vertex_accuracy=0.125, as_good_as_planted=bool(steps), edge_correctness=0.25,
                   mismatched_edges=0 if steps else 2)
        if protocol != "clean":
            row.update(source_case_id=case, draw=0,
                       level="1 flip" if protocol == "flip" else "1 swap",
                       removed_edges=1, added_edges=int(protocol == "swap"))
        return row

    def test_native_layout_round_trip(self):
        rows = [self.row(protocol, case, steps, decoder=decoder)
                for protocol in ("clean", "flip", "swap") for case in ("a", "b")
                for steps, decoder in ((0, "hungarian"), (30, "wl_anchor"))]
        with TemporaryDirectory() as directory:
            paths = store_ablation_results(directory, rows, **self.options)
            root = Path(directory) / self.dataset_id[:24]
            self.assertEqual(paths, {"clean": root / "ablations_validation",
                                     "flip": root / "ablations_flip_validation",
                                     "swap": root / "ablations_swap_validation"})
            hashes, benchmark_rows = {}, read_ablation_results(directory, self.dataset_id, "validation")
            for protocol, folder in paths.items():
                pairs_record = json.loads((folder / "pairs.json").read_text())
                hashes[protocol] = pairs_record["identity"]["pairs_fingerprint"]
                first = "a" if protocol == "clean" else f"a|{protocol}|0"
                self.assertEqual(pairs_record["draw_hashes"][first], f"a-hash-{protocol}")
                if protocol != "clean":
                    noise = pairs_record["identity"]["ablation_noise"]
                    self.assertEqual(noise["seed"], self.options["settings"][f"{protocol}_seed"])
                    self.assertEqual(pairs_record["evaluation"]["ablation_noise"], noise)
                name = "flow_haar_30_wl_anchor"
                method_record = json.loads((folder / name / "record.json").read_text())
                self.assertEqual(method_record["identity"]["settings"]["max_anchor_guesses"], 4)
                self.assertEqual(method_record["identity"]["model"], "weights")
                self.assertEqual(method_record["trained round"]["round"], 1)
                self.assertEqual(method_record["backend"], {"device": "cpu"})
                self.assertEqual(len(pd.read_csv(folder / "pairs.csv.gz")), 2)
                saved = pd.read_csv(folder / name / "results.csv.gz")
                self.assertEqual(saved["pair"].tolist(), [0, 1])
                self.assertNotIn("case_id", saved)
                reopened, _, _, _ = load_method_results(
                    folder, pairs_record["identity"], {name: method_record["identity"]})
                self.assertTrue(reopened["observed_exact"].all())
                macros = result_tables(benchmark_rows[protocol])["macro"].set_index("method")
                self.assertEqual(macros.loc[name, "macro_percent"], 100.0)
            self.assertEqual(len(set(hashes.values())), 3)

    def test_incomplete_disagreeing_and_duplicate_rows_fail_before_storage(self):
        first = self.row("flip", "a", 0)
        second = self.row("flip", "a", 30)
        complete = [first, second]
        cases = [
            ([first, dict(second, case_id="different")], "same flip pairs"),
            ([first, dict(second, draw_hash="different")], "disagree"),
            ([*complete, first], "duplicate"),
        ]
        with TemporaryDirectory() as directory:
            for rows, message in cases:
                with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                    store_ablation_results(directory, rows, **self.options)
                self.assertFalse(list(Path(directory).iterdir()))


if __name__ == "__main__":
    unittest.main()
