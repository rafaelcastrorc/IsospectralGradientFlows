"""Exercise the same archived and live paths as the research notebook."""

import json
import shutil
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from graph_matching.benchmarks import alignment
from graph_matching.data.alignment import alignment_case, external_pairs
from graph_matching.data.datasets import FrozenDataset
from graph_matching.models.adaptive import NAME
from graph_matching.training.alignment import (
    check_checkpoint,
    checkpoint_folder,
    train_alignment,
)

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "trained_weights"
RESULTS = ROOT / "benchmark_results"
EXTERNAL = ROOT / "datasets" / "external_pairs.npz"


def example():
    a = np.eye(12, k=1) + np.eye(12, k=-1)
    a[2, 8] = a[8, 2] = 1
    p = np.random.default_rng(99).permutation(len(a))
    return alignment_case(a, a[p][:, p], p.argsort())


class TestAlignment(unittest.TestCase):
    def test_archive_and_notebook_agree(self):
        scores = alignment.verify_recorded_pairs(RESULTS)
        self.assertEqual(scores.shape, (102, 2))
        table = alignment.recorded_tables(RESULTS)["Overview"]
        self.assertEqual(table.test.idxmax(), NAME)
        self.assertAlmostEqual(table.loc[NAME, "test"], 80.59505509)
        cells = json.loads(next(ROOT.glob("*.ipynb")).read_text())["cells"]
        snapshot = next(c for c in cells if c["id"] == "match-results")
        self.assertTrue(
            "".join(snapshot["source"]).endswith(alignment.recorded_markdown(RESULTS))
        )

    def test_live_aggregation_matches_the_archived_flagship(self):
        index = pd.read_csv(RESULTS / "comparison/notebook_index.csv.gz")
        obs = pd.read_csv(RESULTS / "comparison/flagship_observations.csv.gz")
        data = index.merge(obs[["uid", "new"]], on="uid", validate="m:1")
        data = data.assign(method=NAME, correct=data.new)
        results = []
        for _, group in data.groupby("dataset"):
            panels = {
                "test": group[group.benchmark == "test"],
                "transfer": group[group.benchmark.str.startswith("transfer_")],
                "noise_test": group[group.benchmark == "noise_test"],
            }
            results.append(alignment.live_ranking(panels).loc[NAME].to_numpy())
        np.testing.assert_allclose(
            np.mean(results, axis=0), [100, 73.80332437, 80.59505509]
        )

    def test_transfer_coverage_and_fit_averages(self):
        tables = alignment.recorded_tables(RESULTS)
        overview = tables["Overview"]
        self.assertEqual(
            list(overview.category.unique()),
            ["Learned flows", "Learned non-flows", "Non-learnable methods"],
        )
        for key in ("specialist0", "three0", "restart"):
            self.assertNotIn(key, overview.index)
            self.assertNotIn(key, tables["Original conditions"])
            self.assertNotIn(key, tables["external VA"].index)
            self.assertNotIn(key, tables["external_by_training"].method.values)
        fits = pd.read_csv(RESULTS / "comparison/transfer_fits.csv.gz")
        for panel, metric, count in [
            ("external", "external VA", 859),
            ("molecular", "molecular exact", 5000),
        ]:
            panel_rows = fits[fits.panel == panel]
            table = tables[metric]
            for method, rows in panel_rows.groupby("method"):
                scores = rows.pivot(index="fit", columns="condition", values="score")
                self.assertFalse(scores.isna().any().any())
                self.assertTrue(rows.groupby("fit").pairs.sum().eq(count).all())
                np.testing.assert_allclose(
                    scores[table.columns].mean(), table.loc[method]
                )
            for method in alignment.MULTI_SEED:
                self.assertEqual(
                    panel_rows[panel_rows.method == method].fit.nunique(), 5
                )
                self.assertTrue(np.isfinite(overview.loc[method, metric]))

    def test_specialist_and_three_start_score_each_fit_once(self):
        methods = alignment.select_evaluations(
            alignment.MULTI_SEED, [], WEIGHTS, FrozenDataset.REFERENCE
        )
        rows = next(alignment.evaluate_pairs(methods, [example()]))
        for method in alignment.MULTI_SEED:
            self.assertEqual(
                rows.loc[rows.method == method, "seed"].tolist(), list(range(5))
            )
        rows["correct"] = rows.seed < 2
        scores = alignment.panel_scores(rows, "custom")
        self.assertEqual(set(scores.method), set(alignment.MULTI_SEED))
        np.testing.assert_allclose(scores.exact, 40.0)

    def test_external_inputs_and_scoring(self):
        with np.load(EXTERNAL, allow_pickle=False) as archive:
            cases = json.loads(str(archive["index"]))
            self.assertEqual(len(cases), 859)
            self.assertEqual(len({r["uid"] for r in cases}), 859)
        case = next(external_pairs(EXTERNAL, conditions=["NGAB zinc"]))
        method = alignment.alignment_evaluation("degreeprofile")
        rows = next(alignment.evaluate_pairs([method], [case], external=True))
        scores = alignment.panel_scores(rows, "external")
        self.assertTrue(0 <= scores.loc["degreeprofile", "NGAB zinc"] <= 100)
        self.assertFalse(case["unique"])
        with self.assertRaises(ValueError):
            next(external_pairs(EXTERNAL, conditions=["bad name"]))

    def test_rounds_and_wheel(self):
        for dataset in FrozenDataset:
            for method in alignment.TRAINABLE:
                check_checkpoint(checkpoint_folder(WEIGHTS, dataset, method), method)
        from experiment_runtime import __version__

        with ZipFile(
            ROOT / "dist" / f"notebook_runtime-{__version__}-py3-none-any.whl"
        ) as wheel:
            for file in (ROOT / "src/graph_matching/models/adaptive").iterdir():
                if file.suffix in (".cpp", ".py"):
                    self.assertEqual(
                        wheel.read(file.relative_to(ROOT / "src").as_posix()),
                        file.read_bytes(),
                    )

    @unittest.skipUnless(
        shutil.which("c++"), "C++17 compiler needed for adaptive repair"
    )
    def test_select_train_and_reload_without_overwriting(self):
        pairs = [example()]
        dataset = FrozenDataset.REFERENCE
        with tempfile.TemporaryDirectory() as work:
            for name in alignment.TRAINABLE:
                source = checkpoint_folder(WEIGHTS, dataset, name)
                dest = Path(work) / name
                train_alignment(name, pairs, dest, source=source, steps=1)
                check_checkpoint(source, name)
                with self.assertRaises(FileExistsError):
                    train_alignment(name, pairs, dest, source=source, steps=1)
                methods = alignment.select_evaluations(
                    [name], [], WEIGHTS, dataset, checkpoints={name: dest}
                )
                rows = next(alignment.evaluate_pairs(methods, pairs))
                self.assertEqual(rows.method.tolist(), [name])
                self.assertEqual(
                    alignment.panel_scores(rows, "custom").method.tolist(), [name]
                )
                if name == NAME:
                    self.assertTrue(rows.correct.item())

    def test_fresh_custom_fit_and_invalid_order(self):
        case = example()
        with self.assertRaises(ValueError):
            alignment_case(case["A_raw"], case["B_raw"], np.zeros(12, dtype=int))
        with tempfile.TemporaryDirectory() as work:
            current = train_alignment("dgmc", [case], Path(work) / "fresh", steps=1)
            check_checkpoint(current, "dgmc")
            with self.assertRaises(ValueError):
                check_checkpoint(current, "pcagm")
