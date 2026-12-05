"""Regression tests for the notebook's benchmark list, its rounds of weights, and the noise and
larger-graph benchmark."""

import ast
from collections.abc import Callable
import contextlib
from dataclasses import dataclass
import functools
import hashlib
import json
import io
import math
import operator
from pathlib import Path
import re
import shutil
import tempfile
import types
import unittest

import numpy as np

try:
    import torch
    from torch import nn
except ImportError:
    torch = nn = None
try:
    import pandas as pd
    from scipy.optimize import linear_sum_assignment, quadratic_assignment
except ImportError:
    pd = None

NOTEBOOK = Path(__file__).resolve().parents[1] / "Learned_Isospectral_Flows_Research_Template.ipynb"


def notebook_definitions(*names, **namespace):
    """Execute the named top-level functions, classes, and assignments of the notebook."""
    wanted, found = set(names), []
    for cell in json.loads(NOTEBOOK.read_text())["cells"]:
        if cell["cell_type"] != "code":
            continue
        try:
            tree = ast.parse("".join(cell["source"]))
        except SyntaxError:
            continue
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in wanted:
                found.append((node.name, node))
            elif (isinstance(node, ast.Assign) and len(node.targets) == 1
                  and isinstance(node.targets[0], ast.Name) and node.targets[0].id in wanted):
                found.append((node.targets[0].id, node))
    missing = wanted - {name for name, _ in found}
    if missing:
        raise AssertionError(f"Notebook is missing {sorted(missing)}")
    module = ast.Module(body=[node for _, node in found], type_ignores=[])
    namespace = dict(np=np, math=math, hashlib=hashlib, functools=functools, operator=operator,
                     torch=torch, nn=nn, pd=pd, **namespace)
    if pd is not None:
        namespace.update(linear_sum_assignment=linear_sum_assignment,
                         quadratic_assignment=quadratic_assignment)
    exec(compile(module, str(NOTEBOOK), "exec"), namespace)
    return namespace


GRAPH_HELPERS = ("normalize_adjacency", "round_scores", "is_permutation_matrix", "verify_permutation",
                 "adjacency_mismatches", "result_row", "edge_swap_count", "make_noisy_cases",
                 "haar_orthogonal", "_positive_integer")


def adjacency(n, edges):
    raw = np.zeros((n, n), dtype=np.float32)
    for i, j in edges:
        raw[i, j] = raw[j, i] = 1
    return raw


def frozen_case(ns, raw, case_id, *, unique, seed=0):
    """A pair built like `make_case`: A is a relabeled copy of B."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(raw))
    P = np.eye(len(raw), dtype=np.float32)[order]
    A_raw = raw[np.ix_(order, order)].copy()
    return dict(A=ns["normalize_adjacency"](A_raw), B=ns["normalize_adjacency"](raw), A_raw=A_raw,
                B_raw=raw.copy(), P=P, T0=ns["haar_orthogonal"](len(raw), rng), unique=unique,
                n=len(raw), family="test", name="test", graph_id=case_id, case_id=case_id)


# A spider with legs of one, two, and three edges has no nontrivial automorphism.
SPIDER = adjacency(7, [(0, 1), (0, 2), (2, 3), (0, 4), (4, 5), (5, 6)])
# Distinct eigenvalues and a nonsingular |U||V|^T make the spectral matching matrix unique, so
# it does not depend on the eigensolver. Trees such as SPIDER lack the second property.
WELL_POSED = adjacency(7, [(0, 1), (0, 2), (0, 3), (1, 2), (1, 4), (1, 5), (2, 5), (2, 6), (3, 6)])
CYCLE = adjacency(8, [(i, (i + 1) % 8) for i in range(8)])
COMPLETE = adjacency(5, [(i, j) for i in range(5) for j in range(i + 1, 5)])
# Ten vertices: every pair is an edge except four disjoint pairs.
DENSE = adjacency(10, [(i, j) for i in range(10) for j in range(i + 1, 10)
                       if (i, j) not in {(0, 1), (2, 3), (4, 5), (6, 7)}])


@unittest.skipIf(pd is None, "pandas and SciPy are required")
class NoisyPairs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ns = notebook_definitions(*GRAPH_HELPERS)

    def cases(self):
        return [frozen_case(self.ns, SPIDER, "spider", unique=True),
                frozen_case(self.ns, CYCLE, "cycle", unique=False),
                frozen_case(self.ns, COMPLETE, "complete", unique=False),
                frozen_case(self.ns, DENSE, "dense", unique=False)]

    def test_swap_counts(self):
        count = self.ns["edge_swap_count"]
        self.assertEqual([count(level, 40) for level in ("clean", "1 swap", "3 swaps", "2%", "5%", "20%")],
                         [0, 1, 3, 1, 2, 8])
        self.assertEqual(count("20%", 7), 1)
        for level in ("0 swaps", "swap", "0%", "150%", "x%", "noise"):
            with self.assertRaises(ValueError):
                count(level, 40)

    def test_noisy_copies_change_only_b(self):
        for level in ("1 swap", "20%"):
            noisy = {case["source_case_id"]: case for case in self.ns["make_noisy_cases"](self.cases(), level, 0, 7)}
            self.assertEqual(set(noisy), {"spider", "cycle", "dense"})
            for frozen in self.cases():
                if frozen["case_id"] not in noisy:
                    continue
                case = noisy[frozen["case_id"]]
                B, clean = case["B_raw"], frozen["B_raw"]
                edges = int(clean.sum() // 2)
                swaps = self.ns["edge_swap_count"](level, edges)
                nonedges = len(clean) * (len(clean) - 1) // 2 - edges
                self.assertTrue(np.array_equal(B, B.T) and not np.diag(B).any() and np.isin(B, [0, 1]).all())
                self.assertEqual((case["removed_edges"], case["added_edges"]), (swaps, min(swaps, nonedges)))
                self.assertEqual(int(B.sum() // 2), edges - case["removed_edges"] + case["added_edges"])
                self.assertEqual(int(np.triu(B != clean, 1).sum()), case["removed_edges"] + case["added_edges"])
                for key in ("A", "A_raw", "P", "T0"):
                    self.assertTrue(np.array_equal(case[key], frozen[key]))
                self.assertTrue(np.array_equal(case["B_clean_raw"], clean))
                self.assertTrue(np.allclose(case["B"], self.ns["normalize_adjacency"](B)))
                self.assertEqual(case["case_id"], f"{frozen['case_id']}|{level}|0")
        dense = next(c for c in self.ns["make_noisy_cases"](self.cases(), "20%", 0, 7) if c["source_case_id"] == "dense")
        self.assertEqual((dense["removed_edges"], dense["added_edges"]), (8, 4))

    def test_clean_copy_is_the_frozen_pair(self):
        cases = self.cases()
        frozen = {case["case_id"]: case for case in cases}
        clean = self.ns["make_noisy_cases"](cases, "clean", 0, 7)
        self.assertEqual([case["source_case_id"] for case in clean], ["spider", "cycle", "dense"])
        for case in clean:
            self.assertIs(case["B"], frozen[case["source_case_id"]]["B"])
            self.assertTrue(np.array_equal(case["B_raw"], frozen[case["source_case_id"]]["B_raw"]))
        with self.assertRaises(ValueError):
            self.ns["make_noisy_cases"](self.cases(), "clean", 1, 7)

    def test_copies_are_reproducible_and_independent_of_other_pairs(self):
        make = self.ns["make_noisy_cases"]
        first = make(self.cases(), "5%", 1, 7)
        alone = make(self.cases()[1:2], "5%", 1, 7)[0]
        self.assertTrue(all(np.array_equal(a["B_raw"], b["B_raw"]) for a, b in zip(first, make(self.cases(), "5%", 1, 7))))
        self.assertTrue(np.array_equal(first[1]["B_raw"], alone["B_raw"]))
        other_draw = make(self.cases(), "5%", 2, 7)
        self.assertFalse(np.array_equal(first[1]["B_raw"], other_draw[1]["B_raw"]))


@unittest.skipIf(pd is None, "pandas and SciPy are required")
class PairScores(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ns = notebook_definitions(*GRAPH_HELPERS)

    def noisy(self, raw, unique, level="1 swap"):
        case = frozen_case(self.ns, raw, "case", unique=unique, seed=3)
        return self.ns["make_noisy_cases"]([case], level, 0, 11)[0]

    def test_planted_relabeling_on_noisy_pair(self):
        case = self.noisy(SPIDER, True)
        row = self.ns["result_row"](case, "m", 0, case["P"], 0.0)
        self.assertTrue(row["correct"] and row["as_good_as_planted"])
        self.assertEqual(row["mismatched_edges"], row["planted_mismatched_edges"])
        self.assertEqual(row["planted_mismatched_edges"], case["removed_edges"] + case["added_edges"])
        self.assertEqual(row["node_accuracy"], 1.0)
        self.assertLess(row["edge_correctness"], 1.0)

    def test_exact_match_to_the_observed_graph_is_not_a_clean_match(self):
        case = self.noisy(SPIDER, True)
        identity = np.eye(7, dtype=np.float32)
        observed = dict(case, A_raw=case["B_raw"], P=identity)
        row = self.ns["result_row"](observed, "m", 0, identity, 0.0)
        self.assertEqual(row["mismatched_edges"], 0)
        self.assertFalse(row["correct"])

    def test_automorphism_counts_as_correct(self):
        case = self.noisy(CYCLE, False, "clean")
        rotation = np.eye(8, dtype=np.float32)[[(i + 1) % 8 for i in range(8)]]
        row = self.ns["result_row"](case, "m", 0, case["P"] @ rotation, 0.0)
        self.assertTrue(row["correct"])
        self.assertTrue(math.isnan(row["node_accuracy"]))

    def test_wrong_and_missing_permutations(self):
        case = self.noisy(SPIDER, True, "clean")
        order = case["P"].argmax(axis=1)
        wrong = np.eye(7, dtype=np.float32)[np.r_[order[1], order[0], order[2:]]]
        row = self.ns["result_row"](case, "m", 0, wrong, 0.0)
        self.assertFalse(row["correct"])
        self.assertAlmostEqual(row["node_accuracy"], 5 / 7)
        for permutation in (None, np.ones((7, 7), dtype=np.float32)):
            row = self.ns["result_row"](case, "m", 0, permutation, 0.0)
            self.assertFalse(row["correct"] or row["as_good_as_planted"])
            self.assertEqual((row["edge_correctness"], row["node_accuracy"]), (0.0, 0.0))

    def test_frozen_pair_scores_against_its_own_b(self):
        case = frozen_case(self.ns, CYCLE, "cycle", unique=False)
        self.assertNotIn("B_clean_raw", case)
        row = self.ns["result_row"](case, "m", 0, case["P"], 0.0)
        self.assertTrue(row["correct"])
        self.assertEqual((row["mismatched_edges"], row["planted_mismatched_edges"]), (0, 0))


@unittest.skipIf(torch is None or pd is None, "PyTorch, pandas, and SciPy are required")
class NonlearnedSolvers(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ns = notebook_definitions(*GRAPH_HELPERS, "float64_device", "spectral_alignment", "spectral_match",
                                      "spectral_seed", "faq_match", DEVICE=torch.device("cpu"))

    def test_spectral_check_is_optional(self):
        case = frozen_case(self.ns, SPIDER, "spider", unique=True)
        noisy = self.ns["make_noisy_cases"]([case], "1 swap", 0, 5)[0]
        self.assertIsNone(self.ns["spectral_match"](noisy["A_raw"], noisy["B_raw"]))
        permutation = self.ns["spectral_match"](noisy["A_raw"], noisy["B_raw"], compare_spectra=False)
        self.assertTrue(self.ns["is_permutation_matrix"](permutation, 7))
        exact = self.ns["spectral_match"](case["A_raw"], case["B_raw"])
        self.assertTrue(np.array_equal(exact, self.ns["spectral_match"](case["A_raw"], case["B_raw"],
                                                                         compare_spectra=False)))

    def test_spectral_seed_rounds_to_a_match(self):
        case = frozen_case(self.ns, WELL_POSED, "well posed", unique=True)
        seed = self.ns["spectral_seed"](torch.as_tensor(case["A"])[None], torch.as_tensor(case["B"])[None])
        self.assertEqual(seed.dtype, torch.float32)
        self.assertTrue(self.ns["verify_permutation"](case["A_raw"], case["B_raw"],
                                                      self.ns["round_scores"](seed[0].numpy())))

    def test_batched_seed_equals_each_pair(self):
        # The cycle's repeated eigenvalues run the per-pair loop over equal-eigenvalue blocks at
        # batch positions after the first.
        for raw, name, unique in ((WELL_POSED, "well posed", True), (CYCLE, "cycle", False)):
            with self.subTest(name):
                cases = [frozen_case(self.ns, raw, name, unique=unique, seed=seed) for seed in (0, 1, 2)]
                A, B = (torch.as_tensor(np.stack([case[key] for case in cases])) for key in ("A", "B"))
                batch = self.ns["spectral_seed"](A, B)
                for index in range(len(cases)):
                    alone = self.ns["spectral_seed"](A[index:index + 1], B[index:index + 1])[0]
                    self.assertTrue(torch.allclose(batch[index], alone, atol=1e-6))

    def test_float64_runs_off_mps(self):
        self.assertEqual(self.ns["float64_device"]("mps").type, "cpu")
        self.assertEqual(self.ns["float64_device"]("cpu").type, "cpu")

    def test_faq_starts(self):
        case = frozen_case(self.ns, SPIDER, "spider", unique=True)
        noisy = self.ns["make_noisy_cases"]([case], "20%", 0, 5)[0]
        A, B = noisy["A_raw"], noisy["B_raw"]
        one, ten = self.ns["faq_match"](A, B), self.ns["faq_match"](A, B, starts=10)
        self.assertTrue(np.array_equal(ten, self.ns["faq_match"](A, B, starts=10)))
        self.assertLessEqual(self.ns["adjacency_mismatches"](A, B, ten), self.ns["adjacency_mismatches"](A, B, one))
        self.assertTrue(self.ns["is_permutation_matrix"](ten, 7))
        self.assertIsNone(self.ns["faq_match"](A, B[:6, :6]))


@unittest.skipIf(pd is None or torch is None, "pandas, SciPy, and PyTorch are required")
class SeveralStarts(unittest.TestCase):
    def setUp(self):
        self.calls = []

        def evaluate_model_with_recovery(model, cases, device, *, name, seed=0, **settings):
            # Mismatches depend only on the starting matrix, so the test knows the best start.
            self.calls.append(settings)
            rows = [dict(case_id=case["case_id"], method=name, seed=seed,
                         mismatched_edges=None if case["T0"][0, 0] < -0.9 else
                         int(1000 * abs(float(case["T0"][0, 0]))), seconds=1.0, correct=False)
                    for case in reversed(cases)]
            return pd.DataFrame(rows)

        self.ns = notebook_definitions("haar_orthogonal", "_positive_integer", "start_matrix",
                                       "evaluate_model_starts",
                                       evaluate_model_with_recovery=evaluate_model_with_recovery)
        rng = np.random.default_rng(0)
        self.cases = [dict(case_id=f"pair{i}", n=6, T0=self.ns["haar_orthogonal"](6, rng)) for i in range(5)]

    def test_every_start_is_reported(self):
        rows = self.ns["evaluate_model_starts"](None, self.cases, "cpu", name="m", starts=3,
                                                recovery_method="hungarian")
        self.assertEqual(len(rows), 3 * len(self.cases))
        self.assertTrue(all(call == {"recovery_method": "hungarian"} for call in self.calls))
        for (_, row) in rows.iterrows():
            case = next(case for case in self.cases if case["case_id"] == row["case_id"])
            first = float(self.ns["start_matrix"](case, row["start"])[0, 0])
            expected = None if first < -0.9 else int(1000 * abs(first))
            self.assertEqual(row["mismatched_edges"], expected)
        self.assertEqual(sorted(rows["start"].unique()), [0, 1, 2])

    def test_start_matrices(self):
        case = self.cases[0]
        self.assertIs(self.ns["start_matrix"](case, 0), case["T0"])
        second = self.ns["start_matrix"](case, 2)
        self.assertTrue(np.array_equal(second, self.ns["start_matrix"](case, 2)))
        self.assertTrue(np.allclose(second @ second.T, np.eye(6), atol=1e-5))
        self.assertFalse(np.array_equal(second, self.ns["start_matrix"](self.cases[1], 2)))
        # A noisy copy starts from the same matrices as its frozen pair.
        noisy = dict(case, case_id=f"{case['case_id']}|5%|0", source_case_id=case["case_id"])
        self.assertTrue(np.array_equal(self.ns["start_matrix"](noisy, 2), second))


@unittest.skipIf(pd is None, "pandas is required")
class StartSensitivity(unittest.TestCase):
    def setUp(self):
        attempts = {  # level, pair: mismatched vertex pairs and correctness of starts 0, 1, 2.
            ("clean", "p1"): ([3, 0, 0], [False, True, True]),
            ("clean", "p2"): ([2, 4, 1], [False, False, False]),
            ("5%", "p3"): ([5, 2, 2], [False, True, False]),
            ("5%", "p4"): ([1, 3, 0], [True, False, False]),
        }
        rows = [dict(method="m", seed=0, level=level, case_id=pair, start=start, mismatched_edges=mismatches[start],
                     correct=correct[start], seconds=1.0)
                for (level, pair), (mismatches, correct) in attempts.items() for start in (2, 0, 1)]
        tables = notebook_definitions("start_sensitivity_tables")["start_sensitivity_tables"]
        self.tables = tables(pd.DataFrame(rows), (1, 3))

    def row(self, name, **keys):
        table = self.tables[name]
        for key, value in keys.items():
            table = table[table[key] == value]
        self.assertEqual(len(table), 1)
        return table.iloc[0]

    def test_accuracy_of_each_start(self):
        self.assertEqual([self.row("per_start", level="clean", start=k)["accuracy"] for k in range(3)], [0, 0.5, 0.5])
        spread = self.row("spread", level="clean")
        self.assertEqual((spread["t0"], spread["minimum"], spread["maximum"]), (0, 0, 0.5))
        self.assertAlmostEqual(spread["mean"], 1 / 3)
        # Levels keep the order in which they were run, not alphabetical order.
        self.assertEqual(list(self.tables["spread"]["level"]), ["clean", "5%"])

    def test_verified_stop_on_clean_pairs(self):
        stop = self.row("verified_stop", budget=3)
        self.assertEqual((stop["solved"], stop["mean_starts"], stop["mean_seconds"]), (0.5, 2.5, 2.5))
        stop = self.row("verified_stop", budget=1)
        self.assertEqual((stop["solved"], stop["mean_starts"], stop["mean_seconds"]), (0, 1, 1))

    def test_fewest_mismatches_and_selection_gap(self):
        kept = self.row("fewest_mismatches", level="5%", budget=3)
        self.assertEqual((kept["accuracy"], kept["some_start_correct"], kept["mean_seconds"]), (0.5, 1, 3))
        kept = self.row("fewest_mismatches", level="5%", budget=1)
        self.assertEqual((kept["accuracy"], kept["some_start_correct"], kept["mean_seconds"]), (0.5, 0.5, 1))
        self.assertEqual(self.row("fewest_mismatches", level="clean", budget=3)["accuracy"], 0.5)


def benchmark_definitions(*names, **namespace):
    """Load the benchmark list with stand-ins for the models, losses, and solvers it names."""
    model_methods = {"__init__": lambda self, **settings: None, "to": lambda self, device: self,
                     "eval": lambda self: self, "requires_grad_": lambda self, value: self}
    stand_ins = {name: type(name, (), model_methods)
                 for name in ("ReferenceLearnedFlow", "ReferenceScoreNetwork",
                              "SpectralSeedRecoveryNetwork", "FixedFlow")}
    stand_ins.update({name: (lambda *args, **kwargs: None) for name in
                      ("reference_flow_loss", "reference_score_loss", "spectral_match",
                       "faq_match", "nauty_match")})
    return notebook_definitions(
        "ModelBenchmark", "SolverBenchmark", "REFERENCE_TRAINING_SETTINGS", "BENCHMARKS", "BENCHMARKS_BY_NAME",
        "TRAINED_BENCHMARKS", *names, dataclass=dataclass, Callable=Callable, json=json, re=re, shutil=shutil,
        Path=Path, REFERENCE_SEED=0, **{**stand_ins, **namespace})


class Benchmarks(unittest.TestCase):
    def test_one_list_of_every_benchmark(self):
        ns = benchmark_definitions()
        self.assertEqual([benchmark.name for benchmark in ns["BENCHMARKS"]], [
            "learned_flow", "score_only", "spectral_seed_recovery", "spectral", "spectral_any_spectra",
            "faq", "faq_10_starts", "nauty", "fixed_brockett", "fixed_nonnegative"])
        losses = {benchmark.name: benchmark.loss for benchmark in ns["TRAINED_BENCHMARKS"]}
        self.assertEqual(losses, {"learned_flow": ns["reference_flow_loss"],
                                  "score_only": ns["reference_score_loss"],
                                  "spectral_seed_recovery": ns["reference_score_loss"]})
        fixed = ns["BENCHMARKS_BY_NAME"]["fixed_nonnegative"].factory
        self.assertIs(fixed.func, ns["FixedFlow"])
        self.assertEqual(fixed.keywords, dict(steps=30, step_size=0.25, penalty=0.1))

    def test_labels_and_order(self):
        ns = benchmark_definitions("METHOD_NAMES", "method_display_name", "method_order")
        self.assertEqual(ns["method_display_name"]("spectral_seed_recovery"),
                         "Non-learnable spectral seed + recovery (Oscar)")
        self.assertEqual(ns["method_display_name"]("faq_10_starts"), "FAQ, 10 starts")
        self.assertEqual(ns["method_display_name"]("my model"), "my model")
        methods = ["my model", "nauty", "fixed_brockett", "learned_flow", "faq"]
        self.assertEqual(sorted(methods, key=ns["method_order"]),
                         ["learned_flow", "faq", "nauty", "fixed_brockett", "my model"])

    def test_repository_rounds_match_their_records(self):
        ns = benchmark_definitions("sha256_file")
        root = NOTEBOOK.parent / "benchmarks"
        for benchmark in ns["TRAINED_BENCHMARKS"]:
            record = json.loads((root / benchmark.name / "round_1" / "round.json").read_text())
            self.assertEqual((record["benchmark"], record["round"]), (benchmark.name, 1))
            self.assertEqual(benchmark.training, record["training"])
            self.assertEqual(ns["sha256_file"](root / benchmark.name / "round_1" / "best.pt"), record["sha256"])


class BenchmarkRounds(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.root)
        self.loaded, self.fitted, self.events = [], [], []

        def load_checkpoint(model, path, *, expected_id, expected_step, freeze):
            self.loaded.append((Path(path), expected_id, expected_step, freeze))
            return model, {"best_step": expected_step}

        def fit(model, loss_fn, train_pools, validation_cases, *, output_dir, **settings):
            self.events.append("fit")
            checkpoint = Path(output_dir) / "best.pt"
            checkpoint.write_bytes(b"retrained")
            self.fitted.append((loss_fn, Path(output_dir), settings))
            return dict(checkpoint=str(checkpoint), experiment_id="new", best_step=7, best_validation=0.5)

        def work_dir(*parts):
            folder = self.root / "work" / Path(*parts)
            folder.mkdir(parents=True, exist_ok=True)
            return folder

        self.ns = benchmark_definitions(
            "sha256_file", "benchmark_rounds", "load_benchmark_round", "retrain_benchmark",
            "retrain_benchmarks", "load_benchmarks", contextlib=contextlib,
            load_checkpoint=load_checkpoint, fit=fit, work_dir=work_dir,
            check_cuda_training=lambda settings, pools: self.events.append("cuda check"),
            _overflow_safe_gradient_clipping=contextlib.nullcontext, BENCHMARKS_ROOT=self.root / "benchmarks",
            DEVICE="cpu", runtime=types.SimpleNamespace(name="local"), train_pools={}, validation_cases=[],
            dataset_id="data", QUICK_CHECK=False,
            DATA_SOURCE="reference")

    def add_round(self, name, number, weights=b"weights"):
        folder = self.root / "benchmarks" / name / f"round_{number}"
        folder.mkdir(parents=True)
        (folder / "best.pt").write_bytes(weights)
        record = dict(benchmark=name, round=number, experiment_id=f"id{number}", step=number * 100,
                      sha256=hashlib.sha256(weights).hexdigest())
        (folder / "round.json").write_text(json.dumps(record))
        return folder

    def test_latest_round_is_loaded(self):
        for number in (1, 2, 10):
            self.add_round("score_only", number)
        (self.root / "benchmarks" / "score_only" / "round_11.partial").mkdir()
        self.add_round("learned_flow", 1)
        with contextlib.redirect_stdout(io.StringIO()):
            models, checkpoints = self.ns["load_benchmarks"]()
        self.assertEqual({name: metadata["round"] for name, metadata in checkpoints.items()},
                         {"score_only": 10, "learned_flow": 1})
        self.assertEqual(self.loaded[1][1:], ("id10", 1000, True))
        # Oscar's model has no round here; the fixed flows need no weights.
        self.assertEqual(set(models), {"learned_flow", "score_only", "fixed_brockett", "fixed_nonnegative"})

    def test_changed_weights_are_rejected(self):
        folder = self.add_round("score_only", 1)
        (folder / "best.pt").write_bytes(b"changed")
        benchmark = self.ns["BENCHMARKS_BY_NAME"]["score_only"]
        with self.assertRaisesRegex(ValueError, "differ from their round record"):
            self.ns["load_benchmark_round"](benchmark, folder)

    def test_retraining_adds_a_round(self):
        first = self.add_round("spectral_seed_recovery", 1)
        with contextlib.redirect_stdout(io.StringIO()):
            self.ns["retrain_benchmarks"](("spectral_seed_recovery",))
        self.assertEqual((first / "best.pt").read_bytes(), b"weights")
        second = self.root / "benchmarks" / "spectral_seed_recovery" / "round_2"
        self.assertEqual((second / "best.pt").read_bytes(), b"retrained")
        record = json.loads((second / "round.json").read_text())
        self.assertEqual((record["round"], record["experiment_id"], record["step"]), (2, "new", 7))
        self.assertEqual(record["sha256"], hashlib.sha256(b"retrained").hexdigest())
        self.assertFalse((second.parent / "round_2.partial").exists())
        loss_fn, output_dir, settings = self.fitted[0]
        self.assertIs(loss_fn, self.ns["reference_score_loss"])
        self.assertEqual(output_dir.parts[-2:], ("spectral_seed_recovery", "round_2"))
        # The entry's own settings, not the notebook-wide ones, and the CUDA check runs first.
        reference = self.ns["REFERENCE_TRAINING_SETTINGS"]
        self.assertEqual({key: settings[key] for key in reference}, reference)
        self.assertEqual(record["training"], self.ns["REFERENCE_TRAINING_SETTINGS"])
        self.assertEqual(self.events, ["cuda check", "fit"])

    def test_retraining_needs_a_trainable_benchmark_and_the_full_reference_data(self):
        with self.assertRaisesRegex(ValueError, "Not trainable"):
            self.ns["retrain_benchmarks"](("faq",))
        self.ns["QUICK_CHECK"] = True
        with self.assertRaisesRegex(ValueError, "full reference data"):
            self.ns["retrain_benchmarks"](("score_only",))
        self.ns["retrain_benchmarks"](())
        self.assertEqual(self.fitted, [])


@unittest.skipIf(torch is None or pd is None, "PyTorch, pandas, and SciPy are required")
class SpectralSeedRecovery(unittest.TestCase):
    def test_scores_start_from_the_spectral_seed(self):
        ns = notebook_definitions(*GRAPH_HELPERS, "float64_device", "spectral_alignment", "spectral_seed",
                                  "_batch_inputs", "LearnedFlowNetwork", "SpectralSeedRecoveryNetwork")
        model = ns["SpectralSeedRecoveryNetwork"](width=8, depth=2, seed=0)
        self.assertEqual(tuple(model.recovery.weights[0].shape), (7, 8, 7))
        with torch.no_grad():
            model.recovery.weights[-1].zero_()
            model.recovery.biases[-1].zero_()
        case = frozen_case(ns, WELL_POSED, "well posed", unique=True)
        with torch.no_grad():
            output = model(case["A"], case["B"], case["T0"])
        seed = ns["spectral_seed"](torch.as_tensor(case["A"])[None], torch.as_tensor(case["B"])[None])[0]
        self.assertTrue(torch.allclose(output["scores"], seed))
        self.assertTrue(ns["verify_permutation"](case["A_raw"], case["B_raw"],
                                                 ns["round_scores"](output["scores"].numpy())))


class TrainingIdentity(unittest.TestCase):
    def test_version_4_runs_still_resume(self):
        matches = notebook_definitions("_checkpoint_matches_run")["_checkpoint_matches_run"]
        settings = {f"portable_v{v}": {"version": v} for v in (1, 2, 3, 4)}
        settings["portable_resume"] = {"version": 5}
        for version in (1, 2, 3, 4, 5):
            self.assertTrue(matches({"portable_resume": {"version": version}}, settings))
        self.assertFalse(matches({"portable_resume": {"version": 6}}, settings))


if __name__ == "__main__":
    unittest.main()
