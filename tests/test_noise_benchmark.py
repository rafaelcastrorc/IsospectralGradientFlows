"""The noise and larger-graph benchmark, several starting matrices per pair, and the rounds of
trained weights."""
import hashlib
import json
import math
from pathlib import Path
import shutil
import tempfile
import types
import unittest
from unittest.mock import patch
import zipfile

import numpy as np

try:
    import torch
except ImportError:
    torch = None
else:
    import pandas as pd

    from graph_matching.training import weight_rounds
    from graph_matching.training.checkpoints import sha256_file
    from graph_matching.benchmarks.evaluation import result_row
    from graph_matching.data.datasets import FrozenDataset, dataset_input
    from graph_matching.data.graphs import normalize_adjacency
    from graph_matching.benchmarks.methods import (
        NONLEARNED_METHODS, REFERENCE_MODELS, REFERENCE_TRAINING_SETTINGS, TRIAL_MODELS, UNCLIPPED,
        baseline_evaluations,
        evaluate_baselines,
    )
    from graph_matching.models.spectral_scores import SpectralScoreNetwork
    from graph_matching.data.pairs import haar_orthogonal
    from graph_matching.data.permutations import (
        adjacency_mismatches, is_permutation_matrix, round_scores, verify_permutation,
    )
    from graph_matching.benchmarks.reports import method_display_name, method_order
    from graph_matching.benchmarks.noise_benchmark import (
        edge_swap_count, evaluate_model_starts, make_noisy_cases, start_matrix,
        start_sensitivity_tables,
    )
    from graph_matching.benchmarks.noise_inputs import (
        FrozenNoiseInputs, GeneratedNoiseInputs, NoiseSettings, extra_start, graph_key,
        spectral_radius, write_noise_inputs,
    )
    from graph_matching.data.datasets import pair_set_fingerprint, read_pair_set
    from graph_matching.identity import _data_fingerprint
    from graph_matching.solvers.quadratic_assignment import faq_match
    from graph_matching.solvers.spectral import spectral_match, spectral_scores
    from graph_matching.training.weight_rounds import load_round, model_folder, round_folders, train_round

REPOSITORY = Path(__file__).resolve().parents[1]
TRAINED_WEIGHTS = REPOSITORY / "trained_weights"


def adjacency(n, edges):
    raw = np.zeros((n, n), dtype=np.float32)
    for i, j in edges:
        raw[i, j] = raw[j, i] = 1
    return raw


def frozen_case(raw, case_id, *, unique, seed=0):
    """A frozen pair in the stored format: A is a relabeled copy of B."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(raw))
    P = np.eye(len(raw), dtype=np.float32)[order]
    A_raw = raw[np.ix_(order, order)].copy()
    return dict(A=normalize_adjacency(A_raw), B=normalize_adjacency(raw), A_raw=A_raw,
                B_raw=raw.copy(), P=P, T0=haar_orthogonal(len(raw), rng), unique=unique,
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


@unittest.skipIf(torch is None, "PyTorch is required for the graph-matching package")
class NoisyPairs(unittest.TestCase):
    def cases(self):
        return [frozen_case(SPIDER, "spider", unique=True),
                frozen_case(CYCLE, "cycle", unique=False),
                frozen_case(COMPLETE, "complete", unique=False),
                frozen_case(DENSE, "dense", unique=False)]

    def test_swap_counts(self):
        self.assertEqual([edge_swap_count(level, 40)
                          for level in ("clean", "1 swap", "3 swaps", "2%", "5%", "20%")],
                         [0, 1, 3, 1, 2, 8])
        self.assertEqual(edge_swap_count("20%", 7), 1)
        for level in ("0 swaps", "swap", "0%", "150%", "x%", "noise"):
            with self.assertRaises(ValueError):
                edge_swap_count(level, 40)

    def test_noisy_copies_change_only_b(self):
        for level in ("1 swap", "20%"):
            noisy = {case["source_case_id"]: case
                     for case in make_noisy_cases(self.cases(), level, 0, 7, spectral_radius)}
            self.assertEqual(set(noisy), {"spider", "cycle", "dense"})
            for frozen in self.cases():
                if frozen["case_id"] not in noisy:
                    continue
                case = noisy[frozen["case_id"]]
                B, clean = case["B_raw"], frozen["B_raw"]
                edges = int(clean.sum() // 2)
                swaps = edge_swap_count(level, edges)
                nonedges = len(clean) * (len(clean) - 1) // 2 - edges
                self.assertTrue(np.array_equal(B, B.T) and not np.diag(B).any()
                                and np.isin(B, [0, 1]).all())
                self.assertEqual((case["removed_edges"], case["added_edges"]),
                                 (swaps, min(swaps, nonedges)))
                self.assertEqual(int(B.sum() // 2),
                                 edges - case["removed_edges"] + case["added_edges"])
                self.assertEqual(int(np.triu(B != clean, 1).sum()),
                                 case["removed_edges"] + case["added_edges"])
                for key in ("A", "A_raw", "P", "T0"):
                    self.assertTrue(np.array_equal(case[key], frozen[key]))
                self.assertTrue(np.array_equal(case["B_clean_raw"], clean))
                self.assertTrue(np.array_equal(case["B"], normalize_adjacency(B)))
                self.assertEqual(case["case_id"], f"{frozen['case_id']}|{level}|0")
        dense = next(case for case in make_noisy_cases(self.cases(), "20%", 0, 7, spectral_radius)
                     if case["source_case_id"] == "dense")
        self.assertEqual((dense["removed_edges"], dense["added_edges"]), (8, 4))

    def test_clean_copy_is_the_frozen_pair(self):
        cases = self.cases()
        frozen = {case["case_id"]: case for case in cases}
        clean = make_noisy_cases(cases, "clean", 0, 7, spectral_radius)
        self.assertEqual([case["source_case_id"] for case in clean], ["spider", "cycle", "dense"])
        for case in clean:
            self.assertIs(case["B"], frozen[case["source_case_id"]]["B"])
            self.assertTrue(np.array_equal(case["B_raw"], frozen[case["source_case_id"]]["B_raw"]))
        with self.assertRaises(ValueError):
            make_noisy_cases(self.cases(), "clean", 1, 7, spectral_radius)

    def test_copies_are_reproducible_and_independent_of_other_pairs(self):
        first = make_noisy_cases(self.cases(), "5%", 1, 7, spectral_radius)
        again = make_noisy_cases(self.cases(), "5%", 1, 7, spectral_radius)
        alone = make_noisy_cases(self.cases()[1:2], "5%", 1, 7, spectral_radius)[0]
        self.assertTrue(all(np.array_equal(a["B_raw"], b["B_raw"]) for a, b in zip(first, again)))
        self.assertTrue(np.array_equal(first[1]["B_raw"], alone["B_raw"]))
        other_draw = make_noisy_cases(self.cases(), "5%", 2, 7, spectral_radius)
        self.assertFalse(np.array_equal(first[1]["B_raw"], other_draw[1]["B_raw"]))


@unittest.skipIf(torch is None, "PyTorch is required for the graph-matching package")
class PairScores(unittest.TestCase):
    def noisy(self, raw, unique, level="1 swap"):
        case = frozen_case(raw, "case", unique=unique, seed=3)
        return make_noisy_cases([case], level, 0, 11, spectral_radius)[0]

    def test_planted_relabeling_on_noisy_pair(self):
        case = self.noisy(SPIDER, True)
        row = result_row(case, "m", 0, case["P"])
        self.assertTrue(row["correct"] and row["as_good_as_planted"])
        self.assertEqual(row["mismatched_edges"], row["planted_mismatched_edges"])
        self.assertEqual(row["planted_mismatched_edges"],
                         case["removed_edges"] + case["added_edges"])
        self.assertEqual(row["vertex_accuracy"], 1.0)
        self.assertLess(row["edge_correctness"], 1.0)

    def test_exact_match_to_the_observed_graph_is_not_a_clean_match(self):
        case = self.noisy(SPIDER, True)
        identity = np.eye(7, dtype=np.float32)
        row = result_row(dict(case, A_raw=case["B_raw"], P=identity), "m", 0, identity)
        self.assertEqual(row["mismatched_edges"], 0)
        self.assertFalse(row["correct"])

    def test_automorphism_counts_as_correct(self):
        case = self.noisy(CYCLE, False, "clean")
        rotation = np.eye(8, dtype=np.float32)[[(i + 1) % 8 for i in range(8)]]
        row = result_row(case, "m", 0, case["P"] @ rotation)
        self.assertTrue(row["correct"])
        self.assertTrue(math.isnan(row["vertex_accuracy"]))

    def test_wrong_and_missing_permutations(self):
        case = self.noisy(SPIDER, True, "clean")
        order = case["P"].argmax(axis=1)
        wrong = np.eye(7, dtype=np.float32)[np.r_[order[1], order[0], order[2:]]]
        row = result_row(case, "m", 0, wrong)
        self.assertFalse(row["correct"])
        self.assertAlmostEqual(row["vertex_accuracy"], 5 / 7)
        for permutation in (None, np.ones((7, 7), dtype=np.float32)):
            row = result_row(case, "m", 0, permutation)
            self.assertFalse(row["correct"] or row["as_good_as_planted"])
            self.assertEqual((row["edge_correctness"], row["vertex_accuracy"]), (0.0, 0.0))

    def test_frozen_pair_scores_against_its_own_b(self):
        case = frozen_case(CYCLE, "cycle", unique=False)
        row = result_row(case, "m", 0, case["P"])
        self.assertTrue(row["correct"])
        self.assertEqual((row["mismatched_edges"], row["planted_mismatched_edges"]), (0, 0))


@unittest.skipIf(torch is None, "PyTorch is required for the graph-matching package")
class NonlearnedSolvers(unittest.TestCase):
    def test_spectral_check_is_optional(self):
        case = frozen_case(SPIDER, "spider", unique=True)
        noisy = make_noisy_cases([case], "1 swap", 0, 5, spectral_radius)[0]
        self.assertIsNone(spectral_match(noisy["A_raw"], noisy["B_raw"]))
        permutation = spectral_match(noisy["A_raw"], noisy["B_raw"], compare_spectra=False)
        self.assertTrue(is_permutation_matrix(permutation, 7))
        exact = spectral_match(case["A_raw"], case["B_raw"])
        self.assertTrue(np.array_equal(
            exact, spectral_match(case["A_raw"], case["B_raw"], compare_spectra=False)))

    def test_spectral_scores_round_to_a_match(self):
        case = frozen_case(WELL_POSED, "well posed", unique=True)
        scores = spectral_scores(torch.as_tensor(case["A"])[None], torch.as_tensor(case["B"])[None])
        self.assertEqual(scores.dtype, torch.float32)
        self.assertTrue(verify_permutation(case["A_raw"], case["B_raw"],
                                           round_scores(scores[0].numpy())))

    def test_batched_scores_equal_each_pair(self):
        # The cycle's repeated eigenvalues run the per-pair loop over equal-eigenvalue blocks
        # at batch positions after the first.
        for raw, name, unique in ((WELL_POSED, "well posed", True), (CYCLE, "cycle", False)):
            with self.subTest(name):
                cases = [frozen_case(raw, name, unique=unique, seed=seed) for seed in (0, 1, 2)]
                A, B = (torch.as_tensor(np.stack([case[key] for case in cases]))
                        for key in ("A", "B"))
                batch = spectral_scores(A, B)
                for index in range(len(cases)):
                    alone = spectral_scores(A[index:index + 1], B[index:index + 1])[0]
                    self.assertTrue(torch.allclose(batch[index], alone, atol=1e-6))

    def test_exact_methods_may_reject_noisy_pairs(self):
        # Nauty rejects the noisy spider: no relabeling maps A onto it. That is no failure
        # of the method, because the planted relabeling does not map A onto it either.
        case = frozen_case(SPIDER, "spider", unique=True)
        noisy = make_noisy_cases([case], "1 swap", 0, 5, spectral_radius)
        def nauty_rows(cases):
            evaluations = baseline_evaluations({}, ["nauty"], device="cpu", seed=0,
                                               anchor_states=1, settings={})
            return evaluate_baselines(evaluations, cases)[0]

        rows = nauty_rows(noisy)
        self.assertEqual(rows["correct"].tolist(), [False])
        def no_match(A, B):
            return None

        broken = {**NONLEARNED_METHODS, "nauty": NONLEARNED_METHODS["nauty"]._replace(solve=no_match)}
        with patch.dict("graph_matching.benchmarks.methods.NONLEARNED_METHODS", broken), \
                self.assertRaisesRegex(RuntimeError, "found no match"):
            nauty_rows([case])

    def test_faq_random_starts(self):
        case = frozen_case(SPIDER, "spider", unique=True)
        noisy = make_noisy_cases([case], "20%", 0, 5, spectral_radius)[0]
        A, B = noisy["A_raw"], noisy["B_raw"]
        one = faq_match(A, B, "uniform")
        ten = faq_match(A, B, "uniform", random_starts=9)
        self.assertTrue(np.array_equal(ten, faq_match(A, B, "uniform", random_starts=9)))
        self.assertLessEqual(adjacency_mismatches(A, B, ten), adjacency_mismatches(A, B, one))
        self.assertTrue(is_permutation_matrix(ten, 7))


@unittest.skipIf(torch is None, "PyTorch is required for the graph-matching package")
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

        patcher = patch("graph_matching.benchmarks.noise_benchmark.evaluate_model_with_recovery",
                        evaluate_model_with_recovery)
        patcher.start()
        self.addCleanup(patcher.stop)
        rng = np.random.default_rng(0)
        self.cases = [dict(case_id=f"pair{i}", n=6, T0=haar_orthogonal(6, rng),
                           starts=np.stack([haar_orthogonal(6, rng) for _ in range(2)]))
                      for i in range(5)]

    def test_every_start_is_reported(self):
        rows = evaluate_model_starts(None, self.cases, "cpu", name="m", starts=3,
                                     recovery_method="hungarian")
        self.assertEqual(len(rows), 3 * len(self.cases))
        self.assertTrue(all(call == {"recovery_method": "hungarian"} for call in self.calls))
        for _, row in rows.iterrows():
            case = next(case for case in self.cases if case["case_id"] == row["case_id"])
            first = float(start_matrix(case, row["start"])[0, 0])
            self.assertEqual(row["mismatched_edges"],
                             None if first < -0.9 else int(1000 * abs(first)))
        self.assertEqual(sorted(rows["start"].unique()), [0, 1, 2])

    def test_start_matrices(self):
        case = self.cases[0]
        self.assertIs(start_matrix(case, 0), case["T0"])
        self.assertTrue(np.array_equal(start_matrix(case, 2), case["starts"][1]))
        with self.assertRaisesRegex(ValueError, "has 3 starts, not 4"):
            start_matrix(case, 3)
        with self.assertRaisesRegex(ValueError, "has 3 starts, not 4"):
            evaluate_model_starts(None, self.cases, "cpu", name="m", starts=4)


@unittest.skipIf(torch is None, "PyTorch is required for the graph-matching package")
class NoiseInputs(unittest.TestCase):
    """Inputs of the noise benchmarks computed here and read back from a written folder."""

    def setUp(self):
        from graph_matching.data.graphs import (
            sample_erdos_renyi, sample_regular, sample_sbm, sample_tree)
        self.settings = NoiseSettings(noise_levels=("clean", "1 swap", "20%"), draws=2, seed=7,
                                      larger_sizes=(14,),
                                      larger_per_family={"validation": 1, "test": 1})
        self.generated = GeneratedNoiseInputs(
            per_family={"validation": 1, "test": 1}, pool_seed=1701, include_structured=True,
            samplers={"random": sample_erdos_renyi, "sbm": sample_sbm,
                      "regular": sample_regular, "tree": sample_tree},
            case_seeds={"validation": 3401, "test": 4901})
        self.frozen = {"validation": [frozen_case(SPIDER, "spider", unique=True),
                                      frozen_case(CYCLE, "cycle", unique=False)],
                       "test": [frozen_case(DENSE, "dense", unique=False)]}
        self.other = {"validation": [frozen_case(COMPLETE, "complete", unique=False)],
                      "test": [frozen_case(WELL_POSED, "well posed", unique=True)]}
        self.directory = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.directory)
        self.folder = self.directory / "noise_pairs"
        write_noise_inputs(self.folder, self.generated, [self.frozen, self.other],
                           dataset_ids=["dataset" * 4, "other" * 5], settings=self.settings,
                           starts=3)
        self.inputs = FrozenNoiseInputs(self.folder, "dataset" * 4)

    def case_sets(self, inputs, split, starts):
        return list(inputs.case_sets(split, self.frozen[split], self.settings.larger_sizes,
                                     starts))

    def test_frozen_inputs_equal_the_generated_ones(self):
        self.assertEqual(self.inputs.settings, self.settings)
        for split, starts in (("validation", 3), ("test", 1)):
            read = self.case_sets(self.inputs, split, starts)
            made = self.case_sets(self.generated, split, starts)
            self.assertEqual([case_set.label for case_set in read], ["frozen pairs", "14 vertices"])
            for read_set, made_set in zip(read, made, strict=True):
                self.assertEqual([case["case_id"] for case in read_set.cases],
                                 [case["case_id"] for case in made_set.cases])
                for a, b in zip(read_set.cases, made_set.cases):
                    for key in ("A", "B", "A_raw", "B_raw", "P", "T0"):
                        self.assertTrue(np.array_equal(a[key], b[key]))
                    self.assertEqual(len(a["starts"]), starts - 1)
                    for start in range(1, starts):
                        self.assertTrue(np.array_equal(start_matrix(a, start),
                                                       start_matrix(b, start)))
                        self.assertTrue(np.array_equal(
                            start_matrix(a, start), extra_start(a["case_id"], a["n"], start)))
                for level in self.settings.noise_levels[1:]:
                    for draw in range(2):
                        noisy = make_noisy_cases(read_set.cases, level, draw, 7,
                                                 read_set.spectral_radius)
                        again = make_noisy_cases(made_set.cases, level, draw, 7,
                                                 made_set.spectral_radius)
                        for a, b in zip(noisy, again, strict=True):
                            self.assertTrue(np.array_equal(a["B"], b["B"]))
                            self.assertTrue(np.array_equal(a["B"],
                                                           normalize_adjacency(a["B_raw"])))
                        # A noisy copy keeps the starts of its frozen pair.
                        for a in noisy:
                            source = next(case for case in read_set.cases
                                          if case["case_id"] == a["source_case_id"])
                            for start in range(1, starts):
                                self.assertTrue(np.array_equal(start_matrix(a, start),
                                                               start_matrix(source, start)))

    def test_a_pair_s_starts_do_not_depend_on_the_other_pairs(self):
        cases = self.frozen["validation"]
        alone = next(self.generated.case_sets("validation", cases[1:], (), 3)).cases[0]
        together = next(self.generated.case_sets("validation", cases, (), 3)).cases[1]
        for start in (1, 2):
            self.assertTrue(np.array_equal(start_matrix(alone, start),
                                           start_matrix(together, start)))
        first, second = start_matrix(alone, 1), start_matrix(alone, 2)
        self.assertFalse(np.array_equal(first, second))
        self.assertTrue(np.allclose(first @ first.T, np.eye(8), atol=1e-5))

    def test_each_benchmark_identifies_only_the_files_it_reads(self):
        identities = {(split, starts): self.inputs.identity(split, starts)
                      for split, starts in (("validation", 1), ("validation", 3), ("test", 1))}
        self.assertEqual(len(set(identities.values())), 3)
        other = FrozenNoiseInputs(self.folder, "other" * 5)
        self.assertNotEqual(other.identity("test", 1), identities["test", 1])
        # A changed start file changes the starting-matrix benchmark alone.
        path = self.folder / "starts" / "validation_14" / "start_2.npz"
        manifest = json.loads((self.folder / "noise_pairs.json").read_text())
        manifest["files"]["starts/validation_14/start_2.npz"] = "0" * 64
        (self.folder / "noise_pairs.json").write_text(json.dumps(manifest))
        changed = FrozenNoiseInputs(self.folder, "dataset" * 4)
        self.assertEqual(changed.identity("validation", 1), identities["validation", 1])
        self.assertEqual(changed.identity("test", 1), identities["test", 1])
        self.assertNotEqual(changed.identity("validation", 3), identities["validation", 3])
        with self.assertRaisesRegex(ValueError, "start_2.npz is missing or differs"):
            self.case_sets(changed, "validation", 3)
        self.assertTrue(path.is_file())

    def test_a_changed_file_is_refused_when_read(self):
        path = self.folder / "radii" / "test_14.npz"
        path.write_bytes(path.read_bytes()[:-1] + bytes([path.read_bytes()[-1] ^ 1]))
        inputs = FrozenNoiseInputs(self.folder, "dataset" * 4)
        self.case_sets(inputs, "validation", 3)
        with self.assertRaisesRegex(ValueError, "test_14.npz is missing or differs"):
            self.case_sets(inputs, "test", 1)

    def test_inputs_outside_the_folder_are_refused(self):
        with self.assertRaisesRegex(ValueError, "no inputs for dataset"):
            FrozenNoiseInputs(self.folder, "missing")
        with self.assertRaisesRegex(ValueError, "no test pairs with 16 vertices"):
            self.inputs.larger_cases("test", 16)
        with self.assertRaisesRegex(ValueError, "holds 3 starts per pair, not 4"):
            self.case_sets(self.inputs, "validation", 4)
        with self.assertRaisesRegex(ValueError, "holds 3 starts per pair, not 4"):
            self.inputs.check_starts(4)
        self.generated.check_starts(40)
        (self.folder / "pairs" / "test_14.pkl.gz").unlink()
        with self.assertRaisesRegex(ValueError, r"test_14.pkl.gz is missing or differs"):
            self.inputs.larger_cases("test", 14)
        with self.assertRaisesRegex(ValueError, r"holds no starts/\w+_test/start_1.npz"):
            self.case_sets(self.inputs, "test", 2)
        stranger = next(self.inputs.case_sets("validation", self.frozen["test"], (), 2))
        with self.assertRaisesRegex(ValueError, "no starting matrices for pair dense"):
            start_matrix(stranger.cases[0], 1)
        case_set = self.case_sets(self.inputs, "validation", 1)[0]
        noisy = make_noisy_cases(case_set.cases, "5%", 0, 7, spectral_radius)
        with self.assertRaisesRegex(ValueError, "no spectral radius for this noisy graph"):
            case_set.spectral_radius(noisy[0]["B_raw"])
        self.inputs.check_settings(self.settings)
        with self.assertRaisesRegex(ValueError, r"draws=2, larger_sizes=\[14\]; the benchmark "
                                                r"asks for draws=3, larger_sizes=\[16\]"):
            self.inputs.check_settings(NoiseSettings(**{
                **vars(self.settings), "draws": 3, "larger_sizes": (16,)}))

    def test_larger_pairs_are_pair_sets(self):
        pair_set = read_pair_set(self.folder / "pairs" / "test_14.pkl.gz", "test_14")
        self.assertEqual(pair_set.provenance["split"], "test")
        self.assertEqual(pair_set_fingerprint(self.inputs.larger_cases("test", 14)),
                         pair_set.fingerprint)
        again = self.directory / "again"
        write_noise_inputs(again, self.generated, [self.frozen, self.other],
                           dataset_ids=["dataset" * 4, "other" * 5], settings=self.settings,
                           starts=3)
        # Identical inputs give identical files.
        for path in sorted(self.folder.rglob("*")):
            if path.is_file():
                self.assertEqual(path.read_bytes(),
                                 (again / path.relative_to(self.folder)).read_bytes())

    def test_graph_keys_name_the_graph(self):
        self.assertEqual(graph_key(SPIDER), graph_key(SPIDER.astype(np.float64)))
        self.assertNotEqual(graph_key(SPIDER), graph_key(SPIDER[np.ix_([1, 0, *range(2, 7)],
                                                                         [1, 0, *range(2, 7)])]))


@unittest.skipIf(torch is None, "PyTorch is required for the graph-matching package")
class RepositoryNoisePairs(unittest.TestCase):
    """The repository's noise_pairs folder holds the inputs of the stored noise benchmarks."""

    def test_the_folder_matches_the_stored_results(self):
        results = REPOSITORY / "benchmark_results"
        for dataset in FrozenDataset:
            inputs = FrozenNoiseInputs(REPOSITORY / "datasets" / "noise_pairs", dataset)
            for benchmark, split, starts in (("noise_validation", "validation", 1),
                                             ("noise_test", "test", 1),
                                             ("start_sensitivity", "validation", 10)):
                with self.subTest(dataset=dataset.name, benchmark=benchmark):
                    pairs = json.loads((results / dataset / benchmark / "pairs.json").read_text())
                    self.assertEqual(pairs["identity"]["noise benchmark"]["inputs"],
                                     inputs.identity(split, starts))
                    for n in inputs.settings.larger_sizes:
                        self.assertEqual(pairs["case_fingerprints"][f"{n} vertices"],
                                         _data_fingerprint({}, inputs.larger_cases(split, n)))


@unittest.skipIf(torch is None, "PyTorch is required for the graph-matching package")
class StartSensitivity(unittest.TestCase):
    def setUp(self):
        attempts = {  # level, pair: mismatched vertex pairs and correctness of starts 0, 1, 2.
            ("clean", "p1"): ([3, 0, 0], [False, True, True]),
            ("clean", "p2"): ([2, 4, 1], [False, False, False]),
            ("5%", "p3"): ([5, 2, 2], [False, True, False]),
            ("5%", "p4"): ([1, 3, 0], [True, False, False]),
        }
        rows = [dict(method="m", seed=0, level=level, case_id=pair, start=start,
                     mismatched_edges=mismatches[start], correct=correct[start], seconds=1.0)
                for (level, pair), (mismatches, correct) in attempts.items()
                for start in (2, 0, 1)]
        self.tables = start_sensitivity_tables(pd.DataFrame(rows), (1, 3))

    def row(self, name, **keys):
        table = self.tables[name]
        for key, value in keys.items():
            table = table[table[key] == value]
        self.assertEqual(len(table), 1)
        return table.iloc[0]

    def test_accuracy_of_each_start(self):
        self.assertEqual([self.row("per_start", level="clean", start=k)["accuracy"]
                          for k in range(3)], [0, 0.5, 0.5])
        spread = self.row("spread", level="clean")
        self.assertEqual((spread["t0"], spread["minimum"], spread["maximum"]), (0, 0, 0.5))
        self.assertAlmostEqual(spread["mean"], 1 / 3)
        # Levels keep the order in which they were run, not alphabetical order.
        self.assertEqual(list(self.tables["spread"]["level"]), ["clean", "5%"])

    def test_verified_stop_on_clean_pairs(self):
        stop = self.row("verified_stop", budget=3)
        self.assertEqual((stop["solved"], stop["mean_starts"], stop["mean_seconds"]),
                         (0.5, 2.5, 2.5))
        stop = self.row("verified_stop", budget=1)
        self.assertEqual((stop["solved"], stop["mean_starts"], stop["mean_seconds"]), (0, 1, 1))

    def test_fewest_mismatches_and_selection_gap(self):
        kept = self.row("fewest_mismatches", level="5%", budget=3)
        self.assertEqual((kept["accuracy"], kept["some_start_correct"], kept["mean_seconds"]),
                         (0.5, 1, 3))
        kept = self.row("fewest_mismatches", level="5%", budget=1)
        self.assertEqual((kept["accuracy"], kept["some_start_correct"], kept["mean_seconds"]),
                         (0.5, 0.5, 1))
        self.assertEqual(self.row("fewest_mismatches", level="clean", budget=3)["accuracy"], 0.5)


@unittest.skipIf(torch is None, "PyTorch is required for the graph-matching package")
class MethodLabels(unittest.TestCase):
    def test_labels_and_order(self):
        self.assertEqual(method_display_name("faq_10_starts"),
                         "FAQ, uniform start and 9 random starts")
        self.assertEqual(method_display_name("my model"), "my model")
        methods = ["my model", "faq_uniform", "nauty", "brockett_fixed_flow", "learned_flow_with_recovery"]
        self.assertEqual(sorted(methods, key=method_order),
                         ["learned_flow_with_recovery", "brockett_fixed_flow", "nauty", "faq_uniform", "my model"])


@unittest.skipIf(torch is None, "PyTorch is required for the graph-matching package")
class RepositoryRounds(unittest.TestCase):
    def test_dataset_archive_discovery(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            # No new ZIP leaves legacy names and extracted inputs to the workspace.
            self.assertIsNone(dataset_input([root], "example"))
            flat = root / "example.zip"
            flat.touch()
            self.assertEqual(dataset_input([root], "example"), flat.resolve())
            nested = root / "datasets" / flat.name
            nested.parent.mkdir()
            nested.touch()
            self.assertEqual(dataset_input([root], "example"), nested.resolve())
            self.assertEqual(dataset_input([root], "example", flat), flat)
            other = root / "other"
            (other / "datasets").mkdir(parents=True)
            (other / "datasets" / flat.name).touch()
            with self.assertRaisesRegex(ValueError, "Multiple copies"):
                dataset_input([root, other], "example")

    def test_archives_contain_only_inputs_and_provenance(self):
        root = REPOSITORY / "datasets"
        for dataset in FrozenDataset:
            folder = f"gi_experiments/datasets/{dataset}/"
            files = (["data.pkl", "data_manifest.json", "environment.json"]
                     if dataset == FrozenDataset.REFERENCE else ["data.pkl", "provenance.json"])
            with zipfile.ZipFile(dataset_input([REPOSITORY], dataset.archive)) as archive:
                self.assertCountEqual(archive.namelist(), [folder + name for name in files])
        with zipfile.ZipFile(root / "transfer_pairs.zip") as archive:
            self.assertCountEqual(archive.namelist(), [
                f"gi_experiments/transfer_pairs/{name}/pairs.pkl"
                for name in ("larger_hard_graphs_and_molecules", "nci_molecule_pairs", "polymer_chain_pairs")
            ])

    def test_every_frozen_dataset_has_its_archive_and_weights(self):
        self.assertEqual({path.name for path in TRAINED_WEIGHTS.iterdir() if path.is_dir()},
                         set(FrozenDataset))
        for dataset in FrozenDataset:
            with self.subTest(dataset=dataset.name):
                names = zipfile.ZipFile(REPOSITORY / "datasets" / f"{dataset.archive}.zip").namelist()
                self.assertIn(f"gi_experiments/datasets/{dataset}/data.pkl", names)

    def test_every_round_matches_its_record_and_model(self):
        models = {**REFERENCE_MODELS, **TRIAL_MODELS}
        for dataset in FrozenDataset:
            for name in models:
                self.assertTrue((TRAINED_WEIGHTS / dataset / name / "round_1" / "round.json").is_file())
        records = sorted(TRAINED_WEIGHTS.glob("*/*/round_*/round.json"))
        for path in records:
            record = json.loads(path.read_text())
            dataset, name, folder = path.parts[-4:-1]
            with self.subTest(round=str(path.parent.relative_to(TRAINED_WEIGHTS))):
                self.assertEqual((record["model"], f"round_{record['round']}"), (name, folder))
                self.assertTrue(record["dataset_id"].startswith(dataset))
                # A round records the complete settings it was trained with.
                self.assertEqual(set(record["training"]), set(models[name].training))
                self.assertEqual(sha256_file(path.parent / "best.pt"), record["sha256"])

    def test_every_reference_model_trains_for_40000_updates(self):
        # The published matching networks keep their authors' optimizer settings.
        optimizer_settings = {
            "dgmc": dict(learning_rate=1e-3, lr_min_fraction=1.0, gradient_clip=UNCLIPPED),
            "pca_gm": dict(learning_rate=2e-3),
            # Ten links of 4,000 updates each: 40,000 in all.
            "chfgnn": dict(updates=4000, learning_rate=1e-4, lr_min_fraction=0.05,
                           gradient_clip=UNCLIPPED),
            "tgae": dict(learning_rate=1e-3, lr_min_fraction=1.0, gradient_clip=UNCLIPPED),
        }
        for name, reference in REFERENCE_MODELS.items():
            with self.subTest(model=name):
                self.assertEqual(reference.training, {**REFERENCE_TRAINING_SETTINGS,
                                                      **optimizer_settings.get(name, {})})
        self.assertEqual(REFERENCE_TRAINING_SETTINGS["updates"], 40_000)


@unittest.skipIf(torch is None, "PyTorch is required for the graph-matching package")
class WeightRounds(unittest.TestCase):
    DATASET = "0123456789abcdef" * 4

    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.root)
        self.loaded = []

        def load_checkpoint(model, path, *, expected_id, expected_step, freeze, device):
            self.loaded.append((Path(path), expected_id, expected_step, freeze))
            return model, {"best_step": expected_step}

        patcher = patch.object(weight_rounds, "load_checkpoint", load_checkpoint)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.folder = model_folder(self.root, self.DATASET, "recovery_network")

    def add_round(self, number, weights=b"weights", dataset_id=DATASET):
        folder = self.folder / f"round_{number}"
        folder.mkdir(parents=True)
        (folder / "best.pt").write_bytes(weights)
        record = dict(model="recovery_network", round=number, experiment_id=f"id{number}",
                      step=number * 100, sha256=hashlib.sha256(weights).hexdigest(),
                      dataset_id=dataset_id)
        (folder / "round.json").write_text(json.dumps(record))
        return folder

    def test_rounds_are_ordered_by_number_and_partial_copies_skipped(self):
        for number in (1, 2, 10):
            self.add_round(number)
        (self.folder / "round_11.partial").mkdir()
        self.assertEqual([path.name for path in round_folders(self.folder)],
                         ["round_1", "round_2", "round_10"])
        self.assertEqual(self.folder.relative_to(self.root).parts,
                         (self.DATASET[:24], "recovery_network"))
        self.assertEqual(round_folders(self.root / "missing"), [])

    def test_round_is_loaded_against_its_record(self):
        folder = self.add_round(10)
        _, metadata = load_round(None, folder, dataset_id=self.DATASET[:24], device="cpu")
        self.assertEqual(metadata, {"best_step": 1000, "round": 10})
        self.assertEqual(self.loaded, [(folder / "best.pt", "id10", 1000, True)])

    def test_changed_weights_are_rejected(self):
        folder = self.add_round(1)
        (folder / "best.pt").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "differ from their round record"):
            load_round(None, folder, dataset_id=self.DATASET, device="cpu")

    def test_latest_round_of_each_model_is_loaded(self):
        for number in (1, 2, 10):
            self.add_round(number)
        built = []
        reference = types.SimpleNamespace(build=lambda seed: built.append(seed) or f"model {seed}",
                                          variants={})
        models, checkpoints, missing = weight_rounds.load_latest_rounds(
            {"recovery_network": reference, "learned_flow_with_recovery": reference}, self.root, self.DATASET,
            seed=3, device="cpu")
        self.assertEqual(models, {"recovery_network": "model 3"})
        self.assertEqual(checkpoints, {"recovery_network": {"best_step": 1000, "round": 10}})
        self.assertEqual(missing, ["learned_flow_with_recovery"])
        self.assertEqual(built, [3])

    def test_variants_load_the_latest_round_of_their_model(self):
        self.add_round(1)
        second = self.add_round(2)

        def build(seed, steps=50):
            return f"{steps} steps"

        reference = types.SimpleNamespace(build=build, variants={"1_step": dict(steps=1)})
        models, checkpoints, _ = weight_rounds.load_latest_rounds(
            {"recovery_network": reference}, self.root, self.DATASET, seed=0, device="cpu")
        self.assertEqual(models, {"recovery_network": "50 steps",
                                  "recovery_network_1_step": "1 steps"})
        self.assertEqual(set(checkpoints), set(models))
        self.assertEqual([path for path, *_ in self.loaded], [second / "best.pt"] * 2)

    def test_retraining_needs_known_models_and_a_full_frozen_dataset(self):
        with self.assertRaisesRegex(ValueError, "Unknown reference models"):
            weight_rounds.check_retraining(("faq_uniform",), REFERENCE_MODELS, full_frozen_dataset=True)
        with self.assertRaisesRegex(ValueError, "full frozen dataset"):
            weight_rounds.check_retraining(("recovery_network",), REFERENCE_MODELS, full_frozen_dataset=False)
        weight_rounds.check_retraining((), REFERENCE_MODELS, full_frozen_dataset=False)
        weight_rounds.check_retraining(("recovery_network",), REFERENCE_MODELS, full_frozen_dataset=True)

    def test_rounds_of_another_dataset_are_rejected(self):
        folder = self.add_round(1, dataset_id="f" * 64)
        with self.assertRaisesRegex(ValueError, "Round trained on dataset"):
            load_round(None, folder, dataset_id=self.DATASET, device="cpu")

    def test_training_adds_a_round_after_the_cuda_check(self):
        first = self.add_round(1)
        events, fitted = [], []

        def fit(model, loss_fn, train_pools, validation_cases, *, output_dir, **settings):
            events.append("fit")
            checkpoint = Path(output_dir) / "best.pt"
            checkpoint.parent.mkdir(parents=True)
            checkpoint.write_bytes(b"retrained")
            fitted.append((loss_fn, Path(output_dir), settings))
            return dict(checkpoint=str(checkpoint), experiment_id="new", best_step=7,
                        best_validation=0.5)

        def check_cuda_training(settings, train_pools, *, device, runtime):
            events.append("cuda check")

        training = dict(updates=3)
        with patch.object(weight_rounds, "fit", fit), \
                patch.object(weight_rounds, "check_cuda_training", check_cuda_training):
            second = train_round(
                self.folder, "model", "loss", {}, [], training=training, dataset_id=self.DATASET,
                device="cpu", run_root=self.root / "runs", seed=0,
                runtime=types.SimpleNamespace(name="local"), source="test")
        self.assertEqual(events, ["cuda check", "fit"])
        self.assertEqual((first / "best.pt").read_bytes(), b"weights")
        self.assertEqual(second, self.folder / "round_2")
        self.assertEqual((second / "best.pt").read_bytes(), b"retrained")
        self.assertFalse((self.folder / "round_2.partial").exists())
        record = json.loads((second / "round.json").read_text())
        self.assertEqual({key: record[key] for key in ("model", "round", "experiment_id", "step")},
                         dict(model="recovery_network", round=2, experiment_id="new", step=7))
        self.assertEqual((record["sha256"], record["training"], record["source"]),
                         (hashlib.sha256(b"retrained").hexdigest(), training, "test"))
        loss_fn, output_dir, settings = fitted[0]
        self.assertEqual((loss_fn, output_dir), ("loss", self.root / "runs" / "round_2"))
        self.assertEqual(settings["updates"], 3)


@unittest.skipIf(torch is None, "PyTorch is required for the graph-matching package")
class SpectralScoreNetworkStart(unittest.TestCase):
    def test_scores_start_from_the_spectral_scores(self):
        model = SpectralScoreNetwork(width=8, depth=2, seed=0)
        self.assertEqual(tuple(model.recovery.weights[0].shape), (7, 8, 7))
        with torch.no_grad():
            model.recovery.weights[-1].zero_()
            model.recovery.biases[-1].zero_()
        case = frozen_case(WELL_POSED, "well posed", unique=True)
        with torch.no_grad():
            output = model(case["A"], case["B"], case["T0"])
        scores = spectral_scores(torch.as_tensor(case["A"])[None],
                                 torch.as_tensor(case["B"])[None])[0]
        self.assertTrue(torch.allclose(output["scores"], scores))
        self.assertTrue(verify_permutation(case["A_raw"], case["B_raw"],
                                           round_scores(output["scores"].numpy())))


if __name__ == "__main__":
    unittest.main()
