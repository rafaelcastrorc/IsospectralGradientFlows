"""Matching methods, anchor search and pair sets on small graphs."""
from functools import partial
import importlib
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

try:
    import torch
except ImportError:
    torch = None
else:
    # Bliss imports igraph on first use; importing it here keeps that out of test timings.
    importlib.import_module("igraph")
    import networkx as nx

    from graph_matching.data.datasets import (
        check_pair, pair_set_fingerprint, read_pair_set, write_pair_set,
    )
    from graph_matching.benchmarks.evaluation import evaluate_model, evaluate_solver
    from graph_matching.data.graphs import normalize_adjacency
    from graph_matching.identity import _fingerprint
    from graph_matching.training.losses import make_anchor_supervised_loss, two_start_loss
    from graph_matching.benchmarks.methods import (
        FIXED_FLOWS, METHOD_NAMES, NONLEARNED_METHODS, PAIR_FITTED_MODELS, REFERENCE_MODELS,
        TRIAL_MODELS, Method,
        baseline_evaluations, certify_method, evaluate_baselines, evaluate_network_anchor_search,
        evaluate_nonlearned_method,
    )
    from graph_matching.benchmarks.evaluation import evaluate_model_with_recovery
    from graph_matching.benchmarks.noise_benchmark import evaluate_model_starts
    from graph_matching.models.spectral_scores import (
        AnchorSupervisedScoreNetwork, SpectralScoreNetwork, network_anchor_search_match,
    )
    from graph_matching.models.spectral_two_start_flow import SpectralTwoStartFlow
    from graph_matching.data.pairs import haar_orthogonal
    from graph_matching.data.permutations import permutation_matrix, verify_permutation
    from graph_matching.solvers.anchor_search import (
        anchor_search_permutation, joint_color_classes, spectral_anchor_search_match,
    )
    from graph_matching.solvers.quadratic_assignment import faq_match
    from graph_matching.solvers.spectral import (anchored_spectral_scores, isospectral_scores,
                                                 spectral_match, spectral_scores)


def nonlearned_rows(names, cases, anchor_states):
    """Rows of the named nonlearned methods, evaluated as in a comparison."""
    evaluations = baseline_evaluations({}, names, device=torch.device("cpu"), seed=0,
                                       anchor_states=anchor_states, settings={})
    return evaluate_baselines(evaluations, cases)[0]


def adjacency(graph):
    return nx.to_numpy_array(graph, nodelist=range(graph.number_of_nodes()), dtype=np.float32)


def relabeled_pair(raw, seed, case_id="pair", other=None):
    """A pair in the stored format; `other` makes it non-isomorphic."""
    rng = np.random.default_rng(seed)
    n = len(raw)
    order = rng.permutation(n)
    a_raw = raw[np.ix_(order, order)]
    b_raw = raw if other is None else other
    return dict(case_id=case_id, family="test", name=case_id, n=n, unique=False,
                graph_id="a", other_graph_id="a" if other is None else "b",
                A=normalize_adjacency(a_raw), B=normalize_adjacency(b_raw), A_raw=a_raw, B_raw=b_raw,
                P=None if other is not None else np.eye(n, dtype=np.float32)[order],
                T0=haar_orthogonal(n, rng))


@unittest.skipIf(torch is None, "PyTorch is required for the matching methods")
class MatchingMethods(unittest.TestCase):
    def test_permutation_matrix_matches_index_relabeling(self):
        rng = np.random.default_rng(0)
        B = adjacency(nx.gnp_random_graph(7, 0.5, seed=1))
        indices = rng.permutation(7)
        P = permutation_matrix(indices)
        np.testing.assert_array_equal(P @ B @ P.T, B[np.ix_(indices, indices)])
        with self.assertRaises(ValueError):
            permutation_matrix([0, 0, 1])

    def test_every_method_matches_a_relabeled_rigid_graph(self):
        case = relabeled_pair(adjacency(nx.gnp_random_graph(12, 0.4, seed=3)), seed=4)
        rows = nonlearned_rows(list(NONLEARNED_METHODS), [case], anchor_states=32)
        self.assertEqual(set(rows["method"]), set(NONLEARNED_METHODS))
        failed = rows.loc[~rows["correct"], "method"].tolist()
        # FAQ is a local method and may stop at a wrong vertex. The authors' code of its
        # convex start does on this pair. So does BAPG, a first-order method on the
        # nonconvex Gromov-Wasserstein objective; its plan is that of POT on this pair.
        self.assertLessEqual(set(failed), {"faq_uniform", "sgm_convex", "bapg_gw"})

    def test_parallel_workers_return_the_rows_of_one_process(self):
        cases = [relabeled_pair(adjacency(nx.gnp_random_graph(12, 0.4, seed=seed)), seed=seed,
                                case_id=f"pair {seed}") for seed in range(4)]
        solve = partial(faq_match, start="uniform", random_starts=2)
        serial, parallel = (evaluate_solver(solve, cases, name="faq", processes=processes)
                            for processes in (1, 2))
        pd.testing.assert_frame_equal(serial.drop(columns=["seconds", "timing"]),
                                      parallel.drop(columns=["seconds", "timing"]))
        self.assertTrue(parallel["seconds"].gt(0).all())

    def test_parallel_timing_names_the_workers(self):
        cases = [relabeled_pair(adjacency(nx.path_graph(5)), seed=0)]
        rows = evaluate_solver(lambda P: P, cases, name="identity", inputs=("P",), processes=2)
        self.assertEqual(rows["timing"].tolist(), ["single_pair_cpu_2_workers"])

    def test_the_first_call_of_a_method_in_a_process_is_not_timed(self):
        calls = []

        def solve(P):
            calls.append(P)
            if len(calls) == 1:
                time.sleep(0.2)  # A one-time cost, such as importing the solver's library.
            return P

        cases = [relabeled_pair(adjacency(nx.path_graph(5)), seed=seed, case_id=f"pair {seed}")
                 for seed in range(2)]
        rows = evaluate_solver(solve, cases, name="slow first call", inputs=("P",))
        self.assertEqual(len(calls), 3)
        self.assertTrue(rows["seconds"].lt(0.1).all())
        self.assertEqual(rows["timing"].tolist(), ["single_pair_cpu"] * 2)

    def test_parallel_workers_use_one_blas_thread(self):
        cases = [relabeled_pair(adjacency(nx.path_graph(5)), seed=seed, case_id=f"pair {seed}")
                 for seed in range(2)]
        with patch.dict(os.environ, OMP_NUM_THREADS="13", OPENBLAS_NUM_THREADS="13"):
            rows = evaluate_solver(
                lambda P: P if os.environ["OMP_NUM_THREADS"] == os.environ["OPENBLAS_NUM_THREADS"] == "1"
                else None, cases, name="threads", inputs=("P",), processes=2)
        self.assertTrue(rows["correct"].all())

    def test_exact_methods_certify_non_isomorphic_pairs(self):
        path, star = adjacency(nx.path_graph(5)), adjacency(nx.star_graph(4))
        case = relabeled_pair(path, seed=0, other=star)
        for name in ("nauty", "bliss"):
            rows = certify_method(name, NONLEARNED_METHODS[name], [case])
            self.assertTrue(rows["certified"].all())
        with self.assertRaisesRegex(ValueError, "cannot certify"):
            certify_method("spectral", NONLEARNED_METHODS["spectral"], [case])
        with self.assertRaisesRegex(ValueError, "is isomorphic"):
            certify_method("nauty", NONLEARNED_METHODS["nauty"], [relabeled_pair(path, seed=0)])
        # A pair labeled non-isomorphic that an exact method matches means a wrong label.
        mislabeled = dict(relabeled_pair(path, seed=0), P=None)
        for name in ("nauty", "bliss"):
            with self.assertRaisesRegex(RuntimeError, "labels non-isomorphic"):
                certify_method(name, NONLEARNED_METHODS[name], [mislabeled])

    def test_an_exact_method_that_misses_an_isomorphic_pair_stops_the_evaluation(self):
        case = relabeled_pair(adjacency(nx.path_graph(5)), seed=0)
        def no_match(A, B):
            return None

        broken = Method(no_match, "canonical_label", exact=True)
        with patch.dict(NONLEARNED_METHODS, nauty=broken):
            with self.assertRaisesRegex(RuntimeError, "found no match"):
                nonlearned_rows(["nauty"], [case], anchor_states=32)

    def test_spectral_scores_of_a_pair_do_not_depend_on_its_batch(self):
        # A batched eigendecomposition on the CPU can return another basis for a repeated
        # eigenvalue in the second copy of the same matrix; the 5 x 5 rook's graph shows it.
        raw = adjacency(nx.convert_node_labels_to_integers(
            nx.cartesian_product(nx.complete_graph(5), nx.complete_graph(5))))
        case = relabeled_pair(raw, seed=3)
        A, B = (torch.as_tensor(np.stack([case[key]] * 3), dtype=torch.float64) for key in ("A", "B"))
        alone = spectral_scores(A[:1], B[:1])[0]
        for scores in spectral_scores(A, B):
            self.assertTrue(torch.equal(scores, alone))

    def test_spectral_routes_run_on_one_thread_and_restore_the_thread_count(self):
        # Several training processes share a machine; threaded LAPACK on these small
        # matrices made their threads wait on each other.
        case = relabeled_pair(adjacency(nx.path_graph(6)), seed=0)
        A, B = (torch.as_tensor(case[key], dtype=torch.float64)[None] for key in ("A", "B"))
        previous = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, previous)
        torch.set_num_threads(2)
        solve = torch.linalg.eigh
        threads = []

        def recorded(M, *args, **kwargs):
            threads.append(torch.get_num_threads())
            return solve(M, *args, **kwargs)

        with patch.object(torch.linalg, "eigh", recorded):
            spectral_scores(A, B)
            isospectral_scores(A, B)
            anchored_spectral_scores(A, B, [((0, 0),)])
            spectral_match(case["A"], case["B"])
        self.assertEqual(set(threads), {1})
        self.assertEqual(torch.get_num_threads(), 2)

    def test_spectral_anchor_search_uses_the_budget_it_is_given(self):
        # Rounding and color refinement cannot match this relabeled Petersen graph; the
        # search needs more than one anchor list.
        case = relabeled_pair(adjacency(nx.petersen_graph()), seed=0)
        for states, expected in ((1, False), (32, True)):
            rows = nonlearned_rows(["spectral_anchor_search"], [case], anchor_states=states)
            self.assertEqual(rows["correct"].tolist(), [expected])

    def test_color_refinement_rejects_anchors_no_match_extends(self):
        cycle, path = adjacency(nx.cycle_graph(6)), adjacency(nx.path_graph(6))
        self.assertIsNone(joint_color_classes(cycle, path))
        classes = joint_color_classes(path, path, anchors=((0, 0),))
        self.assertEqual([len(rows) for rows, _ in classes], [1] * 6)
        self.assertIsNone(joint_color_classes(path, path, anchors=((0, 2),)))
        self.assertIsNone(joint_color_classes(path, path, anchors=((0, 0), (1, 0))))

    def test_anchor_search_breaks_symmetry_that_rounding_cannot(self):
        # In a cycle every vertex has the same color and the spectral scores tie.
        case = relabeled_pair(adjacency(nx.cycle_graph(8)), seed=5)
        A, B = case["A_raw"], case["B_raw"]
        tied = np.zeros((8, 8))
        found = anchor_search_permutation(A, B, tied, lambda anchors: tied, max_states=32)
        self.assertTrue(verify_permutation(A, B, permutation_matrix(found)))
        self.assertTrue(verify_permutation(A, B, spectral_anchor_search_match(A, B, max_states=32)))

    def test_network_anchor_search_and_its_training_loss(self):
        torch.manual_seed(0)
        case = relabeled_pair(adjacency(nx.cycle_graph(8)), seed=6)
        model = SpectralScoreNetwork(width=4, depth=2, seed=0).eval()
        rows = evaluate_network_anchor_search(model, [case], name="network", anchor_states=32)
        self.assertTrue(rows["correct"].all())

        anchored = AnchorSupervisedScoreNetwork(width=4, depth=2, seed=0).train()
        batch = {key: torch.as_tensor(np.stack([case[key]] * 2)) for key in ("A", "B", "T0", "P")}
        batch["unique"] = torch.zeros(2)
        output = anchored(batch["A"], batch["B"], batch["T0"])
        loss, metrics = make_anchor_supervised_loss(anchored)(output, batch, 0.5)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertIn("training_anchor_depth", metrics)
        self.assertIsNotNone(anchored.recovery.weights[0].grad)


FIXTURE = Path(__file__).parent / "data" / "method_permutations.npz"


@unittest.skipIf(torch is None, "PyTorch is required for the matching methods")
class PinnedPermutations(unittest.TestCase):
    """Each method's permutation on frozen pairs; any change in an output fails the test.

    The pairs are the smallest validation pair of each hard-families graph family up to 36
    vertices, and two NCI molecule pairs on which FAQ from the convex start depends on the
    floating-point summation order of its matrix products. `nauty` is pinned to its output
    when it was ported; `bliss`, `klus_sahai_32`, `klus_sahai_4096`, `grampa`, `faq_uniform`
    and `faq_convex` to the outputs of the implementations they were ported from.
    `faq_10_starts`, `sgm_convex`, `bapg_gw`, `fugal`, `qpds`, `isorank`, `final`,
    `degree_profile`, `cone_align`, `sgwl` and `pir` are pinned to this package's outputs
    (tests/test_new_baselines.py compares `bapg_gw` and `fugal` with POT and the FUGAL authors'
    code); `pir` maps A exactly onto B on every one of these pairs, and
    `spectral_anchor_guesses` is not pinned. The methods built on
    `spectral_alignment` (`spectral`, `spectral_any_spectra`, `spectral_normalized`,
    `spectral_scores`, `spectral_anchor_search`, `faq_spectral`) are pinned to this
    package's outputs with the float64 PyTorch eigensolver on the CPU: several of these pairs have repeated eigenvalues, so their
    scores depend on the basis the eigensolver returns. -1 marks a method that returned None.
    """

    def test_every_method_returns_its_pinned_permutation(self):
        with np.load(FIXTURE) as saved:
            data = dict(saved)
        for name, method in NONLEARNED_METHODS.items():
            if name == "spectral_anchor_guesses":
                continue  # Depends on the eigensolver's basis; see tests/test_matching_networks.py.
            kwargs = {"max_states": 32} if method.anchor_search else {}
            for k, case_id in enumerate(data["case_ids"]):
                with self.subTest(method=name, pair=str(case_id)):
                    P = method.solve(data[f"A_{k}"], data[f"B_{k}"], **kwargs)
                    found = np.full(len(data[f"A_{k}"]), -1) if P is None else P.argmax(-1)
                    np.testing.assert_array_equal(found, data[f"{name}_{k}"])


@unittest.skipIf(torch is None, "PyTorch is required for the reference models")
class ReferenceModels(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        case = relabeled_pair(adjacency(nx.cycle_graph(6)), seed=8)
        cls.batch = {key: torch.as_tensor(case[key])[None] for key in ("A", "B", "T0", "P")}
        cls.batch["unique"] = torch.zeros(1)
        # The first activation-checkpointed forward pass in a process imports torch.distributed
        # (about 2 s); the learned flow checkpoints its steps.
        REFERENCE_MODELS["learned_flow_with_recovery"].build(seed=0)(*(cls.batch[k] for k in ("A", "B", "T0")))

    def test_every_reference_model_trains_with_its_own_loss(self):
        # Sections 8 and 11 train these from a seed; each loss must reach the model's weights.
        rigid = relabeled_pair(adjacency(nx.gnp_random_graph(12, 0.4, seed=3)), seed=4)
        rigid = {key: torch.as_tensor(rigid[key])[None] for key in ("A", "B", "T0", "P")}
        rigid["unique"] = torch.ones(1)
        for name, reference in REFERENCE_MODELS.items():
            # Only the planted match trains these three, and a symmetric graph has others.
            batch = rigid if name in {"dgmc", "pca_gm", "chfgnn"} else self.batch
            with self.subTest(model=name):
                torch.manual_seed(0)
                model = reference.build(seed=0).train()
                if getattr(model, "training_stages", 1) > 1:
                    model.start_stage(0)  # `train_round` trains a chained model stage by stage.
                output = model(batch["A"], batch["B"], batch["T0"])
                loss, _ = reference.make_loss(model)(output, batch, 0.5)
                loss.backward()
                self.assertTrue(torch.isfinite(loss))
                self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0
                                    for p in model.parameters()))

    def test_baselines_include_the_anchor_search_of_spectral_networks(self):
        case = relabeled_pair(adjacency(nx.petersen_graph()), seed=0)
        models = {"spectral_score_network": SpectralScoreNetwork(width=4, depth=2, seed=0).eval(),
                  "recovery_network": REFERENCE_MODELS["recovery_network"].build(seed=0).eval()}
        rows, _ = evaluate_baselines(baseline_evaluations(
            models, ["nauty"], device=torch.device("cpu"), seed=0, anchor_states=1, settings={}),
            [case])
        self.assertEqual(sorted(rows["method"]), ["nauty", "recovery_network", "spectral_score_network",
                                                  "spectral_score_network_anchor_search"])
        # One anchor list cannot match this relabeled Petersen graph: the budget reached it.
        self.assertFalse(rows.set_index("method").loc["spectral_score_network_anchor_search",
                                                      "correct"])

    def test_each_method_is_identified_by_its_own_inputs_only(self):
        settings = dict(recovery_method="hungarian", sinkhorn_temperature=0.1,
                        sinkhorn_iterations=50, batch_size=16)
        recovery = REFERENCE_MODELS["recovery_network"].build(seed=0).eval()
        spectral = SpectralScoreNetwork(width=4, depth=2, seed=0).eval()
        names = ["nauty", "spectral_anchor_search"]

        def identities(models, **changes):
            options = dict(device=torch.device("cpu"), seed=0, anchor_states=32,
                           settings=settings)
            options.update(changes)
            return {evaluation.name: evaluation.identity
                    for evaluation in baseline_evaluations(models, names, **options)}

        before = identities({"recovery_network": recovery})
        # A new reference model adds its own methods and leaves the others unchanged.
        added = identities({"recovery_network": recovery, "spectral_score_network": spectral})
        self.assertEqual(set(added) - set(before),
                         {"spectral_score_network", "spectral_score_network_anchor_search"})
        self.assertEqual({name: added[name] for name in before}, before)
        # Retrained weights change only the identities of the methods that use them.
        retrained = SpectralScoreNetwork(width=4, depth=2, seed=1).eval()
        changed = identities({"recovery_network": recovery, "spectral_score_network": retrained})
        self.assertEqual({name for name in changed if changed[name] != added[name]},
                         {"spectral_score_network", "spectral_score_network_anchor_search"})
        # A setting changes only the methods that read it.
        unread = identities({"recovery_network": recovery}, settings={**settings,
                                                                      "sinkhorn_temperature": 1.0})
        self.assertEqual(unread, before)
        anchors = identities({"recovery_network": recovery, "spectral_score_network": spectral},
                             anchor_states=4)
        self.assertEqual({name for name in anchors if anchors[name] != added[name]},
                         {"spectral_anchor_search", "spectral_score_network_anchor_search"})
        batches = identities({"recovery_network": recovery}, settings={**settings, "batch_size": 8})
        self.assertEqual({name for name in batches if batches[name] != before[name]},
                         {"recovery_network"})

    def test_starting_matrix_evaluations_cover_only_the_models(self):
        recovery = REFERENCE_MODELS["recovery_network"].build(seed=0).eval()
        evaluations = baseline_evaluations({"recovery_network": recovery}, ["nauty"],
                                           device=torch.device("cpu"), seed=0, anchor_states=32,
                                           settings={}, starts=3)
        self.assertEqual([evaluation.name for evaluation in evaluations], ["recovery_network"])
        self.assertEqual(evaluations[0].identity["starts"], 3)
        case = relabeled_pair(adjacency(nx.petersen_graph()), seed=0)
        rng = np.random.default_rng(0)
        case["starts"] = np.stack([haar_orthogonal(10, rng) for _ in range(2)])
        self.assertEqual(sorted(evaluations[0].evaluate([case])["start"]), [0, 1, 2])

    def test_only_the_exact_methods_certify_non_isomorphic_pairs(self):
        case = relabeled_pair(adjacency(nx.path_graph(5)), seed=1)
        non_isomorphic = relabeled_pair(adjacency(nx.path_graph(5)), seed=0,
                                        other=adjacency(nx.star_graph(4)))

        def certificates(names, pairs):
            evaluations = baseline_evaluations({}, names, device=torch.device("cpu"), seed=0,
                                               anchor_states=1, settings={})
            return evaluate_baselines(evaluations, [case], pairs)[1]

        self.assertIsNone(certificates(["spectral"], [non_isomorphic]))
        self.assertIsNone(certificates(["spectral", "nauty"], []))
        self.assertEqual(certificates(["spectral", "nauty"], [non_isomorphic])["method"].tolist(),
                         ["nauty"])

    def test_every_method_has_one_table_label(self):
        names = [*REFERENCE_MODELS, *TRIAL_MODELS, "individualizing_coset_flow",
                 "assignment_support", *FIXED_FLOWS, *PAIR_FITTED_MODELS, *NONLEARNED_METHODS,
                 *(f"{name}_anchor_search" for name, model in REFERENCE_MODELS.items()
                   if model.anchor_search),
                 *(f"{name}_{suffix}" for name, model in REFERENCE_MODELS.items()
                   for suffix in model.variants)]
        self.assertEqual(sorted(METHOD_NAMES), sorted(names))
        self.assertEqual(len(set(METHOD_NAMES.values())), len(METHOD_NAMES))

    def test_every_method_is_in_one_table_group(self):
        from graph_matching.benchmarks.reports import METHOD_GROUPS
        groups = [members for _, members in METHOD_GROUPS]
        self.assertEqual(sum(len(members) for members in groups), len(METHOD_NAMES))
        self.assertEqual(set().union(*groups), set(METHOD_NAMES))
        learned_flows = dict(METHOD_GROUPS)["Learned flows"]
        for name, model in REFERENCE_MODELS.items():
            with self.subTest(model=name):
                self.assertEqual(name in learned_flows, model.flow)


class AcceleratorScoring(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if torch is None:
            raise unittest.SkipTest("PyTorch is required for the spectral score networks")
        if torch.cuda.is_available():
            cls.device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            cls.device = torch.device("mps")
        else:
            raise unittest.SkipTest("No CUDA or MPS device")
        # Start the device here so its one-time initialization is not part of the test.
        torch.zeros(1, device=cls.device)

    def test_spectral_score_network_scores_pairs_on_the_accelerator(self):
        case = relabeled_pair(adjacency(nx.cycle_graph(8)), seed=7)
        model = SpectralScoreNetwork(width=4, depth=2, seed=0).to(self.device).eval()
        rows = evaluate_model(model, [case], self.device)
        self.assertTrue(rows["finite_scores"].all())
        permutation = network_anchor_search_match(model, case["A_raw"], case["B_raw"], case["T0"],
                                                  max_states=32)
        self.assertTrue(verify_permutation(case["A_raw"], case["B_raw"], permutation))

    def test_every_spectral_route_computes_on_the_cpu(self):
        # On this cycle |U| |V|^T is singular, so another SVD implementation, such as the
        # accelerator's, would give other scores; the accelerator's scores must equal the
        # CPU's bit for bit.
        case = relabeled_pair(adjacency(nx.cycle_graph(8)), seed=7)
        _, U = torch.linalg.eigh(torch.as_tensor(case["A"], dtype=torch.float64))
        _, V = torch.linalg.eigh(torch.as_tensor(case["B"], dtype=torch.float64))
        singular_values = torch.linalg.svdvals(U.abs() @ V.abs().T)
        self.assertLess(float(singular_values[-1] / singular_values[0]), 1e-12)
        # Float32, as the models give them; MPS cannot hold float64.
        A, B = (torch.as_tensor(case[key], dtype=torch.float32)[None] for key in ("A", "B"))
        eigh, svd = torch.linalg.eigh, torch.linalg.svd
        devices = set()

        def recorded(function):
            def call(M, *args, **kwargs):
                devices.add(M.device.type)
                return function(M, *args, **kwargs)
            return call

        routes = {"spectral_scores": spectral_scores, "isospectral_scores": isospectral_scores,
                  "anchored_spectral_scores":
                      lambda A, B: anchored_spectral_scores(A, B, [((0, 0), (1, 1))])}
        model = AnchorSupervisedScoreNetwork(width=4, depth=2, seed=0).to(self.device).train()
        batch = {key: torch.as_tensor(np.stack([case[key]] * 2), device=self.device)
                 for key in ("A", "B", "T0", "P")}
        batch["unique"] = torch.zeros(2, device=self.device)
        with patch.object(torch.linalg, "eigh", recorded(eigh)), \
                patch.object(torch.linalg, "svd", recorded(svd)):
            device_scores = {name: route(A.to(self.device), B.to(self.device))
                             for name, route in routes.items()}
            output = model(batch["A"], batch["B"], batch["T0"])
            make_anchor_supervised_loss(model, unmarked_probability=0.0)(output, batch, 0.5)
            with torch.no_grad():
                network_anchor_search_match(model.eval(), case["A_raw"], case["B_raw"],
                                            case["T0"], max_states=4)
        self.assertEqual(devices, {"cpu"})
        for name, route in routes.items():
            with self.subTest(route=name):
                self.assertEqual(device_scores[name].device.type, self.device.type)
                self.assertTrue(torch.equal(device_scores[name].cpu(), route(A, B)))


# Portable fingerprints of the code the stored results and the trainer identify. Stored
# baseline rows load only while the code that produced them is unchanged, and a training
# run resumes only while its model and loss fingerprints are unchanged; a change to either
# value means the stored rows of the methods using that code are evaluated again, or
# earlier runs start over.
STORED_RESULTS_CODE_IDENTITY = "f5dad9ec792ebf00a5eced152df1b6b3f37c9611b12c1ccaf9aad28ae8aec898"
SPECTRAL_NETWORKS_IDENTITY = "3702540c4717c77c77465921dbdb7f2913b5461814b9f387069c197a7986e0f3"
TWO_START_FLOW_IDENTITY = "2b95640762e25d470dd05d219345bfdf492551d1e5848bc2209f5c552b38e474"


@unittest.skipIf(torch is None, "PyTorch is required for experiment identities")
class Identities(unittest.TestCase):
    def test_code_of_the_stored_results_is_unchanged(self):
        identity = _fingerprint(evaluate_model_with_recovery, evaluate_model_starts,
                                evaluate_nonlearned_method, evaluate_network_anchor_search,
                                certify_method, portable=True, public_library_paths=True)
        self.assertEqual(identity, STORED_RESULTS_CODE_IDENTITY)

    def test_training_identity_of_the_spectral_networks_is_unchanged(self):
        model = AnchorSupervisedScoreNetwork(width=32, depth=3, seed=0)
        objects = (SpectralScoreNetwork(width=32, depth=3, seed=0), model,
                   make_anchor_supervised_loss(model))
        self.assertEqual(_fingerprint(*objects, portable=True), SPECTRAL_NETWORKS_IDENTITY)
        self.assertEqual(len(_fingerprint(*objects)), 64)

    def test_training_identity_of_the_spectral_two_start_flow_is_unchanged(self):
        objects = (SpectralTwoStartFlow(seed=0), two_start_loss)
        self.assertEqual(_fingerprint(*objects, portable=True), TWO_START_FLOW_IDENTITY)
        self.assertEqual(len(_fingerprint(*objects)), 64)


@unittest.skipIf(torch is None, "PyTorch is required for the pair sets")
class PairSets(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        path, star = adjacency(nx.path_graph(5)), adjacency(nx.star_graph(4))
        self.cases = [relabeled_pair(path, seed=1, case_id="positive"),
                      relabeled_pair(path, seed=2, case_id="negative", other=star)]

    def test_round_trip_and_detected_changes(self):
        path = Path(self.temp.name) / "pairs" / "pairs.pkl"
        saved = write_pair_set(path, "small", self.cases, {"source": "test"})
        loaded = read_pair_set(path, "small")
        self.assertEqual((loaded.name, loaded.fingerprint, loaded.provenance),
                         ("small", saved.fingerprint, {"source": "test"}))
        self.assertIsNone(loaded.cases[1]["P"])
        with self.assertRaisesRegex(ValueError, "Expected pair set"):
            read_pair_set(path, "other")
        changed = [dict(self.cases[0], T0=-self.cases[0]["T0"]), self.cases[1]]
        self.assertNotEqual(pair_set_fingerprint(changed), saved.fingerprint)
        with self.assertRaises(FileExistsError):
            write_pair_set(path, "small", changed, {"source": "test"})

    def test_pairs_must_agree_with_their_labels(self):
        positive, negative = self.cases
        with self.assertRaisesRegex(ValueError, "planted permutation fails"):
            check_pair(dict(positive, B_raw=negative["B_raw"]))
        with self.assertRaisesRegex(ValueError, "two different graph IDs"):
            check_pair(dict(negative, other_graph_id=negative["graph_id"]))
        with self.assertRaisesRegex(ValueError, "has fields"):
            check_pair(dict(positive, label=True))


if __name__ == "__main__":
    unittest.main()
