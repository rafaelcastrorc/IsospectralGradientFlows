"""BAPG Gromov-Wasserstein, FUGAL, and the chained FGNNs (ChFGNN).

The comparisons with the authors' code run only where that code is available: POT on the
import path for BAPG; for FUGAL a clone of its repository in GM_FUGAL_REPO; for ChFGNN a clone
of its repository in GM_CHFGNN_REPO and a folder of released links (siamese_*.ckpt) in
GM_CHFGNN_CHECKPOINTS.
"""
import contextlib
import dataclasses
import io
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace
import unittest

import numpy as np
import networkx as nx

try:
    import torch
except ImportError:
    torch = None
else:
    from graph_matching.benchmarks.methods import NONLEARNED_METHODS, REFERENCE_MODELS
    from graph_matching.data.graphs import has_unique_correspondence, normalize_adjacency
    from graph_matching.data.pairs import make_case
    from graph_matching.data.permutations import best_assignment
    from graph_matching.models.chained_fgnn import ChainedFGNN, _feedback
    from graph_matching.solvers.fugal import fugal_match
    from graph_matching.solvers.gromov_wasserstein import bapg_match, bapg_plan
    from graph_matching.training.losses import chained_fgnn_loss
    from graph_matching.training.weight_rounds import load_round, train_round


def pair(graph, seed, case_id="pair"):
    raw = nx.to_numpy_array(graph, nodelist=range(graph.number_of_nodes()), dtype=np.float32)
    record = dict(n=len(raw), adj=normalize_adjacency(raw), raw=raw,
                  unique=has_unique_correspondence(raw), family="test", name=case_id,
                  graph_id=case_id)
    return make_case(record, np.random.default_rng(seed), case_id=case_id)


def random_pairs(count, n=12, p=0.5):
    return [pair(nx.gnp_random_graph(n, p, seed=k), seed=k, case_id=f"pair {k}")
            for k in range(count)]


def noisy(case, flips, seed):
    """The pair with `flips` vertex pairs of B toggled."""
    B = case["B_raw"].copy()
    rng = np.random.default_rng(seed)
    upper = np.transpose(np.triu_indices(len(B), 1))
    for i, j in upper[rng.choice(len(upper), flips, replace=False)]:
        B[i, j] = B[j, i] = 1 - B[i, j]
    return case["A_raw"].astype(float), B.astype(float)


def assert_permutation(P):
    P = np.asarray(P)
    np.testing.assert_array_equal(np.sort(P, axis=None)[-len(P):], np.ones(len(P)))
    np.testing.assert_array_equal(P.sum(0), np.ones(len(P)))
    np.testing.assert_array_equal(P.sum(1), np.ones(len(P)))


def stacked(cases):
    return {key: torch.as_tensor(np.stack([case[key] for case in cases]), dtype=torch.float32)
            for key in ("A", "B", "T0", "P", "unique")}


@unittest.skipIf(torch is None, "PyTorch is required")
class GromovWasserstein(unittest.TestCase):
    def test_it_rounds_its_plan_and_is_registered(self):
        for k, case in enumerate(random_pairs(3, n=30, p=0.3)):
            A, B = noisy(case, 5, k)
            P = bapg_match(A, B)
            assert_permutation(P)
            np.testing.assert_array_equal(P.argmax(1), best_assignment(bapg_plan(A, B)[0]))
        self.assertIs(NONLEARNED_METHODS["bapg_gw"].solve, bapg_match)

    def test_plans_are_pot_s(self):
        try:
            import ot
        except ImportError:
            self.skipTest("POT is not installed")
        for k, case in enumerate(random_pairs(3, n=40, p=0.2)):
            A, B = noisy(case, 10, k)
            plan, _ = bapg_plan(A, B)
            reference = ot.gromov.BAPG_gromov_wasserstein(
                A, B, loss_fun="square_loss", epsilon=0.1, max_iter=2000, tol=1e-6)
            np.testing.assert_array_equal(plan, reference)


@unittest.skipIf(torch is None, "PyTorch is required")
class Fugal(unittest.TestCase):
    def test_it_matches_random_graphs_and_uses_the_selected_weight(self):
        for case in random_pairs(2, n=30, p=0.3):
            P = fugal_match(case["A_raw"], case["B_raw"])
            assert_permutation(P)
            np.testing.assert_array_equal(P.argmax(1), case["P"].argmax(1))
        self.assertEqual(NONLEARNED_METHODS["fugal"].solve.keywords, {"mu": 0.5})

    def test_matchings_are_the_authors(self):
        repository = os.environ.get("GM_FUGAL_REPO")
        if not repository:
            self.skipTest("GM_FUGAL_REPO is not set")
        sys.path.insert(0, repository)
        try:
            from helpers import pred
        finally:
            sys.path.remove(repository)
        for k, case in enumerate(random_pairs(3, n=40, p=0.2)):
            A, B = noisy(case, 10, k)
            for mu in (0.5, 2.0):
                (theirs,), _ = pred.predict_alignment(
                    [nx.from_numpy_array(A)], [nx.from_numpy_array(B)], mu=mu, niter=15)
                np.testing.assert_array_equal(fugal_match(A, B, mu=mu).argmax(1),
                                              [j for _, j in sorted(theirs)])


def small_chain(**options):
    return ChainedFGNN(seed=0, links=3, width=16, extra_passes=2, **options)


@unittest.skipIf(torch is None, "PyTorch is required")
class ChainedFGNNs(unittest.TestCase):
    def test_the_feedback_ranks_matched_vertices_alike(self):
        case = random_pairs(1)[0]
        A, B = case["A_raw"], case["B_raw"]
        planted = case["P"].argmax(1)
        log_scores = np.log(np.clip(case["P"], 1e-9, None)).astype(np.float32)
        columns, common, ranks_a, ranks_b = _feedback(log_scores, A, B)
        np.testing.assert_array_equal(columns, planted)
        self.assertEqual(common, A.sum() / 2)
        np.testing.assert_array_equal(ranks_a, ranks_b[planted])
        self.assertEqual(sorted(ranks_a * 12), list(range(12)))

    def test_a_link_relabels_its_embeddings_with_the_graph(self):
        link = small_chain().links[1].eval()
        A = torch.as_tensor(random_pairs(1)[0]["A_raw"])
        x = torch.zeros(1, 2, 12, 12)
        x[0, 0], x[0, 1] = A, torch.diag(torch.arange(12.0) / 12)
        order = torch.randperm(12, generator=torch.Generator().manual_seed(0))
        with torch.no_grad():
            embedding = link(x)
            relabeled = link(x[:, :, order][:, :, :, order])
        torch.testing.assert_close(relabeled, embedding[:, :, order], rtol=1e-4, atol=1e-5)

    def test_a_pair_matches_the_same_in_any_batch_and_from_weighted_edges(self):
        cases = random_pairs(3)
        batch = stacked(cases)
        model = small_chain().eval()
        with torch.no_grad():
            scores = model(batch["A"], batch["B"], batch["T0"])["scores"]
            alone = model((batch["A"][1] != 0).float(), batch["B"][1], batch["T0"][1])["scores"]
        torch.testing.assert_close(alone, scores[1])
        for case, pair_scores in zip(cases, scores.numpy()):
            for faq in (False, True):
                model.faq = faq
                assert_permutation(model.decode(case, {"scores": pair_scores}))

    def test_the_loop_keeps_the_matching_with_most_common_edges(self):
        case = random_pairs(1)[0]
        batch = stacked([case])
        model = small_chain().eval()
        seen = []
        original = model._pass

        def recorded(*arguments):
            result = original(*arguments)
            seen.append((result[2][0], result[0][0].clone()))
            return result

        model._pass = recorded
        with torch.no_grad():
            kept = model(batch["A"], batch["B"], batch["T0"])["scores"][0]
        self.assertGreaterEqual(len(seen), 3)
        best = max(range(len(seen)), key=lambda k: (seen[k][0], -k))
        torch.testing.assert_close(kept, seen[best][1])

    def test_the_loss_ignores_symmetric_graphs_and_prefers_the_planted_match(self):
        batch = stacked(random_pairs(2))
        batch["unique"] = torch.tensor([1.0, 0.0])
        wrong = batch["P"].roll(1, dims=-1)

        def loss(raw):
            return float(chained_fgnn_loss({"raw": 5 * raw}, batch, 0.5)[0])

        self.assertLess(loss(batch["P"]), loss(wrong))
        self.assertAlmostEqual(loss(torch.stack((batch["P"][0], wrong[1]))), loss(batch["P"]),
                               places=6)

    def test_a_round_trains_the_links_one_after_another(self):
        cases = random_pairs(2)
        pools = {12: [dict(n=12, adj=c["B"], raw=c["B_raw"], unique=c["unique"], family="test",
                           name=c["name"], graph_id=c["graph_id"]) for c in cases]}
        entry = REFERENCE_MODELS["chfgnn"]
        self.assertEqual(entry.training["updates"] * 10, 40000)
        training = {**entry.training, "updates": 2, "batch_max": 2, "validate_every": 1}
        model = small_chain()
        stages, trainable, copied = [], [], []
        original = model.start_stage

        # The patched method is part of the model's fingerprint, so it only records; it must
        # not refer to the test case, whose state depends on the tests run before it.
        def start_stage(stage):
            original(stage)
            if stage is None:
                return
            stages.append(stage)
            trainable.append([link.emb.conv.weight.requires_grad for link in model.links])
            if stage == 2:
                copied.append(all(torch.equal(model.links[2].state_dict()[key], value)
                                  for key, value in model.links[1].state_dict().items()))

        model.start_stage = start_stage
        with TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
            path = train_round(
                Path(folder) / "weights/chfgnn", model, entry.make_loss(0.5), pools, cases,
                training=training, dataset_id="0" * 64, device=torch.device("cpu"),
                run_root=Path(folder) / "runs", seed=0, source="test",
                runtime=SimpleNamespace(name="local"))
            loaded, _ = load_round(small_chain(), path, dataset_id="0" * 24, device="cpu")
            record = (path / "round.json").read_text()
        self.assertEqual(stages, [0, 1, 2])
        # Only the link of the stage trains; link 2 starts from link 1 as selected.
        self.assertEqual(trainable, [[index == stage for index in range(3)] for stage in range(3)])
        self.assertEqual(copied, [True])
        self.assertEqual([stage["stage"] for stage in json.loads(record)["stages"]], [0, 1, 2])
        self.assertIsNone(model.stage)
        for mine, theirs in zip(model.state_dict().values(), loaded.state_dict().values()):
            torch.testing.assert_close(mine, theirs)

    def test_released_links_compute_the_authors_embeddings(self):
        repository = os.environ.get("GM_CHFGNN_REPO")
        checkpoints = os.environ.get("GM_CHFGNN_CHECKPOINTS")
        if not repository or not checkpoints:
            self.skipTest("GM_CHFGNN_REPO and GM_CHFGNN_CHECKPOINTS are not set")
        package = ModuleType("models")
        package.__path__ = [str(Path(repository) / "models")]
        saved = {name: sys.modules.get(name) for name in ("models", "models.config")}
        sys.modules["models"] = package
        config = ModuleType("models.config")
        sys.modules["models.config"] = config

        @dataclasses.dataclass(frozen=True)
        class OptimizationConfig:
            lr: float = 1e-3
            scheduler_decay: float = 0.5
            scheduler_step: int = 3
            lr_min: float = 1e-7

        OptimizationConfig.__module__ = "models.config"
        config.OptimizationConfig = OptimizationConfig
        try:
            from models.block_net import block_res_mem, node_embedding_node_pos
            from models.utils import Network

            def state(path):
                with torch.serialization.safe_globals([OptimizationConfig]):
                    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
                return {key.removeprefix("node_embedder."): value
                        for key, value in checkpoint["state_dict"].items()}

            path = sorted(Path(checkpoints).glob("siamese_*.ckpt"))[3]
            reference = Network({"input": (None, []), "ne": node_embedding_node_pos(
                original_features_num=2, num_blocks=2, in_features=256, depth_of_mlp=2,
                block_inside=block_res_mem)})
            reference.load_state_dict(state(path))
            link = ChainedFGNN(links=1).links[0]
            renamed = {}
            for key, value in state(path).items():
                key = key.replace("ne_emb_mlp3.", "emb.").replace("ne_node_emb_pe.pe.", "rank.pe.")
                for block in (1, 2):
                    key = key.replace(f"ne_bm_block{block}_", f"blocks.{block - 1}.")
                renamed[key] = value
            link.load_state_dict(renamed)
        finally:
            for name, module in saved.items():
                if module is None:
                    sys.modules.pop(name, None)
                else:
                    sys.modules[name] = module
        A = torch.as_tensor(random_pairs(1, n=40, p=0.1)[0]["A_raw"])
        x = torch.zeros(1, 2, 40, 40)
        x[0, 0], x[0, 1] = A, torch.diag(torch.randperm(40).float() / 40)
        with torch.no_grad():
            torch.testing.assert_close(link(x), reference({"input": x})["ne/suffix"],
                                       rtol=0, atol=0)


@unittest.skipIf(torch is None, "PyTorch is required")
class ExternalPairs(unittest.TestCase):
    def test_multimagna_pairs_plant_the_shared_vertices(self):
        from graph_matching.benchmarks.external_pairs import MULTIMAGNA_LEVELS, multimagna_cases

        graph = nx.gnp_random_graph(30, 0.2, seed=0)
        with TemporaryDirectory() as folder:
            for q in (0, *MULTIMAGNA_LEVELS):
                extra = nx.gnp_random_graph(30, q / 400, seed=q)
                edges = sorted(set(graph.edges) | set(extra.edges))
                Path(folder, f"yeast{q}_Y2H1.txt").write_text(
                    "".join(f"{u} {v}\n" for u, v in edges))
            cases = multimagna_cases(folder)
        self.assertEqual([case["case_id"] for case in cases],
                         [f"multimagna-yeast{q}" for q in MULTIMAGNA_LEVELS])
        for case in cases:
            P, A, B = case["P"], case["A_raw"], case["B_raw"]
            # Every edge of yeast0 is an edge of the noisier network under the planted match.
            self.assertEqual((A * (P @ B @ P.T)).sum(), A.sum())
            self.assertTrue(case["unique"])

    def test_snapshot_pairs_keep_their_edges_under_the_planted_match(self):
        from graph_matching.benchmarks.external_pairs import (
            SNAPSHOT_GRAPHS, SNAPSHOT_LEVELS, snapshot_cases)

        graph = nx.gnp_random_graph(25, 0.3, seed=2)
        edges = sorted(graph.edges)
        rng = np.random.default_rng(0)
        with TemporaryDirectory() as folder:
            for directory, (_, stem) in SNAPSHOT_GRAPHS.items():
                Path(folder, directory).mkdir()
                for q in (100, *SNAPSHOT_LEVELS):
                    kept = [edges[i] for i in sorted(rng.choice(
                        len(edges), int(q / 100 * len(edges)), replace=False))]
                    Path(folder, directory, f"{stem}_{q}.txt").write_text(
                        "".join(f"{u} {v}\n" for u, v in kept))
            cases = snapshot_cases(folder)
        self.assertEqual(len(cases), len(SNAPSHOT_GRAPHS) * len(SNAPSHOT_LEVELS))
        self.assertEqual(len({case["case_id"] for case in cases}), len(cases))
        for case in cases:
            P, A, B = case["P"], case["A_raw"], case["B_raw"]
            self.assertEqual(A.shape, B.shape)
            # Every edge of the sparser version is an edge of the full graph under the match.
            self.assertEqual((A * (P @ B @ P.T)).sum(), B.sum())

    def test_ngab_pairs_relabel_the_base_graph(self):
        try:
            from safetensors.numpy import save_file
        except ImportError:
            self.skipTest("safetensors is not installed")
        from graph_matching.benchmarks.external_pairs import ngab_cases

        base = nx.gnp_random_graph(20, 0.3, seed=1)
        corrupted = base.copy()
        corrupted.remove_edge(*next(iter(base.edges)))
        index = lambda graph: np.ascontiguousarray(np.array(list(graph.edges), dtype=np.int64).T)
        with TemporaryDirectory() as folder:
            root = Path(folder, "zinc")
            root.mkdir()
            save_file({"0": index(base), "1": index(base)}, root / "val-base-graphs.safetensors")
            save_file({"0": index(corrupted), "1": index(base)},
                      root / "val-corrupted-graphs.safetensors")
            save_file({key: np.array([20, 20], dtype=np.int64) for key in ("0", "1")},
                      root / "val-orders.safetensors")
            cases = ngab_cases(folder, datasets=("zinc",), count=1)
        self.assertEqual(len(cases), 1)
        P, A, B = cases[0]["P"], cases[0]["A_raw"], cases[0]["B_raw"]
        self.assertEqual((A * (P @ B @ P.T)).sum(), A.sum() - 2)
        self.assertEqual(B.sum(), A.sum() - 2)
