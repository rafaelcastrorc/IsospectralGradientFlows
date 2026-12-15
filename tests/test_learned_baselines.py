"""T-GAE, and SIGMA and GADL fitted to each pair."""
import unittest

import numpy as np
import networkx as nx

try:
    import torch
except ImportError:
    torch = None
else:
    from graph_matching.benchmarks.methods import (
        METHOD_NAMES, PAIR_FITTED_MODELS, REFERENCE_MODELS)
    from graph_matching.models.pair_fitted import GADL, SIGMA, pair_generators
    from graph_matching.models.tgae import TGAE, netsimile_features
    from graph_matching.training.losses import tgae_loss


def ego_features(G):
    """The NetSimile features of netrd's `feature_extraction`, from ego graphs."""
    degree, clustering = dict(G.degree()), nx.clustering(G)
    rows = []
    for v in sorted(G):
        ego = nx.ego_graph(G, v)
        neighbors = [u for u in ego if u != v]
        if not neighbors:
            rows.append([0, clustering[v], 0, 0, 0, 0, 0])
            continue
        rows.append([degree[v], clustering[v], np.mean([degree[u] for u in neighbors]),
                     np.mean([clustering[u] for u in neighbors]), ego.number_of_edges(),
                     sum(1 for u in ego for w in G[u] if w not in ego),
                     len({w for u in G[v] for w in G[u]} - set(G[v]) - {v})])
    return np.array(rows, dtype=float)


def pairs(count, n, p, seed=0):
    """Batched relabeled copies: A[k] = B[k] relabeled so that vertex i of A is order[k][i]."""
    As, Bs, orders = [], [], []
    for k in range(count):
        B = nx.to_numpy_array(nx.gnp_random_graph(n, p, seed=seed + k))
        order = np.random.default_rng(seed + k).permutation(n)
        As.append(B[order][:, order])
        Bs.append(B)
        orders.append(order)
    as_tensor = lambda X: torch.tensor(np.array(X), dtype=torch.float32)
    return as_tensor(As), as_tensor(Bs), np.array(orders)


@unittest.skipIf(torch is None, "PyTorch is required")
class TGAEs(unittest.TestCase):
    def test_features_are_netsimile_s(self):
        for seed, (n, p) in enumerate([(30, 0.2), (40, 0.05), (16, 0.6)]):
            G = nx.gnp_random_graph(n, p, seed=seed)
            ours = netsimile_features(torch.tensor(nx.to_numpy_array(G))[None])[0].numpy()
            np.testing.assert_allclose(ours, ego_features(G), atol=1e-12)

    def test_the_loss_reconstructs_the_graphs_without_the_permutation(self):
        A, B, _ = pairs(3, 20, 0.3)
        model = TGAE(seed=0)
        output = model(A, B, torch.eye(20).expand(3, 20, 20))
        batch = dict(A=A, B=B, P=torch.zeros(3, 20, 20), unique=torch.ones(3))
        loss, _ = tgae_loss(output, batch, 0.1)
        self.assertTrue(torch.isfinite(loss) and loss > 0)
        loss.backward()
        self.assertTrue(all(p.grad is not None for p in model.parameters()))
        # The planted permutation is not read.
        same, _ = tgae_loss(output, {**batch, "P": torch.ones(3, 20, 20)}, 0.1)
        self.assertEqual(float(loss), float(same))

    def test_it_is_registered_with_the_authors_optimizer(self):
        entry = REFERENCE_MODELS["tgae"]
        self.assertEqual(entry.training["learning_rate"], 1e-3)
        self.assertEqual(entry.make_optimizer.keywords, {"weight_decay": 5e-4})


@unittest.skipIf(torch is None, "PyTorch is required")
class PairFitted(unittest.TestCase):
    def test_each_model_recovers_clean_random_graphs(self):
        A, B, orders = pairs(2, 16, 0.4)
        for name, build in PAIR_FITTED_MODELS.items():
            with self.subTest(name=name):
                with torch.inference_mode():
                    scores = build()(A, B, torch.eye(16).expand(2, 16, 16))["scores"]
                self.assertEqual(tuple(scores.shape), (2, 16, 16))
                for k in range(2):
                    from scipy.optimize import linear_sum_assignment
                    np.testing.assert_array_equal(linear_sum_assignment(-scores[k].numpy())[1],
                                                  orders[k])
            self.assertIn(name, METHOD_NAMES)

    def test_a_pair_starts_from_the_same_weights_in_any_batch(self):
        A, B, _ = pairs(3, 12, 0.4)
        model = SIGMA(seed=0)
        alone = model._initial_weights(pair_generators(A[1:2], B[1:2], 0, A.device), A.device)
        batched = model._initial_weights(pair_generators(A, B, 0, A.device), A.device)
        for key, value in alone.items():
            for single, stacked in zip(value if isinstance(value, list) else [value],
                                       batched[key] if isinstance(batched[key], list) else [batched[key]]):
                torch.testing.assert_close(single[0], stacked[1])

    def test_sigma_fits_large_batches_in_chunks(self):
        A, B, _ = pairs(3, 12, 0.4)
        model = SIGMA(seed=0, steps=2)
        whole = model(A, B, torch.eye(12).expand(3, 12, 12))["scores"]
        model.chunk_entries = model.settings["samples"] * 24 ** 2  # one pair per chunk
        chunked = model(A, B, torch.eye(12).expand(3, 12, 12))["scores"]
        torch.testing.assert_close(whole, chunked, atol=1e-3, rtol=1e-3)

    def test_gadl_rejects_unknown_configurations(self):
        with self.assertRaises(ValueError):
            GADL(configuration="cora")


if __name__ == "__main__":
    unittest.main()
