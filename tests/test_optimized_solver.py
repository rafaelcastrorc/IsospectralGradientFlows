"""Compatibility, budget and certification checks on fresh small graphs."""
from pathlib import Path
import unittest
from unittest.mock import patch

import networkx as nx
import numpy as np
import torch

from gi_methods import optimized_solver as adapter
from gi_methods import _reference as ref
from gi_methods.solvers import Solver, load_model
from gi_methods.optimized_flow_reference import make_optimized_model, spectral_matching_scores

ROOT = Path(__file__).resolve().parents[1]


def hard_negative():
    rook = nx.cartesian_product(nx.complete_graph(4), nx.complete_graph(4))
    shrikhande = nx.Graph()
    for i in range(4):
        for j in range(4):
            for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, -1)):
                shrikhande.add_edge((i, j), ((i + di) % 4, (j + dj) % 4))
    return tuple(nx.to_numpy_array(g, dtype=np.float32) for g in (rook, shrikhande))


class OptimizedSolverTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_legacy_decoder_orientation_and_automorphism(self):
        a = nx.to_numpy_array(nx.cycle_graph(9), dtype=np.float32)
        order = np.random.default_rng(19).permutation(9)
        b = a[np.ix_(order, order)]
        planted = np.argsort(order)
        # A shifted cycle matching is also valid. Return that witness, not labels.
        alternative = planted[np.roll(np.arange(9), 1)]
        scores = 10 * np.eye(9)[alternative]
        p, stats = adapter.legacy_decode(a, b, [scores, scores.T])
        np.testing.assert_array_equal(a, b[np.ix_(p, p)])
        self.assertFalse(np.array_equal(p, planted))
        self.assertEqual(stats['chosen_start'], 0)
        self.assertEqual(stats['legacy_anchor_attempts'], [0, 0])

    def test_markers_change_only_hint_and_keep_anchor_order(self):
        a = torch.zeros(1, 5, 5)
        b = torch.zeros_like(a)
        with patch.object(adapter, 'spectral_matching_scores', side_effect=lambda x, y: (x, y)):
            left, right = adapter.marked_spectral_scores(a, b, ((1, 3), (2, 4)))
            reversed_left, _ = adapter.marked_spectral_scores(a, b, ((2, 4), (1, 3)))
        self.assertEqual(a.count_nonzero(), 0)
        self.assertEqual(b.count_nonzero(), 0)
        self.assertEqual(left[0, 1, 1], .25)
        self.assertEqual(left[0, 2, 2], .5)
        self.assertEqual(right[0, 3, 3], .25)
        self.assertEqual(right[0, 4, 4], .5)
        self.assertFalse(torch.equal(left, reversed_left))

    def test_saved_models_and_real_search_respect_one_shared_budget(self):
        a, b = hard_negative()
        self.assertFalse(nx.is_isomorphic(nx.from_numpy_array(a), nx.from_numpy_array(b)))
        t = ref.haar_orthogonal(len(a), np.random.default_rng(42))
        for name in ('optimized_flow_sr', 'optimized_flow_sre'):
            model = load_model(name, ROOT / 'checkpoints/optimized40k' / f'{name}.pt')
            result = Solver(name + '_deep32', model=model, max_states=3).solve(a, b, t)
            self.assertEqual(result.status, 'UNKNOWN')
            stats = result.stats
            self.assertLessEqual(stats['anchor_states'], 3)
            self.assertEqual(sum(stats['per_start_anchor_states']), stats['anchor_states'])
            self.assertGreater(stats['anchor_pair_evaluations'], 0)
            self.assertEqual(stats['anchor_flow_trajectories'], 2 * stats['anchor_pair_evaluations'])
            self.assertEqual(stats['anchor_nn_calls'],
                             stats['base_nn_calls'] * stats['anchor_pair_evaluations'])
            self.assertEqual(stats['network_step_evaluations'],
                             45 * (2 + stats['anchor_flow_trajectories']))
            self.assertTrue(all(x <= 4 for x in stats['legacy_anchor_attempts']))

    def test_ordered_anchor_cache_reuses_both_starts(self):
        model = make_optimized_model('optimized_flow_sre').eval()
        a, b = hard_negative()
        t = np.eye(len(a), dtype=np.float32)
        calls = []

        def search(*args, max_states, score_callback, **kwargs):
            self.assertGreaterEqual(max_states, 1)
            calls.append(score_callback(((0, 0),)))
            return None, dict(anchor_states=1, incompatible_states=0, max_depth=1)

        with patch.object(adapter, 'legacy_decode', return_value=(None,
                dict(stage='unknown', chosen_start=None, legacy_anchor_attempts=[0, 0]))), \
                patch.object(adapter, 'deep_search', side_effect=search):
            _, stats = adapter.solve_optimized(a, b, t, model, paired_anchors=True, max_states=2)
        self.assertEqual(stats['anchor_states'], 2)
        self.assertEqual(stats['anchor_pair_evaluations'], 1)
        self.assertEqual(stats['anchor_cache_hits'], 1)
        self.assertEqual(stats['anchor_flow_trajectories'], 2)
        self.assertEqual(len(calls), 2)

    def test_legacy_success_does_not_run_additional_search(self):
        model = make_optimized_model('optimized_flow_sr').eval()
        a = nx.to_numpy_array(nx.path_graph(5), dtype=np.float32)
        with patch.object(adapter, 'legacy_decode', return_value=(np.arange(5),
                dict(stage='legacy_wl', chosen_start=0, legacy_anchor_attempts=[0, 0]))), \
                patch.object(adapter, 'deep_search') as search:
            p, stats = adapter.solve_optimized(a, a, np.eye(5), model, paired_anchors=True)
        search.assert_not_called()
        np.testing.assert_array_equal(p, np.arange(5))
        self.assertEqual(stats['anchor_flow_trajectories'], 0)

    def test_model_label_cannot_hide_another_configuration(self):
        sr = make_optimized_model('optimized_flow_sr')
        with self.assertRaises(ValueError):
            Solver('optimized_flow_sre', model=sr)
        sr.steps = 44
        with self.assertRaises(ValueError):
            Solver('optimized_flow_sr', model=sr)


if __name__ == '__main__':
    unittest.main()
