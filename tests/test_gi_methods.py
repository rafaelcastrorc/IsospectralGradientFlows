"""Contracts for exact GI, signed data, anchors and native backends."""
import ast
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import networkx as nx
import numpy as np
import torch

from gi_methods import _reference as ref
from gi_methods.datasets import signed_case, save_pairs, load_pairs, pair_fingerprint
from gi_methods.evaluation import metrics, IsolatedSolver
from gi_methods.nauty import canonical, match, backend, NativeNauty
from gi_methods.opc import finite_chain, topology_key
from gi_methods.solvers import Solver, Result

ROOT = Path(__file__).resolve().parents[1]


class GraphContracts(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.a = nx.to_numpy_array(nx.cycle_graph(12), dtype=np.float32)
        self.q = np.random.default_rng(4).permutation(12)
        self.b = self.a[np.ix_(self.q, self.q)]

    def test_original_definitions_and_archive_are_preserved(self):
        identity = json.loads((ROOT / 'integration_checks/reference_identity.json').read_text())
        notebook = json.loads((ROOT / 'Learned_Isospectral_Flows_Research_Template.ipynb').read_text(encoding='utf-8'))
        snapshot = (ROOT / 'src/gi_methods/_reference.py').read_text()
        for index, digest in identity['protected_cells'].items():
            source = ''.join(notebook['cells'][int(index)]['source'])
            self.assertEqual(hashlib.sha256(source.encode()).hexdigest(), digest)
            # The original definitions stay in main's notebook, not a second Python copy.
            self.assertNotIn(source.strip(), snapshot)
        self.assertEqual(hashlib.sha256((ROOT / 'gi_experiments.zip').read_bytes()).hexdigest(), identity['reference_archive_sha256'])
        for cell in notebook['cells']:
            if cell['cell_type'] == 'code':
                ast.parse(''.join(cell['source']))

    def test_nauty_native_groups_and_witnesses_cross_word_boundaries(self):
        for n in (4, 12, 31, 32, 33, 70):
            a = nx.to_numpy_array(nx.cycle_graph(n))
            q = np.random.default_rng(n).permutation(n)
            b = a[np.ix_(q, q)]
            p, iso = match(a, b)
            self.assertTrue(iso)
            np.testing.assert_array_equal(a, b[np.ix_(p, p)])
            graph = backend.Graph(number_of_vertices=n, adjacency_dict={i:np.flatnonzero(a[i]).tolist() for i in range(n)})
            _, size, exponent, _, _ = backend.autgrp(graph)
            self.assertEqual(size * 10 ** exponent, 2 * n)

    def test_exact_solvers_distinguish_cospectral_regular_graphs(self):
        rook = nx.cartesian_product(nx.complete_graph(4), nx.complete_graph(4))
        shrikhande = nx.Graph()
        for i in range(4):
            for j in range(4):
                for di, dj in ((1,0),(-1,0),(0,1),(0,-1),(1,1),(-1,-1)):
                    shrikhande.add_edge((i,j), ((i+di)%4,(j+dj)%4))
        a, b = map(nx.to_numpy_array, (rook, shrikhande))
        np.testing.assert_allclose(np.linalg.eigvalsh(a), np.linalg.eigvalsh(b), atol=1e-10)
        self.assertFalse(nx.is_isomorphic(rook, shrikhande))
        for name in ('nauty', 'bliss'):
            result = Solver(name).solve(a, b)
            self.assertEqual(result.status, 'NONISO')
            self.assertIsNone(result.permutation)

    def test_canonical_topology_keys_agree_with_vf2(self):
        graphs = [g for g in nx.graph_atlas_g() if 2 <= len(g) <= 6 and nx.is_connected(g)][::3]
        keys = []
        for graph in graphs:
            a = nx.to_numpy_array(graph)
            q = np.random.default_rng(len(a)).permutation(len(a))
            self.assertEqual(topology_key(a), topology_key(a[np.ix_(q, q)]))
            keys.append(canonical(a)[1])
        self.assertEqual(len(set((len(g), k) for g, k in zip(graphs, keys))), len(graphs))

    def test_exact_gi_accepts_alternative_automorphism(self):
        case = signed_case(dict(case_id='cycle', family='cycle', n=12, A_raw=self.a,
            B_raw=self.a, T0=np.eye(12), P=np.eye(12), label=True))
        row = metrics(case, Result(np.roll(np.arange(12), 1), 'ISO', 0.))
        self.assertTrue(row['exact_gi'])
        self.assertEqual(row['node_acc'], 0.)
        self.assertEqual(row['raw_squared_residual'], 0.)

    def test_negative_failure_is_unknown_not_a_proof(self):
        a, b = (nx.to_numpy_array(g) for g in (nx.path_graph(6), nx.cycle_graph(6)))
        case = signed_case(dict(case_id='negative', n=6, A_raw=a, B_raw=b, T0=np.eye(6),
            P=None, label=False, family='negative'))
        result = Solver('spectral').solve(a, b)
        self.assertEqual(result.status, 'UNKNOWN')
        row = metrics(case, result)
        self.assertIsNone(row['node_acc'])
        self.assertIsNone(row['exact_gi'])

    def test_anchor_budget_and_no_label_input(self):
        for budget in (1, 16, 32):
            result = Solver('spectral_deep32', max_states=budget).solve(self.a, self.b)
            self.assertLessEqual(result.stats['anchor_states'], budget)
            if result.status == 'ISO':
                np.testing.assert_array_equal(self.a, self.b[np.ix_(result.permutation, result.permutation)])

    def test_finite_chain_hydrogen_caps_and_size(self):
        for repeats in (2, 4, 8):
            raw, metadata = finite_chain('*CC*', repeats)
            self.assertEqual(len(raw), 2 * repeats)
            self.assertEqual(int(raw.sum()), 2 * (len(raw) - 1))
            self.assertTrue(nx.is_isomorphic(nx.from_numpy_array(raw), nx.path_graph(len(raw))))
            self.assertNotIn('*', metadata['chain_smiles'])
        with self.assertRaises(ValueError):
            finite_chain('*CC', 4)

    def test_pair_fingerprint_detects_corruption(self):
        case = signed_case(dict(case_id='cycle', family='cycle', n=12, A_raw=self.a,
            B_raw=self.b, T0=np.eye(12), P=np.eye(12)[np.argsort(self.q)], label=True))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'pairs.pkl'
            save_pairs(path, [case])
            cases, manifest = load_pairs(path)
            self.assertEqual(pair_fingerprint(cases), manifest['pair_fingerprint'])
            path.write_bytes(path.read_bytes() + b'changed')
            with self.assertRaises(ValueError):
                load_pairs(path)

    def test_worker_timeout_kills_and_restarts(self):
        solver = IsolatedSolver('fixed_flow', timeout=.000001)
        self.addCleanup(solver.close)
        result = solver.solve(self.a, self.b, np.eye(12))
        self.assertEqual(result.status, 'TIMEOUT')
        self.assertIsNone(solver.process)
        solver.timeout = 10.
        result = solver.solve(self.a, self.b, np.eye(12))
        self.assertNotIn(result.status, ('ERROR', 'TIMEOUT'))
