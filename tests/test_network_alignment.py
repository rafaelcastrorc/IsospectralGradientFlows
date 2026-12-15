"""The network-alignment baselines: QP-DS, IsoRank, FINAL, DegreeProfile, CONE-Align and S-GWL.

The comparisons with the authors' code run only where that code is available, in clones
named by environment variables: GM_SKITSAS_REPO (Skitsas et al.'s Framework_GraphAlignment,
for IsoRank), GM_NETALIGN_REPO (networkAlignment, for its port of FINAL), GM_SGWL_REPO
(HongtengXu/s-gwl), and GM_CONE_REPO with GM_POT_REPO (GemsLab/CONE-Align and a POT source
tree with `ot/bregman`, whose Sinkhorn it calls).
"""
import contextlib
import importlib.util
import io
import os
import sys
import types
import unittest

import numpy as np
import networkx as nx
from scipy.optimize import linear_sum_assignment
from scipy.stats import wasserstein_distance

from graph_matching.benchmarks.methods import NONLEARNED_METHODS
from graph_matching.solvers import cone_align, network_alignment as na, scalable_gw


def pair(n, p, flipped, seed):
    """A random graph B, a relabeled copy A with a fraction `flipped` of vertex pairs
    toggled, and the planted matching (vertex i of A is vertex order[i] of B)."""
    B = nx.to_numpy_array(nx.gnp_random_graph(n, p, seed=seed))
    order = np.random.default_rng(seed).permutation(n)
    A = B[order][:, order]
    upper = np.triu_indices(n, 1)
    flips = np.random.default_rng(seed + 1).choice(len(upper[0]), int(flipped * len(upper[0])),
                                                   replace=False)
    A[upper[0][flips], upper[1][flips]] = 1 - A[upper[0][flips], upper[1][flips]]
    A = np.triu(A, 1)
    return A + A.T, B, order


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def repository(variable):
    path = os.environ.get(variable)
    if not path:
        raise unittest.SkipTest(f"{variable} is not set")
    return path


METHODS = ("qpds", "isorank", "final", "degree_profile", "cone_align", "sgwl")


class Registered(unittest.TestCase):
    def test_every_method_recovers_clean_random_graphs(self):
        for seed in range(2):
            A, B, order = pair(30, 0.3, 0.0, seed)
            for name in METHODS:
                with self.subTest(name=name, seed=seed):
                    P = np.asarray(NONLEARNED_METHODS[name].solve(A, B))
                    np.testing.assert_array_equal(P.sum(0), 1)
                    np.testing.assert_array_equal(P.sum(1), 1)
                    np.testing.assert_array_equal(P.argmax(1), order)

    def test_sgwl_uses_the_selected_step(self):
        self.assertEqual(NONLEARNED_METHODS["sgwl"].solve.keywords, {"beta": 0.025})

    def test_cone_align_matches_a_pair_the_same_every_time(self):
        A, B, _ = pair(40, 0.15, 0.02, 3)
        np.testing.assert_array_equal(cone_align.cone_match(A, B), cone_align.cone_match(A, B))

    def test_sgwl_matches_every_vertex_when_a_part_is_unmatched(self):
        # Two components of different sizes in each graph, and isolated vertices.
        A, B, _ = pair(24, 0.25, 0.05, 4)
        A[:, :3] = A[:3, :] = 0
        P = scalable_gw.sgwl_match(A, B, clusters=3, max_part=4)
        np.testing.assert_array_equal(P.sum(0), 1)
        np.testing.assert_array_equal(P.sum(1), 1)


class DegreeProfile(unittest.TestCase):
    def test_distances_are_wasserstein_distances_of_neighbor_degrees(self):
        A, B, _ = pair(30, 0.2, 0.02, 0)
        A[0] = A[:, 0] = 0
        D = na.degree_profile_distances(A, B)
        values = [na._standardized_outdegrees(X > 0) for X in (A, B)]
        outdegrees = [X.sum(1).astype(int) - 1 for X in (A, B)]

        def profile(g, X, i):
            return values[g][outdegrees[g][X[i] > 0]] if X[i].any() else values[g][:1]
        for i in range(30):
            for j in range(30):
                self.assertAlmostEqual(D[i, j], wasserstein_distance(profile(0, A, i),
                                                                     profile(1, B, j)), 12)


class AuthorsCode(unittest.TestCase):
    def test_isorank_scores_are_skitsas_et_al_s(self):
        isorank = load(os.path.join(repository("GM_SKITSAS_REPO"), "algorithms", "isorank",
                                    "isorank2.py"), "isorank2")
        sparse_L = isorank.create_L
        # Their code reads the `.A` attribute that recent SciPy removed from sparse matrices.
        isorank.create_L = lambda *a, **k: types.SimpleNamespace(A=sparse_L(*a, **k).toarray())
        for seed in range(3):
            A, B, _ = pair(40, 0.15, 0.03, seed)
            theirs = isorank.main(dict(Src=A, Tar=B, L=None), alpha=0.9, tol=1e-12, maxiter=100,
                                  lalpha=10000, weighted=True)
            ours = na.isorank_scores(A, B)
            self.assertLess(np.abs(ours - theirs).max() / np.abs(theirs).max(), 1e-5)  # float32
            np.testing.assert_array_equal(na.isorank_match(A, B).argmax(1),
                                          linear_sum_assignment(-theirs)[1])

    def test_final_scores_are_the_networkalignment_port_s(self):
        path = os.path.join(repository("GM_NETALIGN_REPO"), "algorithms", "FINAL", "FINAL.py")
        source = open(path).read()
        body = source[source.index("    def align(self):"):source.index("    def get_alignment_matrix")]
        namespace = {}
        exec("import numpy as np\nfrom numpy import inf\nfrom sklearn.preprocessing import "
             "normalize\nclass Final:\n" + body, namespace)
        for seed in range(3):
            A, B, _ = pair(40, 0.15, 0.03, seed)
            final, n = namespace["Final"](), len(A)
            final.A1, final.A2, final.alpha, final.maxiter, final.tol = A, B, 0.82, 30, 1e-4
            final.H = np.ones((n, n)) / n
            final.N1, final.N2 = np.ones((n, 1)), np.ones((n, 1))
            final.E1, final.E2 = A[None], B[None]
            with contextlib.redirect_stdout(io.StringIO()):
                theirs = final.align()
            np.testing.assert_allclose(na.final_scores(A, B), theirs, rtol=1e-10)

    def test_sgwl_pairs_are_the_authors(self):
        sys.path.insert(0, repository("GM_SGWL_REPO"))
        try:
            from methods import DataIO, GromovWassersteinGraphToolkit as toolkit
        finally:
            sys.path.pop(0)
        settings = dict(loss_type="L2", ot_method="proximal", beta=0.2, iter_bound=1e-10,
                        inner_iteration=2, sk_bound=1e-30, node_prior=1000, max_iter=4,
                        cost_bound=1e-26, update_p=False, lr=0, alpha=1)
        # 250 vertices: split once into parts of at most 200 vertices.
        for n, p, flipped, seed in [(30, 0.2, 0.0, 0), (60, 0.1, 0.03, 2), (250, 0.04, 0.01, 3)]:
            A, B, _ = pair(n, p, flipped, seed)
            graphs = []
            for X in (A.copy(), B.copy()):
                X[np.diag_indices(n)] = (X.sum(1) == 0)  # Skitsas et al.'s self-loops
                probabilities, cost, names = DataIO.extract_graph_info(nx.Graph(X), weights=None)
                graphs.append((0.5 * (cost + cost.T), probabilities / probabilities.sum(), names))
            with contextlib.redirect_stdout(io.StringIO()):
                theirs, _, _ = toolkit.recursive_direct_graph_matching(
                    graphs[0][0], graphs[1][0], graphs[0][1], graphs[1][1], graphs[0][2],
                    graphs[1][2], dict(settings, outer_iteration=n), weights=None,
                    predefine_barycenter=False, cluster_num=2, partition_level=3, max_node_num=200)
            self.assertEqual(sorted((int(s), int(t)) for s, t in scalable_gw.sgwl_pairs(A, B, beta=0.2)),
                             sorted((int(s), int(t)) for s, t in theirs))

    def test_cone_align_follows_the_authors(self):
        cone_path, pot_path = repository("GM_CONE_REPO"), repository("GM_POT_REPO")
        saved = {name: sys.modules.get(name) for name in ("ot", "theano", "theano.tensor", "utils")}
        ot = types.ModuleType("ot")
        ot.__path__ = [os.path.join(pot_path, "ot")]
        sys.modules["ot"] = ot
        sys.path.insert(0, cone_path)
        try:
            from ot.bregman._sinkhorn import sinkhorn
            ot.sinkhorn = lambda a, b, M, reg, **k: sinkhorn(np.asarray(a), np.asarray(b),
                                                             np.asarray(M), reg, **k)
            sys.modules.pop("utils", None)
            unsup_align = load(os.path.join(cone_path, "unsup_align.py"), "unsup_align")
            M = np.random.default_rng(0).random((12, 12))
            for reg in (1.0, 0.05):
                np.testing.assert_array_equal(
                    cone_align.sinkhorn_knopp(np.ones(12), np.ones(12), M, reg, stop=1e-3),
                    sinkhorn(np.ones(12), np.ones(12), M, reg, stopThr=1e-3))
            from scipy import sparse
            for n, p, flipped, seed in [(30, 0.2, 0.0, 0), (60, 0.1, 0.02, 1)]:
                A, B, _ = pair(n, p, flipped, seed)
                X, Y = (cone_align.netmf_embedding(G, n - 1) for G in (A, B))
                with contextlib.redirect_stdout(io.StringIO()):
                    R, _ = unsup_align.convex_init_sparse(
                        X, Y, K_X=sparse.csr_matrix(A), K_Y=sparse.csr_matrix(B), niter=10, reg=1.0)
                    np.random.seed(123)
                    R, _ = unsup_align.align(X, Y, np.asarray(R), lr=1.0, bsz=10, nepoch=5,
                                             niter=10, reg=0.05)
                mapped = X @ np.asarray(R)
                theirs = linear_sum_assignment(
                    np.linalg.norm(mapped[:, None] - Y[None], axis=2))[1]
                ours = linear_sum_assignment(cone_align.cone_distances(A, B, seed=123))[1]
                np.testing.assert_array_equal(ours, theirs)
        finally:
            sys.path.remove(cone_path)
            for name, module in saved.items():
                if module is None:
                    sys.modules.pop(name, None)
                else:
                    sys.modules[name] = module


if __name__ == "__main__":
    unittest.main()
