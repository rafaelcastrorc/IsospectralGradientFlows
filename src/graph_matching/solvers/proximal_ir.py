"""Proximal individualization-refinement (PIR): a network-free matcher for noisy graph pairs.

A best-first search tree whose nodes individualize vertex pairs. At a node, each anchor
(i, j) adds k * 0.25 * rho to entry (i, i) of A and (j, j) of B, k the anchor's depth and rho
the spectral radius of A. The marked graphs are refined by the proximal coset step
U [K_eta o (U^T M V)] V^T with a Cauchy kernel K_eta over eigenvalue differences, alternated
with Sinkhorn under the anchors, eta from 0.2 to 0.02 and the temperature from 1 to 0.1. Every
iterate is rounded by the Hungarian algorithm. The roots start from the uniform matrix and
from spectral scores. Each candidate is cleaned by projected power iterations and
best-improvement pairwise swaps, and scored by the number of edges it maps onto edges.
The pivot of a node is its least decided row; the first level branches on 16 images and
deeper levels on 4, within 24 nodes. A candidate that maps A exactly onto B ends the search.

Isospectral pairs run first an exact search: individualization-refinement in which a child
survives only if the eigenspace features of the marked graphs still admit a zero-cost
assignment (the invariant of Klus and Sahai, `klus_sahai`), within 16,384
eigendecompositions; if it verifies no isomorphism, the noisy search follows.

Convention: r[i] = j maps vertex i of A to vertex j of B; agreement = sum A * B[r][:, r].
"""
import heapq

import numpy as np
from scipy.optimize import linear_sum_assignment

from ..data.permutations import permutation_matrix
from .klus_sahai import assignment_cost, spectral_features


def hungarian(S):
    rows, cols = linear_sum_assignment(S, maximize=True)
    r = np.empty(len(S), dtype=np.int64)
    r[rows] = cols
    return r


def agreement(A, B, r):
    return float((A * B[np.ix_(r, r)]).sum())


class Pair:
    def __init__(self, A, B, anchors=(), marker=0.25):
        self.A = np.asarray(A, dtype=np.float64)
        self.B = np.asarray(B, dtype=np.float64)
        self.n = len(A)
        rho = max(np.abs(np.linalg.eigvalsh(self.A)).max(), 1e-9)
        Am, Bm = self.A.copy(), self.B.copy()
        # Spectral individualization: the k-th anchor (i, j) marks both diagonals equally.
        for k, (i, j) in enumerate(anchors, start=1):
            Am[i, i] += k * marker * rho
            Bm[j, j] += k * marker * rho
        la, U = np.linalg.eigh(Am)
        mb, V = np.linalg.eigh(Bm)
        scale = max(np.abs(la).max(), np.abs(mb).max(), 1e-9)
        self.lam, self.U, self.mu, self.V = la / scale, U, mb / scale, V
        # Spectral discrepancy: by Weyl, edge noise moves sorted eigenvalues by at most this.
        self.gap = float(np.abs(np.sort(self.lam) - np.sort(self.mu)).max())
        self.edges_A = self.A.sum() / 2
        self.cache = {}

    def kernel(self, eta):
        if eta not in self.cache:
            d = self.lam[:, None] - self.mu[None, :]
            self.cache[eta] = eta ** 2 / (d ** 2 + eta ** 2)
        return self.cache[eta]

    def prox(self, M, eta):
        return self.U @ (self.kernel(eta) * (self.U.T @ M @ self.V)) @ self.V.T


def sinkhorn(X, tau, anchors=(), iters=40):
    Z = X / (X.std() + 1e-12) / tau
    Z = Z - Z.max(axis=1, keepdims=True)
    P = np.exp(Z)
    for i, j in anchors:
        P[i, :] = 0; P[:, j] = 0; P[i, j] = 1
    for _ in range(iters):
        P /= P.sum(axis=1, keepdims=True) + 1e-300
        P /= P.sum(axis=0, keepdims=True) + 1e-300
    return P


ETAS = tuple(np.geomspace(0.2, 0.02, 8))
TAUS = tuple(np.geomspace(1.0, 0.1, 8))


EXACT_ETAS = tuple(np.geomspace(1e-3, 1e-6, 8))


def refine(base, anchors=(), M=None, exact=False):
    """Anchored proximal-Sinkhorn iteration. Returns the Hungarian roundings along the path."""
    pair = Pair(base.A, base.B, anchors) if anchors else base
    n = pair.n
    etas = EXACT_ETAS if exact else ETAS
    if M is None:
        M = np.full((n, n), 1.0 / n)
    for i, j in anchors:
        M[i, :] = 0; M[:, j] = 0; M[i, j] = 1
    rounded = []
    for eta, tau in zip(etas, TAUS):
        X = pair.prox(M, eta)
        for i, j in anchors:
            X[i, :] = X.min(); X[:, j] = X.min(); X[i, j] = X.max() + 1
        rounded.append(hungarian(X))
        M = sinkhorn(X, tau, anchors)
    rounded.append(hungarian(M))
    return rounded, M


def spectral_start(pair):
    """Ungated spectral scores: sum over eigenvalue-matched pairs of |u_i||v_j| products."""
    K = pair.kernel(0.02)
    S = np.abs(pair.U) @ K @ np.abs(pair.V).T
    return S / S.sum(axis=1, keepdims=True)


def swap_search(A, B, r, max_swaps=None):
    """Best-improvement pairwise swaps with O(n^2) incremental updates of M = A C."""
    n = len(r)
    r = r.copy()
    C = B[np.ix_(r, r)]
    M = A @ C
    max_swaps = max_swaps or 4 * n
    for _ in range(max_swaps):
        d = np.diag(M)
        gain = M + M.T - d[:, None] - d[None, :] + 2 * A * C
        np.fill_diagonal(gain, -np.inf)
        flat = int(np.argmax(gain))
        i, k = divmod(flat, n)
        if gain[i, k] <= 1e-9:
            break
        # C' = Q C Q swaps rows and columns i, k; A C' = (A Q C) Q.
        r[i], r[k] = r[k], r[i]
        diff_rows = C[i, :] - C[k, :]
        M = M + np.outer(A[:, k] - A[:, i], diff_rows)          # A Q C
        C[[i, k], :] = C[[k, i], :]
        C[:, [i, k]] = C[:, [k, i]]
        M[:, [i, k]] = M[:, [k, i]]
    return r


def power_cleanup(A, B, r, iters=30):
    """Projected power iterations: rematch by aligned neighbor pairs while agreement rises."""
    best, best_a = r, agreement(A, B, r)
    for _ in range(iters):
        P = np.zeros_like(A); P[np.arange(len(best)), best] = 1
        W = A @ P @ B
        cand = hungarian(W + 1e-6 * P)
        a = agreement(A, B, cand)
        if a <= best_a:
            break
        best, best_a = cand, a
    return best


def clean(A, B, r):
    a = agreement(A, B, r)
    while True:
        r2 = swap_search(A, B, power_cleanup(A, B, r))
        a2 = agreement(A, B, r2)
        if a2 <= a:
            return r
        r, a = r2, a2


class Search:
    def __init__(self, A, B, budget=24, branching=4, extra_roots=(), first_width=None, exact_factor=8):
        self.pair = Pair(A, B)
        self.A, self.B = self.pair.A, self.pair.B
        self.budget, self.branching = budget, branching
        self.best, self.best_a = None, -1.0
        self.extra_roots = list(extra_roots)
        self.first_width = first_width
        self.nodes = 0
        self.seen = set()
        # Isospectral pair: the noise-free limit applies, so refine with the exact kernel and
        # search deeper; a verified isomorphism ends the search.
        self.exact = self.pair.gap < 1e-8 and self.A.sum() == self.B.sum()
        self.exact_limit = 2048 * exact_factor

    def offer(self, r):
        key = r.tobytes()
        if key in self.seen:
            self.last_a = -1.0
            return False
        self.seen.add(key)
        r = clean(self.A, self.B, r)
        a = agreement(self.A, self.B, r)
        self.last_a = a
        if a > self.best_a:
            self.best, self.best_a = r, a
        return a >= self.pair.edges_A * 2 - 1e-9 and self.A.sum() == self.B.sum()  # isomorphism

    def node(self, anchors, M0=None):
        self.nodes += 1
        rounded, M = refine(self.pair, anchors, None if M0 is None else M0.copy(), self.exact)
        cands = sorted(rounded, key=lambda r: -agreement(self.A, self.B, r))[:3]
        self.last_score = -1.0
        for r in cands:
            if self.offer(r):
                return True, M
            self.last_score = max(self.last_score, self.last_a)
        return False, M

    def exact_search(self, anchors, M, limit):
        """Zero-noise limit: individualization-refinement in which a child survives only if
        the eigenspace features of the marked graphs still admit a zero-cost assignment
        (the invariant of Klus and Sahai), with children ordered by the proximal matrix."""
        n = len(self.A)
        depth = len(anchors)
        Am, Bm = self.A.copy(), self.B.copy()
        for k, (i, j) in enumerate(anchors, start=1):
            Am[i, i] += k; Bm[j, j] += k
        fixed = {i for i, _ in anchors}
        used = {j for _, j in anchors}
        P = M / M.sum(axis=1, keepdims=True)
        ent = -(P * np.log(P + 1e-300)).sum(axis=1)
        ent[list(fixed)] = -np.inf
        i = int(np.argmax(ent))
        Am[i, i] += depth + 1
        fa = spectral_features(Am)
        deg_a, deg_b = self.A.sum(axis=1), self.B.sum(axis=1)
        for j in [j for j in np.argsort(-M[i]) if j not in used and deg_b[j] == deg_a[i]]:
            if self.eig_calls >= limit:
                return False
            self.eig_calls += 1
            Bc = Bm.copy(); Bc[j, j] += depth + 1
            cost, _ = assignment_cost(fa, spectral_features(Bc))
            if cost is None:
                continue
            rows, perm = linear_sum_assignment(cost)
            r = np.empty(n, dtype=np.int64); r[rows] = perm
            if np.array_equal(self.A, self.B[np.ix_(r, r)]):
                self.best, self.best_a = r, float(self.A.sum())
                return True
            if cost[rows, perm].sum() >= 1e-6:
                continue
            child = anchors + ((i, int(j)),)
            Mc = M.copy(); Mc[i, :] = 0; Mc[:, j] = 0; Mc[i, j] = 1
            Mc = Mc + 1e-3 * (1.0 / n)
            if self.exact_search(child, Mc, limit):
                return True
        return False

    def run(self):
        self.eig_calls = 0
        for r in self.extra_roots:
            if self.offer(np.asarray(r)):
                return self.best
        done, M = self.node(())
        if done:
            return self.best
        done, Ms = self.node((), spectral_start(self.pair))
        if done:
            return self.best
        if self.exact:
            if self.exact_search((), M + Ms, limit=self.exact_limit):
                return self.best
        frontier = [(0.0, 0, (), M + Ms)]
        tick = 1
        while frontier and self.nodes < self.budget:
            _, _, anchors, M = heapq.heappop(frontier)
            fixed = {i for i, _ in anchors}
            used = {j for _, j in anchors}
            # Individualize the vertex whose row is least decided, among the high-degree ones.
            P = M / M.sum(axis=1, keepdims=True)
            ent = -(P * np.log(P + 1e-300)).sum(axis=1)
            deg = self.A.sum(axis=1)
            score = ent + 1e-3 * deg
            score[list(fixed)] = -np.inf
            i = int(np.argmax(score))
            width = self.branching if anchors or not self.first_width else self.first_width
            deg_b = self.B.sum(axis=1)
            rank = M[i] - 10.0 * np.abs(deg_b - deg[i]) / max(deg[i], 1)
            order = [j for j in np.argsort(-rank) if j not in used][:width]
            children = []
            for j in order:
                if self.nodes >= self.budget:
                    break
                child = anchors + ((i, int(j)),)
                done, Mc = self.node(child)
                if done:
                    return self.best
                heapq.heappush(frontier, (-self.last_score, tick, child, Mc))
                tick += 1
        return self.best


def pir_match(A, B, budget=24, first_width=16):
    """PIR's permutation matrix for binary adjacency matrices A and B (the settings selected on
    the reference validation pairs)."""
    return permutation_matrix(Search(A, B, budget=budget, first_width=first_width).run())
