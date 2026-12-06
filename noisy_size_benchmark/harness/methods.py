"""Matching methods: trained models, fixed flow, spectral matching, FAQ and nauty."""
import hashlib
import inspect
import time
from collections import defaultdict

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment, quadratic_assignment
from scipy.spatial.distance import cdist

import template

CHECK = """    if not np.allclose(values_a, values_b, rtol=tolerance, atol=tolerance):
        return None
"""


def spectral_without_eigenvalue_check(ns):
    """Template spectral_match with the equal-eigenvalue test removed."""
    source = inspect.getsource(ns["spectral_match"])
    if CHECK not in source:
        raise RuntimeError("spectral_match source changed; update CHECK.")
    scope = dict(ns)
    exec(source.replace(CHECK, ""), scope)
    return scope["spectral_match"]


def faq(A, B, P0="barycenter"):
    """scipy FAQ, one run from P0, maximizing edge overlap."""
    result = quadratic_assignment(A, B, method="faq", options=dict(maximize=True, P0=P0))
    return np.eye(len(A), dtype=np.float32)[result.col_ind]


def faq_restarts(A, B, restarts=10):
    """scipy FAQ from the barycenter and restarts - 1 random starts; keep the fewest mismatched pairs."""
    seed = int.from_bytes(hashlib.sha256(np.ascontiguousarray(A).tobytes() + np.ascontiguousarray(B).tobytes()).digest()[:8], "little")
    rng = np.random.default_rng(seed)
    best, best_mismatches = None, None
    for k in range(restarts):
        start = "barycenter" if k == 0 else "randomized"
        result = quadratic_assignment(A, B, method="faq", options=dict(maximize=True, P0=start, rng=rng))
        P = np.eye(len(A), dtype=np.float32)[result.col_ind]
        mismatches = int(np.count_nonzero(np.triu(A != P @ B @ P.T, 1)))
        if best is None or mismatches < best_mismatches:
            best, best_mismatches = P, mismatches
    return best


def grampa_scores(A, B, eta=0.03):
    """GRAMPA similarity (Fan, Mao, Wu and Xu, 2020): sum_ij w(l_i, m_j) u_i u_i^T J v_j v_j^T.

    Eigenvalues are divided by the spectral radius; w(l, m) = 1 / ((l - m)^2 + eta^2). eta was chosen on validation
    with check_grampa_eta.py.
    """
    values_a, U = np.linalg.eigh(np.asarray(A, dtype=np.float64))
    values_b, V = np.linalg.eigh(np.asarray(B, dtype=np.float64))
    values_a, values_b = values_a / np.abs(values_a).max(), values_b / np.abs(values_b).max()
    weights = 1 / ((values_a[:, None] - values_b[None]) ** 2 + eta ** 2)
    return U @ (weights * np.outer(U.sum(0), V.sum(0))) @ V.T


def grampa(A, B, eta=0.03):
    """GRAMPA similarity rounded by the Hungarian algorithm."""
    return np.eye(len(A), dtype=np.float32)[linear_sum_assignment(grampa_scores(A, B, eta), maximize=True)[1]]


def degree_profiles(A):
    """Cumulative distribution of the out-degrees (degree - 1) of each vertex's neighbors, over 0, ..., n - 1."""
    A = np.asarray(A) > 0
    n, out = len(A), A.sum(1) - 1
    counts = np.zeros((n, n))
    for i in range(n):
        counts[i] = np.bincount(out[A[i]], minlength=n)[:n] if A[i].any() else np.eye(n)[0]  # no neighbors: mass at 0
    return np.cumsum(counts / counts.sum(1, keepdims=True), axis=1)


def degree_profile(A, B):
    """Degree profile matching (Ding, Ma, Wu and Xu, 2021): Hungarian on the Wasserstein-1 distance between the
    neighbor out-degree distributions of each pair of vertices. The clean-up stage of the paper is not included."""
    distances = cdist(degree_profiles(A), degree_profiles(B), "cityblock")
    return np.eye(len(A), dtype=np.float32)[linear_sum_assignment(distances)[1]]


def faq_start(scores, ns, temperature=2.0, mix=0.5):
    """Doubly stochastic FAQ start: Sinkhorn of the scores, averaged with the barycenter with weight mix."""
    P = ns["log_sinkhorn"](torch.as_tensor(scores, dtype=torch.float64), temperature).exp().numpy()
    # Sinkhorn may stop early; a rank-one correction makes all row and column sums exactly 1.
    P = P / np.maximum(P.sum(1, keepdims=True), 1)
    P = P / np.maximum(P.sum(0, keepdims=True), 1)
    rows, columns = np.maximum(1 - P.sum(1), 0), np.maximum(1 - P.sum(0), 0)
    if rows.sum() > 1e-12:
        P = P + np.outer(rows, columns) / rows.sum()
    return (1 - mix) * P + mix / len(P)


class FAQRefinement(torch.nn.Module):
    """One FAQ run on the unweighted graphs, started from the scores of a model."""

    def __init__(self, model, ns, **start):
        super().__init__()
        self.model, self.ns, self.start = model, ns, start

    def forward(self, A, B, T0):
        scores = self.ns["output_scores"](self.model(A, B, T0)).cpu().numpy()
        graphs_a, graphs_b = ((X > 0).cpu().numpy().astype(np.float32) for X in (A, B))
        refined = [faq(a, b, faq_start(s, self.ns, **self.start)) if np.isfinite(s).all() else np.full_like(s, np.nan)
                   for a, b, s in zip(graphs_a, graphs_b, scores)]
        return torch.as_tensor(np.stack(refined))


def spectral_scores(ns):
    """Spectral matching matrix before rounding, with the model interface; no trained weights."""
    def scores(A, B, T0):
        return torch.as_tensor(np.stack([ns["spectral_seed"](a, b) for a, b in zip(A.cpu().numpy(), B.cpu().numpy())]))
    return scores


def build(ns, device="cpu"):
    """Return {name: (kind, callable)}; kind is 'model' or 'solver'."""
    models = template.load_models(ns, device)
    brockett = ns["FixedFlow"](steps=30, step_size=0.25, penalty=0.0).to(device).eval()
    return {
        "learned flow + recovery": ("model", models["learned flow + recovery"]),
        "recovery only": ("model", models["recovery only"]),
        "spectral score model": ("model", models["spectral score model"]),
        "Brockett flow": ("model", brockett),
        "spectral matching": ("solver", spectral_without_eigenvalue_check(ns)),
        "FAQ": ("solver", faq),
        "FAQ, 10 starts": ("solver", faq_restarts),
        "nauty": ("solver", ns["nauty_match"]),
        "GRAMPA": ("solver", grampa),
        "degree profile": ("solver", degree_profile),
        "learned flow + recovery + FAQ": ("model", FAQRefinement(models["learned flow + recovery"], ns)),
        "recovery only + FAQ": ("model", FAQRefinement(models["recovery only"], ns)),
        "spectral score model + FAQ": ("model", FAQRefinement(models["spectral score model"], ns)),
        "spectral matching + FAQ": ("model", FAQRefinement(spectral_scores(ns), ns)),
    }


@torch.inference_mode()
def run_model(model, cases, ns, device="cpu", batch_size=16):
    """Predicted permutation and batch-amortized seconds for each case, in input order."""
    out = [None] * len(cases)
    groups = defaultdict(list)
    for index, case in enumerate(cases):
        groups[case["n"]].append(index)
    dtype = ns["model_dtype"](model)
    for _, indices in sorted(groups.items()):
        for start in range(0, len(indices), batch_size):
            chosen = indices[start:start + batch_size]
            started = time.perf_counter()
            A, B, T0 = (torch.as_tensor(np.stack([cases[i][key] for i in chosen]), dtype=dtype, device=device)
                        for key in ("A", "B", "T0"))
            scores = ns["output_scores"](model(A, B, T0)).cpu().numpy()
            seconds = (time.perf_counter() - started) / len(chosen)
            for i, matrix in zip(chosen, scores):
                t = time.perf_counter()
                P_hat = ns["round_scores"](matrix) if np.isfinite(matrix).all() else None
                out[i] = (P_hat, seconds + time.perf_counter() - t)
    return out


def run_solver(solver, cases):
    out = []
    for case in cases:
        started = time.perf_counter()
        P_hat = solver(case["A_raw"], case["B_raw"])
        out.append((P_hat, time.perf_counter() - started))
    return out
