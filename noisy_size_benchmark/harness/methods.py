"""Matching methods: trained models, fixed flow, spectral matching, FAQ and nauty."""
import hashlib
import inspect
import time
from collections import defaultdict

import numpy as np
import torch
from scipy.optimize import quadratic_assignment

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


def faq(A, B):
    """scipy FAQ, one run from the barycenter, maximizing edge overlap."""
    result = quadratic_assignment(A, B, method="faq", options=dict(maximize=True, P0="barycenter"))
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
