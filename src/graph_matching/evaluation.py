"""Evaluate models and solvers on frozen pairs and summarize accuracy.

All methods share the same frozen pairs and starting matrices. Tables include the
successful pairs and denominators, separately by graph family and size.
Validation selects checkpoints by the mean accuracy across family/size groups.
"""
from collections import defaultdict
import math
import time

import numpy as np
import pandas as pd
import torch

from .losses import log_sinkhorn
from .models.flows import FixedFlow
from .permutations import (
    adjacency_mismatches, is_permutation_matrix, round_scores, sinkhorn_permutation,
    verify_permutation,
)


def synchronize(device):
    device = torch.device(device)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def output_scores(output):
    """A custom model can return scores directly, or a dict containing 'scores'."""
    scores = output if torch.is_tensor(output) else output["scores"]
    if not torch.is_tensor(scores):
        raise TypeError("The model must return a score tensor or {'scores': tensor, ...}.")
    return scores


def _forward_with_path(model, A, B, T0, *, return_path):
    if getattr(model, "supports_optional_path", False):
        return model(A, B, T0, return_path=return_path)
    return model(A, B, T0)


def model_dtype(model):
    for value in list(model.parameters()) + list(model.buffers()):
        if value.is_floating_point():
            return value.dtype
    return torch.float32


def result_row(case, method, seed, permutation, seconds, parameters=0):
    """Score one predicted permutation of a pair.

    `correct` requires an exact match of A to the graph it relabels. A noisy pair keeps
    that graph in B_clean_raw, and its B_raw is the observed noisy graph. The other
    scores compare A with the observed graph: the mismatched vertex pairs, whether there
    are no more of them than for the planted relabeling P, the fraction of A's edges
    mapped onto edges, and, for asymmetric graphs, the fraction of vertices mapped as by P.
    """
    A, B = case["A_raw"], case["B_raw"]
    target = case["B_clean_raw"] if "B_clean_raw" in case else B
    planted = adjacency_mismatches(A, B, case["P"])
    mismatches = None if permutation is None else adjacency_mismatches(A, B, permutation)
    valid = is_permutation_matrix(permutation, len(A))
    if valid:
        order = np.asarray(permutation).argmax(axis=1)
        edges = np.triu(A, 1) == 1
        mapped = np.triu(B[np.ix_(order, order)], 1) == 1
        edge_correctness = np.count_nonzero(edges & mapped) / np.count_nonzero(edges)
        vertices = float(np.mean(order == case["P"].argmax(axis=1)))
    else:
        edge_correctness, vertices = 0.0, 0.0
    return dict(
        method=method, seed=seed, case_id=case["case_id"], graph_id=case["graph_id"],
        family=case["family"], n=case["n"], name=case["name"],
        correct=verify_permutation(A, target, permutation),
        mismatched_edges=mismatches,
        planted_mismatched_edges=planted,
        as_good_as_planted=valid and mismatches <= planted,
        edge_correctness=edge_correctness,
        # Several vertex maps are correct for a symmetric graph, so only asymmetric graphs count.
        node_accuracy=vertices if case["unique"] else math.nan,
        seconds=seconds, parameters=parameters,
    )


@torch.inference_mode()
def evaluate_model(model, cases, device, *, name="model", seed=0, batch_size=16,
                   loss_fn=None, loss_temperature=None, measure_matches=True):
    """Evaluate matches and optionally measure the objective on the same forward pass."""
    if (loss_fn is None) != (loss_temperature is None):
        raise ValueError("Supply both the loss function and its evaluation temperature.")
    if not measure_matches and loss_fn is None:
        raise ValueError("Loss-only evaluation requires a loss function.")
    if not cases or batch_size < 1:
        raise ValueError("Provide nonempty evaluation cases and a positive batch_size.")
    if len({case["case_id"] for case in cases}) != len(cases):
        raise ValueError("Evaluation case IDs must be distinct.")
    device = torch.device(device)
    groups = defaultdict(list)
    for case in cases:
        groups[case["n"]].append(case)
    training = model.training
    model.to(device).eval()
    dtype = model_dtype(model)
    parameters = sum(p.numel() for p in model.parameters())
    rows = []
    loss_sum = 0.0
    return_path = loss_fn is not None and getattr(loss_fn, "requires_path", True)
    try:
        for n, group in sorted(groups.items()):
            for start in range(0, len(group), batch_size):
                selected = group[start:start + batch_size]
                synchronize(device)
                started = time.perf_counter()
                A, B, T0 = (torch.as_tensor(np.stack([case[key] for case in selected]),
                                            dtype=dtype, device=device)
                             for key in ("A", "B", "T0"))
                output = _forward_with_path(model, A, B, T0, return_path=return_path)
                if loss_fn is not None:
                    batch = {"A": A, "B": B, "T0": T0}
                    for key in ("P", "unique"):
                        batch[key] = torch.as_tensor(
                            np.stack([case[key] for case in selected]), dtype=dtype, device=device
                        )
                    result = loss_fn(output, batch, loss_temperature)
                    loss = result[0] if isinstance(result, tuple) else result
                    if loss.ndim != 0:
                        raise ValueError(f"Expected a scalar evaluation loss at n={n}.")
                    loss_value = float(loss)
                    if not math.isfinite(loss_value):
                        raise FloatingPointError(f"Nonfinite evaluation loss at n={n}.")
                    # Weight the last, smaller batch by its pair count.
                    loss_sum += loss_value * len(selected)
                if not measure_matches:
                    continue
                scores = output_scores(output)
                if scores.shape != A.shape:
                    raise ValueError(f"Expected scores of shape {tuple(A.shape)}, got {tuple(scores.shape)}.")
                scores = scores.cpu().numpy()
                synchronize(device)
                model_seconds = (time.perf_counter() - started) / len(selected)
                for case, matrix in zip(selected, scores):
                    started = time.perf_counter()
                    permutation = round_scores(matrix) if np.isfinite(matrix).all() else None
                    row = result_row(case, name, seed, permutation, 0.0, parameters)
                    row["seconds"] = model_seconds + time.perf_counter() - started
                    row["timing"] = "batch_amortized"
                    row["finite_scores"] = bool(np.isfinite(matrix).all())
                    rows.append(row)
    finally:
        model.train(training)
    frame = pd.DataFrame(rows)
    if loss_fn is not None:
        frame.attrs["objective_loss"] = loss_sum / len(cases)
    return frame


def evaluate_solver(solver, cases, *, name, seed=0, inputs=("A_raw", "B_raw"), parameters=0,
                    timing="single_pair_cpu"):
    """Run a solver on one pair at a time and verify each returned permutation.

    Args:
        solver: Callable that receives the case fields named in `inputs` and returns a
            permutation matrix, or None when it finds no match.
        cases: Frozen evaluation pairs.
        name: Method name recorded in every row.
        seed: Seed recorded in every row: the model's training seed, or the reference
            checkpoints' seed for the nonlearned methods of a baseline comparison.
        inputs: Case fields passed to the solver, in order. The default passes the
            binary adjacency matrices; a learned solver can also take "T0".
        parameters: Number of trained parameters used by the solver.
        timing: Label recorded with the per-pair time.
    """
    rows = []
    for case in cases:
        started = time.perf_counter()
        permutation = solver(*(case[key] for key in inputs))
        row = result_row(case, name, seed, permutation, 0.0, parameters)
        row["seconds"] = time.perf_counter() - started
        row["timing"] = timing
        rows.append(row)
    return pd.DataFrame(rows)


def validation_score(rows):
    """Equal weight per nonempty graph-family/size cell, as in the GPU report."""
    if rows.empty:
        raise ValueError("Validation needs at least one graph pair.")
    return float(rows.groupby(["family", "n"])["correct"].mean().mean())


def result_tables(rows):
    """Include denominators; keep results for separate training seeds separate."""
    if rows.empty:
        raise ValueError("No results to summarize.")
    if rows.duplicated(["method", "seed", "case_id"]).any():
        raise ValueError("Duplicate method/seed/case rows would count a pair twice.")
    tables = {}
    for name, extra in (("overall", []), ("by_family", ["family"]),
                        ("by_size", ["n"]), ("by_family_size", ["family", "n"])):
        grouped = rows.groupby(["method", "seed", *extra], as_index=False).agg(
            correct=("correct", "sum"), pairs=("correct", "size"),
            mean_seconds=("seconds", "mean"), parameters=("parameters", "first"))
        grouped["percent"] = 100 * grouped["correct"] / grouped["pairs"]
        tables[name] = grouped
    tables["macro"] = tables["by_family_size"].groupby(["method", "seed"], as_index=False).agg(
        macro_percent=("percent", "mean"), family_size_cells=("percent", "size"))
    return tables


def select_fixed_flow(validation_cases, device, *, name, steps=30,
                      step_sizes=(0.25, 1.0, 4.0), penalties=(0.0,), batch_size=16):
    """Choose fixed-flow hyperparameters on validation cases only."""
    trials, best_model, best_score = [], None, -1.0
    for step_size in step_sizes:
        for penalty in penalties:
            model = FixedFlow(steps=steps, step_size=step_size, penalty=penalty).to(device)
            rows = evaluate_model(model, validation_cases, device, name=name, batch_size=batch_size)
            score = validation_score(rows)
            trials.append(dict(method=name, steps=steps, step_size=step_size,
                               penalty=penalty, validation_macro=score))
            if score > best_score:
                best_score, best_model = score, model
    if best_model is None:
        raise ValueError("Provide at least one step size and penalty to compare.")
    return best_model, pd.DataFrame(trials)


@torch.inference_mode()
def evaluate_model_with_recovery(model, cases, device, *, name, seed=0, batch_size=16,
                        recovery_method="hungarian", sinkhorn_temperature=0.1,
                        sinkhorn_iterations=50):
    """Evaluate frozen graph pairs with the requested recovery rule."""
    if recovery_method == "hungarian":
        rows = evaluate_model(model, cases, device, name=name, seed=seed, batch_size=batch_size)
        return rows.assign(recovery="hungarian")
    if recovery_method != "sinkhorn":
        raise ValueError(f"Unknown evaluation recovery: {recovery_method}")
    if not cases or int(batch_size) != batch_size or batch_size < 1:
        raise ValueError("Provide nonempty evaluation cases and a positive integer batch size.")
    if len({case["case_id"] for case in cases}) != len(cases):
        raise ValueError("Evaluation case IDs must be distinct.")
    device = torch.device(device)
    groups = defaultdict(list)
    for case in cases:
        groups[case["n"]].append(case)
    was_training = model.training
    model.to(device).eval()
    dtype = model_dtype(model)
    parameters = sum(p.numel() for p in model.parameters())
    rows = []
    try:
        for n, group in sorted(groups.items()):
            for start in range(0, len(group), batch_size):
                selected = group[start:start + batch_size]
                synchronize(device)
                started = time.perf_counter()
                A, B, T0 = (torch.as_tensor(np.stack([case[k] for case in selected]),
                                            dtype=dtype, device=device) for k in ("A", "B", "T0"))
                scores = output_scores(_forward_with_path(model, A, B, T0, return_path=False))
                if scores.shape != A.shape:
                    raise ValueError(f"Expected score shape {A.shape}, got {scores.shape}.")
                log_assignment = log_sinkhorn(scores, sinkhorn_temperature, sinkhorn_iterations)
                finite = (torch.isfinite(scores).all(dim=(-2, -1)) &
                          torch.isfinite(log_assignment).all(dim=(-2, -1))).cpu().numpy()
                assignments = log_assignment.cpu().numpy()
                synchronize(device)
                model_seconds = (time.perf_counter() - started) / len(selected)
                for case, matrix, is_finite in zip(selected, assignments, finite):
                    started = time.perf_counter()
                    permutation = sinkhorn_permutation(matrix) if is_finite else None
                    row = result_row(case, name, seed, permutation, 0.0, parameters)
                    row.update(seconds=model_seconds + time.perf_counter() - started,
                               timing="batch_amortized", finite_scores=bool(is_finite),
                               recovery="sinkhorn")
                    rows.append(row)
    finally:
        model.train(was_training)
    return pd.DataFrame(rows)
