"""Evaluate models and solvers on frozen pairs and summarize accuracy.

All methods share the same frozen pairs and starting matrices; `evaluate_model_starts`
in `noise_benchmark` adds further starts. Tables include the
successful pairs and denominators, separately by graph family and size.
Validation selects checkpoints by the mean accuracy across family/size groups.

A `DecodingModel` recovers its own permutations, in training validation and in every
comparison; Hungarian and Sinkhorn recovery apply to the other models.
"""
from collections import defaultdict
from functools import partial
from contextlib import contextmanager
import math
import time

import numpy as np
import pandas as pd
import torch

from ..training.losses import log_sinkhorn
from ..models.decoding import DecodingModel
from ..models.flows import FixedFlow
from ..data.permutations import (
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


def result_row(case, method, seed, permutation, parameters=0):
    """Score one predicted permutation of a pair; the caller adds the time it took.

    `correct` requires an exact match of A to the graph it relabels. A noisy pair keeps
    that graph in B_clean_raw, and its B_raw is the observed noisy graph. The other
    scores compare A with the observed graph: the mismatched vertex pairs, whether there
    are no more of them than for the planted relabeling P, the fraction of A's edges
    mapped onto edges, and, for asymmetric graphs, the fraction of vertices mapped as by P.

    Args:
        case: Pair with A_raw, B_raw, P and unique, and B_clean_raw for a noisy copy.
        method: Method name recorded in the row.
        seed: Seed recorded in the row.
        permutation: Predicted permutation matrix, or None when the method found none.
        parameters: Number of trained parameters of the method.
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
        vertex_accuracy=vertices if case["unique"] else math.nan,
        parameters=parameters,
    )


@contextmanager
def _evaluation_mode(model, device):
    """Move the model to the device in evaluation mode, and restore its mode afterwards."""
    training = model.training
    model.to(device).eval()
    try:
        yield
    finally:
        model.train(training)


def _batches(cases, batch_size):
    """Batches of at most batch_size pairs of one size, from the smallest size up."""
    if not cases or int(batch_size) != batch_size or batch_size < 1:
        raise ValueError("Provide nonempty evaluation cases and a positive integer batch size.")
    if len({case["case_id"] for case in cases}) != len(cases):
        raise ValueError("Evaluation case IDs must be distinct.")
    groups = defaultdict(list)
    for case in cases:
        groups[case["n"]].append(case)
    for _, group in sorted(groups.items()):
        for start in range(0, len(group), int(batch_size)):
            yield group[start:start + int(batch_size)]


def _batch_rows(selected, matrices, finite, recover, model_seconds, *, method, seed, parameters):
    """Result rows of one batch: recover each finite output and time the recovery.

    Args:
        selected: The pairs of the batch.
        matrices: The model's output for each pair: a NumPy matrix, or for a model with
            `DecodingModel` a dict of NumPy arrays.
        finite: Whether each output is finite enough to recover; otherwise the pair gets
            no permutation.
        recover: Function from (pair, output) to a permutation matrix.
        model_seconds: The batch's model time per pair, added to each pair's recovery time.
        method: Method name recorded in every row.
        seed: Training seed recorded in every row.
        parameters: Number of trained parameters of the model.
    """
    rows = []
    for case, matrix, is_finite in zip(selected, matrices, finite):
        started = time.perf_counter()
        permutation = recover(case, matrix) if is_finite else None
        row = result_row(case, method, seed, permutation, parameters)
        row.update(seconds=model_seconds + time.perf_counter() - started,
                   timing="batch_amortized", finite_scores=bool(is_finite))
        rows.append(row)
    return rows


def _stack(selected, keys, dtype, device):
    """Batched tensors of the named fields of the selected pairs."""
    return tuple(torch.as_tensor(np.stack([case[key] for case in selected]), dtype=dtype, device=device)
                 for key in keys)


@torch.inference_mode()
def evaluate_model(model, cases, device, *, name="model", seed=0, batch_size=16,
                   loss_fn=None, loss_temperature=None, measure_matches=True):
    """Evaluate matches and optionally measure the objective on the same forward pass.

    Pairs run in batches of one graph size; each pair's time is its share of the batch's
    model time plus its own Hungarian rounding, or its own `decode` for a `DecodingModel`.

    Args:
        model: Model returning scores, or a dict with "scores".
        cases: Frozen evaluation pairs with distinct case IDs.
        device: Evaluation device.
        name: Method name recorded in every row.
        seed: Training seed recorded in every row.
        batch_size: Largest number of pairs per forward pass.
        loss_fn: Training objective to measure on the same forward passes, or None.
        loss_temperature: Temperature passed to loss_fn; required with it.
        measure_matches: False measures only the objective and returns no rows.

    Returns:
        The result rows; with loss_fn, attrs["objective_loss"] holds the mean loss per pair.
    """
    if (loss_fn is None) != (loss_temperature is None):
        raise ValueError("Supply both the loss function and its evaluation temperature.")
    if not measure_matches and loss_fn is None:
        raise ValueError("Loss-only evaluation requires a loss function.")
    device = torch.device(device)
    dtype = model_dtype(model)
    parameters = sum(p.numel() for p in model.parameters())
    rows = []
    loss_sum = 0.0
    return_path = loss_fn is not None and getattr(loss_fn, "requires_path", True)
    decoding = isinstance(model, DecodingModel)
    recover = model.decode if decoding else lambda case, scores: round_scores(scores)
    with _evaluation_mode(model, device):
        for selected in _batches(cases, batch_size):
            n = selected[0]["n"]
            synchronize(device)
            started = time.perf_counter()
            A, B, T0 = _stack(selected, ("A", "B", "T0"), dtype, device)
            output = _forward_with_path(model, A, B, T0, return_path=return_path)
            if loss_fn is not None:
                P, unique = _stack(selected, ("P", "unique"), dtype, device)
                result = loss_fn(output, {"A": A, "B": B, "T0": T0, "P": P, "unique": unique},
                                 loss_temperature)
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
            if not decoding:
                matrices = scores.cpu().numpy()
                finite = np.isfinite(matrices).all(axis=(-2, -1))
            else:
                arrays = {key: value.cpu().numpy() for key, value in output.items()}
                matrices = [{key: value[k] for key, value in arrays.items()}
                            for k in range(len(selected))]
                # The decoder skips a nonfinite matrix and uses the model's others.
                finite = [any(np.isfinite(value).all() for value in matrix.values())
                          for matrix in matrices]
            synchronize(device)
            model_seconds = (time.perf_counter() - started) / len(selected)
            rows += _batch_rows(selected, matrices, finite, recover, model_seconds,
                                method=name, seed=seed, parameters=parameters)
    frame = pd.DataFrame(rows)
    if loss_fn is not None:
        frame.attrs["objective_loss"] = loss_sum / len(cases)
    return frame


def _timed_solve(solver, arguments, name):
    """The solver's permutation for one pair and the seconds it took.

    The first pair a process solves with a method is solved once untimed before it is timed,
    so one-time costs, such as importing the solver's library, are not counted in its seconds.
    """
    if name not in _timed_solve.methods_run:
        solver(*arguments)
        _timed_solve.methods_run.add(name)
    started = time.perf_counter()
    permutation = solver(*arguments)
    return permutation, time.perf_counter() - started


# Methods this process has already run once.
_timed_solve.methods_run = set()


def evaluate_solver(solver, cases, *, name, seed=0, inputs=("A_raw", "B_raw"), parameters=0,
                    timing="single_pair_cpu", processes=1):
    """Run a solver on each pair and verify each returned permutation.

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
        timing: Where the per-pair time was measured, recorded in every row, such as
            "single_pair_cpu". With several processes, the number of worker processes
            is added, as in "single_pair_cpu_14_workers".
        processes: Number of worker processes that solve pairs at the same time, as
            joblib's n_jobs: -1 uses every CPU the machine or container allows. Each
            worker solves one pair at a time with one BLAS thread, and a pair's seconds
            are measured in its worker while the other workers run. A solver must be
            picklable to run in workers.
    """
    arguments = [tuple(case[key] for key in inputs) for case in cases]
    if processes == 1:
        solved = [_timed_solve(solver, pair, name) for pair in arguments]
    else:
        # Imported here, like igraph for Bliss, so the method code's fingerprint reaches no
        # joblib object.
        from joblib import Parallel, delayed, effective_n_jobs, parallel_config
        # One BLAS thread per worker, even where the environment sets more for one process.
        with parallel_config(backend="loky", inner_max_num_threads=1):
            solved = Parallel(n_jobs=processes)(delayed(_timed_solve)(solver, pair, name)
                                                for pair in arguments)
        timing = f"{timing}_{effective_n_jobs(processes)}_workers"
    return pd.DataFrame([
        dict(result_row(case, name, seed, permutation, parameters), seconds=seconds, timing=timing)
        for case, (permutation, seconds) in zip(cases, solved, strict=True)])


def validation_score(rows):
    """Mean accuracy over the nonempty (graph family, size) groups, each weighted equally."""
    if rows.empty:
        raise ValueError("Validation needs at least one graph pair.")
    return float(rows.groupby(["family", "n"])["correct"].mean().mean())


def result_tables(rows):
    """Summaries of per-pair rows for each method and seed.

    "overall", "by_family", "by_size" and "by_family_size" give the correct pairs, the
    pairs, the percent correct, the mean time per pair and the parameter count; "macro"
    gives macro_percent, the mean percent over (graph family, size) groups (100 times the
    validation score), and family_size_cells, the number of groups.
    """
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
    """Choose fixed-flow hyperparameters on validation cases only.

    Args:
        validation_cases: Frozen validation pairs.
        device: Evaluation device.
        name: Method name of the fixed flow.
        steps: Flow steps of every candidate.
        step_sizes: Cayley step sizes to try.
        penalties: Weights of the flow's penalty term to try.
        batch_size: Largest number of pairs per forward pass.

    Returns:
        The flow with the best validation score, and a table of every candidate's score.
    """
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


def select_solver_setting(solve, validation_cases, *, name, keyword, values, processes=-1):
    """Choose one setting of a nonlearned solver on validation cases only.

    Args:
        solve: Function from the binary adjacency matrices (A, B) and the setting, passed
            as `keyword`, to a permutation matrix.
        validation_cases: Frozen validation pairs.
        name: Method name recorded in the rows.
        keyword: Name of the setting's argument of `solve`.
        values: Values to try, in order; the first of equally good values is kept.
        processes: Worker processes of `evaluate_solver`.

    Returns:
        The value with the best validation score, and a table of every value's score.
    """
    trials, best_value, best_score = [], None, -1.0
    for value in values:
        rows = evaluate_solver(partial(solve, **{keyword: value}), validation_cases, name=name,
                               processes=processes)
        score = validation_score(rows)
        trials.append({"method": name, keyword: value, "validation_macro": score})
        if score > best_score:
            best_score, best_value = score, value
    if best_value is None:
        raise ValueError("Provide at least one value to compare.")
    return best_value, pd.DataFrame(trials)


@torch.inference_mode()
def evaluate_model_with_recovery(model, cases, device, *, name, seed=0, batch_size=16,
                                 recovery_method="hungarian", sinkhorn_temperature=0.1,
                                 sinkhorn_iterations=50):
    """Evaluate frozen graph pairs with the requested recovery rule.

    A `DecodingModel` recovers its own permutations; its rows record its
    `recovery_label`, and the recovery settings do not apply.

    Args:
        model: Model returning scores, or a dict with "scores".
        cases: Frozen evaluation pairs with distinct case IDs.
        device: Evaluation device.
        name: Method name recorded in every row.
        seed: Training seed recorded in every row.
        batch_size: Largest number of pairs per forward pass.
        recovery_method: "hungarian" rounds the scores; "sinkhorn" rounds the Sinkhorn
            assignment of the scores.
        sinkhorn_temperature: Temperature of the Sinkhorn assignment.
        sinkhorn_iterations: Normalization rounds of the Sinkhorn assignment.
    """
    if isinstance(model, DecodingModel):
        rows = evaluate_model(model, cases, device, name=name, seed=seed, batch_size=batch_size)
        return rows.assign(recovery=model.recovery_label)
    if recovery_method == "hungarian":
        rows = evaluate_model(model, cases, device, name=name, seed=seed, batch_size=batch_size)
        return rows.assign(recovery="hungarian")
    if recovery_method != "sinkhorn":
        raise ValueError(f"Unknown evaluation recovery: {recovery_method}")
    device = torch.device(device)
    dtype = model_dtype(model)
    parameters = sum(p.numel() for p in model.parameters())
    rows = []
    with _evaluation_mode(model, device):
        for selected in _batches(cases, batch_size):
            synchronize(device)
            started = time.perf_counter()
            A, B, T0 = _stack(selected, ("A", "B", "T0"), dtype, device)
            scores = output_scores(_forward_with_path(model, A, B, T0, return_path=False))
            if scores.shape != A.shape:
                raise ValueError(f"Expected scores of shape {tuple(A.shape)}, got {tuple(scores.shape)}.")
            log_assignment = log_sinkhorn(scores, sinkhorn_temperature, sinkhorn_iterations)
            finite = (torch.isfinite(scores).all(dim=(-2, -1)) &
                      torch.isfinite(log_assignment).all(dim=(-2, -1))).cpu().numpy()
            assignments = log_assignment.cpu().numpy()
            synchronize(device)
            model_seconds = (time.perf_counter() - started) / len(selected)
            rows += _batch_rows(selected, assignments, finite,
                                lambda case, assignment: sinkhorn_permutation(assignment),
                                model_seconds, method=name, seed=seed, parameters=parameters)
    return pd.DataFrame(rows).assign(recovery="sinkhorn")
