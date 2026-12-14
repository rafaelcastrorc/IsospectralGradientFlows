"""Noisy copies of frozen pairs, several starting matrices per pair, and their summaries.

A noisy copy removes random edges of B and adds as many random nonedges, while A, P, T0
and the extra starting matrices stay frozen. A prediction is still correct only if it maps
A exactly onto the clean B, the graph that A relabels; `result_row` reads that graph from
B_clean_raw.
"""
from collections import defaultdict
import hashlib
import math

import numpy as np
import pandas as pd

from .evaluation import evaluate_model_with_recovery, result_tables
from ..models.flows import _positive_integer


def edge_swap_count(level, edges):
    """Number of edges removed from B, and nonedges added, at one noise level.

    Args:
        level: "clean"; "<k> swap" or "<k> swaps" for k swaps; or "<p>%" for p percent of
            B's edges, rounded and at least one.
        edges: Number of edges in B.
    """
    if level == "clean":
        return 0
    count, _, unit = level.partition(" ")
    if unit in {"swap", "swaps"} and count.isdigit() and int(count) > 0:
        return int(count)
    if level.endswith("%"):
        try:
            percent = float(level[:-1])
        except ValueError:
            percent = math.nan
        if math.isfinite(percent) and 0 < percent <= 100:
            return max(1, round(percent / 100 * edges))
    raise ValueError(f"Unknown noise level {level!r}. "
                     "Use 'clean', '<k> swaps', or '<p>%' with 0 < p <= 100.")


def make_noisy_cases(cases, level, draw, seed, spectral_radius):
    """Noisy copies of frozen pairs for one noise level and draw.

    Each copy removes random edges of B and adds as many random nonedges; a graph with
    fewer nonedges than swaps gets all of them. A, P, T0 and the pair's other fields are
    frozen, so every method sees the same noisy pairs. B_clean_raw keeps the graph that A
    relabels. A complete graph is left out at every level, because it has no nonedge to add
    and any relabeling matches it.

    The noisy B is divided by its spectral radius, as `normalize_adjacency` divides a graph.

    Args:
        cases: Frozen evaluation pairs from `make_evaluation_cases`.
        level: Noise level, as accepted by `edge_swap_count`.
        draw: Index of the independent noisy copy. The clean level has only draw 0.
        seed: Base seed. A copy depends only on this seed, the draw, the level, and the
            pair's case_id, so it does not change when other pairs are added or removed.
        spectral_radius: Function from a noisy binary adjacency matrix to its spectral
            radius, such as `FrozenNoiseInputs.spectral_radius`.
    """
    if level == "clean" and draw != 0:
        raise ValueError("The clean level has one copy, draw 0.")
    noisy_cases = []
    for case in cases:
        raw = case["B_raw"]
        rows, columns = np.triu_indices(len(raw), 1)
        present = raw[rows, columns] == 1
        edges, nonedges = np.flatnonzero(present), np.flatnonzero(~present)
        if len(nonedges) == 0:
            continue
        swaps = edge_swap_count(level, len(edges))
        digest = hashlib.sha256(f"{case['case_id']}|{level}".encode()).digest()
        rng = np.random.default_rng(
            np.random.SeedSequence([seed, draw, int.from_bytes(digest[:8], "little")]))
        removed = rng.choice(edges, size=min(swaps, len(edges)), replace=False)
        added = rng.choice(nonedges, size=min(swaps, len(nonedges)), replace=False)
        noisy = raw.copy()
        noisy[rows[removed], columns[removed]] = noisy[columns[removed], rows[removed]] = 0
        noisy[rows[added], columns[added]] = noisy[columns[added], rows[added]] = 1
        if swaps == 0:
            B = case["B"]
        else:
            radius = spectral_radius(noisy)
            if radius == 0:
                raise ValueError("Cannot normalize an edgeless graph by its spectral radius.")
            B = (noisy / radius).astype(np.float32)
        noisy_cases.append(dict(
            case, case_id=f"{case['case_id']}|{level}|{draw}", source_case_id=case["case_id"],
            B_raw=noisy, B=B,
            B_clean_raw=raw, removed_edges=len(removed), added_edges=len(added),
        ))
    return noisy_cases


def label_noisy_rows(rows, noisy, label, level, draw):
    """Add the case set, noise level, copy, and edge swaps of each pair to its result rows.

    Args:
        rows: Result rows of the noisy pairs.
        noisy: The noisy pairs from `make_noisy_cases`.
        label: Name of the case set, such as "frozen pairs" or "96 vertices".
        level: Noise level of the pairs.
        draw: Index of the noisy copy.
    """
    details = pd.DataFrame([
        {key: case[key] for key in ("case_id", "source_case_id", "removed_edges", "added_edges")}
        for case in noisy])
    return (rows.merge(details, on="case_id", validate="many_to_one")
            .assign(case_set=label, level=level, draw=draw))


def start_matrix(case, start):
    """Starting matrix number `start` for a pair: its frozen T0, then its "starts" sequence.

    A noisy copy keeps the starts of its frozen pair, as it keeps its T0, so noise levels
    are compared from the same starts. `NoiseInputs.case_sets` adds the "starts" sequence.
    """
    if start == 0:
        return case["T0"]
    if start > len(case["starts"]):
        raise ValueError(f"Pair {case['case_id']} has {len(case['starts']) + 1} starts, "
                         f"not {start + 1}.")
    return case["starts"][start - 1]


def evaluate_model_starts(model, cases, device, *, name, seed=0, starts=1, **settings):
    """Evaluate a model once from each of several starting matrices per pair.

    Returns the `evaluate_model_with_recovery` rows of every start, with a "start" column.
    Start 0 is the pair's frozen T0, so its rows are the model's ordinary results.

    Args:
        model: The model to evaluate.
        cases: Evaluation pairs.
        device: Device the model runs on.
        name: Method name recorded in every row.
        seed: Training seed of the model, recorded in every row.
        starts: Number of starting matrices per pair.
        settings: Recovery and batch settings for `evaluate_model_with_recovery`.
    """
    starts = _positive_integer(starts, "number of starts")
    return pd.concat([
        evaluate_model_with_recovery(
            model, [dict(case, T0=start_matrix(case, start)) for case in cases], device,
            name=name, seed=seed, **settings).assign(start=start)
        for start in range(starts)
    ], ignore_index=True)


def noise_tables(rows):
    """Summaries of a noise and larger-graph comparison, separately for every noise level.

    Each level gets the `result_tables` summaries with a "level" column. "quality" has the
    mean as_good_as_planted, edge_correctness and vertex_accuracy of each method, seed and
    level; "noise" has the pair count and the mean edges removed and added at each level.

    Args:
        rows: Per-pair result rows with the columns that `label_noisy_rows` adds.
    """
    tables = defaultdict(list)
    for level in dict.fromkeys(rows["level"]):
        for name, table in result_tables(rows[rows["level"] == level]).items():
            tables[name].append(table.assign(level=level))
    tables = {name: pd.concat(parts, ignore_index=True) for name, parts in tables.items()}
    tables["quality"] = rows.groupby(["method", "seed", "level"], as_index=False, sort=False).agg(
        pairs=("case_id", "size"), as_good_as_planted=("as_good_as_planted", "mean"),
        edge_correctness=("edge_correctness", "mean"), vertex_accuracy=("vertex_accuracy", "mean"))
    tables["noise"] = rows.drop_duplicates("case_id").groupby(
        "level", as_index=False, sort=False).agg(
        pairs=("case_id", "size"), removed_edges=("removed_edges", "mean"),
        added_edges=("added_edges", "mean"))
    return tables


def start_sensitivity_tables(rows, start_budgets):
    """Summaries of the starting-matrix benchmark for every model and noise level.

    "per_start" has the accuracy of each start, and "spread" the T0 accuracy and the mean,
    minimum, and maximum accuracy across starts. For each budget of k starts:
    "verified_stop" (clean pairs) tries starts in order and stops at the first that maps A
    exactly onto the observed B, which needs no ground truth; "fewest_mismatches" (every
    level) keeps the start with the fewest mismatched vertex pairs after running all k.
    Its "some_start_correct" column uses the planted relabeling, so it is a diagnostic of
    the selection, not a score.

    Args:
        rows: Result rows of every start, with "level" and "start" columns.
        start_budgets: Numbers of starts k to summarize.
    """
    keys = ["method", "seed", "level"]
    pair = keys + ["case_id"]
    # Order pairs by start while keeping the levels in the order they were run.
    level_rank = rows["level"].map({level: i for i, level in enumerate(dict.fromkeys(rows["level"]))})
    rows = rows.assign(level_rank=level_rank).sort_values(
        ["method", "seed", "level_rank", "case_id", "start"], kind="stable").drop(columns="level_rank")
    per_start = rows.groupby(keys + ["start"], as_index=False, sort=False).agg(
        pairs=("case_id", "size"), accuracy=("correct", "mean"))
    spread = per_start.groupby(keys, as_index=False, sort=False).agg(
        starts=("start", "size"), mean=("accuracy", "mean"),
        minimum=("accuracy", "min"), maximum=("accuracy", "max"))
    first = per_start[per_start["start"] == 0][keys + ["accuracy"]].rename(columns={"accuracy": "t0"})
    spread = spread.merge(first, on=keys, validate="one_to_one")
    verified_stop, fewest_mismatches = [], []
    for budget in sorted(start_budgets):
        within = rows[rows["start"] < budget]
        clean = within[within["level"] == "clean"]
        verified = clean["mismatched_edges"].eq(0)
        # Starts tried: every start up to and including the first verified one.
        tried = clean[verified.groupby([clean[key] for key in pair]).cumsum().sub(verified).eq(0)]
        stops = tried.groupby(pair, as_index=False, sort=False).agg(
            starts_used=("start", "size"), seconds=("seconds", "sum"))
        stops = stops.merge(verified.groupby([clean[key] for key in pair]).any().rename("solved")
                            .reset_index(), on=pair, validate="one_to_one")
        verified_stop.append(stops.groupby(keys, as_index=False, sort=False).agg(
            pairs=("case_id", "size"), solved=("solved", "mean"),
            mean_starts=("starts_used", "mean"), mean_seconds=("seconds", "mean")
        ).assign(budget=budget))
        mismatches = pd.to_numeric(within["mismatched_edges"]).fillna(np.inf)
        # The earliest start wins a tie.
        kept = within.loc[mismatches.groupby([within[key] for key in pair], sort=False).idxmin()]
        per_pair = within.groupby(pair, as_index=False, sort=False).agg(
            seconds=("seconds", "sum"), some_start_correct=("correct", "max"))
        kept = kept[pair + ["correct"]].merge(per_pair, on=pair, validate="one_to_one")
        fewest_mismatches.append(kept.groupby(keys, as_index=False, sort=False).agg(
            pairs=("case_id", "size"), accuracy=("correct", "mean"),
            mean_seconds=("seconds", "mean"), some_start_correct=("some_start_correct", "mean")
        ).assign(budget=budget))
    return dict(per_start=per_start, spread=spread,
                verified_stop=pd.concat(verified_stop, ignore_index=True),
                fewest_mismatches=pd.concat(fewest_mismatches, ignore_index=True))


def comparison_tables(rows, evaluation):
    """Summary tables of a comparison, from the report that produced it.

    Args:
        rows: Per-pair result rows of the comparison.
        evaluation: The comparison's evaluation context. Its "start_sensitivity" or
            "noise_benchmark" entry selects the starting-matrix or the noise and size summaries.
    """
    if "start_sensitivity" in evaluation:
        return start_sensitivity_tables(rows, evaluation["start_sensitivity"]["start_budgets"])
    return noise_tables(rows) if "noise_benchmark" in evaluation else result_tables(rows)
