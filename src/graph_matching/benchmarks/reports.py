"""Notebook tables for comparisons on one evaluation split."""
from html import escape
import json

from IPython.display import HTML, Markdown, display
import numpy as np
import pandas as pd

from .benchmark_results import is_stored_results, read_results, results_folder
from .evaluation import result_tables
from .methods import (
    FIXED_FLOWS, METHOD_NAMES, NONLEARNED_METHODS, PAIR_FITTED_MODELS, REFERENCE_MODELS,
    REFERENCE_VARIANTS, TRIAL_NAMES,
)
from .noise_benchmark import noise_tables, start_sensitivity_tables


FAMILY_NAMES = {
    "random": "Erdős–Rényi",
    "sbm": "Stochastic block model",
    "regular": "Regular",
    "tree": "Trees",
    "structured": "Structured",
    "hard_srg": "Strongly regular",
    "cfi": "CFI",
    "latin_square": "Latin square",
    "molecular_nci": "NCI molecules",
    "polymer_opc": "Polymer chains",
}


def show_table(table, title):
    display(HTML(f"""
    <style>
        .results-table {{
            padding: 22px 0 32px;
            font-family: Arial, sans-serif;
        }}
        .results-table h3 {{
            margin: 0 0 20px;
            font-size: 19px;
        }}
        .results-table table {{
            border-collapse: collapse;
            font-size: 14px;
        }}
        .results-table th, .results-table td {{
            padding: 10px 14px !important;
            text-align: center !important;
            border-bottom: 1px solid rgba(128, 128, 128, 0.25);
        }}
        .results-table th {{
            white-space: normal;
        }}
        .results-table td {{
            white-space: nowrap;
        }}
        .results-table th:first-child,
        .results-table td:first-child {{
            text-align: left !important;
        }}
    </style>
    <div class="results-table">
        <h3>{escape(title)}</h3>
        <div style="overflow-x: auto; max-width: 100%;">
            {table.to_html(index=False, border=0)}
        </div>
    </div>
    """))


def method_display_name(method):
    """Table label of a method: its `METHOD_NAMES` label, or the method key itself for a
    model not listed there, such as one trained in Section 11."""
    return METHOD_NAMES.get(method, method)


def method_order(method):
    """Sort key: methods in METHOD_NAMES order, then others by name."""
    preferred = list(METHOD_NAMES)
    return preferred.index(method) if method in preferred else len(preferred), method


def sort_by_method(table):
    """Rows of a summary table in `method_order`, keeping the order within each method."""
    rank = {method: i for i, method in enumerate(sorted(table["method"].unique(), key=method_order))}
    return table.iloc[np.argsort(table["method"].map(rank).to_numpy(), kind="stable")]


def display_comparison(table, group, title):
    table = table.copy()
    multiple_seeds = table["seed"].nunique() > 1
    pairs = list(dict.fromkeys(zip(table["method"], table["seed"])))
    pairs.sort(key=lambda pair: (method_order(pair[0]), pair[1]))
    def method_label(method, seed):
        label = method_display_name(method)
        return f"{label} (seed {seed})" if multiple_seeds else label
    table["label"] = [method_label(m, s) for m, s in zip(table["method"], table["seed"])]
    table["result"] = table.apply(
        lambda r: f'{int(r["correct"]):,}/{int(r["pairs"]):,} ({r["percent"]:.1f}%)', axis=1)
    result = table.pivot(index=group, columns="label", values="result")
    result = result.reindex(columns=[method_label(m, s) for m, s in pairs])
    if group == "family":
        order = [f for f in FAMILY_NAMES if f in result.index]
        order += [f for f in result.index if f not in FAMILY_NAMES]
        result = result.reindex(order).rename(index=FAMILY_NAMES)
    result = result.rename_axis(columns=None).reset_index().rename(
        columns={"n": "Vertices", "family": "Graph family"})
    show_table(result.fillna("—"), title)


def show_split_heading(title, split):
    """Show a comparison's heading, which names its split, and the split's note."""
    split_label = {"validation": "Validation", "test": "Held-out test",
                   "transfer": "Transfer pairs"}[split]
    display(HTML(f"<h2>{split_label} — {escape(title)}</h2>"))
    if split == "validation":
        display(Markdown(
            "**Validation split only.** Use these scores for model selection and tuning. "
            "Reserve the held-out test split for final evaluation."
        ))
    elif split == "transfer":
        display(Markdown(
            "**Transfer pairs.** No model trains on these graphs or is selected with them. "
            "Accuracy counts the isomorphic pairs."
        ))


def show_results(tables, title, *, split):
    """Show one split's overall, per-family, per-size, per-family-size and macro accuracy.

    The tables appear under a heading that names the split.
    """
    show_split_heading(title, split)
    overall = sort_by_method(tables["overall"]).copy()
    overall["method"] = overall["method"].map(method_display_name)
    overall["mean_ms"] = overall["mean_seconds"] * 1000
    columns = ["method", "correct", "pairs", "percent", "mean_ms", "parameters"]
    if overall["seed"].nunique() > 1:
        columns.insert(0, "seed")
    show_table(overall[columns].round(2).rename(columns={
        "seed": "Seed", "method": "Method", "correct": "Correct matches",
        "pairs": "Pairs", "percent": "Accuracy (%)",
        "mean_ms": "Mean time (ms)", "parameters": "Parameters",
    }), "Overall results")
    display_comparison(tables["by_family"], "family", "Results by graph family")
    display_comparison(tables["by_size"], "n", "Results by graph size")
    detail = tables["by_family_size"]
    families = [f for f in FAMILY_NAMES if f in set(detail["family"])]
    families += [f for f in detail["family"].unique() if f not in FAMILY_NAMES]
    for family in families:
        display_comparison(detail[detail["family"] == family], "n",
                           f"{FAMILY_NAMES.get(family, family)} — Results by size")
    macro = sort_by_method(tables["macro"]).copy()
    macro["method"] = macro["method"].map(method_display_name)
    if macro["seed"].nunique() == 1:
        macro = macro.drop(columns="seed")
    show_table(macro.round(2).rename(columns={
        "seed": "Seed", "method": "Method", "macro_percent": "Macro accuracy (%)",
        "family_size_cells": "Family–size groups",
    }), "Macro accuracy")


def _pivot(table, columns, cell, order=None):
    """One row per method and seed, one column per value of `columns`.

    Args:
        table: Summary rows with "method" and "seed" columns.
        columns: Column whose values become the table's columns.
        cell: Function from a summary row to the text of its cell.
        order: Order of the columns; None keeps the order of their first appearance.
    """
    table = sort_by_method(table)
    multiple_seeds = table["seed"].nunique() > 1
    labels = [method_display_name(method) + (f" (seed {seed})" if multiple_seeds else "")
              for method, seed in zip(table["method"], table["seed"])]
    table = table.assign(Method=labels, value=[cell(row) for _, row in table.iterrows()])
    result = table.pivot(index="Method", columns=columns, values="value")
    result = result.reindex(index=list(dict.fromkeys(labels)),
                            columns=order if order is not None else list(dict.fromkeys(table[columns])))
    return result.rename_axis(columns=None).reset_index().fillna("—")


def _pivot_by_method(table, columns, cell, heading, order=None):
    """Show the `_pivot` of a summary under `heading`."""
    show_table(_pivot(table, columns, cell, order), heading)


def show_noise_results(tables, title, *, split):
    """Show every summary by noise level, then the results by graph size and family.

    Args:
        tables: Summaries from `noise_tables`.
        title: Title of the comparison.
        split: "validation" or "test", shown in the heading.
    """
    show_split_heading(title, split)
    levels = list(tables["noise"]["level"])
    show_table(tables["noise"].round(2).rename(columns={
        "level": "Noise level", "pairs": "Pairs", "removed_edges": "Mean edges removed",
        "added_edges": "Mean nonedges added"}), "Noise applied to B")

    def percent(column):
        return lambda row: "—" if pd.isna(row[column]) else f"{100 * row[column]:.1f}%"

    _pivot_by_method(tables["overall"], "level",
                     lambda row: f'{int(row["correct"]):,}/{int(row["pairs"]):,} ({row["percent"]:.1f}%)',
                     "Recovers a true match, by noise level", levels)
    _pivot_by_method(tables["macro"], "level", lambda row: f'{row["macro_percent"]:.1f}%',
                     "Macro accuracy over family–size groups, by noise level", levels)
    _pivot_by_method(tables["quality"], "level", percent("as_good_as_planted"),
                     "No more mismatched vertex pairs than the planted relabeling", levels)
    _pivot_by_method(tables["quality"], "level", percent("edge_correctness"),
                     "Edges of A mapped onto edges of the observed B", levels)
    _pivot_by_method(tables["quality"], "level", percent("vertex_accuracy"),
                     "Vertices mapped as by the planted relabeling (asymmetric graphs)", levels)
    clean = sort_by_method(tables["by_size"][tables["by_size"]["level"] == levels[0]])
    timing = clean.assign(Method=clean["method"].map(method_display_name), ms=1000 * clean["mean_seconds"])
    timing = timing.pivot(index="Method", columns="n", values="ms").reindex(
        list(dict.fromkeys(timing["Method"])))
    show_table(timing.round(2).rename_axis(columns=None).reset_index(),
               f"Mean time per pair (ms) by graph size, noise level {levels[0]}")
    for level in levels:
        by_size = tables["by_size"]
        display_comparison(by_size[by_size["level"] == level], "n",
                           f"Noise level {level} — Results by graph size")
    for level in levels:
        by_family = tables["by_family"]
        display_comparison(by_family[by_family["level"] == level], "family",
                           f"Noise level {level} — Results by graph family")


def _start_sensitivity_parts(tables):
    """Headings and tables of the starting-matrix benchmark, in the order they are shown.

    Args:
        tables: Summaries from `start_sensitivity_tables`.
    """
    levels = list(dict.fromkeys(tables["spread"]["level"]))
    per_start = tables["per_start"]
    yield ("Accuracy from each starting matrix on clean pairs (start 0 is the frozen T0)",
           _pivot(per_start[per_start["level"] == "clean"], "start",
                  lambda row: f'{100 * row["accuracy"]:.1f}%'))
    yield ("Accuracy across starts: mean (minimum–maximum), and from T0, by noise level",
           _pivot(tables["spread"], "level",
                  lambda row: f'{100 * row["mean"]:.1f}% ({100 * row["minimum"]:.1f}–'
                              f'{100 * row["maximum"]:.1f}); T0 {100 * row["t0"]:.1f}%', levels))
    yield ("Clean pairs, restart until a start maps A exactly onto B: by budget of starts",
           _pivot(tables["verified_stop"], "budget",
                  lambda row: f'{100 * row["solved"]:.1f}% solved; {row["mean_starts"]:.2f} starts; '
                              f'{1000 * row["mean_seconds"]:.1f} ms'))
    fewest = tables["fewest_mismatches"]
    for budget in dict.fromkeys(fewest["budget"]):
        yield (f"Fewest mismatched vertex pairs among {budget} start{'s' if budget > 1 else ''}: "
               "accuracy and total time per pair, by noise level",
               _pivot(fewest[fewest["budget"] == budget], "level",
                      lambda row: f'{100 * row["accuracy"]:.1f}%; {1000 * row["mean_seconds"]:.1f} ms',
                      levels))
    largest = fewest[fewest["budget"] == fewest["budget"].max()]
    yield (f"Diagnostic, not a score: selection gap among {largest['budget'].max()} starts. Pairs where "
           "some start is correct (known only from the planted relabeling) minus pairs where the kept "
           "start is correct",
           _pivot(largest, "level",
                  lambda row: f'{100 * row["some_start_correct"]:.1f}% − {100 * row["accuracy"]:.1f}% = '
                              f'{100 * (row["some_start_correct"] - row["accuracy"]):.1f} points', levels))


def show_start_sensitivity(tables, title, *, split):
    """Show how each model's results depend on its starting matrix.

    Args:
        tables: Summaries from `start_sensitivity_tables`.
        title: Title of the comparison.
        split: "validation" or "test", shown in the heading.
    """
    show_split_heading(title, split)
    for heading, table in _start_sensitivity_parts(tables):
        show_table(table, heading)


# The reference models that are learned flows; every other reference model and its anchor
# search is a learned model without a flow.
LEARNED_FLOWS = tuple(name for name, model in REFERENCE_MODELS.items() if model.flow)


def _reference_model(name):
    """The reference model a method's rows come from, or None for a method without one.

    A variant, such as the bridge with one step, and an anchor search scored by a network
    come from their reference model.
    """
    name = REFERENCE_VARIANTS.get(name, name)
    if name.endswith("_anchor_search") and name.removesuffix("_anchor_search") in REFERENCE_MODELS:
        name = name.removesuffix("_anchor_search")
    return name if name in REFERENCE_MODELS else None


METHOD_GROUPS = (
    ("Learned flows", {name for name in METHOD_NAMES if _reference_model(name) in LEARNED_FLOWS}),
    ("Flow trials and controls", set(TRIAL_NAMES)),
    ("Fixed flows", set(FIXED_FLOWS)),
    ("Learned, no flow", {name for name in METHOD_NAMES if _reference_model(name) is not None
                          and _reference_model(name) not in LEARNED_FLOWS}),
    ("Fitted to each pair, no flow", set(PAIR_FITTED_MODELS)),
    ("Not learned, no flow", set(NONLEARNED_METHODS) - set(TRIAL_NAMES)),
)


def _grouped(table):
    """The rows of a summary table under each `METHOD_GROUPS` heading, in `method_order`."""
    unknown = set(table["method"]) - set().union(*(members for _, members in METHOD_GROUPS))
    if unknown:
        raise ValueError(f"Methods without a group: {sorted(unknown)}")
    for heading, members in METHOD_GROUPS:
        part = sort_by_method(table[table["method"].isin(members)])
        if len(part):
            yield heading, part


def _markdown_table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"]
    return "\n".join(lines + ["| " + " | ".join(row) + " |" for row in rows])


def _macro_markdown(rows):
    """The "Macro accuracy" table of `show_results`, one table per method group."""
    macro = result_tables(rows)["macro"]
    if macro["seed"].nunique() != 1:
        raise ValueError("Recorded results have one seed per method.")
    return "\n\n".join(
        f"###### {heading}\n\n" + _markdown_table(
            ["Method", "Macro accuracy (%)", "Family–size groups"],
            [[method_display_name(row.method), f"{row.macro_percent:.2f}", str(row.family_size_cells)]
             for row in part.itertuples()])
        for heading, part in _grouped(macro))


def _noise_macro_markdown(rows):
    """The macro accuracy by noise level of `show_noise_results`, one table per method group."""
    tables = noise_tables(rows)
    levels = list(tables["noise"]["level"])
    macro = tables["macro"]
    parts = []
    for heading, part in _grouped(macro.drop_duplicates("method")):
        lines = []
        for method in part["method"]:
            by_level = macro[macro["method"] == method].set_index("level")["macro_percent"]
            lines.append([method_display_name(method)]
                         + [f"{by_level[level]:.1f}%" if level in by_level else "—" for level in levels])
        parts.append(f"###### {heading}\n\n" + _markdown_table(["Method", *levels], lines))
    return "\n\n".join(parts)


def _start_sensitivity_markdown(tables):
    """The tables of `show_start_sensitivity`, each under its heading."""
    return "\n\n".join(
        f"##### {heading}\n\n" + _markdown_table(
            [str(column) for column in table.columns],
            [[str(value) for value in row] for row in table.itertuples(index=False)])
        for heading, table in _start_sensitivity_parts(tables))


EXTERNAL_BENCHMARKS = (("external_multimagna", "MultiMAGNA yeast networks"),
                       ("external_ngab", "NGAB validation pairs"),
                       ("external_real_graphs", "Real graphs with uniform edge noise"),
                       ("external_ba500", "BA-500 with 5% more edges"),
                       ("external_snapshot_graphs", "HighSchool and Voles with real noise"))


def _external_markdown(rows, skipped):
    """Mean vertex accuracy and edge correctness of each method on each pair family.

    Args:
        rows: Stored rows of an external benchmark.
        skipped: Methods left out of the benchmark, each with the reason.
    """
    families = sorted(rows["family"].unique())
    means = rows.groupby(["method", "family"])[["vertex_accuracy", "edge_correctness"]].mean()
    table = pd.DataFrame({"method": sorted(rows["method"].unique())})
    parts = []
    for heading, part in _grouped(table):
        lines = [[method_display_name(method)]
                 + [f"{100 * means.loc[(method, family), 'vertex_accuracy']:.1f} / "
                    f"{100 * means.loc[(method, family), 'edge_correctness']:.1f}"
                    if (method, family) in means.index else "—" for family in families]
                 for method in part["method"]]
        parts.append(f"###### {heading}\n\n" + _markdown_table(["Method", *families], lines))
    if skipped:
        parts.append("Left out: " + "; ".join(f"{method_display_name(name)} ({reason})"
                                              for name, reason in sorted(skipped.items())) + ".")
    return "\n\n".join(parts)


def recorded_results_markdown(root, datasets, transfer_pair_sets):
    """Markdown of the notebook's recorded tables of every stored benchmark.

    The notebook's recorded cells show this markdown below their heading and note, built
    from the stored results; storing new results means writing it into those cells again.

    Args:
        root: The `benchmark_results` folder.
        datasets: Pairs of a dataset's title, such as "Reference dataset", and its dataset ID.
        transfer_pair_sets: Names of the stored transfer pair sets, in display order.

    Returns:
        A dict with the markdown of "validation", "test", "transfer", "noise_validation",
        "noise_test", "start_sensitivity" and, once their results are stored, "external".
    """
    validation, test, transfer, noise_validation, noise, starts = [], [], [], [], [], []
    external = []
    for title, dataset_id in datasets:
        rows, _, _ = read_results(results_folder(root, dataset_id, "validation"))
        validation.append(f"#### {title}: {rows['case_id'].nunique():,} validation pairs\n\n"
                          f"##### Macro accuracy\n\n{_macro_markdown(rows)}")
        rows, _, _ = read_results(results_folder(root, dataset_id, "test"))
        test.append(f"#### {title}: {rows['case_id'].nunique():,} test pairs\n\n"
                    f"##### Macro accuracy\n\n{_macro_markdown(rows)}")
        for name in transfer_pair_sets:
            rows, _, _ = read_results(results_folder(root, dataset_id, f"transfer_{name}"))
            transfer.append(f"#### {title} models: `{name}`, {rows['case_id'].nunique():,} isomorphic pairs"
                            f"\n\n##### Macro accuracy\n\n{_macro_markdown(rows)}")
        for benchmark, parts in (("noise_validation", noise_validation), ("noise_test", noise)):
            rows, _, _ = read_results(results_folder(root, dataset_id, benchmark))
            parts.append(f"#### {title}\n\n##### Macro accuracy over family–size groups, by noise level"
                         f"\n\n{_noise_macro_markdown(rows)}")
        rows, _, pairs = read_results(results_folder(root, dataset_id, "start_sensitivity"))
        budgets = pairs["evaluation"]["start_sensitivity"]["start_budgets"]
        starts.append(f"#### {title}\n\n"
                      f"{_start_sensitivity_markdown(start_sensitivity_tables(rows, budgets))}")
        for benchmark, name in EXTERNAL_BENCHMARKS:
            folder = results_folder(root, dataset_id, benchmark)
            if not is_stored_results(folder):
                continue
            rows, _, _ = read_results(folder)
            skipped = (json.loads((folder / "skipped.json").read_text(encoding="utf-8"))
                       if (folder / "skipped.json").is_file() else {})
            external.append(f"#### {title} models: {name}, {rows['case_id'].nunique():,} pairs\n\n"
                            f"##### Vertex accuracy / edge correctness (%)\n\n"
                            f"{_external_markdown(rows, skipped)}")
    tables = {"validation": "\n\n".join(validation), "test": "\n\n".join(test),
              "transfer": "\n\n".join(transfer), "noise_validation": "\n\n".join(noise_validation),
              "noise_test": "\n\n".join(noise), "start_sensitivity": "\n\n".join(starts)}
    if external:
        tables["external"] = "\n\n".join(external)
    return tables


def recorded_ranking(root, datasets, transfer_pair_sets):
    """Rank methods with complete coverage using the records on disk, including reruns.

    Each family/size cell gets equal weight within a condition. The original clean test
    also occurs in noise_test, so count it only once. Timings do not enter the ranking.
    """
    columns = {}
    for dataset in datasets:
        for split in ("test", *("transfer_" + key for key in transfer_pair_sets), "noise_test"):
            rows, _, _ = read_results(results_folder(root, dataset, split))
            if split != "noise_test":
                rows = rows.assign(case_set=split, level="clean")
            else:
                rows = rows.loc[~((rows.case_set == "frozen pairs") & (rows.level == "clean"))]
            keys = ["case_set", "level", "method"]
            cells = rows.groupby(keys + ["family", "n"]).correct.mean()
            means = cells.groupby(level=keys).mean().unstack("method")
            for (group, level), scores in means.iterrows():
                columns[dataset, group, level] = 100 * scores
    scores = pd.DataFrame(columns).dropna()
    clean = scores.columns.get_level_values(2) == "clean"
    result = pd.DataFrame({"Clean": scores.loc[:, clean].mean(axis=1),
                           "Noisy": scores.loc[:, ~clean].mean(axis=1),
                           "Equal conditions": scores.mean(axis=1)})
    result["Balanced"] = (result.Clean + result.Noisy) / 2
    return result.sort_values("Equal conditions", ascending=False, kind="stable")
