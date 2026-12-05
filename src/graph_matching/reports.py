"""Notebook tables for comparisons on one evaluation split."""
from html import escape

from IPython.display import HTML, Markdown, display
import numpy as np
import pandas as pd

from .methods import METHOD_NAMES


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


def _pivot_by_method(table, columns, cell, heading, order=None):
    """Show one row per method and seed, one column per value of `columns`.

    Args:
        table: Summary rows with "method" and "seed" columns.
        columns: Column whose values become the table's columns.
        cell: Function from a summary row to the text of its cell.
        heading: Title of the table.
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
    show_table(result.rename_axis(columns=None).reset_index().fillna("—"), heading)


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


def show_start_sensitivity(tables, title, *, split):
    """Show how each model's results depend on its starting matrix.

    Args:
        tables: Summaries from `start_sensitivity_tables`.
        title: Title of the comparison.
        split: "validation" or "test", shown in the heading.
    """
    show_split_heading(title, split)
    levels = list(dict.fromkeys(tables["spread"]["level"]))
    per_start = tables["per_start"]
    _pivot_by_method(per_start[per_start["level"] == "clean"], "start",
                     lambda row: f'{100 * row["accuracy"]:.1f}%',
                     "Accuracy from each starting matrix on clean pairs (start 0 is the frozen T0)")
    _pivot_by_method(
        tables["spread"], "level",
        lambda row: f'{100 * row["mean"]:.1f}% ({100 * row["minimum"]:.1f}–{100 * row["maximum"]:.1f}); '
                    f'T0 {100 * row["t0"]:.1f}%',
        "Accuracy across starts: mean (minimum–maximum), and from T0, by noise level", levels)
    _pivot_by_method(
        tables["verified_stop"], "budget",
        lambda row: f'{100 * row["solved"]:.1f}% solved; {row["mean_starts"]:.2f} starts; '
                    f'{1000 * row["mean_seconds"]:.1f} ms',
        "Clean pairs, restart until a start maps A exactly onto B: by budget of starts")
    fewest = tables["fewest_mismatches"]
    for budget in dict.fromkeys(fewest["budget"]):
        _pivot_by_method(
            fewest[fewest["budget"] == budget], "level",
            lambda row: f'{100 * row["accuracy"]:.1f}%; {1000 * row["mean_seconds"]:.1f} ms',
            f"Fewest mismatched vertex pairs among {budget} start{'s' if budget > 1 else ''}: "
            "accuracy and total time per pair, by noise level", levels)
    largest = fewest[fewest["budget"] == fewest["budget"].max()]
    _pivot_by_method(
        largest, "level",
        lambda row: f'{100 * row["some_start_correct"]:.1f}% − {100 * row["accuracy"]:.1f}% = '
                    f'{100 * (row["some_start_correct"] - row["accuracy"]):.1f} points',
        f"Diagnostic, not a score: selection gap among {largest['budget'].max()} starts. Pairs where "
        "some start is correct (known only from the planted relabeling) minus pairs where the kept "
        "start is correct", levels)
