"""Notebook tables for comparisons on one evaluation split."""
from html import escape

from IPython.display import HTML, Markdown, display


METHOD_NAMES = {
    "learned_flow": "Learned flow + recovery",
    "score_only": "Recovery only",
    "spectral": "Spectral",
    "nauty": "Nauty",
    "fixed_brockett": "Brockett",
    "fixed_nonnegative": "Nonnegative flow",
    "spectral_score_network": "Spectral score network",
    "anchor_supervised_network": "Anchor-supervised network",
    "spectral_score_network_anchor_search": "Spectral score network + anchor search",
    "anchor_supervised_network_anchor_search": "Anchor-supervised network + anchor search",
    "bliss": "Bliss",
    "spectral_scores": "Spectral scores",
    "spectral_anchor_search": "Spectral scores + anchor search",
    "klus_sahai_32": "Klus–Sahai (32 states)",
    "klus_sahai_4096": "Klus–Sahai (4,096 states)",
    "grampa": "GRAMPA",
    "faq_uniform": "FAQ, uniform start",
    "faq_convex": "FAQ, convex-relaxation start",
    "faq_spectral": "FAQ, spectral start",
}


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


def display_comparison(table, group, title):
    table = table.copy()
    multiple_seeds = table["seed"].nunique() > 1
    pairs = list(dict.fromkeys(zip(table["method"], table["seed"])))
    preferred = list(METHOD_NAMES)
    pairs.sort(key=lambda pair: (preferred.index(pair[0]) if pair[0] in preferred else len(preferred),
                                 pair[0], pair[1]))
    def method_label(method, seed):
        label = METHOD_NAMES.get(method, method)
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


def show_results(tables, title, *, split):
    """Label the evaluation split above every comparison."""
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
    overall = tables["overall"].copy()
    overall["method"] = overall["method"].map(METHOD_NAMES).fillna(overall["method"])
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
    macro = tables["macro"].copy()
    macro["method"] = macro["method"].map(METHOD_NAMES).fillna(macro["method"])
    if macro["seed"].nunique() == 1:
        macro = macro.drop(columns="seed")
    show_table(macro.round(2).rename(columns={
        "seed": "Seed", "method": "Method", "macro_percent": "Macro accuracy (%)",
        "family_size_cells": "Family–size groups",
    }), "Macro accuracy")
