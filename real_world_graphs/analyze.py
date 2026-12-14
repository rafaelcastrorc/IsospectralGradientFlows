"""Summaries and figures of the real-world benchmark (reads results/, writes results/).

Clean rows come from main's stored results (benchmark_results/<reference dataset>/
transfer_*), so the clean numbers are the same as in the team's tables. Noise rows and
negative decisions come from run_benchmark.py.

    python real_world_graphs/analyze.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
STORED = HERE.parent / "benchmark_results" / "9624d142d7f6d6f3f1ba5aff"
STORED_SETS = {"polymer": "transfer_polymer_chain_pairs", "nci": "transfer_nci_molecule_pairs",
               "larger_hard": "transfer_larger_hard_graphs_and_molecules"}
SETS = ("polymer", "nci")
SIZE_BINS = [0, 32, 64, 128, 256]
SIZE_LABELS = ["<=32", "33-64", "65-128", "129-256"]
# Methods shown in the compact tables; every method is in the full CSV tables.
KEY_METHODS = [
    "proximal_coset_flow", "individualizing_coset_flow", "coset_projected_flow",
    "spectral_two_start_learned_flow", "double_bracket_flow_matching", "schrodinger_bridge_faq",
    "learned_flow_with_recovery", "recovery_network", "spectral_score_network",
    "spectral_score_network_anchor_search", "anchor_supervised_score_network_anchor_search",
    "brockett_fixed_flow", "spectral", "spectral_anchor_search", "grampa", "faq_10_starts",
    "faq_spectral", "faq_convex", "klus_sahai_4096", "nauty",
]


def symmetry():
    return pd.read_csv(RESULTS / "graph_symmetry.csv")


def dataset_overview(sym):
    g = sym.groupby("set")
    return pd.DataFrame({
        "positives": g.size(),
        "n_min": g["n"].min(), "n_median": g["n"].median(), "n_max": g["n"].max(),
        "asymmetric_%": 100 * g["asymmetric"].mean(),
        "median_log10_aut": g["log10_aut"].median(),
        "max_log10_aut": g["log10_aut"].max(),
        "vertices_in_nontrivial_orbits_%": 100 * g["nontrivial_vertices"].mean(),
        "wl_discrete_%": 100 * g["wl_discrete"].mean(),
        "wl_merges_non_orbit_vertices_%": 100 * (g["wl_gap"].apply(lambda s: (s > 0).mean())),
        "simple_spectrum_%": 100 * g["simple_spectrum"].mean(),
    }).round(1)


def stored_rows(key):
    """main's stored clean rows of one transfer set, one row per pair and method."""
    folder = STORED / STORED_SETS[key]
    pairs = pd.read_csv(folder / "pairs.csv.gz")
    frames = []
    for path in sorted(folder.glob("*/results.csv.gz")):
        r = pd.read_csv(path, low_memory=False)
        frames.append(r.merge(pairs, left_on="pair", right_index=True, validate="many_to_one"))
    return pd.concat(frames, ignore_index=True).assign(set=key)


def clean_rows(sym):
    rows = pd.concat([stored_rows(s) for s in SETS], ignore_index=True)
    rows = rows.merge(sym.drop(columns=["n", "family", "graph_id"]), on=["set", "case_id"], how="left")
    rows["size_bin"] = pd.cut(rows["n"], SIZE_BINS, labels=SIZE_LABELS)
    rows["symmetry"] = rows["asymmetric"].map({True: "asymmetric", False: "symmetric"})
    return rows


def percent(rows, by):
    table = rows.groupby(["method", *by], observed=True)["correct"].mean().mul(100).unstack(by)
    order = [m for m in KEY_METHODS if m in table.index] + sorted(set(table.index) - set(KEY_METHODS))
    return table.loc[order].round(1)


def clean_tables(rows):
    overall = rows.groupby(["method", "set"])["correct"].mean().mul(100).unstack("set")
    seconds = rows.groupby(["method", "set"])["seconds"].median().mul(1000).unstack("set")
    overall = overall.join(seconds.add_suffix("_median_ms"))
    order = [m for m in KEY_METHODS if m in overall.index] + sorted(set(overall.index) - set(KEY_METHODS))
    return dict(
        overall=overall.loc[order].round(1),
        by_size=percent(rows, ["set", "size_bin"]),
        by_symmetry=percent(rows, ["set", "symmetry"]),
    )


def noise_tables(sym):
    frames = [pd.read_csv(RESULTS / f"{s}_noise_rows.csv.gz", low_memory=False) for s in SETS
              if (RESULTS / f"{s}_noise_rows.csv.gz").is_file()]
    if not frames:
        return {}
    rows = pd.concat(frames, ignore_index=True)
    rows = rows[rows["level"] != "clean"]
    levels = ["1 swap", "2%", "5%", "10%", "20%"]
    out = {}
    for metric in ("correct", "as_good_as_planted", "edge_correctness"):
        t = rows.groupby(["method", "set", "level"])[metric].mean().mul(100).unstack(["set", "level"])
        t = t.reindex(columns=[(s, lv) for s in SETS for lv in levels if (s, lv) in t.columns])
        out[metric] = t.round(1)
    return out


def negative_tables():
    frames = [pd.read_csv(RESULTS / f"{s}_negative_decisions.csv") for s in SETS
              if (RESULTS / f"{s}_negative_decisions.csv").is_file()]
    if not frames:
        return None
    rows = pd.concat(frames, ignore_index=True)
    g = rows.groupby(["set", "tier"])
    return pd.DataFrame({
        "pairs": g.size(), "median_n": g["n"].median(),
        "degree_sequence_rejects_%": 100 * g["degree_rejects"].mean(),
        "1WL_rejects_%": 100 * g["wl_rejects"].mean(),
        "spectrum_rejects_%": 100 * g["spectrum_rejects"].mean(),
        "nauty_median_ms": 1000 * g["nauty_seconds"].median(),
        "bliss_median_ms": 1000 * g["bliss_seconds"].median(),
    }).round(2)


def figures(rows, noise):
    shown = ["proximal_coset_flow", "spectral_two_start_learned_flow", "learned_flow_with_recovery",
             "spectral_score_network_anchor_search", "grampa", "faq_10_starts", "faq_convex", "nauty"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    for ax, s in zip(axes, SETS):
        t = rows[rows["set"] == s].groupby(["method", "size_bin"], observed=True)["correct"].mean().mul(100)
        for m in shown:
            if m in t.index.get_level_values(0):
                ax.plot(t[m].index.astype(str), t[m].values, marker="o", label=m)
        ax.set_title(f"{s}: exact match vs size (clean)")
        ax.set_xlabel("vertices")
    axes[0].set_ylabel("% pairs matched exactly")
    axes[1].legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(RESULTS / "clean_accuracy_by_size.png", dpi=130)
    if noise:
        t = noise["as_good_as_planted"]
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
        for ax, s in zip(axes, SETS):
            if s not in t.columns.get_level_values(0):
                continue
            sub = t[s]
            for m in [m for m in shown if m in sub.index]:
                ax.plot(sub.columns, sub.loc[m].values, marker="o", label=m)
            ax.set_title(f"{s}: as good as planted under noise")
            ax.set_xlabel("edge swaps in B")
        axes[0].set_ylabel("% pairs")
        axes[1].legend(fontsize=7, loc="lower left")
        fig.tight_layout()
        fig.savefig(RESULTS / "noise_as_good_as_planted.png", dpi=130)


def main():
    sym = symmetry()
    report = ["# Real-world graphs: summary tables", ""]

    def add(title, table):
        report.extend([f"## {title}", "", table.to_markdown(), ""])

    add("Datasets and symmetry (isomorphic pairs)", dataset_overview(sym))
    rows = clean_rows(sym)
    tables = clean_tables(rows)
    add("Clean (main's stored results, reference weights): % exact match, median ms per pair",
        tables["overall"])
    add("Clean: % exact match by size", tables["by_size"])
    add("Clean: % exact match, asymmetric vs symmetric graphs", tables["by_symmetry"])
    # On these molecules 1-WL classes equal the automorphism orbits, so "1-WL discrete"
    # is the same split as "asymmetric" and is not shown separately.
    if (STORED / STORED_SETS["larger_hard"]).is_dir():
        h = stored_rows("larger_hard")
        t = h.groupby(["method", "family"])["correct"].mean().mul(100).unstack("family")
        order = [m for m in KEY_METHODS if m in t.index] + sorted(set(t.index) - set(KEY_METHODS))
        sizes = h[h.method == "nauty"].groupby("family")["n"].agg(["size", "min", "max"])
        add("Known hard graphs (CFI, Latin square SRG) and larger NCI molecules: % exact match",
            t.loc[order].round(1))
        add("Known hard graphs: pairs and sizes", sizes)
        tables["larger_hard"] = t.loc[order].round(1)
    noise = noise_tables(sym)
    for metric, table in noise.items():
        add(f"Noise: % {metric}", table)
    negatives = negative_tables()
    if negatives is not None:
        add("Non-isomorphic pairs: what cheap invariants reject, and exact certificate time", negatives)
    for name, table in {**tables, **{f"noise_{k}": v for k, v in noise.items()}}.items():
        table.to_csv(RESULTS / f"table_{name}.csv")
    if negatives is not None:
        negatives.to_csv(RESULTS / "table_negatives.csv")
    figures(rows, noise)
    (RESULTS / "SUMMARY.md").write_text("\n".join(report), encoding="utf-8")
    print("\n".join(report))


if __name__ == "__main__":
    main()
