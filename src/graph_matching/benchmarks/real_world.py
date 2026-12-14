"""Held-out polymer and NCI diagnostics and one-draw noise evaluation (PR #8).

Use existing transfer inputs, method identities and exact-recovery scoring. These
additional conditions are separate from the original 54-condition ranking.
"""
import hashlib
import json
from pathlib import Path

import pandas as pd
import torch

from ..data.real_world import hard_negatives, same_degree_sequence, symmetry_stats, wl_equivalent
from ..identity import _fingerprint
from .methods import NONLEARNED_METHODS, certify_method, evaluate_baselines
from .noise_benchmark import label_noisy_rows, make_noisy_cases
from .noise_inputs import spectral_radius

PAIR_SETS = {"polymer": "polymer_chain_pairs", "nci": "nci_molecule_pairs"}
LEVELS = ("1 swap", "2%", "5%", "10%", "20%")
SEED = 20261203
CHUNK = 25


def _spectrum_rejects(a, b):
    """Use the repository spectral solver's float64 comparison and 1e-7 tolerances."""
    x, y = (torch.linalg.eigvalsh(torch.as_tensor(g, dtype=torch.float64)) for g in (a, b))
    return not torch.allclose(x, y, rtol=1e-7, atol=1e-7)


def negative_decisions(key, cases, tiers):
    """Report necessary-condition rejections separately from exact certificates."""
    rows = []
    for case, tier in zip(cases, tiers, strict=True):
        if case["P"] is not None:
            raise ValueError("Expected negative pairs only.")
        a, b = case["A_raw"], case["B_raw"]
        rows.append(dict(set=key, case_id=case["case_id"], family=case["family"], n=case["n"],
                         tier=tier, degree_rejects=not same_degree_sequence(a, b),
                         wl_rejects=not wl_equivalent(a, b), spectrum_rejects=_spectrum_rejects(a, b)))
    table = pd.DataFrame(rows)
    for name in ("nauty", "bliss"):
        cert = certify_method(name, NONLEARNED_METHODS[name], cases)
        if not cert.certified.all() or set(cert.case_id) != set(table.case_id):
            raise ValueError(f"Incomplete {name} certificates for {key}")
        table = table.merge(cert[["case_id", "seconds"]].rename(columns={"seconds": name + "_seconds"}),
                            on="case_id", validate="one_to_one")
    return table


def _diagnostics(sets, archive):
    symmetry, decisions = [], []
    for key, saved in sets.items():
        positives = [c for c in saved.cases if c["P"] is not None]
        negatives = [c for c in saved.cases if c["P"] is None]
        for base in positives:
            symmetry.append(dict(set=key, case_id=base["case_id"], graph_id=base["graph_id"],
                                 family=base["family"], **symmetry_stats(base["A_raw"])))
        tiers = ["transfer_negative"] * len(negatives)
        for tier, case in hard_negatives(archive, key, positives):
            negatives.append(case)
            tiers.append(tier)
        decisions.append(negative_decisions(key, negatives, tiers))
    return pd.DataFrame(symmetry), pd.concat(decisions, ignore_index=True)


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def diagnostics(sets, archive, folder, *, store=False, force=False):
    """Share graph-only measurements across the two training datasets."""
    archive, folder = Path(archive), Path(folder)
    identity = dict(transfer={k: p.fingerprint for k, p in sets.items()},
                    partners=_digest(archive),
                    code=_fingerprint(_diagnostics, portable=True, public_library_paths=True))
    files = [folder / name for name in ("graph_symmetry.csv.gz", "negative_decisions.csv.gz")]
    metadata = folder / "diagnostics.json"
    record = json.loads(metadata.read_text()) if metadata.is_file() else {}
    if (not force and record.get("identity") == identity and all(f.is_file() for f in files)
            and record.get("hashes") == [_digest(f) for f in files]):
        return tuple(pd.read_csv(f) for f in files)
    if not store:
        raise ValueError("Missing or stale real-world diagnostics. Set STORE_BENCHMARK_RESULTS = True.")
    frames = _diagnostics(sets, archive)
    folder.mkdir(parents=True, exist_ok=True)
    for frame, path in zip(frames, files):
        tmp = path.with_suffix(".partial")
        frame.to_csv(tmp, index=False, compression={"method": "gzip", "mtime": 0})
        tmp.replace(path)
    tmp = metadata.with_suffix(".partial")
    tmp.write_text(json.dumps(dict(identity=identity, hashes=[_digest(f) for f in files]),
                              indent=2) + "\n")
    tmp.replace(metadata)
    return frames


def noise_settings():
    """Fingerprint generation separately from the original synthetic noise protocol."""
    return dict(levels=list(LEVELS), seed=SEED, draw=0, chunk=CHUNK,
                generator_code=_fingerprint(noise_rows, portable=True, public_library_paths=True))


def noise_rows(key, positives, evaluations):
    """Use draw zero and fixed chunks to bound memory on large polymers."""
    frames = []
    for level in LEVELS:
        cases = make_noisy_cases(positives, level, 0, SEED, spectral_radius)
        for start in range(0, len(cases), CHUNK):
            part = cases[start:start + CHUNK]
            rows, _ = evaluate_baselines(evaluations, part)
            frames.append(label_noisy_rows(rows, part, key, level, 0))
    return pd.concat(frames, ignore_index=True), None, {}


def diagnostics_tables(symmetry, decisions):
    """One graph per positive source, one certificate pair per negative."""
    graphs = symmetry.groupby("set")
    summary = graphs.agg(pairs=("case_id", "size"), min_n=("n", "min"), median_n=("n", "median"),
                         max_n=("n", "max"), median_log10_aut=("log10_aut", "median"),
                         max_log10_aut=("log10_aut", "max"), max_wl_gap=("wl_gap", "max"))
    for key in ("asymmetric", "simple_spectrum", "wl_discrete", "nontrivial_vertices"):
        summary[key + "_pct"] = 100 * graphs[key].mean()
    groups = decisions.groupby(["set", "tier"])
    negative = groups.agg(pairs=("case_id", "size"), median_n=("n", "median"))
    for key in ("degree", "wl", "spectrum"):
        negative[key + "_reject_pct"] = 100 * groups[key + "_rejects"].mean()
    for key in ("nauty", "bliss"):
        negative[key + "_median_ms"] = 1000 * groups[key + "_seconds"].median()
    return {"Graph symmetry": summary, "Negative pairs": negative}


def _accuracy(rows, groups, metric="correct"):
    return (rows.groupby(["method", *groups], observed=True)[metric].mean()
            .mul(100).unstack(groups))


def benchmark_tables(clean, noise, larger, symmetry):
    """Pair-weighted percentages, keeping the clean graph and observed edges separate."""
    joined = clean.merge(symmetry[["set", "case_id", "graph_id", "n", "asymmetric"]],
                         on=["set", "case_id", "graph_id", "n"], how="left", validate="many_to_one")
    if joined.asymmetric.isna().any():
        raise ValueError("No matching symmetry record for a clean pair.")
    joined["size"] = pd.cut(joined.n, [0, 32, 64, 128, 256], labels=["≤32", "33–64", "65–128", "129–256"])
    joined["symmetry"] = joined.asymmetric.map({True: "asymmetric", False: "symmetric"})
    overall = _accuracy(joined, ["set"])
    times = joined.groupby(["method", "set"]).seconds.median().mul(1000).unstack("set")
    tables = {"Clean recovery (%) and median time": overall.join(times.add_suffix("_ms")),
              "Clean recovery by size (%)": _accuracy(joined, ["set", "size"]),
              "Clean recovery by symmetry (%)": _accuracy(joined, ["set", "symmetry"]),
              "Larger transfer graphs by family (%)": _accuracy(larger, ["family"])}
    for metric, title in (("correct", "Exact recovery (%)"),
                          ("as_good_as_planted", "As good as planted (%)"),
                          ("edge_correctness", "Edge correctness (%)")):
        table = _accuracy(noise, ["case_set", "level"], metric)
        tables[title] = table.loc[:, [(key, level) for key in PAIR_SETS for level in LEVELS]]
    return tables


def plot_transfer(tables, methods):
    """Size and noise plots for selected methods, drawn from the displayed tables."""
    import matplotlib.pyplot as plt
    from .methods import METHOD_NAMES

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharey=True)
    for row, (title, xlabel) in enumerate((("Clean recovery by size (%)", "Vertices"),
                                           ("As good as planted (%)", "Edge swaps"))):
        for axis, key in zip(axes[row], PAIR_SETS):
            data = tables[title][key]
            for method in methods:
                if method in data.index:
                    axis.plot(data.columns.astype(str), data.loc[method], marker="o",
                              label=METHOD_NAMES[method])
            axis.set(title=f"{key.upper()} · {title}", xlabel=xlabel, ylim=(-2, 102))
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", ncol=2)
    fig.tight_layout(rect=(0, 0.16, 1, 1))
    return fig


def display_table(table):
    """Use the same labels and method order in live and recorded tables."""
    from .reports import FAMILY_NAMES, method_display_name, method_order

    labels = {
        "set": "Set", "tier": "Tier", "method": "Method", "pairs": "Pairs",
        "min_n": "Min n", "median_n": "Median n", "max_n": "Max n",
        "median_log10_aut": "Median log₁₀(Aut)", "max_log10_aut": "Max log₁₀(Aut)",
        "max_wl_gap": "Max WL gap", "asymmetric_pct": "Asymmetric (%)",
        "simple_spectrum_pct": "Simple spectrum (%)", "wl_discrete_pct": "Discrete 1-WL (%)",
        "nontrivial_vertices_pct": "Vertices in nontrivial orbits (%)",
        "degree_reject_pct": "Degree rejects (%)", "wl_reject_pct": "1-WL rejects (%)",
        "spectrum_reject_pct": "Spectrum rejects (%)", "nauty_median_ms": "Nauty (ms)",
        "bliss_median_ms": "Bliss (ms)", "polymer_ms": "Polymer (ms)", "nci_ms": "NCI (ms)",
        "polymer": "Polymer", "nci": "NCI",
    }
    if table.index.name == "method":
        table = table.loc[sorted(table.index, key=method_order)].rename(index=method_display_name)
    if isinstance(table.columns, pd.MultiIndex):
        table = table.copy()
        table.columns = [f"{labels[key]} · {value}" for key, value in table.columns]
    frame = table.reset_index()
    if "set" in frame:
        frame["set"] = frame["set"].replace({"nci": "NCI", "polymer": "Polymer"})
    if "tier" in frame:
        frame["tier"] = frame["tier"].replace({"degree": "Degree matched", "wl": "1-WL equivalent",
                                                "transfer_negative": "Original"})
    return frame.rename(columns={**FAMILY_NAMES, **labels})


def recorded_markdown(root, datasets):
    """Render the same table values as the live notebook using existing frozen records."""
    from .benchmark_results import read_results
    from .reports import _markdown_table

    root = Path(root)
    symmetry = pd.read_csv(root / "real_world" / "graph_symmetry.csv.gz")
    decisions = pd.read_csv(root / "real_world" / "negative_decisions.csv.gz")

    def render(title, table):
        table = display_table(table)
        decimals = 4 if title == "Negative pairs" else 2

        def format_value(x):
            if pd.isna(x):
                return "—"
            if isinstance(x, float):
                return f"{x:.{decimals}f}"
            return str(x)

        rows = [[format_value(x) for x in row] for row in table.itertuples(index=False, name=None)]
        return f"**{title}**\n\n" + _markdown_table(list(table.columns), rows)

    parts = [render(title, frame) for title, frame in diagnostics_tables(symmetry, decisions).items()]
    for label, dataset in datasets:
        def read(name):
            return read_results(root / dataset / name)[0]

        clean = pd.concat([read("transfer_" + name).assign(set=key)
                           for key, name in PAIR_SETS.items()])
        noise = pd.concat([read("noise_real_world_" + key) for key in PAIR_SETS])
        larger = read("transfer_larger_hard_graphs_and_molecules")
        tables = benchmark_tables(clean, noise, larger, symmetry)
        parts.append("#### " + label)
        parts.extend(render(title, table) for title, table in tables.items())
    return "\n\n".join(parts)
