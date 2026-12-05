"""Summary tables for per-pair noise results."""
import numpy as np
import pandas as pd

from noise import LEVELS

METRICS = ("clean_match", "as_good_as_planted", "edge_correctness", "node_accuracy")
BASE_ORDER = ("learned flow + recovery", "recovery only", "spectral score model", "Brockett flow",
              "spectral matching", "FAQ", "FAQ, 10 starts", "GRAMPA", "degree profile", "nauty",
              "learned flow + recovery + FAQ", "recovery only + FAQ", "spectral score model + FAQ",
              "spectral matching + FAQ")
ORDER = tuple(dict.fromkeys(label for name in BASE_ORDER
                            for label in ((name,) if "starts" in name else (name, f"{name}, 3 starts", f"{name}, 10 starts"))))


def _ordered(frame, level="method"):
    present = [m for m in ORDER if m in frame.index.get_level_values(level)]
    return frame.reindex(present, level=level) if isinstance(frame.index, pd.MultiIndex) else frame.reindex(present)


def ordered_levels(rows):
    return rows.assign(level=pd.Categorical(rows.level, [l for l in LEVELS if l in set(rows.level)], ordered=True))


def per_case(rows):
    """Average over noise draws: one value per method, level and case."""
    keys = ["method", "level", "case_id", "family", "n"]
    return ordered_levels(rows).groupby(keys, as_index=False, observed=True)[list(METRICS) + ["seconds"]].mean()


def bootstrap_ci(values, reps=2000, seed=0):
    rng = np.random.default_rng(seed)
    values = np.asarray(values, dtype=float)
    values = values[~np.isnan(values)]
    if len(values) == 0:
        return np.nan, np.nan
    means = values[rng.integers(len(values), size=(reps, len(values)))].mean(1)
    return np.percentile(means, 2.5), np.percentile(means, 97.5)


def level_table(rows, metric="clean_match", ci=True):
    """Percent by method (rows) and noise level (columns), averaged over cases; optional 95% bootstrap CI."""
    cases = per_case(rows)
    table = 100 * cases.pivot_table(index="method", columns="level", values=metric, aggfunc="mean", observed=True)
    table = _ordered(table)
    if not ci:
        return table.round(1)
    cells = {}
    for (method, level), group in cases.groupby(["method", "level"], observed=True):
        low, high = bootstrap_ci(group[metric])
        cells[(method, level)] = f"{100 * group[metric].mean():.1f} [{100 * low:.1f}, {100 * high:.1f}]"
    out = pd.Series(cells).unstack()
    out.index.name = "method"
    return _ordered(out)[[l for l in LEVELS if l in out.columns]]


def macro_table(rows, metric="clean_match"):
    """Percent by method and level: equal weight per family x size cell."""
    cases = per_case(rows)
    cell = cases.groupby(["method", "level", "family", "n"], observed=True)[metric].mean()
    table = 100 * cell.groupby(["method", "level"], observed=True).mean().unstack()
    return _ordered(table).round(1)


def family_table(rows, metric="clean_match", levels=None):
    """Percent by method and family for the given noise levels."""
    cases = per_case(rows)
    if levels is not None:
        cases = cases[cases.level.isin(levels)]
    table = 100 * cases.pivot_table(index=["method", "level"], columns="family", values=metric, aggfunc="mean", observed=True)
    return _ordered(table).round(1)


def size_table(rows, metric="clean_match", levels=None):
    cases = per_case(rows)
    if levels is not None:
        cases = cases[cases.level.isin(levels)]
    table = 100 * cases.pivot_table(index=["method", "level"], columns="n", values=metric, aggfunc="mean", observed=True)
    return _ordered(table).round(1)


def noise_summary(rows):
    """Realized changes per noisy pair by noise level."""
    first = ordered_levels(rows.drop_duplicates("noisy_case_id"))
    first = first.assign(changed_fraction=(first.removed + first.added) / (2 * first.edges))
    return first.groupby("level", observed=True).agg(
        pairs=("noisy_case_id", "size"), removed_mean=("removed", "mean"), removed_min=("removed", "min"),
        removed_max=("removed", "max"), changed_fraction=("changed_fraction", "mean"),
        disconnected=("noisy_connected", lambda s: int((~s).sum())),
        still_isomorphic=("noisy_isomorphic", "sum")).round(3)


def timing_table(rows):
    """Mean seconds per pair by method and graph size."""
    table = 1000 * rows.groupby(["method", "n"]).seconds.mean().unstack()
    return _ordered(table).round(2)
