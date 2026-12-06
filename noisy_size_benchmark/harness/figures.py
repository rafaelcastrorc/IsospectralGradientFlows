"""Figures for the noise benchmark."""
import matplotlib.pyplot as plt
import numpy as np

import summarize

COLORS = {
    "learned flow + recovery": "#257de0", "recovery only": "#f47230", "spectral score model": "#00b894",
    "Brockett flow": "#f2a600", "spectral matching": "#ee7fac", "FAQ": "#008a17", "FAQ, 10 starts": "#6a4ce2",
}
GROUPS = {
    "Trained models": ("learned flow + recovery", "recovery only", "spectral score model"),
    "Non-learned methods": ("Brockett flow", "spectral matching", "FAQ", "FAQ, 10 starts"),
}
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
TITLES = {"clean_match": "Recovers a true match (%)", "edge_correctness": "Edges preserved (%)",
          "as_good_as_planted": "As good as planted (%)", "node_accuracy": "Node accuracy, asymmetric graphs (%)"}


def _style(ax):
    ax.set_facecolor("white")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _end_labels(ax, ends, gap=6.0):
    """Label line ends on the right when their end values are at least gap apart; return whether labeled."""
    values = sorted(e[2] for e in ends)
    if any(b - a < gap for a, b in zip(values, values[1:])):
        return False
    placed = []
    for name, x, y in sorted(ends, key=lambda e: e[2]):
        target = y if not placed else max(y, placed[-1] + gap)
        placed.append(target)
        ax.annotate(name, xy=(x, y), xytext=(x + 0.18, target), fontsize=8.5, color=TEXT, va="center",
                    arrowprops=dict(arrowstyle="-", color=GRID, lw=0.8) if abs(target - y) > 1 else None)
    return True


START_GROUPS = {
    "1 start": ("learned flow + recovery", "recovery only", "spectral score model", "FAQ"),
    "10 starts": ("learned flow + recovery, 10 starts", "recovery only, 10 starts", "spectral score model, 10 starts",
                  "FAQ, 10 starts"),
}


def base_color(name):
    """Color of the method without its start count."""
    return COLORS[name.split(", ")[0]]


def level_curves(rows, metrics=("clean_match", "edge_correctness"), reps=2000, groups=GROUPS, color=COLORS.get):
    """Mean over pairs by noise level with 95% bootstrap band; one row per metric, one column per method group."""
    cases = summarize.per_case(rows[rows.method.isin([n for names in groups.values() for n in names])])
    levels = list(cases.level.cat.categories)
    fig, axes = plt.subplots(len(metrics), len(groups), figsize=(11, 3.6 * len(metrics)), squeeze=False)
    fig.patch.set_facecolor("white")
    any_labeled = False
    for i, metric in enumerate(metrics):
        for j, (group, names) in enumerate(groups.items()):
            ax = axes[i, j]
            _style(ax)
            ends = []
            for name in names:
                data = cases[cases.method == name]
                stats = [(100 * g[metric].mean(), *(100 * np.array(summarize.bootstrap_ci(g[metric], reps))))
                         for _, g in data.groupby("level", observed=True)]
                mean, low, high = map(np.array, zip(*stats))
                x = np.arange(len(levels))
                ax.fill_between(x, low, high, color=color(name), alpha=0.15, linewidth=0)
                ax.plot(x, mean, color=color(name), linewidth=2, marker="o", markersize=5,
                        markeredgecolor="white", markeredgewidth=1, label=name)
                ends.append((name, x[-1], mean[-1]))
            any_labeled = _end_labels(ax, ends) or any_labeled
            ax.set_xticks(range(len(levels)), levels)
            ax.set_ylim(-3, 103)
            ax.set_title(f"{group}: {TITLES[metric]}", fontsize=10.5, color=TEXT, loc="left")
            if i == len(metrics) - 1:
                ax.set_xlabel("Noise on B", fontsize=9.5, color=MUTED)
            ax.legend(loc="upper right" if metric == "clean_match" else "lower left",
                      fontsize=8, frameon=False, labelcolor=TEXT)
    for ax in axes.flat:
        ax.set_xlim(-0.2, len(levels) + 0.9 if any_labeled else len(levels) - 0.6)
    fig.tight_layout()
    return fig


def size_curves(rows, levels=("clean", "1 swap", "5%"), metric="clean_match", reps=2000, groups=GROUPS):
    """Mean over pairs by graph size with 95% bootstrap band; one row per method group, one column per noise level."""
    cases = summarize.per_case(rows[rows.method.isin([n for names in groups.values() for n in names])
                                    & rows.level.isin(levels)])
    sizes = sorted(cases.n.unique())
    fig, axes = plt.subplots(len(groups), len(levels), figsize=(4 * len(levels), 3.4 * len(groups)), squeeze=False)
    fig.patch.set_facecolor("white")
    for i, (group, names) in enumerate(groups.items()):
        for j, level in enumerate(levels):
            ax = axes[i, j]
            _style(ax)
            for name in names:
                data = cases[(cases.method == name) & (cases.level == level)]
                stats = [(sizes.index(n), 100 * g[metric].mean(), *(100 * np.array(summarize.bootstrap_ci(g[metric], reps))))
                         for n, g in data.groupby("n")]
                x, mean, low, high = map(np.array, zip(*stats))
                ax.fill_between(x, low, high, color=COLORS[name], alpha=0.15, linewidth=0)
                ax.plot(x, mean, color=COLORS[name], linewidth=2, marker="o", markersize=5,
                        markeredgecolor="white", markeredgewidth=1, label=name)
            ax.set_xticks(range(len(sizes)), sizes)
            ax.set_ylim(-3, 103)
            ax.set_title(f"{group}: {level}", fontsize=10.5, color=TEXT, loc="left")
            if j == 0:
                ax.set_ylabel(TITLES[metric], fontsize=9.5, color=MUTED)
            if i == len(groups) - 1:
                ax.set_xlabel("Vertices", fontsize=9.5, color=MUTED)
            if j == len(levels) - 1:
                ax.legend(loc="upper right", fontsize=8, frameon=False, labelcolor=TEXT)
    fig.tight_layout()
    return fig
