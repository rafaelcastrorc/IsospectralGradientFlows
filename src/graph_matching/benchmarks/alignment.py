"""Evaluate additional alignment methods using the notebook's pair and result conventions."""

import hashlib
import json
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from graph_matching.data.datasets import FrozenDataset
from graph_matching.models import alignment as neural
from graph_matching.models import pair_optimizers
from graph_matching.models.adaptive import NAME, AdaptiveProximalCoset
from graph_matching.solvers import alignment as classical
from graph_matching.training.alignment import check_checkpoint, checkpoint_folder

from .evaluation import evaluate_solver
from .methods import BaselineEvaluation, evaluate_baselines

STAGES = {
    "incumbent": "incumbent",
    "residual": "residual",
    "balanced": "balanced",
    "restart": "restart",
    NAME: "flagship",
}
TRAINABLE = (NAME, *neural.METHODS)
MULTI_SEED = ("specialist", "three")
METHODS = (
    *TRAINABLE,
    *MULTI_SEED,
    *pair_optimizers.METHODS,
    "fixed",
    *classical.METHODS,
)


def _fixed(a, b):
    from graph_matching.models.adaptive.schedules import FixedSchedule
    from graph_matching.models.adaptive.trajectory import (
        decode,
        frames_for,
        normalize,
        trajectories,
    )

    pair = {"A": normalize(a), "B": normalize(b), "A_obj": a, "B_obj": b}
    schedule = FixedSchedule(
        steps=12,
        units="scale",
        eta_start=8.0,
        eta_end=2.4,
        mix=0.75,
        temperature_start=0.2,
        temperature_end=0.01,
        power=2.0,
    )
    return decode(pair, trajectories(frames_for([pair], "cpu"), schedule)[0])


@torch.no_grad()
def _seed_prediction(matcher, name, a, b, device):
    """Run one fit independently. Only its own three trajectories compete."""
    from graph_matching.models.adaptive.trajectory import (
        decode,
        frames_for,
        normalize,
        trajectories,
    )

    pair = {"A": normalize(a), "B": normalize(b), "A_obj": a, "B_obj": b}
    frames = frames_for([pair], device)
    head = matcher.specialist if name == "specialist" else None
    states = trajectories(frames, matcher.base, specialist=head)[0]
    return np.eye(len(a), dtype=np.float32)[decode(pair, states)]


def alignment_evaluation(
    name,
    root="trained_weights",
    dataset=FrozenDataset.REFERENCE,
    *,
    checkpoint=None,
    device="cpu",
    seed=0,
    control="full",
):
    """Construct a reusable notebook evaluation. Checkpoints are folders, never test rows."""
    key = NAME if name in STAGES or name in MULTI_SEED else name
    if key not in METHODS:
        raise ValueError(f"Unknown method {name!r}")
    identity = {"method": name, "seed": seed, "device": str(device), "control": control}
    if key in TRAINABLE:
        folder = check_checkpoint(
            checkpoint or checkpoint_folder(root, dataset, key), key
        )
        identity["weights"] = json.loads((folder / "manifest.json").read_text())[
            "sha256"
        ]
        with torch.random.fork_rng():
            model = (
                AdaptiveProximalCoset(folder / "best.pt", device=device)
                if key == NAME
                else neural.load(name, folder, device)
            )
    elif checkpoint is not None:
        raise ValueError(f"{name} has no offline checkpoint")
    if name in MULTI_SEED:
        identity["training_seeds"] = list(range(len(model.proposals.specialists)))
    if control != "full" and name != NAME:
        raise ValueError(
            "Only the complete adaptive model supports the final-stage controls"
        )

    def solve(a, b, start, case_seed):
        if key == NAME:
            p = model(
                a, b, T0=start, seed=case_seed, stage=STAGES[name], control=control
            )
        elif name == "fixed":
            p = _fixed(a, b)
        elif name in classical.METHODS:
            p = classical.solve(name, a, b, case_seed)
            if p is None:
                return None
            if np.ndim(p) == 2:
                return p
        elif name in neural.METHODS:
            p = neural.predict(name, model, a, b, case_seed)
        else:
            p = pair_optimizers.predict(name, a, b, case_seed, device)[name]
        if not np.array_equal(np.sort(p), np.arange(len(a))):
            raise ValueError(f"{name} returned an invalid mapping")
        return np.eye(len(a), dtype=np.float32)[p]

    def evaluate(cases):
        if name in MULTI_SEED:
            # Each fit sees every case once. Average scores in panel_scores, not
            # permutations or best-of-seed outcomes.
            cases = list(cases)
            return pd.concat(
                [
                    evaluate_solver(
                        partial(_seed_prediction, matcher, name, device=device),
                        cases,
                        name=name,
                        seed=fit,
                        timing="single_pair_" + str(device),
                    )
                    for fit, matcher in enumerate(model.proposals.specialists)
                ],
                ignore_index=True,
            )
        # The pairwise optimizers fit without labels. Keep their RNG local to the evaluation.
        selected = [
            dict(c, alignment_seed=c.get("alignment_seed", seed + i))
            for i, c in enumerate(cases)
        ]
        with torch.random.fork_rng():
            return evaluate_solver(
                solve,
                selected,
                name=name,
                seed=seed,
                inputs=("A_raw", "B_raw", "T0", "alignment_seed"),
                timing="single_pair_" + str(device),
            )

    package = Path(__file__).resolve().parents[1]
    files = [
        Path(__file__),
        Path(neural.__file__),
        Path(pair_optimizers.__file__),
        Path(classical.__file__),
    ]
    if key in (NAME, "fixed"):
        files.extend(
            sorted(
                f
                for f in (package / "models/adaptive").iterdir()
                if f.suffix in (".py", ".cpp")
            )
        )
    identity["implementation"] = hashlib.sha256(
        b"".join(p.read_bytes() for p in files)
    ).hexdigest()
    return BaselineEvaluation(name, identity, evaluate)


def select_evaluations(
    names, existing, root, dataset, *, checkpoints=None, device="cpu", control="full"
):
    """Mix already loaded main models and the new methods in one evaluation."""
    index = {e.name: e for e in existing}
    if isinstance(names, str):
        names = (names,)
    if not names or len(names) != len(set(names)):
        raise ValueError("Choose distinct method IDs")
    overrides = checkpoints or {}
    if set(overrides) - set(names):
        raise ValueError("Checkpoint override for an unselected method")
    result = []
    for name in names:
        if name in index:
            if name in overrides:
                raise ValueError("Select the main model's weight round in Section 7")
            result.append(index[name])
        else:
            result.append(
                alignment_evaluation(
                    name,
                    root,
                    dataset,
                    checkpoint=overrides.get(name),
                    device=device,
                    control=control if name == NAME else "full",
                )
            )
    return result


def evaluate_pairs(evaluations, cases, *, external=False, chunk_size=16):
    """Bound memory on large external networks. Keep the original VA convention elsewhere."""
    from itertools import islice

    cases = iter(cases)
    offset = 0
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    while batch := list(islice(cases, chunk_size)):
        # Case seeds should not restart at each chunk boundary.
        batch = [
            dict(c, alignment_seed=c.get("alignment_seed", offset + i))
            for i, c in enumerate(batch)
        ]
        offset += len(batch)
        if external:
            # result_row masks vertex accuracy on symmetric graphs by default. The
            # external task scores planted labels on every pair. Only change the scoring mask.
            batch = [dict(c, unique=True) for c in batch]
        rows, _ = evaluate_baselines(evaluations, batch)
        yield rows


def panel_scores(rows, panel):
    """Percentages, giving each nonempty family-size cell one vote on original tasks."""
    if panel == "external":
        return 100 * rows.groupby(["method", "family"]).vertex_accuracy.mean().unstack(
            "family"
        )
    if panel == "molecular":
        return 100 * rows.groupby(
            ["method", "case_set", "level"]
        ).correct.mean().unstack(["case_set", "level"])
    keys = ["method"] + (["case_set", "level"] if "level" in rows else [])
    means = (
        rows.groupby(keys + ["family", "n"])
        .correct.mean()
        .groupby(level=list(range(len(keys))))
        .mean()
    )
    return (100 * means).rename("exact").reset_index()


def live_ranking(panels):
    """Aggregate a full original test suite for one setting, counting clean pairs once."""
    parts = []
    for panel in ("test", "transfer", "noise_test"):
        rows = panels[panel]
        if panel == "test":
            rows = rows.assign(case_set="test", level="clean")
        if panel == "noise_test":
            rows = rows.loc[
                ~((rows.case_set == "frozen pairs") & (rows.level == "clean"))
            ]
        parts.append(panel_scores(rows, panel))
    scores = pd.concat(parts).pivot(
        index="method", columns=["case_set", "level"], values="exact"
    )
    clean = scores.columns.get_level_values("level") == "clean"
    if scores.shape[1] != 27 or sum(clean) != 7 or scores.isna().any().any():
        raise ValueError(
            "A complete setting needs seven clean and twenty noisy conditions per method."
        )
    return pd.DataFrame(
        {
            "Clean": scores.loc[:, clean].mean(axis=1),
            "Noisy": scores.loc[:, ~clean].mean(axis=1),
            "Test": scores.mean(axis=1),
        }
    ).sort_values("Test", ascending=False)


def recorded_tables(root, *, include_stages=False):
    """Read the frozen comparison, verifying the separate denominators before display."""
    path = Path(root) / "comparison"

    def read(name):
        return pd.read_csv(path / (name + ".csv"))

    s = read("summary").set_index("id")
    stages = s.pop("intermediate") if "intermediate" in s else None
    if not s.index.is_unique:
        raise ValueError("Duplicate archived method")
    nb = read("notebook")
    t = ~nb.benchmark.str.contains("validation")
    clean = nb.level.eq("clean")
    if [sum(t & clean), sum(t & ~clean), sum(~t)] != [14, 40, 48]:
        raise ValueError("Incomplete notebook conditions")
    for key, mask in [
        ("test", t),
        ("clean", t & clean),
        ("noisy", t & ~clean),
        ("validation", ~t),
    ]:
        np.testing.assert_allclose(nb.loc[mask, s.index].mean(skipna=False), s[key])
    result = {"Overview": s, "Original conditions": nb}
    for file, col, count in [
        ("external", "external VA", 18),
        ("molecular", "molecular exact", 10),
    ]:
        table = read(file).set_index("method")
        if not table.index.is_unique or table.shape[1] != count:
            raise ValueError(f"Invalid {file} comparison")
        if not s.index[s[col].notna()].isin(table.index).all():
            raise ValueError(f"Missing {file} condition scores")
        np.testing.assert_allclose(
            table.mean(axis=1, skipna=False), s.loc[table.index, col]
        )
        result[col] = table
    for file in (
        "paired",
        "family_accuracy",
        "controls",
        "molecular_repair",
        "seed_summary",
        "verified_scores",
        "external_by_training",
        "redraw",
    ):
        result[file] = read(file)
    if (path / "molecular_by_training.csv").exists():
        result["molecular_by_training"] = read("molecular_by_training")
    if not include_stages:
        result["seed_summary"] = result["seed_summary"].drop(
            columns=["seed0", "seed1", "seed2"], errors="ignore"
        )
    if stages is not None and not include_stages:
        hidden = s.index[stages]
        result["Overview"] = s.drop(index=hidden)
        result["Original conditions"] = nb.drop(columns=hidden)
        for key in ("external VA", "molecular exact"):
            result[key] = result[key].drop(index=hidden, errors="ignore")
        by_fit = result["external_by_training"]
        result["external_by_training"] = by_fit.loc[~by_fit.method.isin(hidden)]
    # The run archive used "flagship" as a short column key. Present the public
    # model ID in both the selector and data frames.
    aliases = {"flagship": NAME}
    for key, original in result.items():
        table = original.rename(columns=aliases, index=aliases)
        result[key] = table
        if "method" in table:
            table["method"] = table["method"].replace(aliases)
    return result


def verify_recorded_pairs(root):
    """Recompute the two final runs from unique observations, retaining shared cases."""
    folder = Path(root) / "comparison"
    index = pd.read_csv(folder / "notebook_index.csv.gz")
    obs = pd.read_csv(folder / "flagship_observations.csv.gz")
    data = index.merge(obs[["uid", "old", "new"]], on="uid", how="left", validate="m:1")
    if data[["old", "new"]].isna().any().any():
        raise ValueError("Missing pair observations")
    data = data.loc[~((data.case_set == "frozen pairs") & (data.level == "clean"))]
    keys = ["dataset", "benchmark", "case_set", "level"]
    scores = (
        100
        * data.groupby(keys + ["family", "n"])[["old", "new"]]
        .mean()
        .groupby(keys)
        .mean()
    )
    expected = recorded_tables(root, include_stages=True)[
        "Original conditions"
    ].set_index(keys)[["restart", NAME]]
    if not scores.index.sort_values().equals(expected.index.sort_values()):
        raise ValueError("Recorded condition keys differ")
    np.testing.assert_allclose(scores.loc[expected.index], expected)
    return scores.rename(columns={"old": "restart", "new": NAME})


def recorded_markdown(root):
    """The notebook's static comparison is reproducible without evaluating models."""
    tables = recorded_tables(root)
    overview = tables["Overview"]

    def number(x):
        return "—" if pd.isna(x) else f"{x:.2f}"

    lines = []
    for category, group in overview.groupby("category", sort=False):
        lines += [
            f"#### {category}",
            "",
            "| Method or configuration | Reference + Hard families | External VA | Molecular exact | Clean | Noisy | Validation |",
            "|:--|--:|--:|--:|--:|--:|--:|",
        ]
        for key, row in group.sort_values(
            "test", ascending=False, kind="stable"
        ).iterrows():
            values = " | ".join(
                number(row[k])
                for k in (
                    "test",
                    "external VA",
                    "molecular exact",
                    "clean",
                    "noisy",
                    "validation",
                )
            )
            lines.append(f"| {row['name']} | {values} |")
        lines.append("")
    lines += [
        "#### Highest scores by benchmark and method category",
        "",
        "| Category | Benchmark | Method | Score | Coverage |",
        "|:--|:--|:--|--:|--:|",
    ]
    for category, group in overview.groupby("category", sort=False):
        for col, label in (
            ("test", "Reference + Hard families"),
            ("external VA", "External vertex accuracy"),
            ("molecular exact", "NCI + polymer exact recovery"),
        ):
            scores = group[col].dropna()
            if scores.empty:
                continue
            best = scores.max()
            names = " and ".join(group.loc[scores.index[scores == best], "name"])
            lines.append(
                f"| {category} | {label} | {names} | {number(best)}% | {len(scores)}/{len(group)} |"
            )
    lines += [
        "",
        f"#### {overview.at[NAME, 'name']} by condition",
        "",
        "Both training settings use the same adaptive checkpoint. Coverage counts configurations with complete results within each category.",
        "",
        "| Benchmark | Cases | Noise | Reference | Hard families |",
        "|:--|:--|:--|--:|--:|",
    ]
    panel = tables["Original conditions"]
    wide = panel.pivot(
        index=["benchmark", "case_set", "level"], columns="dataset", values=NAME
    )
    for (task, group, level), row in wide.iterrows():
        lines.append(
            f"| {task.replace('_', ' ')} | {group} | {level} | {number(row[FrozenDataset.REFERENCE])} | {number(row[FrozenDataset.HARD_FAMILIES])} |"
        )
    for title in ["external VA", "molecular exact"]:
        lines += [
            "",
            f"**{title[0].upper() + title[1:]} (%)**",
            "",
            "| Condition | Score |",
            "|:--|--:|",
        ]
        lines.extend(
            f"| {key} | {number(x)} |" for key, x in tables[title].loc[NAME].items()
        )
    # Embed the full matrices as collapsible Markdown so a reader of the
    # unexecuted notebook can look up scores even without the Python runtime.
    panels = []
    for dataset in FrozenDataset:
        group = panel[panel.dataset == dataset]
        for task, subset in group.groupby("benchmark", sort=False):
            data = subset.set_index(["case_set", "level"])[overview.index].T
            data.columns = [
                " ".join(dict.fromkeys(map(str, parts))) for parts in data.columns
            ]
            panels.append(
                (
                    dataset.name.replace("_", " ").title()
                    + " / "
                    + task.replace("_", " "),
                    data,
                )
            )
    panels.extend((key, tables[key]) for key in ("external VA", "molecular exact"))
    lines += [
        "",
        "#### Full condition tables",
        "",
        (
            "Expand a panel to see its scores in percent. Columns follow the case set and corruption level. "
            "The method IDs correspond to the recorded tables above. Historical diagnostics may have no live selector."
        ),
    ]
    for label, data in panels:
        lines += [
            "",
            "<details>",
            f"<summary>{label}</summary>",
            "",
            "| Category | Method ID | " + " | ".join(data.columns) + " |",
            "|:--|:--|" + "--:|" * data.shape[1],
        ]
        for key in overview.index.intersection(data.index, sort=False):
            lines.append(
                f"| {overview.at[key, 'category']} | {key} | "
                + " | ".join(number(x) for x in data.loc[key])
                + " |"
            )
        lines += ["", "</details>"]
    return "\n".join(lines)
