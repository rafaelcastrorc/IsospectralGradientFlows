"""Evaluate the proximal coset flow on noisy copies of a frozen validation split.

    python evaluate_noise.py --dataset reference
    python evaluate_noise.py --dataset reference --weights runs/weights/.../best.pt --draws 3

The noisy pairs are built as the repository's noise benchmark builds them
(`make_noisy_cases`, with the seed and levels of `noise_pairs/noise_pairs.json`), so draw
d of a level is the benchmark's draw d. A pair is correct when the returned permutation
maps A exactly onto the clean graph that the noisy B came from.

Rows, on the same pairs and device:

    two_start_flow       the trained spectral two-start learned flow
    proximal_coset_flow  this model; without --weights its flow stage has the two-start
                         flow's stored weights and its second stage is untrained

For context the script also prints the repository's stored results of a few methods on the
same levels and draws (`benchmark_results/<dataset>/noise_validation`).
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
# The model shares the coset-projected flow's module and its workspace helpers.
sys.path.insert(0, str(HERE.parent / "coset_projected_flow"))

from workspace import DATASETS, load_dataset, load_two_start_flow, use_repo  # noqa: E402

STORED_METHODS = ("spectral_two_start_learned_flow", "double_bracket_flow_matching",
                  "spectral_score_network", "spectral_scores", "grampa", "faq_spectral",
                  "faq_convex")


def _arguments():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", choices=sorted(DATASETS), required=True)
    parser.add_argument("--levels", nargs="+", default=None,
                        help="Noise levels; the benchmark's levels when omitted.")
    parser.add_argument("--draws", type=int, default=1,
                        help="Noisy copies per pair and level; the benchmark has 3.")
    parser.add_argument("--weights", default=None, help="best.pt of a train.py run.")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--repo", default=None, help="P1_Isospectral_Gradient_Flows checkout.")
    parser.add_argument("--work", default=str(HERE / "work"), help="Folder for extracted datasets.")
    parser.add_argument("--output", default=str(HERE / "evaluations"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--pairs-per-group", type=int, default=None,
                        help="Keep this many pairs of each family and size; for a quick check.")
    parser.add_argument("--label", default=None, help="Name of the output files.")
    return parser.parse_args()


def _stored_results(repo, dataset_id, levels, draws):
    """Percent correct by method and level of the stored noise benchmark, same draws."""
    folder = Path(repo) / "benchmark_results" / dataset_id[:24] / "noise_validation"
    if not (folder / "pairs.csv.gz").is_file():
        return None
    pairs = pd.read_csv(folder / "pairs.csv.gz")
    frames = []
    for method in STORED_METHODS:
        path = folder / method / "results.csv.gz"
        if path.is_file():
            rows = pd.read_csv(path)
            described = pairs.iloc[rows["pair"].to_numpy()].reset_index(drop=True)
            frames.append(pd.concat([rows[["method", "correct"]], described], axis=1))
    if not frames:
        return None
    rows = pd.concat(frames, ignore_index=True)
    rows = rows[(rows["case_set"] == "frozen pairs") & (rows["draw"] < draws)
                & rows["level"].isin(levels)]
    return (rows.groupby(["method", "level"])["correct"].mean().mul(100).unstack("level")
            .reindex(index=[m for m in STORED_METHODS if m in set(rows["method"])],
                     columns=levels))


def main():
    args = _arguments()
    repo = use_repo(args.repo)
    from graph_matching.benchmarks.evaluation import evaluate_model
    from graph_matching.benchmarks.noise_benchmark import make_noisy_cases
    from graph_matching.benchmarks.noise_inputs import spectral_radius
    from graph_matching.training.checkpoints import load_checkpoint

    from proximal_coset_flow import ProximalCosetFlow

    settings = json.loads((repo / "noise_pairs" / "noise_pairs.json").read_text())["settings"]
    levels = args.levels or settings["noise_levels"]
    data = load_dataset(repo, args.dataset, args.work)
    cases = data["validation_cases"]
    if args.pairs_per_group is not None:
        kept, counts = [], {}
        for case in cases:
            group = (case["family"], case["n"])
            counts[group] = counts.get(group, 0) + 1
            if counts[group] <= args.pairs_per_group:
                kept.append(case)
        cases = kept

    baseline, _ = load_two_start_flow(repo, data["dataset_id"], seed=args.seed, device=args.device)
    model = ProximalCosetFlow(seed=args.seed)
    if args.weights is None:
        model.load_flow_weights(baseline.state_dict())
        model.to(args.device).eval()
        source = "untrained second stage"
    else:
        model, _ = load_checkpoint(model, args.weights, device=args.device, freeze=True)
        source = str(args.weights)

    frames = []
    for level in levels:
        for draw in range(1 if level == "clean" else args.draws):
            noisy = make_noisy_cases(cases, level, draw, settings["seed"], spectral_radius)
            for name, method in (("two_start_flow", baseline), ("proximal_coset_flow", model)):
                rows = evaluate_model(method, noisy, args.device, name=name, seed=args.seed)
                frames.append(rows.assign(level=level, draw=draw))
            done = pd.concat(frames[-2:])
            print(f"{level} draw {draw}: " + ", ".join(
                f"{name} {100 * part['correct'].mean():.1f}%"
                for name, part in done.groupby("method", sort=False)), flush=True)
    rows = pd.concat(frames, ignore_index=True)

    def table(column):
        return (rows.groupby(["method", "level"], sort=False)[column].mean().mul(100)
                .unstack("level").reindex(columns=levels).round(1))

    print(f"\n{args.dataset} validation, {len(cases)} pairs before noise, {args.draws} draw(s), "
          f"{args.device}; second stage: {source}")
    print("correct (%):")
    print(table("correct").to_string())
    print("no more mismatches than the planted permutation (%):")
    print(table("as_good_as_planted").to_string())
    vertex = rows.dropna(subset=["vertex_accuracy"])
    print("vertices mapped as planted, asymmetric graphs (%):")
    print((vertex.groupby(["method", "level"], sort=False)["vertex_accuracy"].mean().mul(100)
           .unstack("level").reindex(columns=levels).round(1)).to_string())
    by_family = (rows.groupby(["method", "level", "family"], sort=False)["correct"].mean()
                 .mul(100).round(0).unstack("family"))
    print("correct by family (%):")
    print(by_family.to_string())
    stored = None if args.pairs_per_group else _stored_results(repo, data["dataset_id"],
                                                               levels, args.draws)
    if stored is not None:
        print("stored results of the repository on the same levels and draws, correct (%):")
        print(stored.round(1).to_string())

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    label = args.label or f"{args.dataset}_noise_{'trained' if args.weights else 'untrained'}"
    rows.to_csv(output / f"{label}_rows.csv.gz", index=False)
    table("correct").to_csv(output / f"{label}_correct_by_level.csv")
    by_family.to_csv(output / f"{label}_correct_by_family.csv")
    if stored is not None:
        stored.to_csv(output / f"{label}_stored_reference.csv")


if __name__ == "__main__":
    main()
