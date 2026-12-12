"""Evaluate the coset-projected flow on a frozen split with the repository's evaluation.

    python evaluate.py --dataset hard_families --split validation
    python evaluate.py --dataset hard_families --split validation --weights runs/weights/.../best.pt

Without --weights, the flow stage loads the trained spectral two-start learned flow of the
dataset and the coset stage is untrained: its correction network is near zero, so it runs
the plain sharpening iteration. That measures what the coset stage adds before any training.

Three methods run on the same pairs and device, and each is a row of the report:

    two_start_flow            the trained spectral two-start learned flow, as a baseline
    coset_flow_equal_decoding this model, its decoder limited to the coset stage's two
                              matrices: the same decoding effort as the baseline
    coset_flow                this model with its own decoder, which also tries the flow's
                              two matrices

The test split is for a final report of a model whose settings are fixed on validation;
--split test needs --confirm-test.
"""
import argparse
from pathlib import Path

import pandas as pd
import torch

from workspace import DATASETS, DEFAULT_WORK, HERE, load_dataset, load_two_start_flow, use_repo


def _arguments():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", choices=sorted(DATASETS), required=True)
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--confirm-test", action="store_true")
    parser.add_argument("--weights", default=None, help="best.pt of a train.py run.")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--repo", default=None, help="P1_Isospectral_Gradient_Flows checkout.")
    parser.add_argument("--work", default=str(DEFAULT_WORK), help="Folder for extracted datasets.")
    parser.add_argument("--output", default=str(HERE / "evaluations"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--coset-steps", type=int, default=12)
    parser.add_argument("--power", type=float, default=3.0)
    parser.add_argument("--no-color-mask", action="store_true")
    parser.add_argument("--label", default=None, help="Name of the output files.")
    return parser.parse_args()


def main():
    args = _arguments()
    if args.split == "test" and not args.confirm_test:
        raise SystemExit("The test split is held out. Pass --confirm-test for a final report.")
    repo = use_repo(args.repo)
    from graph_matching.benchmarks.evaluation import evaluate_model, validation_score
    from graph_matching.training.checkpoints import load_checkpoint

    from coset_projected_flow import CosetProjectedFlow

    data = load_dataset(repo, args.dataset, args.work)
    cases = data["validation_cases"] if args.split == "validation" else data["test_cases"]
    baseline, _ = load_two_start_flow(repo, data["dataset_id"], seed=args.seed, device=args.device)

    model = CosetProjectedFlow(seed=args.seed, coset_steps=args.coset_steps, power=args.power,
                               use_color_mask=not args.no_color_mask)
    if args.weights is None:
        model.load_flow_weights(baseline.state_dict())
        model.to(args.device).eval()
        source = "untrained coset stage"
    else:
        model, _ = load_checkpoint(model, args.weights, device=args.device, freeze=True)
        source = str(args.weights)

    frames = [evaluate_model(baseline, cases, args.device, name="two_start_flow", seed=args.seed)]
    model.decode_flow_matrices = False
    frames.append(evaluate_model(model, cases, args.device, name="coset_flow_equal_decoding",
                                 seed=args.seed))
    model.decode_flow_matrices = True
    frames.append(evaluate_model(model, cases, args.device, name="coset_flow", seed=args.seed))
    rows = pd.concat(frames, ignore_index=True)

    groups = (rows.groupby(["family", "n", "method"])["correct"].agg(["sum", "count"])
              .assign(cell=lambda t: t["sum"].astype(int).astype(str) + "/" + t["count"].astype(str))
              ["cell"].unstack("method")[[frame["method"].iloc[0] for frame in frames]])
    macro = {frame["method"].iloc[0]: 100 * validation_score(frame) for frame in frames}
    seconds = {frame["method"].iloc[0]: frame["seconds"].mean() for frame in frames
               if "seconds" in frame}
    print(f"{args.dataset} {args.split}, {len(cases)} pairs, {args.device}; coset stage: {source}")
    print(groups.to_string())
    print("macro accuracy (%):", {name: round(value, 2) for name, value in macro.items()})
    if seconds:
        print("mean seconds per pair:", {name: round(value, 4) for name, value in seconds.items()})

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    label = args.label or f"{args.dataset}_{args.split}_{'trained' if args.weights else 'untrained'}"
    rows.to_csv(output / f"{label}_rows.csv.gz", index=False)
    groups.to_csv(output / f"{label}_by_family_size.csv")
    pd.Series(macro, name="macro_percent").to_csv(output / f"{label}_macro.csv")


if __name__ == "__main__":
    main()
