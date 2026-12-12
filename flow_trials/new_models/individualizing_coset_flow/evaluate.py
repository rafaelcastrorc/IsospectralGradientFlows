"""Evaluate the individualizing coset flow on a frozen split with the repository's evaluation.

    python evaluate.py --dataset hard_families --split validation
    python evaluate.py --dataset hard_families --split validation --weights ../coset_projected_flow/runs/weights/.../best.pt

The model has the weights of the coset-projected flow. Without --weights its flow stage
loads the trained spectral two-start learned flow and its coset stage is untrained.

Rows of the report, all on the same pairs and device:

    coset_flow                 the coset-projected flow with its own decoder, as the baseline
    individualizing_flow_<k>   this model with a budget of k search states
    index_order_<k>            this model with the largest budget, its candidates tried in
                               index order instead of the order of the model's scores
    search_alone_<k>           the search with no model at all, from the two graphs

The last two rows separate what the search does from what the flow's scores add.
--split test needs --confirm-test, as in the coset-projected flow.
"""
import argparse
from pathlib import Path
import sys

import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
# The model shares the coset-projected flow's module and its workspace helpers.
sys.path.insert(0, str(HERE.parent / "coset_projected_flow"))

from workspace import DATASETS, load_dataset, load_two_start_flow, use_repo  # noqa: E402


def _arguments():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", choices=sorted(DATASETS), required=True)
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--confirm-test", action="store_true")
    parser.add_argument("--weights", default=None,
                        help="best.pt of a coset-projected flow trained with its train.py.")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--repo", default=None, help="P1_Isospectral_Gradient_Flows checkout.")
    parser.add_argument("--work", default=str(HERE / "work"), help="Folder for extracted datasets.")
    parser.add_argument("--output", default=str(HERE / "evaluations"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--search-states", type=int, nargs="+", default=[32, 256],
                        help="Search budgets to report, in increasing order.")
    parser.add_argument("--label", default=None, help="Name of the output files.")
    return parser.parse_args()


def main():
    args = _arguments()
    if args.split == "test" and not args.confirm_test:
        raise SystemExit("The test split is held out. Pass --confirm-test for a final report.")
    repo = use_repo(args.repo)
    from graph_matching.benchmarks.evaluation import (
        evaluate_model, evaluate_solver, validation_score,
    )
    from graph_matching.data.permutations import permutation_matrix
    from graph_matching.training.checkpoints import load_checkpoint

    from coset_projected_flow import CosetProjectedFlow
    from individualizing_coset_flow import IndividualizingCosetFlow, individualization_search

    data = load_dataset(repo, args.dataset, args.work)
    cases = data["validation_cases"] if args.split == "validation" else data["test_cases"]
    model = IndividualizingCosetFlow(seed=args.seed)
    if args.weights is None:
        reference, _ = load_two_start_flow(repo, data["dataset_id"], seed=args.seed, device="cpu")
        model.load_flow_weights(reference.state_dict())
        model.to(args.device).eval()
        source = "untrained coset stage"
    else:
        model, _ = load_checkpoint(model, args.weights, device=args.device, freeze=True)
        source = str(args.weights)
    largest = max(args.search_states)

    def with_search(states, scored, name):
        model.search_states, model.score_candidates = states, scored
        return evaluate_model(model, cases, args.device, name=name, seed=args.seed)

    def search_alone(A, B):
        indices, _ = individualization_search(A, B, max_states=largest)
        return None if indices is None else permutation_matrix(indices)

    # The same weights in the coset-projected flow, whose decoder has no search.
    baseline = CosetProjectedFlow(seed=args.seed)
    baseline.load_state_dict(model.state_dict())
    baseline.to(args.device).eval()
    frames = [evaluate_model(baseline, cases, args.device, name="coset_flow", seed=args.seed)]
    frames += [with_search(states, True, f"individualizing_flow_{states}")
               for states in args.search_states]
    frames.append(with_search(largest, False, f"index_order_{largest}"))
    frames.append(evaluate_solver(search_alone, cases, name=f"search_alone_{largest}",
                                  seed=args.seed))
    rows = pd.concat(frames, ignore_index=True)
    names = [frame["method"].iloc[0] for frame in frames]

    groups = (rows.groupby(["family", "n", "method"])["correct"].agg(["sum", "count"])
              .assign(cell=lambda t: t["sum"].astype(int).astype(str) + "/" + t["count"].astype(str))
              ["cell"].unstack("method")[names])
    macro = {name: 100 * validation_score(frame) for name, frame in zip(names, frames)}
    seconds = {name: frame["seconds"].mean() for name, frame in zip(names, frames)}
    print(f"{args.dataset} {args.split}, {len(cases)} pairs, {args.device}; coset stage: {source}")
    print(groups.to_string())
    print("macro accuracy (%):", {name: round(value, 2) for name, value in macro.items()})
    print("mean seconds per pair:", {name: round(value, 4) for name, value in seconds.items()})

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    label = args.label or f"{args.dataset}_{args.split}_{'trained' if args.weights else 'untrained'}"
    rows.to_csv(output / f"{label}_rows.csv.gz", index=False)
    groups.to_csv(output / f"{label}_by_family_size.csv")
    pd.Series(macro, name="macro_percent").to_csv(output / f"{label}_macro.csv")


if __name__ == "__main__":
    main()
