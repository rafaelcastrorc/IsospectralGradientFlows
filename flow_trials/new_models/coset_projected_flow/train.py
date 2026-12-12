"""Train the coset-projected flow on a frozen dataset with the repository's trainer.

    python train.py --dataset hard_families --mode coset_stage --device cuda

Modes:
    coset_stage  The flow stage loads the trained weights of the spectral two-start learned
                 flow for the dataset and stays frozen; only the coset stage trains. The
                 recommended first run: it is the cheapest, and at update 0 the model already
                 matches the two-start flow on every pair that flow solves.
    joint        The flow stage loads the same weights and trains together with the coset
                 stage.
    scratch      Both stages train from their initialization.

The training settings are `REFERENCE_TRAINING_SETTINGS`, the settings of every reference
model, unless a flag changes one. The run folder, with latest.pt for resuming, goes under
--output; the selected weights are copied to
<output>/weights/<dataset id>/coset_projected_flow/<mode>/best.pt with a result.json.
Running the same command again resumes an interrupted run.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

import torch

from workspace import DATASETS, DEFAULT_WORK, HERE, load_dataset, load_two_start_flow, use_repo

MODES = ("coset_stage", "joint", "scratch")


def _arguments():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", choices=sorted(DATASETS), required=True)
    parser.add_argument("--mode", choices=MODES, default="coset_stage")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--repo", default=None, help="P1_Isospectral_Gradient_Flows checkout.")
    parser.add_argument("--work", default=str(DEFAULT_WORK), help="Folder for extracted datasets.")
    parser.add_argument("--output", default=str(HERE / "runs"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--updates", type=int, default=None,
                        help="Optimizer updates; the reference setting when omitted.")
    parser.add_argument("--validate-every", type=int, default=None)
    parser.add_argument("--coset-steps", type=int, default=12)
    parser.add_argument("--power", type=float, default=3.0)
    parser.add_argument("--no-color-mask", action="store_true")
    parser.add_argument("--deficit-weight", type=float, default=1.0)
    parser.add_argument("--validation-pairs-per-group", type=int, default=None,
                        help="Keep this many validation pairs of each family and size; "
                             "for a quick check only, never for a reported run.")
    return parser.parse_args()


def main():
    args = _arguments()
    repo = use_repo(args.repo)
    from graph_matching.benchmarks.methods import REFERENCE_TRAINING_SETTINGS
    from graph_matching.training.trainer import _overflow_safe_gradient_clipping, fit

    from coset_projected_flow import CosetProjectedFlow, make_coset_flow_loss

    data = load_dataset(repo, args.dataset, args.work)
    dataset_id = data["dataset_id"]
    validation_cases = data["validation_cases"]
    if args.validation_pairs_per_group is not None:
        kept, counts = [], {}
        for case in validation_cases:
            group = (case["family"], case["n"])
            counts[group] = counts.get(group, 0) + 1
            if counts[group] <= args.validation_pairs_per_group:
                kept.append(case)
        validation_cases = kept

    model = CosetProjectedFlow(seed=args.seed, coset_steps=args.coset_steps, power=args.power,
                               use_color_mask=not args.no_color_mask,
                               train_flow=args.mode != "coset_stage")
    flow_round = None
    if args.mode != "scratch":
        reference, flow_round = load_two_start_flow(repo, dataset_id, seed=args.seed, device="cpu")
        model.load_flow_weights(reference.state_dict())

    training = dict(REFERENCE_TRAINING_SETTINGS)
    if args.updates is not None:
        training["updates"] = args.updates
    if args.validate_every is not None:
        training["validate_every"] = args.validate_every
    name = f"coset_projected_flow_{args.mode}"
    run_root = Path(args.output) / dataset_id[:24] / args.mode
    with _overflow_safe_gradient_clipping():
        trained = fit(model, make_coset_flow_loss(model, deficit_weight=args.deficit_weight),
                      data["pools"]["train"], validation_cases, device=args.device,
                      output_dir=run_root, name=name, seed=args.seed, **training)

    destination = Path(args.output) / "weights" / dataset_id[:24] / "coset_projected_flow" / args.mode
    destination.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(trained["checkpoint"], destination / "best.pt")
    record = dict(
        model="coset_projected_flow", mode=args.mode, dataset_id=dataset_id, seed=args.seed,
        experiment_id=trained["experiment_id"], step=trained["best_step"],
        validation_score=trained["best_validation"],
        validation_pairs=len(validation_cases),
        sha256=hashlib.sha256((destination / "best.pt").read_bytes()).hexdigest(),
        training_seconds=trained["training_seconds"], device=str(args.device),
        model_settings=dict(coset_steps=args.coset_steps, power=args.power,
                            use_color_mask=not args.no_color_mask,
                            deficit_weight=args.deficit_weight),
        flow_round=flow_round, training=training,
    )
    (destination / "result.json").write_text(json.dumps(record, indent=2, default=str) + "\n",
                                             encoding="utf-8")
    print(f"Selected update {trained['best_step']} with validation macro accuracy "
          f"{100 * trained['best_validation']:.2f}%. Weights: {destination / 'best.pt'}")


if __name__ == "__main__":
    main()
