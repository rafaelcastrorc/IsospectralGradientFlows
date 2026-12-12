"""Train the proximal coset flow on a frozen dataset with the repository's trainer.

    python train.py --dataset reference --mode second_stage --device cuda

Modes:
    second_stage  The flow stage loads the trained weights of the spectral two-start
                  learned flow for the dataset and stays frozen; the two tracks of the
                  second stage train. The recommended first run.
    joint         The flow stage loads the same weights and trains with the tracks. Only
                  this mode lets the flow stage adapt to the ungated spectral scores that
                  it reads on noisy pairs.
    scratch       Everything trains from its initialization.

--coset-weights starts the flow stage and the orthogonal track from a trained
coset-projected flow (best.pt of its train.py) in place of the two-start flow's weights.

The trainer samples isomorphic pairs; the model swaps edges of B in --noise-probability
of each training batch. Validation, which selects the saved weights, runs on the frozen
validation pairs and on their noisy copies at --validation-noise-levels, built as the
noise benchmark builds its draw 0, so the selected update is the best on clean and noisy
pairs together. The score is the macro accuracy over family and size of `correct`, which
for a noisy pair asks for the clean graph's permutation.

The training settings are `REFERENCE_TRAINING_SETTINGS` unless a flag changes one. The run
folder, with latest.pt for resuming, goes under --output; the selected weights are copied
to <output>/weights/<dataset id>/proximal_coset_flow/<mode>/best.pt with a result.json.
Running the same command again resumes an interrupted run.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys

import torch

HERE = Path(__file__).resolve().parent
# The model shares the coset-projected flow's module and its workspace helpers.
sys.path.insert(0, str(HERE.parent / "coset_projected_flow"))

from workspace import DATASETS, load_dataset, load_two_start_flow, use_repo  # noqa: E402

MODES = ("second_stage", "joint", "scratch")


def _arguments():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", choices=sorted(DATASETS), required=True)
    parser.add_argument("--mode", choices=MODES, default="second_stage")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--repo", default=None, help="P1_Isospectral_Gradient_Flows checkout.")
    parser.add_argument("--work", default=str(HERE / "work"), help="Folder for extracted datasets.")
    parser.add_argument("--output", default=str(HERE / "runs"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--updates", type=int, default=None,
                        help="Optimizer updates; the reference setting when omitted.")
    parser.add_argument("--validate-every", type=int, default=None)
    parser.add_argument("--coset-weights", default=None,
                        help="best.pt of a coset-projected flow to start from.")
    parser.add_argument("--noise-probability", type=float, default=0.5)
    parser.add_argument("--bandwidth-start", type=float, default=0.2)
    parser.add_argument("--bandwidth-end", type=float, default=0.02)
    parser.add_argument("--deficit-weight", type=float, default=1.0)
    parser.add_argument("--validation-noise-levels", nargs="*", default=["1 swap", "2%", "5%"])
    parser.add_argument("--validation-pairs-per-group", type=int, default=None,
                        help="Keep this many validation pairs of each family and size; "
                             "for a quick check only, never for a reported run.")
    return parser.parse_args()


def main():
    args = _arguments()
    repo = use_repo(args.repo)
    from graph_matching.benchmarks.methods import REFERENCE_TRAINING_SETTINGS
    from graph_matching.benchmarks.noise_benchmark import make_noisy_cases
    from graph_matching.benchmarks.noise_inputs import spectral_radius
    from graph_matching.training.trainer import _overflow_safe_gradient_clipping, fit

    from proximal_coset_flow import ProximalCosetFlow, make_proximal_flow_loss

    data = load_dataset(repo, args.dataset, args.work)
    dataset_id = data["dataset_id"]
    clean_cases = data["validation_cases"]
    if args.validation_pairs_per_group is not None:
        kept, counts = [], {}
        for case in clean_cases:
            group = (case["family"], case["n"])
            counts[group] = counts.get(group, 0) + 1
            if counts[group] <= args.validation_pairs_per_group:
                kept.append(case)
        clean_cases = kept
    noise_seed = json.loads((repo / "noise_pairs" / "noise_pairs.json").read_text())["settings"]["seed"]
    validation_cases = list(clean_cases)
    for level in args.validation_noise_levels:
        validation_cases += make_noisy_cases(clean_cases, level, 0, noise_seed, spectral_radius)

    model = ProximalCosetFlow(seed=args.seed, train_flow=args.mode != "second_stage",
                              noise_probability=args.noise_probability,
                              bandwidth_start=args.bandwidth_start,
                              bandwidth_end=args.bandwidth_end)
    flow_round = None
    if args.coset_weights is not None:
        checkpoint = torch.load(args.coset_weights, map_location="cpu", weights_only=True)
        model.load_coset_flow_weights(checkpoint["model"])
    elif args.mode != "scratch":
        reference, flow_round = load_two_start_flow(repo, dataset_id, seed=args.seed, device="cpu")
        model.load_flow_weights(reference.state_dict())

    training = dict(REFERENCE_TRAINING_SETTINGS)
    if args.updates is not None:
        training["updates"] = args.updates
    if args.validate_every is not None:
        training["validate_every"] = args.validate_every
    name = f"proximal_coset_flow_{args.mode}"
    run_root = Path(args.output) / dataset_id[:24] / args.mode
    with _overflow_safe_gradient_clipping():
        trained = fit(model, make_proximal_flow_loss(model, deficit_weight=args.deficit_weight),
                      data["pools"]["train"], validation_cases, device=args.device,
                      output_dir=run_root, name=name, seed=args.seed, **training)

    destination = Path(args.output) / "weights" / dataset_id[:24] / "proximal_coset_flow" / args.mode
    destination.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(trained["checkpoint"], destination / "best.pt")
    record = dict(
        model="proximal_coset_flow", mode=args.mode, dataset_id=dataset_id, seed=args.seed,
        experiment_id=trained["experiment_id"], step=trained["best_step"],
        validation_score=trained["best_validation"],
        validation_pairs=len(validation_cases), clean_validation_pairs=len(clean_cases),
        validation_noise_levels=args.validation_noise_levels,
        sha256=hashlib.sha256((destination / "best.pt").read_bytes()).hexdigest(),
        training_seconds=trained["training_seconds"], device=str(args.device),
        model_settings=dict(noise_probability=args.noise_probability,
                            bandwidth_start=args.bandwidth_start,
                            bandwidth_end=args.bandwidth_end,
                            deficit_weight=args.deficit_weight),
        coset_weights=args.coset_weights, flow_round=flow_round, training=training,
    )
    (destination / "result.json").write_text(json.dumps(record, indent=2, default=str) + "\n",
                                             encoding="utf-8")
    print(f"Selected update {trained['best_step']} with validation macro accuracy "
          f"{100 * trained['best_validation']:.2f}% on {len(validation_cases)} clean and noisy "
          f"pairs. Weights: {destination / 'best.pt'}")


if __name__ == "__main__":
    main()
