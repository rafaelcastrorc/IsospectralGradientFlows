"""Rounds of trained weights of the reference models, one folder per training run.

The weights of a model trained on one dataset live in
`<root>/<dataset id prefix>/<model name>/round_<k>/`. Each round holds `best.pt` and
`round.json`, which records the experiment identifier, the selected update, the
validation score, the SHA-256 hash of the weights, the dataset, and the training
settings; other files of a round are kept as records. Retraining adds a round; earlier
rounds never change.
"""
import json
from pathlib import Path
import re
import shutil

import torch

from .checkpoints import load_checkpoint, sha256_file
from .trainer import _overflow_safe_gradient_clipping, check_cuda_training, fit


def model_folder(root, dataset_id, name):
    """Folder of one model's rounds for one dataset.

    Args:
        root: The repository's `trained_weights` folder.
        dataset_id: Identifier of the dataset the model is trained on, or its first 24
            characters, such as `FrozenDataset.REFERENCE`.
        name: Key of the model in `REFERENCE_MODELS`.
    """
    return Path(root) / dataset_id[:24] / name


def round_folders(folder):
    """Round folders of one model, from oldest to latest; unfinished `.partial` copies are skipped."""
    folder = Path(folder)
    rounds = [(int(match[1]), path) for path in (folder.iterdir() if folder.is_dir() else ())
              if path.is_dir() and (match := re.fullmatch(r"round_(\d+)", path.name))]
    return [path for _, path in sorted(rounds)]


def load_round(model, folder, *, dataset_id, device, freeze=True, final=False):
    """Load and optionally freeze the weights of one round after checking them against its record.

    Args:
        model: Freshly built model of the round's architecture.
        folder: The round folder.
        dataset_id: Identifier of the dataset in use, or its first 24 characters; the round
            must be trained on it.
        device: Device that runs the loaded model.

    Returns:
        The model and the metadata of `load_checkpoint`, with the round number.
    """
    folder = Path(folder)
    record = json.loads((folder / "round.json").read_text(encoding="utf-8"))
    if not record["dataset_id"].startswith(dataset_id):
        raise ValueError(f"Round trained on dataset {record['dataset_id'][:24]}, "
                         f"not {dataset_id[:24]}: {folder}")
    if final and record["step"] != record["training"]["updates"]:
        record = {**record, **record["final"]}
        path = folder / "final.pt"
    else:
        path = folder / "best.pt"
    if sha256_file(path) != record["sha256"]:
        raise ValueError(f"Weights differ from their round record: {path}")
    model, metadata = load_checkpoint(model, path, expected_id=record["experiment_id"],
                                      expected_step=record["step"], freeze=freeze, device=device)
    return model, {**metadata, "round": record["round"]}


def load_latest_rounds(reference_models, root, dataset_id, *, seed, device):
    """Load and freeze the latest round of every model trained on one dataset.

    Args:
        reference_models: `REFERENCE_MODELS`, or a subset of it.
        root: The repository's `trained_weights` folder.
        dataset_id: Identifier of the dataset in use, or its first 24 characters, such as
            `FrozenDataset.REFERENCE`.
        seed: Initialization seed of the freshly built models the weights load into.
        device: Device that runs the loaded models.

    Returns:
        The loaded models and their `load_round` metadata, both keyed by name, and the
        names of the models with no round for this dataset. A model's variants load the
        same round, under "<name>_<suffix>".
    """
    models, checkpoints, missing = {}, {}, []
    for name, entry in reference_models.items():
        rounds = round_folders(model_folder(root, dataset_id, name))
        if not rounds:
            missing.append(name)
            continue
        builds = {name: {}, **{f"{name}_{suffix}": options
                               for suffix, options in entry.variants.items()}}
        for method, options in builds.items():
            models[method], checkpoints[method] = load_round(
                entry.build(seed=seed, **options), rounds[-1], dataset_id=dataset_id,
                device=device)
    return models, checkpoints, missing


def check_retraining(names, reference_models, *, full_frozen_dataset):
    """Refuse to retrain unknown models, or to add rounds trained on partial or custom data.

    A round is selected on its dataset's validation pairs and stored under that dataset,
    so it must be trained on a complete frozen dataset.

    Args:
        names: Names of the models to retrain.
        reference_models: `REFERENCE_MODELS`.
        full_frozen_dataset: Whether the selected data is a complete frozen dataset (not
            a quick check and not a custom dataset).
    """
    unknown = [name for name in names if name not in reference_models]
    if unknown:
        raise ValueError(f"Unknown reference models: {unknown}. Choose from {list(reference_models)}.")
    if names and not full_frozen_dataset:
        raise ValueError("Retrain reference models on a full frozen dataset, not a quick check "
                         "or a custom dataset.")


def warm_start(model, folder, dataset_id, parent="latest"):
    """Copy a selected checkpoint into a new model, preserving its trainable parameter mask."""
    rounds = round_folders(folder)
    if not rounds:
        raise FileNotFoundError(f"No round to continue in {folder}")
    source = rounds[-1] if parent == "latest" else Path(folder) / f"round_{parent}"
    model, info = load_round(model, source, dataset_id=dataset_id, device="cpu", freeze=False)
    model.train()
    return {key: info[key] for key in ("round", "sha256", "experiment_id", "best_step")}


def save_final(folder, record, state):
    """Keep the last update separately when validation chose an earlier checkpoint."""
    if state["step"] != record["training"]["updates"] or state.get("experiment_id", record["experiment_id"]) != record["experiment_id"]:
        raise ValueError("Final checkpoint does not match this training run")
    if state["step"] != record["step"]:
        path = Path(folder) / "final.pt"
        torch.save(dict(model=state["model"], step=state["step"],
                        experiment_id=record["experiment_id"]), path)
        record["final"] = dict(step=state["step"], sha256=sha256_file(path))


def train_round(folder, model, loss_fn, train_pools, validation_cases, *, training, dataset_id,
                device, run_root, seed, runtime, source, fit_fn=None, parent=None, keep_final=False,
                make_optimizer=None):
    """Train a model with `fit` and save its validation-selected weights as the next round.

    A model with `training_stages` > 1 is trained in stages, one `fit` run each with the
    training settings and a fresh optimizer: `model.start_stage(k)` prepares stage k, and
    each stage starts from the weights the previous one selected. The weights of the last
    stage are the round's weights.

    The round is written to a `.partial` folder and renamed when complete, so an
    interrupted copy never becomes the latest round. An interrupted training run resumes
    from `run_root / "round_<k>"` when called again.

    Args:
        folder: The model's folder of rounds (`model_folder`).
        model: Freshly built model.
        loss_fn: Training objective of the model.
        train_pools: Training structures by graph size.
        validation_cases: Validation pairs that select the checkpoint.
        training: Complete training settings for `fit`, recorded with the round.
        dataset_id: Full identifier of the training dataset.
        device: Training device.
        run_root: Folder of the training runs; round k trains in its `round_<k>` folder.
        seed: Seed passed to `fit`; build `model` from the same seed.
        runtime: The notebook runtime, which names the provider and checks CUDA.
        source: Description of the run, recorded with the round.
        fit_fn: Optional training protocol with the same checkpoint result as fit.
        make_optimizer: Function from (parameters, lr) to a fresh optimizer, called with the
            learning rate of `training`. None uses the Adam of `fit`.

    Returns:
        The new round folder.
    """
    folder = Path(folder)
    rounds = round_folders(folder)
    number = int(rounds[-1].name.removeprefix("round_")) + 1 if rounds else 1
    check_cuda_training(training, train_pools, device=device, runtime=runtime)
    stages = int(getattr(model, "training_stages", 1))
    stage_records = []
    for stage in range(stages):
        output_dir = Path(run_root) / f"round_{number}"
        name = folder.name
        if stages > 1:
            model.start_stage(stage)
            output_dir, name = output_dir / f"stage_{stage}", f"{name} stage {stage}"
        optimizer = None
        if make_optimizer is not None:
            optimizer = make_optimizer(model.parameters(), lr=training["learning_rate"])
        train = fit if fit_fn is None else fit_fn
        extra = {} if optimizer is None else dict(optimizer=optimizer)
        with _overflow_safe_gradient_clipping():
            trained = train(model, loss_fn, train_pools, validation_cases, device=device,
                            output_dir=output_dir, name=name, seed=seed,
                            provider_name=runtime.name, **extra, **training)
        stage_records.append(dict(stage=stage, experiment_id=trained["experiment_id"],
                                  step=trained["best_step"],
                                  validation_score=trained["best_validation"]))
    if stages > 1:
        model.start_stage(None)
    destination = folder / f"round_{number}"
    staging = destination.with_name(f"{destination.name}.partial")
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True)
    shutil.copyfile(trained["checkpoint"], staging / "best.pt")
    record = dict(
        model=folder.name, round=number, experiment_id=trained["experiment_id"],
        step=trained["best_step"], validation_score=trained["best_validation"],
        sha256=sha256_file(staging / "best.pt"), dataset_id=dataset_id, source=source,
        training=training,
    )
    if parent is not None:
        record["parent"] = parent
    if keep_final and record["step"] != training["updates"]:
        latest = Path(trained["checkpoint"]).with_name("latest.pt")
        save_final(staging, record, torch.load(latest, weights_only=True, map_location="cpu"))
    if optimizer is not None:
        record["optimizer"] = type(optimizer).__name__
    if stages > 1:
        record["stages"] = stage_records
    (staging / "round.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    staging.rename(destination)
    return destination


def train_flow_round(name, entry, root, dataset_id, train_pools, validation_cases, *,
                     noise_root, device, run_root, runtime, start_from=None, base_round=1):
    """Reproduce a shorter flow protocol and publish it through the usual round writer."""
    from ..benchmarks.noise_benchmark import make_noisy_cases
    from ..benchmarks.noise_inputs import FrozenNoiseInputs, spectral_radius
    from ..models.spectral_two_start_flow import SpectralTwoStartFlow
    from .trainer import fit_noisy_flow

    model = entry.build(seed=0)
    coset = name in ("coset_projected_flow", "proximal_coset_flow")
    parent = None
    if start_from is not None:
        parent = warm_start(model, model_folder(root, dataset_id, name), dataset_id, start_from)
    elif name != "assignment_flow":
        folder = model_folder(root, dataset_id, "spectral_two_start_learned_flow") / f"round_{base_round}"
        base, _ = load_round(SpectralTwoStartFlow(), folder, dataset_id=dataset_id, device="cpu")
        if coset:
            model.load_flow_weights(base.state_dict())
        else:
            model.load_state_dict(base.state_dict())
    validation = list(validation_cases)
    if name != "coset_projected_flow":
        inputs = FrozenNoiseInputs(noise_root, dataset_id[:24])
        if coset:
            for level in ("1 swap", "2%", "5%"):
                validation.extend(make_noisy_cases(validation_cases, level, 0,
                                                   inputs.settings.seed, spectral_radius))
        else:
            radius = next(inputs.case_sets("validation", validation_cases, (), 1)).spectral_radius
            validation = [make_noisy_cases(validation_cases, level, 0, inputs.settings.seed, radius)
                          for level in ("clean", "1 swap", "2%", "5%")]
    return train_round(
        model_folder(root, dataset_id, name), model, entry.make_loss(model), train_pools,
        validation, training=entry.training, dataset_id=dataset_id, device=device,
        run_root=run_root, seed=0 if coset else 20261212, runtime=runtime,
        source=f"Retrained {name} on {device}", fit_fn=fit if coset else fit_noisy_flow,
        parent=parent, keep_final=name in ("quadratic_cayley_flow", "robust_cayley_flow",
                                           "coset_projected_flow", "proximal_coset_flow"))


class _ZeroField(torch.nn.Module):
    def forward(self, a, b, theta, *args):
        return torch.zeros_like(theta)


class _SpectralStarts(torch.nn.Module):
    def forward(self, a, b, theta, spectral):
        count = len(theta) // 2
        return torch.cat([spectral[:count], theta[:count]])


class _SpectralOnly(torch.nn.Module):
    def forward(self, a, b, theta):
        from ..models.flow_prior import flow_prior
        return flow_prior(a, b)


def ablation_models(root, dataset_id, device):
    """Build independent diagnostic variants of the latest rounds for Sections 12.6–7."""
    from ..benchmarks.methods import TRAINED_MODELS
    from ..models.individualizing_coset_flow import IndividualizingCosetFlow

    models = {}
    for name, label in (("assignment_flow", "assignment"), ("robust_cayley_flow", "robust"),
                        ("quadratic_cayley_flow", "quadratic"), ("coset_projected_flow", "coset"),
                        ("proximal_coset_flow", "proximal")):
        entry = TRAINED_MODELS[name]
        folder = round_folders(model_folder(root, dataset_id, name))[-1]
        record = json.loads((folder / "round.json").read_text())
        models[label], _ = load_round(entry.build(seed=0), folder, dataset_id=dataset_id, device=device)
        if label == "assignment":
            for key, steps, learned in (("assignment_prior", 0, False),
                                        ("assignment_support", 8, False), ("assignment_one", 1, True)):
                variant = entry.build(seed=0, learned=learned)
                variant.load_state_dict(models[label].state_dict())
                variant.steps = steps
                models[key] = variant
            continue
        models[label + "_last"], _ = load_round(entry.build(seed=0), folder, dataset_id=dataset_id,
                                               device=device, final=True)
        if label in ("coset", "proximal"):
            initial = entry.build(seed=0)
            if "parent" in record:
                warm_start(initial, folder.parent, dataset_id, record["parent"]["round"])
            else:
                initial.single.load_state_dict(models[label].single.state_dict())
            models[label + "_initial"] = initial

    for key, states, order in (("individual32", 32, True), ("individual_index", 256, False),
                               ("individual256", 256, True)):
        variant = IndividualizingCosetFlow(train_flow=False, search_states=states,
                                          score_candidates=order)
        variant.load_state_dict(models["coset"].state_dict())
        models[key] = variant
    fixed = TRAINED_MODELS["proximal_coset_flow"].build(seed=0)
    fixed.single = _SpectralStarts()
    fixed.coset.network = _ZeroField()
    fixed.stochastic.network = _ZeroField()
    models["proximal_fixed"] = fixed
    models["prior_only"] = _SpectralOnly()
    frozen = TRAINED_MODELS["quadratic_cayley_flow"].build(seed=0)
    base = model_folder(root, dataset_id, "spectral_two_start_learned_flow")
    models["enhanced_frozen"], _ = load_round(frozen, base / "round_1", dataset_id=dataset_id,
                                              device=device)
    return {name: model.to(device).eval().requires_grad_(False) for name, model in models.items()}
