"""Warm-start Model A flow matching, then the original terminal objective.

Run from a source checkout with ``PYTHONPATH=src python -m
isospectral_flow_matching.training --repo-root . --output-root runs/model_a``.
The default experiment is 5,000 + 5,000 additional updates per arm and loss.
These are configurable experiment defaults, not settings specified by Model A.
"""
from __future__ import annotations

import argparse
import copy
from dataclasses import asdict, dataclass
import functools
import hashlib
import json
import math
import os
from pathlib import Path

import torch
from torch import nn

from .assets import load_baseline, load_reference_data
from .geometry import effective_generator, sample_path


@dataclass(frozen=True)
class ExperimentConfig:
    fm_updates: int = 5_000
    terminal_updates: int = 5_000
    learning_rate: float = 1e-4
    seed: int = 0
    validate_every: int = 1_000
    checkpoint_every: int = 250
    log_every: int = 50
    batch_max: int = 32
    batch_elements: int = 32_768
    evaluation_batch_size: int = 16
    activation_checkpointing: str = "off"

    def validate(self):
        for key in ("fm_updates", "terminal_updates", "validate_every", "checkpoint_every",
                    "log_every", "batch_max", "batch_elements", "evaluation_batch_size"):
            value = getattr(self, key)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{key} must be a positive integer.")
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive and finite.")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or self.seed < 0:
            raise ValueError("seed must be a nonnegative integer.")
        if self.activation_checkpointing not in {"off", "on", "auto"}:
            raise ValueError("activation_checkpointing must be off, on, or auto.")


class FlowMatchingStage(nn.Module):
    """Training adapter around exactly one existing model, without new weights.

    The legacy trainer calls forward before its loss function. Defer the single
    network evaluation until the loss sees the training permutation P. This
    avoids accidentally running all 45 terminal steps during flow matching.
    The adapter is removed at the stage boundary and is never an inference model.
    """

    supports_activation_checkpointing = True
    supports_optional_path = True

    def __init__(self, base, spectral_scores_fn):
        super().__init__()
        self.base = base
        self.spectral_scores_fn = spectral_scores_fn

    def forward(self, A, B, theta0, *, return_path=False, checkpoint_activations=False):
        if return_path:
            raise ValueError("Flow matching supervises a sampled state, not a rollout.")
        return {"base": self.base, "A": A, "B": B, "T0": theta0,
                "spectral_scores_fn": self.spectral_scores_fn}


def flow_matching_loss(output, batch, temperature):
    """Eq. (5): Frobenius squared sum per pair, averaged over the batch.

    Physical t=k/K and the existing network feature (k+1)/K are kept distinct.
    Uniform discrete step sampling aligns training with the untouched rollout.
    Target geometry is label-dependent only during training, and detached.
    """
    del temperature
    base, A, B = output["base"], output["A"], output["B"]
    single = base.single if hasattr(base, "single") else base
    count, steps = len(A), single.steps
    with torch.no_grad():
        # The legacy trainer saves/restores the global CPU/CUDA torch RNG. Its
        # graph/permutation/start sampler has a separate NumPy Generator, so
        # drawing t here does not perturb the paired control's training pairs.
        k = torch.randint(steps, (count, 1, 1), device=A.device)
        t = k.to(torch.float64) / steps
        Qt, target = sample_path(output["T0"], batch["P"], t)
        Qt, target = Qt.to(A.dtype), target.to(A.dtype)
        feature_time = (k.to(A.dtype) + 1) / steps
        S = output["spectral_scores_fn"](A, B)
    predicted = effective_generator(single, A, B, Qt, feature_time, S)
    loss = (predicted - target).square().sum(dim=(-2, -1)).mean()
    return loss, {
        "flow_matching": loss.detach(),
        "target_generator_norm": target.square().sum(dim=(-2, -1)).sqrt().mean(),
        "predicted_generator_norm": predicted.detach().square().sum(dim=(-2, -1)).sqrt().mean(),
    }


flow_matching_loss.requires_path = False


def _stage_validation(model, cases, device, *, evaluator, **kwargs):
    base = model.base if isinstance(model, FlowMatchingStage) else model
    return evaluator(base, cases, device, **kwargs)


def _sha(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def _json_identity(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _model_hash(model):
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        digest.update(name.encode())
        digest.update(str(tensor.dtype).encode())
        digest.update(str(tuple(tensor.shape)).encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def configure_execution(loss: str, device):
    """Retain each source run's deterministic/TF32 policy; record the new backend."""
    device = torch.device(device)
    if loss not in {"sr", "sre"}:
        raise ValueError("loss must be sr or sre.")
    deterministic = loss == "sre"
    if device.type == "cuda":
        previous = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
        if torch.cuda.is_initialized() and previous != ":4096:8":
            raise RuntimeError("Restart the process with CUBLAS_WORKSPACE_CONFIG=:4096:8 before CUDA use.")
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        # Preserve the completed runs' solver preference. The original trainer
        # records it in execution provenance, including after a resume.
        torch.backends.cuda.preferred_linalg_library("cusolver")
    torch.use_deterministic_algorithms(deterministic, warn_only=False)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def _fit_stage(bundle, model, data, root, config, *, stage, arm, stop_after=None):
    """Reuse the original trainer, losses, clipping, schedules and resume logic."""
    legacy = bundle.module
    fm = stage == 1 and arm == "flow_matching"
    stage_model = FlowMatchingStage(model, legacy.spectral_matching_scores) if fm else model
    objective = flow_matching_loss if fm else bundle.loss_fn
    settings = dict(
        updates=config.fm_updates if stage == 1 else config.terminal_updates,
        learning_rate=config.learning_rate, lr_min_fraction=0.05,
        batch_max=config.batch_max, batch_elements=config.batch_elements,
        temperature_start=0.5, temperature_end=0.1, gradient_clip=1.0,
        validate_every=config.validate_every, checkpoint_every=config.checkpoint_every,
        log_every=config.log_every, evaluation_batch_size=config.evaluation_batch_size,
        # One FM network evaluation needs no rollout activation checkpointing.
        activation_checkpointing="off" if fm else config.activation_checkpointing,
        validation_evaluator=functools.partial(
            _stage_validation, evaluator=legacy.evaluate_spectral_protocol),
        report_loss_curve=None,
    )
    # Each arm uses the same sampler seed, optimizer reset, LR and temperature
    # schedule at the same stage boundary. Extra FM random times never touch it.
    seed = config.seed + stage - 1
    with legacy._overflow_safe_gradient_clipping():
        run = legacy.fit(
            stage_model, objective, data.train_pools, data.validation_cases,
            device=next(model.parameters()).device, output_dir=root,
            name=f"{bundle.loss_name}_{arm}_stage{stage}", seed=seed,
            allow_new_trial=False, provider_name="model_a_source_checkout",
            stop_after=stop_after, **settings,
        )
    latest_path = Path(run["run_folder"]) / "latest.pt"
    saved = torch.load(latest_path, map_location="cpu", weights_only=True)
    if saved["step"] != run["updates"]:
        raise RuntimeError("The stage's latest checkpoint disagrees with its completed updates.")
    if stage == 1:
        # fit() restores validation-best on return. Stage 2 must instead start
        # from the actual final stage-1 update, in BOTH arms. Otherwise a strong
        # initial checkpoint could silently discard the entire FM intervention.
        stage_model.load_state_dict(saved["model"], strict=True)
    result = {
        "stage": stage, "objective": "flow_matching" if fm else "original_terminal",
        "updates": run["updates"], "scheduled_updates": settings["updates"],
        "seed": seed, "learning_rate": config.learning_rate,
        "optimizer_reset_at_start": True,
        "experiment_id": run["experiment_id"], "run_folder": run["run_folder"],
        "latest_checkpoint": str(latest_path), "latest_sha256": _sha(latest_path),
        "best_checkpoint": run["checkpoint"], "best_sha256": _sha(run["checkpoint"]),
        "best_update": run["best_step"], "best_validation_macro": run["best_validation"],
        "training_seconds": run["training_seconds"],
        "parameters": run["parameters"],
        "handoff": "latest" if stage == 1 else "validation_best",
        "handoff_model_sha256": _model_hash(model),
    }
    _json(root / "stage_result.json", result)
    return result


def _evaluate(bundle, model, data, config, name, destination):
    rows = bundle.module.evaluate_spectral_protocol(
        model, data.validation_cases, next(model.parameters()).device,
        name=name, seed=config.seed, batch_size=config.evaluation_batch_size)
    rows.to_csv(destination, index=False)
    return {"method": name, "correct": int(rows.correct.sum()), "pairs": len(rows),
            "validation_macro": float(bundle.module.validation_score(rows)),
            "pooled_accuracy": float(rows.correct.mean()),
            "validation_pairs": str(destination), "validation_pairs_sha256": _sha(destination)}


def run_paired_loss(bundle, data, output_root, config=ExperimentConfig(), *,
                    stop_after=None, allow_cpu_smoke=False):
    """Run frozen baseline, FM→terminal, and terminal→terminal for one loss.

    stop_after is an optional per-stage optimizer-update cap for resumability
    verification; it does not change the schedule or mark an unfinished run as
    completed. A later call without the cap resumes the same stage/trial.
    """
    config.validate()
    device = next(bundle.model.parameters()).device
    if device.type != "cuda" and not allow_cpu_smoke:
        raise RuntimeError("Full experiments require CUDA; CPU is reserved for bounded smoke tests.")
    if allow_cpu_smoke and (config.fm_updates > 2 or config.terminal_updates > 2
                            or len(data.validation_cases) > 4
                            or sum(map(len, data.train_pools.values())) > 4):
        raise ValueError("CPU smoke tests are limited to two updates/stage and four train/validation cases.")
    configure_execution(bundle.loss_name, device)
    parameters = sum(p.numel() for p in bundle.model.parameters())
    if parameters != 16_225:
        raise ValueError("Expected the unchanged 16,225-parameter spectral model.")
    source_state = copy.deepcopy(bundle.model.state_dict())
    source_hash = _model_hash(bundle.model)
    source_files = {p.name: _sha(p) for p in sorted(Path(__file__).parent.glob("*.py"))}
    protocol = {
        "version": 1, "proposal": "professor_Model_A_equations_3_to_6",
        "loss": bundle.loss_name, "config": asdict(config),
        "source": bundle.provenance, "data": data.provenance,
        "code_sha256": source_files, "initial_model_sha256": source_hash,
        "parameters": parameters, "cpu_smoke": bool(allow_cpu_smoke),
        "path": "Q0 exp(t log(Q0.T P)); float64, target-compatible determinant",
        "time_sampling": "k uniform in 0..44; physical t=k/45; network feature=(k+1)/45",
        "generator": "45*step_size*skew(Q.T@(A@Q@B+same_network))",
        "fm_reduction": "sum_matrix_entries_then_mean_batch",
        "stage_handoff": "latest_stage1_weights; reset_Adam; validation_best_stage2",
        "comparison": "equal_optimizer_updates_and_stage_schedules; not_equal_wall_time",
        "selection": "source_native_two_start_WL_Hungarian_anchor4_family_size_macro",
        "test_split_used": False,
    }
    identity = _json_identity(protocol)
    root = Path(output_root).resolve() / bundle.loss_name / identity[:20]
    root.mkdir(parents=True, exist_ok=True)
    # The original trainer also protects immutable provenance. This outer lock
    # prevents two processes racing across the boundary between its two stages.
    import fcntl
    with (root / "worker.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        protocol_path = root / "protocol.json"
        if protocol_path.exists() and json.loads(protocol_path.read_text()) != protocol:
            raise RuntimeError("Existing paired experiment has a different protocol.")
        _json(protocol_path, protocol)
        _json(root / "status.json", {"status": "running", "experiment_id": identity})
        try:
            baseline = _evaluate(bundle, bundle.model, data, config, "frozen_baseline",
                                 root / "frozen_validation_pairs.csv")
            results = {"frozen_baseline": baseline}
            for arm in ("flow_matching", "terminal_control"):
                # Build the exact source architecture afresh, then load the SAME
                # original best checkpoint state for each independent arm.
                model = copy.deepcopy(bundle.model)
                model.load_state_dict(source_state, strict=True)
                arm_root = root / arm
                arm_root.mkdir(exist_ok=True)
                stages = []
                for stage in (1, 2):
                    stage_root = arm_root / f"stage{stage}"
                    stage_root.mkdir(exist_ok=True)
                    stage_result = _fit_stage(bundle, model, data, stage_root, config,
                                              stage=stage, arm=arm, stop_after=stop_after)
                    stages.append(stage_result)
                    if stage_result["updates"] != stage_result["scheduled_updates"]:
                        partial = {"status": "paused", "experiment_id": identity,
                                   "root": str(root), "arm": arm, "stages": stages}
                        _json(root / "status.json", partial)
                        return partial
                metric = _evaluate(bundle, model, data, config, arm,
                                   arm_root / "validation_pairs.csv")
                metric.update(stages=stages,
                              added_updates=config.fm_updates + config.terminal_updates,
                              checkpoint=stages[-1]["best_checkpoint"],
                              checkpoint_sha256=stages[-1]["best_sha256"],
                              model_sha256=_model_hash(model))
                results[arm] = metric
                _json(arm_root / "result.json", metric)
            fm, control = results["flow_matching"], results["terminal_control"]
            result = {"status": "completed", "experiment_id": identity,
                      "root": str(root), "loss": bundle.loss_name,
                      "results": results, "test_split_used": False,
                      "comparison": {
                          "fm_minus_frozen_macro": fm["validation_macro"] - baseline["validation_macro"],
                          "control_minus_frozen_macro": control["validation_macro"] - baseline["validation_macro"],
                          "fm_minus_control_macro": fm["validation_macro"] - control["validation_macro"],
                          "fm_minus_control_correct": fm["correct"] - control["correct"],
                      }}
            _json(root / "result.json", result)
            _json(root / "status.json", {"status": "completed", "experiment_id": identity})
            return result
        except BaseException as error:
            _json(root / "status.json", {"status": "interrupted", "experiment_id": identity,
                                        "error_type": type(error).__name__, "error": str(error)})
            raise
        finally:
            # Protect the caller's baseline object as well as the on-disk inputs.
            if _model_hash(bundle.model) != source_hash:
                raise RuntimeError("The frozen baseline weights were unexpectedly modified.")


def run_experiments(repo_root, output_root, *, losses=("sr", "sre"),
                    config=ExperimentConfig(), device="cuda", dataset_path=None,
                    stop_after=None):
    """Public full-data entry point; never loads test cases into the trainer."""
    config.validate()
    device = torch.device(device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("Use a CUDA runtime for the complete paired experiment.")
    repo_root, output_root = Path(repo_root).resolve(), Path(output_root).resolve()
    losses = tuple(losses)
    if not losses or len(set(losses)) != len(losses) or set(losses) - {"sr", "sre"}:
        raise ValueError("Choose sr, sre, or both exactly once.")
    results = {}
    for loss in losses:
        configure_execution(loss, device)
        cache_root = output_root / "inputs"
        bundle = load_baseline(loss, repo_root, cache_root, device)
        data = load_reference_data(repo_root, cache_root, bundle.module, dataset_path=dataset_path)
        results[loss] = run_paired_loss(bundle, data, output_root, config, stop_after=stop_after)
        if results[loss]["status"] != "completed":
            break
    _json(output_root / "comparison.json", results)
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--output-root", type=Path, default=Path("runs/model_a"))
    parser.add_argument("--dataset-path", type=Path)
    parser.add_argument("--loss", choices=("sr", "sre", "both"), default="both")
    parser.add_argument("--fm-updates", type=int, default=5_000)
    parser.add_argument("--terminal-updates", type=int, default=5_000)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--stop-after", type=int)
    args = parser.parse_args(argv)
    config = ExperimentConfig(fm_updates=args.fm_updates, terminal_updates=args.terminal_updates,
                              learning_rate=args.learning_rate, seed=args.seed)
    result = run_experiments(args.repo_root, args.output_root,
                             losses=("sr", "sre") if args.loss == "both" else (args.loss,),
                             config=config, device=args.device, dataset_path=args.dataset_path,
                             stop_after=args.stop_after)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
