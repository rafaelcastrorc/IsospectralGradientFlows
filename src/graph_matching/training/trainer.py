"""Train any model and loss; checkpoint, resume, and select by validation.

`fit(model, loss_fn, ...)` accepts a PyTorch model and loss. The model receives
`A, B, T0` and returns a score tensor or a dictionary containing `scores` and any
tensors needed by the loss. The loss receives `output, batch, temperature` and
returns a scalar or a scalar with metrics. The trainer fingerprints the initial
model state, source, loss, optimizer, data, and settings; reconstruct the same
setup to resume. These definitions keep the source they had in the research
notebook, so runs started there resume unchanged.
"""
from contextlib import contextmanager
import copy
import json
import math
from pathlib import Path
import random
import time
import warnings

import numpy as np
import pandas as pd
import torch

from ..benchmarks.evaluation import _forward_with_path, evaluate_model, model_dtype, synchronize, validation_score
from ..identity import _backend_identity, _data_fingerprint, _fingerprint, _optimizer_fingerprint
from ..data.pairs import make_case, sample_training_batch


def _random_states():
    numpy_state = np.random.get_state()
    state = dict(
        python=random.getstate(), torch=torch.get_rng_state(),
        numpy=(numpy_state[0], numpy_state[1].tolist(), *numpy_state[2:]),
    )
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    if torch.backends.mps.is_available():
        state["mps"] = torch.mps.get_rng_state()
    return state


def _restore_random_states(state, *, backend_changed=False):
    random.setstate(state["python"])
    name, values, position, gaussian, cached = state["numpy"]
    np.random.set_state((name, np.asarray(values, dtype=np.uint32), position, gaussian, cached))

    def restore(set_state, saved, label, *args):
        try:
            set_state(saved.cpu(), *args)
        except RuntimeError:
            if not backend_changed:
                raise
            warnings.warn(f"Could not restore the {label} RNG format. Using the seeded RNG.")

    restore(torch.set_rng_state, state["torch"], "CPU")
    if "cuda" in state and torch.cuda.is_available():
        # A checkpoint may come from a machine with a different number of GPUs.
        for index, value in enumerate(state["cuda"][:torch.cuda.device_count()]):
            restore(torch.cuda.set_rng_state, value, f"CUDA device {index}", index)
    if "mps" in state and torch.backends.mps.is_available():
        restore(torch.mps.set_rng_state, state["mps"], "MPS")


def _cpu_state(model):
    return {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}


def _checkpoint_to_cpu(value):
    """Serialize model and optimizer tensors independently of the training device."""
    if torch.is_tensor(value):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {key: _checkpoint_to_cpu(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_checkpoint_to_cpu(item) for item in value)
    return value


def _save_checkpoint(path, contents):
    temporary = path.with_suffix(".tmp")
    torch.save(contents, temporary)
    temporary.replace(path)


def _checkpoint_matches_run(saved_settings, settings):
    saved_portable = saved_settings.get("portable_resume")
    if saved_portable is not None:
        return saved_portable in (
            settings["portable_resume"], settings["portable_v4"], settings["portable_v3"],
            settings["portable_v2"], settings["portable_v1"]
        )
    # Runtime-bound checkpoints also require the original environment and component hashes.
    return saved_settings == {
        **{key: value for key, value in settings.items()
           if key not in {"portable_resume", "portable_v1", "portable_v2", "portable_v3",
                          "portable_v4", "previous_model_fingerprint"}},
        "model_fingerprint": settings["previous_model_fingerprint"],
        "training_fingerprint": saved_settings.get("training_fingerprint"),
    }


def _find_training_checkpoint(run_root, run_dir, settings, incoming, *, allow_new_trial):
    """Choose the newest compatible checkpoint, preferring the local copy at equal steps."""
    local = run_dir / "latest.pt"
    candidates = [local] if local.is_file() else []
    candidates.extend(sorted(run_root.glob("*/latest.pt")))
    explicit = None
    imported = set()
    if incoming is not None:
        source = Path(incoming).expanduser()
        if source.is_file():
            explicit = source
            paths = [source]
        elif source.is_dir():
            paths = sorted(source.rglob("latest.pt"))
            if not paths:
                raise FileNotFoundError(f"No latest.pt training checkpoints in {source}")
        else:
            raise FileNotFoundError(f"Resume input missing: {source}")
        imported = {path.resolve() for path in paths}
        candidates.extend(paths)

    found_import = False
    selected, selected_path = None, None
    for path in dict.fromkeys(path.resolve() for path in candidates):
        direct = path == local.resolve() or (explicit is not None and path == explicit.resolve())
        sidecar = path.parent / "settings.json"
        if not direct and sidecar.is_file():
            # A session can stop while writing the sidecar. latest.pt is self-contained.
            try:
                hint = json.loads(sidecar.read_text())
            except json.JSONDecodeError:
                hint = None
            if isinstance(hint, dict) and not _checkpoint_matches_run(hint, settings):
                continue
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        saved_settings = checkpoint.get("settings")
        if not isinstance(saved_settings, dict) or "optimizer" not in checkpoint:
            if direct:
                raise ValueError(f"{path} has no training state. Transfer latest.pt to resume.")
            continue
        if not _checkpoint_matches_run(saved_settings, settings):
            if direct:
                raise ValueError(
                    f"{path} does not match this model, loss, optimizer, data, or training settings. "
                    "A latest.pt without a portable_resume record resumes only on the runtime "
                    "that wrote it: resume it there once and transfer the latest.pt it then writes."
                )
            continue
        if checkpoint.get("experiment_id") != _fingerprint(saved_settings.get("portable_resume", saved_settings)):
            raise ValueError(f"Checkpoint experiment identity does not match its settings: {path}")
        found_import |= path in imported
        if selected is None or checkpoint["step"] > selected["step"]:
            selected, selected_path = checkpoint, path

    if incoming is not None and not found_import and not allow_new_trial:
        raise ValueError(f"No compatible training checkpoint in {incoming}. "
                         "Use the same experiment settings as the source run.")
    return selected, selected_path


def _resolve_activation_checkpointing(model, device, policy, largest_batch_elements):
    """Resolve the execution policy without adding it to model or experiment identity."""
    if policy not in {"auto", "on", "off"}:
        raise ValueError("activation_checkpointing must be auto, on, or off.")
    if not getattr(model, "supports_activation_checkpointing", False):
        if policy != "auto":
            raise ValueError("This model does not expose activation checkpointing controls.")
        return None
    if policy != "auto":
        return policy == "on"
    if device.type != "cuda":
        return True
    free_bytes, _ = torch.cuda.mem_get_info(device)
    # Leave room for allocator workspaces and other processes. The OOM retry covers
    # estimates that are too low and memory pressure that changes after this query.
    required = max(24 * 1024**3, 2 * model.activation_memory_estimate(largest_batch_elements))
    return free_bytes < required


def _training_execution(device, provider_name, policy, enabled):
    execution = dict(provider=provider_name, activation_checkpointing=dict(policy=policy, enabled=enabled))
    if device.type == "cuda":
        preferred_linalg = getattr(torch.backends.cuda, "preferred_linalg_library", None)
        execution.update(gpu=torch.cuda.get_device_name(device), cuda=torch.version.cuda,
                         linalg_backend=preferred_linalg().name.lower() if preferred_linalg else None)
    return execution


def _gradients_with_oom_retry(compute_gradients, optimizer, checkpoint_activations, retry_cuda_oom):
    """Retry a failed gradient pass before the caller updates the optimizer."""
    if not retry_cuda_oom:
        return compute_gradients(checkpoint_activations), False
    state = _random_states()
    try:
        return compute_gradients(checkpoint_activations), False
    except torch.cuda.OutOfMemoryError:
        pass
    # Leave the exception handler so the failed graph can be released. Clear any
    # partial gradients and replay the exact same batch and RNG state.
    optimizer.zero_grad(set_to_none=True)
    torch.cuda.empty_cache()
    _restore_random_states(state)
    return compute_gradients(True), True


def fit(model, loss_fn, train_pools, validation_cases, *, device,
        output_dir, name="learned_flow", seed=0, updates=20_000,
        learning_rate=3e-4, lr_min_fraction=0.05, batch_max=32, batch_elements=32768,
        temperature_start=0.5, temperature_end=0.1, gradient_clip=1.0,
        validate_every=1000, checkpoint_every=250, log_every=50,
        evaluation_batch_size=16, optimizer=None, resume_from=None, allow_new_trial=False,
        report_loss_curve=None, activation_checkpointing="auto", provider_name=None):
    """Train any model and loss callable; restore the best validation weights.

    model(A, B, T0) may return a score tensor or a dict containing scores.
    loss_fn(output, batch, temperature) returns a scalar, or (scalar, metrics).
    Construct the same initial model to resume.

    Args:
        model: Freshly built model, or the same initial model when resuming.
        loss_fn: Training objective.
        train_pools: Training structures by graph size; batches draw pairs from them.
        validation_cases: Frozen validation pairs that select the checkpoint.
        device: Training device.
        output_dir: Folder of the run folders; each run gets a folder named by its identity.
        name: Name shown in progress messages.
        seed: Seed of the batch sampling, the loss probe and the Python, NumPy and PyTorch
            random states during training. The model arrives already initialized; build it
            from the same seed.
        updates: Number of optimizer updates.
        learning_rate: Learning rate at the first update; it decays along a cosine.
        lr_min_fraction: Learning rate at the last update, as a fraction of the first.
        batch_max: Largest number of pairs in a training batch.
        batch_elements: Largest batch size times n squared, which bounds memory for large n.
        temperature_start: Sinkhorn temperature at the first update.
        temperature_end: Sinkhorn temperature at the last update.
        gradient_clip: Largest gradient norm.
        validate_every: Updates between validation checks.
        checkpoint_every: Updates between saves of latest.pt.
        log_every: Updates between training-loss log lines.
        evaluation_batch_size: Largest number of pairs per validation forward pass.
        optimizer: Optimizer to use instead of Adam at `learning_rate`.
        resume_from: A latest.pt, or a folder searched for latest.pt files, to resume from.
            The runs already in `output_dir` are always considered.
        allow_new_trial: With a resume folder, start a run that has no matching checkpoint
            instead of raising; sweeps use this.
        report_loss_curve: Function called with the run folder, the training history and
            the loss history at each checkpoint save, or None. Given one, the trainer also
            measures the objective on a fixed training sample and on validation at each
            validation check.
        activation_checkpointing: "on" always uses activation checkpointing and "off"
            never does. "auto" uses it off CUDA; on CUDA it uses it when free memory is
            below the estimate for the largest batch, and retries a batch with it after an
            out-of-memory error. Models without the option accept only "auto".
        provider_name: Name of the runtime provider, recorded with the run.
    """
    device = torch.device(device)
    run_root = Path(output_dir)
    sizes = sorted(n for n, records in train_pools.items() if records)
    if not sizes or not validation_cases:
        raise ValueError("Training and validation sets must be nonempty.")
    for value in (updates, batch_max, batch_elements, validate_every, checkpoint_every,
                  log_every, evaluation_batch_size):
        if int(value) != value or value < 1:
            raise ValueError("Training counts and intervals must be positive integers.")
    if (learning_rate <= 0 or not 0 <= lr_min_fraction <= 1 or gradient_clip <= 0
            or temperature_start <= 0 or temperature_end <= 0):
        raise ValueError("Use positive learning rate, gradient clip, and temperatures.")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model.to(device)
    dtype = model_dtype(model)
    if optimizer is None:
        optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    base_lrs = [group["lr"] for group in optimizer.param_groups]
    run_settings = dict(updates=updates, base_lrs=base_lrs, lr_min_fraction=lr_min_fraction,
                        batch_max=batch_max, batch_elements=batch_elements,
                        temperature_start=temperature_start, temperature_end=temperature_end,
                        gradient_clip=gradient_clip, seed=seed, dtype=str(dtype),
                        validate_every=validate_every, checkpoint_every=checkpoint_every,
                        log_every=log_every, evaluation_batch_size=evaluation_batch_size,
                        data_fingerprint=_data_fingerprint(train_pools, validation_cases))
    portable_resume = dict(
        version=5, **run_settings,
        model_fingerprint=_fingerprint(model, portable=True),
        loss_fingerprint=_fingerprint(loss_fn, portable=True),
        optimizer_fingerprint=_optimizer_fingerprint(optimizer, model, portable=True),
        training_fingerprint=_fingerprint(fit, sample_training_batch,
                                          evaluate_model, validation_score, portable=True),
    )
    # Version 4 runs differ only in the columns of evaluation rows (no noise or
    # assignment-quality scores); training, validation accuracy and checkpoint selection are
    # the same, so a version 4 run resumes when its model, loss, optimizer and data
    # fingerprints still match.
    portable_v4 = {
        **portable_resume,
        "version": 4,
        "training_fingerprint": "7214c31e03448e3c02091e5b9fe1d4fd7d4a08676dd5c3553b6fe65881130519",
    }
    # Reconstruct the verified predecessor with the same initial weights. Checking its
    # full fingerprint keeps different widths, seeds, losses, and implementations distinct.
    predecessor = vars(type(model)).get("checkpoint_predecessor")
    previous_model = predecessor(model) if predecessor is not None else model
    previous_class = vars(type(previous_model)).get("previous_checkpoint_class", type(previous_model))
    portable_v1 = dict(
        version=1, **run_settings,
        model_fingerprint=_fingerprint(previous_model, portable=True, model_class=previous_class),
        loss_fingerprint=portable_resume["loss_fingerprint"],
        optimizer_fingerprint=portable_resume["optimizer_fingerprint"],
        # Trainer fingerprint recorded by version-1 checkpoints. Since then the model changed
        # only in whether it stores the flow path, which leaves updates and numerics unchanged.
        training_fingerprint="a01b77d17f094864b6a92b96a63e7500ce1fbdc4233db2c7e555ccb73d922b9f",
    )
    # Published trainer fingerprints pair with the predecessor model. Version 3
    # introduced loss diagnostics, and version 2 checkpoints still carry validation accuracy.
    portable_v3 = {
        **portable_resume,
        "version": 3,
        "model_fingerprint": _fingerprint(previous_model, portable=True),
        "training_fingerprint": "4fbd3817ecb7901c13ea1c7376812ca535839a820b81bada8f70957111897f6d",
    }
    portable_v2 = {
        **portable_v3,
        "version": 2,
        "training_fingerprint": "f1a5d19e94797873126dbe469cc792d637f7631075e4a306f87dc2fc372277bb",
    }
    backend = _backend_identity(device)
    largest_batch_elements = max(max(1, min(batch_max, batch_elements // n**2)) * n**2 for n in sizes)
    checkpoint_activations = _resolve_activation_checkpointing(
        model, device, activation_checkpointing, largest_batch_elements
    )
    execution = _training_execution(device, provider_name, activation_checkpointing, checkpoint_activations)
    settings = dict(
        **run_settings, portable_resume=portable_resume, backend=backend,
        model_fingerprint=_fingerprint(model), loss_fingerprint=_fingerprint(loss_fn),
        optimizer_fingerprint=_optimizer_fingerprint(optimizer, model),
        portable_v1=portable_v1, portable_v2=portable_v2, portable_v3=portable_v3,
        portable_v4=portable_v4,
        previous_model_fingerprint=_fingerprint(previous_model, model_class=previous_class),
    )
    experiment_id = _fingerprint(portable_resume)
    output_dir = run_root / experiment_id[:24]
    latest_path, best_path = output_dir / "latest.pt", output_dir / "best.pt"
    saved, source_path = _find_training_checkpoint(
        run_root, output_dir, settings, resume_from, allow_new_trial=allow_new_trial)
    if saved is None and best_path.exists():
        raise FileNotFoundError(f"Missing latest checkpoint in {output_dir}; refusing to overwrite best.pt.")
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"[{name}] experiment {experiment_id[:24]}: {output_dir.resolve()}", flush=True)
    history, validation, loss_history = [], [], []
    diagnostics = {}
    if report_loss_curve is not None:
        # A separate generator fixes the training probe without consuming optimizer samples.
        probe_rng = np.random.default_rng(seed)
        train_probe = [
            make_case(train_pools[n][index], probe_rng, case_id=f"loss-probe-{n}-{index}")
            for n in sizes
            for index in probe_rng.choice(
                len(train_pools[n]), size=min(evaluation_batch_size, len(train_pools[n])),
                replace=False,
            )
        ]
        # Hold the temperature fixed so annealing cannot masquerade as overfitting.
        diagnostics = dict(loss_fn=loss_fn, loss_temperature=temperature_start)
    completed, best_step, best_score, best_state = 0, 0, -1.0, None
    training_seconds = 0.0
    runtime_history = [dict(after_update=0, backend=backend, execution=execution)]

    if saved is not None:
        if not 0 <= saved["step"] <= updates or not 0 <= saved["best_step"] <= saved["step"]:
            raise ValueError("Checkpoint contains invalid training steps.")
        model.load_state_dict(saved["model"])
        # Restore momentum from the checkpoint and keep the destination's kernel implementation.
        kernel_options = [{key: group[key] for key in ("foreach", "fused") if key in group}
                          for group in optimizer.param_groups]
        optimizer.load_state_dict(saved["optimizer"])
        for group, options in zip(optimizer.param_groups, kernel_options):
            for key in ("foreach", "fused"):
                group.pop(key, None)
            group.update(options)
        completed, best_step, best_score = saved["step"], saved["best_step"], saved["best_score"]
        best_state = saved["best_model"]
        history, validation = saved["history"], saved["validation"]
        loss_history = list(saved.get("loss_history", ()))
        training_seconds = saved["training_seconds"]
        rng.bit_generator.state = saved["sampling_rng"]
        previous_backend = saved["settings"]["backend"]
        runtime_history = list(saved.get("runtime_history", [dict(after_update=0, backend=previous_backend)]))
        previous_execution = runtime_history[-1].get("execution", {})
        # Older checkpoints did not record the CUDA device. Restore their RNG state
        # when possible while allowing a different GPU to use its seeded RNG format.
        cuda_changed = device.type == "cuda" and any(
            previous_execution.get(key) != execution.get(key) for key in ("gpu", "cuda")
        )
        backend_changed = previous_backend != backend or cuda_changed
        if backend_changed or previous_execution != execution:
            runtime_history.append(dict(after_update=completed, backend=backend, execution=execution))
        _restore_random_states(saved["random_states"], backend_changed=backend_changed)
        print(f"[{name}] loaded {source_path}", flush=True)
        print(f"[{name}] " + ("training already completed; loading best weights." if completed == updates
                             else f"resuming after update {completed}/{updates}."), flush=True)

    def save():
        _save_checkpoint(latest_path, dict(
            experiment_id=experiment_id, model=_cpu_state(model),
            optimizer=_checkpoint_to_cpu(optimizer.state_dict()),
            step=completed, best_step=best_step, best_score=best_score,
            best_model=best_state, settings=settings, runtime_history=runtime_history,
            history=history, validation=validation, loss_history=loss_history,
            training_seconds=training_seconds,
            sampling_rng=copy.deepcopy(rng.bit_generator.state), random_states=_random_states(),
        ))
        _save_checkpoint(best_path, dict(experiment_id=experiment_id, model=best_state,
                                         step=best_step, score=best_score))
        pd.DataFrame(history).to_csv(output_dir / "training.csv", index=False)
        pd.DataFrame(validation).to_csv(output_dir / "validation.csv", index=False)
        if loss_history and report_loss_curve is not None:
            report_loss_curve(output_dir, history, loss_history)

    def record_loss(validation_loss):
        probe = evaluate_model(
            model, train_probe, device, batch_size=evaluation_batch_size,
            measure_matches=False, **diagnostics,
        )
        loss_history.append(dict(
            step=completed, training_loss=probe.attrs["objective_loss"],
            validation_loss=validation_loss, temperature=temperature_start,
            training_pairs=len(train_probe), validation_pairs=len(validation_cases),
        ))

    def validate():
        nonlocal best_score, best_step, best_state
        state = _random_states()
        try:
            rows = evaluate_model(model, validation_cases, device, name=name,
                                  seed=seed, batch_size=evaluation_batch_size, **diagnostics)
            if diagnostics:
                record_loss(rows.attrs["objective_loss"])
        finally:
            _restore_random_states(state)
        score = validation_score(rows)
        validation.append(dict(step=completed, macro=score,
                               correct=int(rows.correct.sum()), pairs=len(rows)))
        if score > best_score:
            best_score, best_step, best_state = score, completed, _cpu_state(model)
        print(f"[{name}] validation {completed}: macro={score:.4f}; "
              f"best={best_score:.4f} at {best_step}", flush=True)

    (output_dir / "model.txt").write_text(repr(model), encoding="utf-8")
    (output_dir / "settings.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    needs_loss_point = bool(
        saved is not None and diagnostics and
        (not loss_history or loss_history[-1]["step"] != completed)
    )
    if saved is None:
        validate()
    elif needs_loss_point:
        # Measure the recovered weights at their saved update without altering rankings.
        state = _random_states()
        try:
            rows = evaluate_model(
                model, validation_cases, device, batch_size=evaluation_batch_size,
                measure_matches=False, **diagnostics,
            )
            record_loss(rows.attrs["objective_loss"])
        finally:
            _restore_random_states(state)
    # A transferred checkpoint is copied into the writable workspace before training resumes.
    if saved is None or source_path != latest_path.resolve() or completed == updates or needs_loss_point:
        save()
    return_path = getattr(loss_fn, "requires_path", True)

    def compute_gradients(use_checkpoint):
        A, B, T0 = (batch[key] for key in ("A", "B", "T0"))
        if use_checkpoint is None:
            output = _forward_with_path(model, A, B, T0, return_path=return_path)
        else:
            output = model(A, B, T0, return_path=return_path, checkpoint_activations=use_checkpoint)
        result = loss_fn(output, batch, temperature)
        loss, metrics = result if isinstance(result, tuple) else (result, {})
        if loss.ndim != 0 or not torch.isfinite(loss):
            raise FloatingPointError(f"Loss must be a finite scalar; failed at update {step}.")
        loss.backward()
        gradient_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), gradient_clip, error_if_nonfinite=True)
        return loss.detach(), metrics, gradient_norm

    for step in range(completed + 1, updates + 1):
        synchronize(device)
        started = time.perf_counter()
        n = sizes[int(rng.integers(len(sizes)))]
        batch_size = max(1, min(batch_max, batch_elements // n**2))
        arrays = sample_training_batch(train_pools[n], batch_size, rng)
        batch = {key: torch.as_tensor(value, dtype=dtype, device=device)
                 for key, value in arrays.items()}
        progress = (step - 1) / max(1, updates - 1)
        temperature = temperature_start + progress * (temperature_end - temperature_start)
        scale = lr_min_fraction + (1 - lr_min_fraction) * 0.5 * (1 + math.cos(math.pi * progress))
        for group, base_lr in zip(optimizer.param_groups, base_lrs):
            group["lr"] = base_lr * scale
        model.train()
        optimizer.zero_grad(set_to_none=True)
        retry_cuda_oom = (
            activation_checkpointing == "auto" and device.type == "cuda" and checkpoint_activations is False
        )
        (loss, metrics, gradient_norm), fell_back = _gradients_with_oom_retry(
            compute_gradients, optimizer, checkpoint_activations, retry_cuda_oom
        )
        if fell_back:
            checkpoint_activations = True
            execution = _training_execution(device, provider_name, activation_checkpointing, True)
            runtime_history.append(dict(after_update=completed, backend=backend, execution=execution,
                                        reason="cuda_oom"))
            print(f"[{name}] Update {step} retried with activation checkpointing after CUDA ran out of memory.",
                  flush=True)
        optimizer.step()
        if not torch.stack([torch.isfinite(p).all() for p in model.parameters()]).all():
            raise FloatingPointError(f"Nonfinite model parameters at update {step}.")
        synchronize(device)
        training_seconds += time.perf_counter() - started
        completed = step
        history.append({"step": step, "n": n, "batch_size": batch_size, "temperature": temperature,
                        "learning_rate": optimizer.param_groups[0]["lr"],
                        "gradient_norm": float(gradient_norm), "training_seconds": training_seconds,
                        **{key: float(value) for key, value in metrics.items()}, "loss": float(loss)})
        if step == 1 or step % log_every == 0 or step == updates:
            print(f"[{name}] {step}/{updates}: loss={float(loss):.5f}; n={n}; batch={batch_size}", flush=True)
        if step % validate_every == 0 or step == updates:
            validate()
        if step % checkpoint_every == 0 or step % validate_every == 0 or step == updates:
            save()
    model.load_state_dict(best_state)
    model.eval()
    return dict(model=model, name=name, seed=seed, parameters=sum(p.numel() for p in model.parameters()),
                best_step=best_step, best_validation=best_score, updates=completed,
                training_seconds=training_seconds, history=pd.DataFrame(history),
                validation=pd.DataFrame(validation), checkpoint=str(best_path),
                experiment_id=experiment_id, run_folder=str(output_dir))


@contextmanager
def _overflow_safe_gradient_clipping():
    """Recover finite L2 norms that overflow the standard PyTorch calculation."""
    original = torch.nn.utils.clip_grad_norm_

    def clip(parameters, max_norm, norm_type=2.0, error_if_nonfinite=False, foreach=None):
        params = [parameters] if isinstance(parameters, torch.Tensor) else list(parameters)
        try:
            return original(params, max_norm, norm_type=norm_type,
                            error_if_nonfinite=error_if_nonfinite, foreach=foreach)
        except RuntimeError as error:
            if (not error_if_nonfinite or float(norm_type) != 2.0
                    or 'The total norm of order' not in str(error)
                    or 'non-finite' not in str(error)):
                raise
            grads = [p.grad.detach() for p in params if p.grad is not None]
            if not grads:
                raise
            # PyTorch checks the norm before scaling. Keep CUDA gradients on their device
            # and use the CPU for mixed devices or devices without float64 support.
            device = grads[0].device
            if device.type != "cuda" or any(grad.device != device for grad in grads):
                device = torch.device("cpu")
            local_grads = [(grad.to(device=device), torch.complex128 if grad.is_complex() else torch.float64)
                           for grad in grads]
            norms = [torch.linalg.vector_norm(grad, dtype=dtype) for grad, dtype in local_grads]
            total = float(torch.linalg.vector_norm(torch.stack(norms)))
            if not math.isfinite(total):
                raise
            coefficient = min(float(max_norm) / (total + 1e-6), 1.0)
            with torch.no_grad():
                # Scale in wide precision too so a tiny coefficient cannot round to zero.
                for grad, (local, dtype) in zip(grads, local_grads):
                    scaled = local.to(dtype=dtype, copy=True).mul_(coefficient)
                    if grad.device != device:
                        # Cast on the CPU before copying to a device such as MPS.
                        scaled = scaled.to(dtype=grad.dtype)
                    grad.copy_(scaled)
            print(f"[gradient clipping] Recovered L2 norm overflow on {device}: {total:.6e}", flush=True)
            return torch.tensor(total, dtype=torch.float64)

    torch.nn.utils.clip_grad_norm_ = clip
    try:
        yield
    finally:
        torch.nn.utils.clip_grad_norm_ = original


def check_cuda_training(settings, train_pools, *, device, runtime):
    """Check the CUDA linear solve at every training shape before a run starts.

    The solve kernel can depend on both the graph size and the batch size, so a failing
    build stops here instead of partway through training. Does nothing on other devices.

    Args:
        settings: Training settings for `fit`. `batch_max` and `batch_elements` set the
            batch size for each graph size.
        train_pools: Training structures by graph size.
        device: Training device.
        runtime: The notebook runtime, whose `configure_torch` runs the check.
    """
    if torch.device(device).type != "cuda":
        return
    solve_shapes = [(max(1, min(settings["batch_max"], settings["batch_elements"] // n**2)), n)
                    for n in sorted(train_pools)]
    runtime.configure_torch(check_cuda=True, cuda_solve_shapes=solve_shapes)


def _swap_training_edges(B, rng):
    """Draw one of the four training levels without changing the clean loss target."""
    from ..benchmarks.noise_benchmark import edge_swap_count
    from ..data.graphs import normalize_adjacency

    level = rng.choice(("clean", "1 swap", "2%", "5%"), p=(.4, .2, .2, .2))
    if level == "clean":
        return B
    raw = (B != 0).astype(np.float32)
    i, j = np.triu_indices(len(B), 1)
    edges, absent = np.flatnonzero(raw[i, j]), np.flatnonzero(raw[i, j] == 0)
    count = min(len(edges), len(absent), edge_swap_count(level, len(edges)))
    if not count:
        return B
    for choices, value in ((edges, 0), (absent, 1)):
        k = rng.choice(choices, count, replace=False)
        raw[i[k], j[k]] = raw[j[k], i[k]] = value
    return normalize_adjacency(raw)


def fit_noisy_flow(model, loss_fn, train_pools, validation_groups, *, device, output_dir,
                   name, seed, provider_name, **settings):
    """Cayley and Assignment protocol. Each validation level gets equal weight.

    The graph sampler and edge swaps share one stream. Save that stream with Adam so
    a resumed run sees the same pairs. The ordinary fit protocol stays unchanged.
    """
    cases = [case for group in validation_groups for case in group]
    identity = _fingerprint(model, loss_fn, fit_noisy_flow, _swap_training_edges,
                            sample_training_batch, evaluate_model, validation_score,
                            _data_fingerprint(train_pools, cases), name, settings, seed,
                            portable=True)
    folder = Path(output_dir) / identity[:24]
    folder.mkdir(parents=True, exist_ok=True)
    latest, best = folder / "latest.pt", folder / "best.pt"
    model.to(device)
    rng = np.random.default_rng(seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=settings["learning_rate"])
    start, high, selected = 0, -1., 0
    if latest.exists():
        state = torch.load(latest, map_location="cpu", weights_only=True)
        if state["experiment_id"] != identity or not best.exists():
            raise ValueError(f"Incomplete or incompatible training run in {folder}")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        rng.bit_generator.state = state["rng"]
        start, high, selected = state["step"] + 1, state["high"], state["selected"]

    sizes = sorted(train_pools)
    updates = settings["updates"]
    for step in range(start, updates + 1):
        if step:
            model.train()
            n = int(rng.choice(sizes))
            count = max(1, min(settings["batch_max"], settings["batch_elements"] // (n*n)))
            arrays = sample_training_batch(train_pools[n], count, rng)
            noisy = np.stack([_swap_training_edges(b, rng) for b in arrays["B"]])
            clean = {k: torch.as_tensor(v, device=device) for k, v in arrays.items()}
            progress = (step - 1) / max(1, updates - 1)
            minimum = settings["lr_min_fraction"]
            scale = minimum + (1 - minimum) * .5 * (1 + math.cos(math.pi * progress))
            optimizer.param_groups[0]["lr"] = settings["learning_rate"] * scale
            temperature = (settings["temperature_start"] * (1 - progress)
                           + settings["temperature_end"] * progress)
            optimizer.zero_grad(set_to_none=True)
            output = model(clean["A"], torch.as_tensor(noisy, device=device), clean["T0"])
            loss, _ = loss_fn(output, clean, temperature)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite loss at update {step}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), settings["gradient_clip"],
                                           error_if_nonfinite=True)
            optimizer.step()
            if step % settings["log_every"] == 0:
                print(f"[{name}] update {step}: loss={loss.item():.5f}", flush=True)
        if step % settings["validate_every"] == 0 or step == updates:
            model.eval()
            scores = []
            for group in validation_groups:
                rows = evaluate_model(model, group, device, name=name,
                                      batch_size=settings["evaluation_batch_size"])
                if not rows.finite_scores.all():
                    raise FloatingPointError(f"Nonfinite validation scores at update {step}")
                scores.append(validation_score(rows))
            score = sum(scores) / len(scores)
            if score > high:
                high, selected = score, step
                _save_checkpoint(best, dict(model=_cpu_state(model), experiment_id=identity,
                                            step=step, score=score))
            print(f"[{name}] validation {step}: {score:.5f}, selected {selected}", flush=True)
        if step % settings["checkpoint_every"] == 0 or step == updates:
            _save_checkpoint(latest, dict(model=_cpu_state(model), experiment_id=identity,
                                          optimizer=optimizer.state_dict(), rng=rng.bit_generator.state,
                                          step=step, high=high, selected=selected))
    return dict(checkpoint=best, experiment_id=identity, best_step=selected, best_validation=high)
