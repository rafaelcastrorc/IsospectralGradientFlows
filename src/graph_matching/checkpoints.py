"""Load validation-selected weights without training or writing."""
import hashlib
from pathlib import Path

import torch


def sha256_file(path):
    """Identify the exact contents of a reference archive or checkpoint."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_checkpoint(model, path, *, device, expected_id=None, expected_step=None, freeze=False):
    """Load best.pt directly, with no training or writes.

    Args:
        model: Freshly constructed model whose architecture matches the checkpoint.
        path: The best.pt file saved by `fit`.
        device: Device that runs the loaded model.
        expected_id: Required prefix of the experiment identity saved in the file.
            None accepts any identity.
        expected_step: Required optimizer update of the saved weights. None accepts any.
        freeze: Disable gradients so the loaded weights cannot be trained.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint missing: {path}. No training will be started.")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if expected_id is not None and not str(checkpoint.get("experiment_id", "")).startswith(expected_id):
        raise ValueError(f"Unexpected experiment identity in {path}")
    if expected_step is not None and checkpoint.get("step") != expected_step:
        raise ValueError(f"Expected checkpoint update {expected_step}, got {checkpoint.get('step')}: {path}")
    if "model" not in checkpoint:
        raise ValueError(f"Checkpoint does not contain model weights: {path}")
    try:
        model.load_state_dict(checkpoint["model"], strict=True)
    except RuntimeError as exc:
        raise RuntimeError(f"Checkpoint incompatible with this model architecture: {path}") from exc
    model.to(device).eval()
    if freeze:
        model.requires_grad_(False)
    metadata = {
        "checkpoint": str(path.resolve()), "sha256": sha256_file(path),
        "experiment_id": checkpoint.get("experiment_id"),
        "best_step": checkpoint.get("step"), "best_validation": checkpoint.get("score"),
    }
    return model, metadata
