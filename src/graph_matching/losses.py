"""Trajectory and soft-assignment losses, and the reference objectives."""
import math

import torch

from .models.flows import _positive_integer


def log_sinkhorn(scores, temperature=0.2, iterations=50):
    """Return log soft assignments after alternating row/column normalization."""
    if scores.ndim < 2 or scores.shape[-1] != scores.shape[-2] or scores.shape[-1] < 1:
        raise ValueError("Sinkhorn expects square score matrices.")
    temperature = float(temperature)
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be finite and positive.")
    iterations = _positive_integer(iterations, "iterations")
    z = scores / temperature
    for _ in range(iterations):
        z = z - torch.logsumexp(z, dim=-1, keepdim=True)
        z = z - torch.logsumexp(z, dim=-2, keepdim=True)
    return z


def _loss_inputs(batch):
    A, B, P = batch["A"], batch["B"], batch["P"]
    if A.ndim != 3 or A.shape != B.shape or A.shape != P.shape:
        raise ValueError("A, B, and P must be equally shaped [batch,n,n] tensors.")
    n = A.shape[-1]
    if A.shape[-2] != n or n < 2:
        raise ValueError("Losses require square matrices with n >= 2.")
    unique = batch["unique"].reshape(-1).to(dtype=A.dtype, device=A.device)
    if unique.shape != (A.shape[0],):
        raise ValueError("unique must contain one mask value per graph pair.")
    denominator = B.square().sum(dim=(-2, -1)).clamp_min(torch.finfo(B.dtype).eps)
    return A, B, P, unique, denominator


def path_losses(path, batch):
    """Differentiable components; later flow steps have weights proportional to k²."""
    A, B, P, unique, denominator = _loss_inputs(batch)
    if path.ndim != 4 or path.shape[1] == 0 or path.shape[0] != A.shape[0] or path.shape[2:] != A.shape[1:]:
        raise ValueError("path must be [batch,steps,n,n] with at least one step.")
    n = A.shape[-1]
    weights = torch.square(torch.arange(1, path.shape[1] + 1, dtype=A.dtype, device=A.device))
    weights = weights / torch.sum(weights)
    residual = A[:, None] - (path @ B[:, None]) @ path.transpose(-2, -1)
    reconstruction = .5 * torch.sum(torch.square(residual), dim=(-2, -1)) / denominator[:, None]
    nonnegative = torch.sum(torch.square(path.clamp_max(0)), dim=(-2, -1)) / n
    supervision = torch.sum(torch.square(path - P[:, None]), dim=(-2, -1)) / (2 * n)
    # Symmetric graphs may have several correct permutations; do not enforce one label.
    supervision = supervision * unique[:, None]
    return {name: torch.mean(torch.sum(values * weights[None], dim=1))
            for name, values in (("path_reconstruction", reconstruction),
                                 ("path_nonnegative", nonnegative),
                                 ("path_supervision", supervision))}


def assignment_losses(scores, batch, temperature, iterations=50):
    """Differentiable graph error, entropy, and masked supervision on soft assignments."""
    A, B, P, unique, denominator = _loss_inputs(batch)
    if scores.shape != A.shape:
        raise ValueError("scores must have the same [batch,n,n] shape as A.")
    n = A.shape[-1]
    log_assignment = log_sinkhorn(scores, temperature, iterations)
    assignment = torch.exp(log_assignment)
    residual = A - (assignment @ B) @ assignment.transpose(-2, -1)
    reconstruction = torch.mean(.5 * torch.sum(torch.square(residual), dim=(-2, -1)) / denominator)
    entropy = torch.mean(-torch.sum(assignment * log_assignment, dim=(-2, -1)) / (n * math.log(n)))
    cross_entropy = -torch.sum(P * log_assignment, dim=(-2, -1)) / n
    supervision = torch.mean(unique * cross_entropy)
    return {"terminal_reconstruction": reconstruction, "terminal_entropy": entropy,
            "terminal_supervision": supervision}


def reference_flow_loss(output, batch, temperature):
    """Original joint objective for the flow and its second network."""
    parts = {**path_losses(output["path"], batch),
             **assignment_losses(output["scores"], batch, temperature)}
    loss = (parts["path_reconstruction"] + parts["path_nonnegative"]
            + parts["path_supervision"] + parts["terminal_reconstruction"]
            + 0.05 * parts["terminal_entropy"] + parts["terminal_supervision"])
    return loss, {name: value.detach() for name, value in {**parts, "loss": loss}.items()}


def reference_score_loss(output, batch, temperature):
    """Original terminal objective for the scoring-only network."""
    parts = {name: batch["A"].new_zeros(()) for name in
             ("path_reconstruction", "path_nonnegative", "path_supervision")}
    parts.update(assignment_losses(output["scores"], batch, temperature))
    loss = (parts["terminal_reconstruction"] + 0.05 * parts["terminal_entropy"]
            + parts["terminal_supervision"])
    return loss, {name: value.detach() for name, value in {**parts, "loss": loss}.items()}
