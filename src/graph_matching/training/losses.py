"""Trajectory and soft-assignment losses, and the reference objectives."""
import math

import numpy as np
import torch

from ..data.graphs import has_odd_automorphism
from ..models.flows import _positive_integer
from ..solvers.spectral import anchored_spectral_scores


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
    """Joint objective of `ReferenceLearnedFlow`: the path losses plus the terminal losses, terminal entropy weighted 0.05."""
    parts = {**path_losses(output["path"], batch),
             **assignment_losses(output["scores"], batch, temperature)}
    loss = (parts["path_reconstruction"] + parts["path_nonnegative"]
            + parts["path_supervision"] + parts["terminal_reconstruction"]
            + 0.05 * parts["terminal_entropy"] + parts["terminal_supervision"])
    return loss, {name: value.detach() for name, value in {**parts, "loss": loss}.items()}


def reference_score_loss(output, batch, temperature):
    """Terminal objective of the networks without a flow (the recovery network and the
    spectral score networks): Sinkhorn reconstruction, 0.05 times the entropy, and
    supervision."""
    parts = {name: batch["A"].new_zeros(()) for name in
             ("path_reconstruction", "path_nonnegative", "path_supervision")}
    parts.update(assignment_losses(output["scores"], batch, temperature))
    loss = (parts["terminal_reconstruction"] + 0.05 * parts["terminal_entropy"]
            + parts["terminal_supervision"])
    return loss, {name: value.detach() for name, value in {**parts, "loss": loss}.items()}


def make_anchor_supervised_loss(model, unmarked_probability=0.5):
    """Reference score objective on spectral scores with sampled true anchors.

    Each training pair is unmarked with probability `unmarked_probability`; otherwise
    it marks between one and ceil(log2 n) vertices of A together with their planted
    matches in B. Evaluation outputs, which already contain scores, use the reference
    score objective directly.

    Args:
        model: The `AnchorSupervisedScoreNetwork` being trained.
        unmarked_probability: Probability that a training pair has no anchors. The
            anchor-supervised checkpoint was trained with 0.5: on average half of each
            batch trains the scores without anchors, which are the network's output and
            rank the first anchor of the search.
    """
    def anchor_supervised_loss(output, batch, temperature):
        if "scores" in output:
            return reference_score_loss(output, batch, temperature)
        A, B, T0 = output["A"], output["B"], output["T0"]
        count, n, _ = A.shape
        depths = torch.randint(1, math.ceil(math.log2(n)) + 1, (count,))
        depths = torch.where(torch.rand(count) < unmarked_probability, 0, depths)
        planted = batch["P"].detach().argmax(-1).cpu().numpy()
        anchors = []
        for k, depth in enumerate(depths.tolist()):
            rows = torch.randperm(n)[:depth].tolist()
            anchors.append([(i, int(planted[k, i])) for i in rows])
        scores = model.refine_spectral_scores(A, B, T0, anchored_spectral_scores(A, B, anchors))
        loss, metrics = reference_score_loss({"scores": scores}, batch, temperature)
        metrics["training_anchor_depth"] = depths.float().mean()
        metrics["training_unmarked_fraction"] = (depths == 0).float().mean()
        return loss, metrics

    anchor_supervised_loss.requires_path = False
    return anchor_supervised_loss


def _pair_assignment_losses(scores, batch, temperature):
    """The terms of `assignment_losses` for each pair, before the mean over the batch.

    The reference objectives keep their own code: their source is part of the identity of
    their training runs.
    """
    A, B, P, unique, denominator = _loss_inputs(batch)
    n = A.shape[-1]
    log_assignment = log_sinkhorn(scores, temperature)
    assignment = log_assignment.exp()
    residual = A - (assignment @ B) @ assignment.transpose(-2, -1)
    return {
        "terminal_supervision": unique * -(P * log_assignment).sum(dim=(-2, -1)) / n,
        "terminal_reconstruction": .5 * residual.square().sum(dim=(-2, -1)) / denominator,
        "terminal_entropy": -(assignment * log_assignment).sum(dim=(-2, -1)) / (n * math.log(n)),
    }


def _reachable_starts(batch):
    """Which of the two starts of each pair can reach a correct permutation.

    A Cayley step keeps the determinant of the orthogonal matrix, so a flow from `T0` can
    only reach permutations whose sign equals det(T0), and the opposite start only the
    others. The planted permutation P has one sign; when B has an odd automorphism, a
    correct permutation of the other sign also exists, and both starts can reach one.

    Returns:
        Two [batch] boolean tensors, for T0 and for its opposite start, and the [batch]
        boolean tensor of pairs whose graph has an odd automorphism.
    """
    P, T0 = batch["P"], batch["T0"]
    # The nonzero entries of the normalized B are its edges.
    graphs = (batch["B"].detach() != 0).cpu().numpy().astype(np.float32)
    odd = torch.tensor([has_odd_automorphism(raw) for raw in graphs], device=P.device)
    order = P.argmax(dim=-1)
    inversions = torch.triu(order.unsqueeze(-1) > order.unsqueeze(-2), diagonal=1)
    planted_sign = 1 - 2 * inversions.sum(dim=(-2, -1)).remainder(2).to(T0.dtype)
    flip = torch.linalg.slogdet(T0).sign != planted_sign
    return ~flip | odd, flip | odd, odd


def two_start_loss(output, batch, temperature):
    """Objective of the spectral two-start learned flow: supervision, reconstruction and
    0.05 times the entropy of the Sinkhorn assignment, averaged over the starts that can
    reach a correct permutation.

    Each term is computed for both starts of every pair; a pair's term is its mean over
    the starts that `_reachable_starts` allows, so a flow is never trained toward a
    permutation it cannot reach.

    Args:
        output: Model output with "scores" from T0 and "opposite_scores" from the
            opposite start.
        batch: Training batch with A, B, T0, P and unique.
        temperature: Sinkhorn temperature.
    """
    base_reachable, opposite_reachable, odd = _reachable_starts(batch)
    base = _pair_assignment_losses(output["scores"], batch, temperature)
    opposite = _pair_assignment_losses(output["opposite_scores"], batch, temperature)
    base_weight = base_reachable.to(output["scores"].dtype)
    opposite_weight = opposite_reachable.to(output["scores"].dtype)
    parts = {name: ((base_weight * base[name] + opposite_weight * opposite[name])
                    / (base_weight + opposite_weight)).mean() for name in base}
    loss = (parts["terminal_supervision"] + parts["terminal_reconstruction"]
            + 0.05 * parts["terminal_entropy"])
    metrics = {name: value.detach() for name, value in {**parts, "loss": loss}.items()}
    metrics["both_starts_reachable_fraction"] = odd.float().mean()
    return loss, metrics


two_start_loss.requires_path = False


def dgmc_loss(output, batch, temperature):
    """Objective of `DeepGraphMatchingConsensus`: the negative log-likelihood of the planted
    match of every vertex, before and after the consensus steps.

    As in the other objectives, the term of a symmetric graph is zero: several vertex maps
    are correct for it.
    """
    P, unique = batch["P"], batch["unique"].reshape(-1).to(batch["P"])
    initial, final = (-torch.log((output[key] * P).sum(-1) + 1e-8).mean(-1)
                      for key in ("initial_scores", "scores"))
    loss = (unique * (initial + final)).mean()
    return loss, {"loss": loss.detach(), "initial_nll": (unique * initial).mean().detach(),
                  "final_nll": (unique * final).mean().detach()}


dgmc_loss.requires_path = False


def chained_fgnn_loss(output, batch, temperature):
    """Objective of one link of `ChainedFGNN`: the authors' cross-entropy of the planted
    match, over the vertices of A for each vertex of B, averaged over the vertices of B.

    As in the other objectives, the term of a symmetric graph is zero: several vertex maps
    are correct for it.
    """
    P, unique = batch["P"], batch["unique"].reshape(-1).to(batch["P"])
    per_pair = torch.nn.functional.cross_entropy(output["raw"], P, reduction="none").mean(-1)
    loss = (unique * per_pair).mean()
    return loss, {"loss": loss.detach()}


chained_fgnn_loss.requires_path = False


def permutation_loss(output, batch, temperature):
    """Objective of `PCAGM`: binary cross-entropy between the doubly stochastic scores and
    the planted permutation, summed over the vertex pairs and divided by n.

    The term of a symmetric graph is zero: several vertex maps are correct for it.
    """
    P, unique = batch["P"], batch["unique"].reshape(-1).to(batch["P"])
    # Sinkhorn may leave an entry above 1 by a rounding error.
    entropy = torch.nn.functional.binary_cross_entropy(
        output["scores"].clamp(max=1), P, reduction="none")
    loss = (unique * entropy.sum(dim=(-2, -1)) / P.shape[-1]).mean()
    return loss, {"loss": loss.detach()}


permutation_loss.requires_path = False


def tgae_loss(output, batch, temperature):
    """Objective of `TGAE`: the authors' graph-autoencoder loss, the binary cross-entropy
    between sigmoid(Z Z^T) and the adjacency matrix of each graph, its edges weighted by the
    ratio of non-edges to edges and the mean scaled by n^2 / (2 * non-edges), averaged over
    both graphs of every pair. It does not read the planted permutation.
    """
    terms = []
    for key in ("A", "B"):
        embeddings = output[f"embeddings_{key}"]
        adjacency = (batch[key] != 0).to(embeddings.dtype)
        entries = adjacency.shape[-1] ** 2
        edges = adjacency.sum(dim=(-2, -1))
        weight = 1 + ((entries - edges) / edges - 1)[:, None, None] * adjacency
        reconstructed = torch.sigmoid(embeddings @ embeddings.transpose(-1, -2))
        entropy = torch.nn.functional.binary_cross_entropy(reconstructed, adjacency,
                                                           weight=weight, reduction="none")
        terms.append(entries / (2 * (entries - edges)) * entropy.mean(dim=(-2, -1)))
    loss = torch.stack(terms).mean()
    return loss, {"loss": loss.detach()}


tgae_loss.requires_path = False


def make_anchor_flow_loss(model, unmarked_probability=0.5):
    """`reference_flow_loss` of an anchored flow, with anchors sampled as in
    `make_anchor_supervised_loss`.

    Evaluation outputs, which already contain scores, have no anchors.

    Args:
        model: The `AnchorFlow` being trained.
        unmarked_probability: Probability that a training pair has no anchors.
    """
    def anchor_flow_loss(output, batch, temperature):
        if "scores" in output:
            return reference_flow_loss(output, batch, temperature)
        A, B, T0 = output["A"], output["B"], output["T0"]
        count, n, _ = A.shape
        # The sampling of make_anchor_supervised_loss, whose source is part of the identity
        # of its training runs.
        depths = torch.randint(1, math.ceil(math.log2(n)) + 1, (count,))
        depths = torch.where(torch.rand(count) < unmarked_probability, 0, depths)
        planted = batch["P"].detach().argmax(-1).cpu().numpy()
        anchors = []
        for k, depth in enumerate(depths.tolist()):
            rows = torch.randperm(n)[:depth].tolist()
            anchors.append([(i, int(planted[k, i])) for i in rows])
        result = model.anchored_output(A, B, T0, anchors, return_path=True)
        loss, metrics = reference_flow_loss(result, batch, temperature)
        metrics["training_anchor_depth"] = depths.float().mean()
        metrics["training_unmarked_fraction"] = (depths == 0).float().mean()
        return loss, metrics

    return anchor_flow_loss
