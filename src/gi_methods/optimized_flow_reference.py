"""Preserved implementation of the completed optimized spectral single-flow models.

Source: completed SRE notebook definitions, SHA-256
bb48e18a358d3682dfaa200f987087008862cddd0182facdc1353d5b6ffde993.
The model/loss definitions below retain their original ASTs. Shared primitives
are imported only after their ASTs were verified identical to that source.
SR inference follows the separate-forward policy in historical_sr.py; SRE uses
the original concatenated two-start forward. Neither model is the reference
flow-plus-recovery architecture or Ronghan's seven-channel spectral scorer.

This module defines models and losses only: importing it does not load data,
restore checkpoints, train, or evaluate a dataset. The public constructor only
exposes the completed SR and sign-supervised-B SRE configurations.
"""
import math

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from ._reference import (
    LearnedFlowNetwork, _batch_inputs, _positive_integer, cayley_step,
    path_losses, assignment_losses, _loss_inputs, log_sinkhorn,
)

SOURCE_DEFINITIONS_SHA256 = "bb48e18a358d3682dfaa200f987087008862cddd0182facdc1353d5b6ffde993"
# AST hashes serialize field pairs and omit empty type_params (Python 3.10+).
PRESERVED_DEFINITION_AST_SHA256 = {'SingleNetworkFlow': '8e3e694ed3db323410a4ea9e40c1314513ec23dc545600659211468d9b1e55ba',
 'OptimizedSingleNetworkFlow': '7b1b722e401cae8c999bf23e72d4f9244fb58179c37d3fd951461cc642599847',
 'FusedLearnedFlowNetwork': '15c2587624f842e924938adde1c12e761dc7ad66d665ebce1a0877c4b0e12cd4',
 'FusedSingleNetworkFlow': 'ceb6fe5c46ac8fef60f709ae06ebf6e2d535613d8f56bf5d8823ccdf22c10cdc',
 'make_custom_model': 'bf0e9dd75544de46dd166148b0f4cb0fb96969e106f9325685dbe8beea3722d8',
 'make_flow_loss': '22c3482a78cbc71a3781ee90e32913c7f7bcd643eb31096effb80af03ddd6cdc',
 'opposite_initialization': '8be49b70a2e2f3f9c8eacde9601bdc1df4127330adc4fc34eacac80dc2aaaca9',
 '_gpu_sign_targets': '5ee7d843a2292d0e7a45c8d591a293236c24600214525a8c2360e0bf483e6075',
 'SignTrainingFlow': 'f4e4e456315c9bfb74df118fdaa5c6f85dbf12a8d055699da7c412050fe76731',
 '_per_pair_parts': 'dfaaa196dea9f2a4af6ef0131a095c7e93be39137d51fdecceae2bad88994452',
 'make_sign_guided_loss': '1295cc5fea534f5744e8c60ac7ce9ad1404a42b829bd48a60973d835b7ba5911',
 'spectral_matching_scores': '3a071b8f015d27b834a2de71aceaf977417aa0ca486df550b2e44d59798af4d6',
 'spectral_input_channels': '3ab90e40b3dbacd7a3f53085f6803f09face5f212abb063fa4113afe57b569ad',
 'SpectralLearnedFlowNetwork': '6f625c2ac5bb379f8eb46c4d2e9886b9a977cbb6030e2b4927847fde138a462c',
 'SpectralSingleNetworkFlow': 'd88722b9789a0d613625656c8528c3d95107c874d5a31be4105875593398ba82',
 'SpectralSignTrainingFlow': '8945d248e0981908c037eb8e5e59b2ee75af7fa57c0b6fa2eac5a3f23f1b4f97'}
SHARED_DEFINITION_AST_SHA256 = {'LearnedFlowNetwork': '8eae8de71411c38a1bae257433d69dce5c2ae5d9df92bec566c7ba8f586f6067',
 '_batch_inputs': '5321225736186d5ae655fe358425663c8c484e0ccac0fead2c8a3abb02a3a04f',
 '_positive_integer': '0fa6a10d97f7c55085444ffef370df6c35bdaa13859d7c44715d1938f39b62b0',
 'cayley_step': 'c115c6c11ec390bded2b057834de930d230b84b3518eae07283d86f7f3a959c6',
 'path_losses': 'ee0fd422d09d205a7113c54ee0ad267c906d278593129fa5c69509fa1f48911e',
 'assignment_losses': '88fd7d1612f309cda6d961200139502395ed98d264e790732b85c3d25bcb3ebc',
 '_loss_inputs': 'f821b7c4874fe91d696a36beb5e97c322e7f600c9f81336333e6e32c1076cb4a',
 'log_sinkhorn': '40d30d9736eb3b2f914d7a8d7601704b07af6926c2d09839a922df42a7d3cd32'}

class SingleNetworkFlow(nn.Module):
    """Use one learned correction network across a configurable Cayley flow."""

    def __init__(self, *, steps, step_size, seed, width=32, depth=3):
        super().__init__()
        self.steps = _positive_integer(steps, "steps")
        self.step_size = float(step_size)
        if not math.isfinite(self.step_size) or self.step_size <= 0:
            raise ValueError("step_size must be finite and positive.")
        self.flow = LearnedFlowNetwork(width=width, depth=depth, seed=2 * int(seed))

    def flow_step(self, theta, A, B, identity, fraction):
        proposal = A @ theta @ B + self.flow(A, B, theta, fraction)
        return cayley_step(theta, self.step_size * proposal, identity)

    def forward(self, A, B, theta0):
        parameter = next(self.parameters())
        A, B, theta, unbatched = _batch_inputs(A, B, theta0, parameter.device, parameter.dtype)
        identity = torch.eye(theta.shape[-1], device=theta.device, dtype=theta.dtype)
        path = []
        for k in range(self.steps):
            args = (theta, A, B, identity, (k + 1) / self.steps)
            if self.training and torch.is_grad_enabled():
                # Recompute activations during backpropagation to bound memory for longer flows.
                theta = checkpoint(self.flow_step, *args, use_reentrant=False)
            else:
                theta = self.flow_step(*args)
            path.append(theta)
        output = {"theta": theta, "scores": theta, "path": torch.stack(path, dim=1)}
        return {key: value[0] for key, value in output.items()} if unbatched else output


class OptimizedSingleNetworkFlow(SingleNetworkFlow):
    """Allocate the trajectory only when the caller needs intermediate matrices."""

    supports_optional_path = True
    previous_checkpoint_class = SingleNetworkFlow

    def forward(self, A, B, theta0, *, return_path=True):
        if return_path:
            return super().forward(A, B, theta0)
        parameter = next(self.parameters())
        A, B, theta, unbatched = _batch_inputs(A, B, theta0, parameter.device, parameter.dtype)
        identity = torch.eye(theta.shape[-1], device=theta.device, dtype=theta.dtype)
        use_checkpoint = self.training and torch.is_grad_enabled()
        for k in range(self.steps):
            args = (theta, A, B, identity, (k + 1) / self.steps)
            if use_checkpoint:
                theta = checkpoint(self.flow_step, *args, use_reentrant=False)
            else:
                theta = self.flow_step(*args)

        if unbatched:
            theta = theta[0]
        return {"theta": theta, "scores": theta}


class FusedLearnedFlowNetwork(LearnedFlowNetwork):
    """Combine the four full-matrix channel projections in one convolution."""

    @staticmethod
    def _aggregate(weight, bias, H, A, B):
        batch, channels, n, m = H.shape
        out_channels = weight.shape[1]
        # These four projections share H. Keep their channel blocks and weight order intact.
        combined = torch.nn.functional.conv2d(
            H, weight[:4].reshape(4 * out_channels, channels, 1, 1)
        ).reshape(batch, 4, out_channels, n, m)
        z0, z1, z2, z3 = combined.unbind(dim=1)
        left, right = A[:, None], B[:, None]
        Z = z0 + left @ z1
        Z = Z + z2 @ right
        Z = Z + left @ z3 @ right

        def mix(W, features):
            return torch.nn.functional.conv2d(features, W[:, :, None, None])

        Z = Z + mix(weight[4], H.mean(dim=-1, keepdim=True))
        Z = Z + mix(weight[5], H.mean(dim=-2, keepdim=True))
        Z = Z + mix(weight[6], H.mean(dim=(-2, -1), keepdim=True))
        return Z + bias[None, :, None, None]


class FusedSingleNetworkFlow(OptimizedSingleNetworkFlow):
    """Run the custom flow with fused projections and optional activation recomputation."""

    supports_activation_checkpointing = True

    def __init__(self, *, steps, step_size, seed, width=32, depth=3):
        super().__init__(steps=steps, step_size=step_size, seed=seed, width=width, depth=depth)
        self.flow = FusedLearnedFlowNetwork(width=width, depth=depth, seed=2 * int(seed))

    def checkpoint_predecessor(self):
        """Reproduce the prior executable model identity from the same initial weights."""
        previous = OptimizedSingleNetworkFlow(
            steps=self.steps, step_size=self.step_size, seed=0,
            width=self.flow.weights[0].shape[1], depth=len(self.flow.weights) - 1,
        ).to(dtype=self.flow.weights[0].dtype)
        previous.load_state_dict(self.state_dict(), strict=True)
        return previous

    def activation_memory_estimate(self, batch_elements):
        """Estimate retained activations using the largest configured batch."""
        # Allow for the fused projection, its matrix products, and autograd intermediates.
        channels = sum(layer.shape[2] + 16 * layer.shape[1] for layer in self.flow.weights)
        return batch_elements * channels * self.steps * self.flow.weights[0].element_size()

    def forward(self, A, B, theta0, *, return_path=True, checkpoint_activations=True):
        parameter = next(self.parameters())
        A, B, theta, unbatched = _batch_inputs(A, B, theta0, parameter.device, parameter.dtype)
        identity = torch.eye(theta.shape[-1], device=theta.device, dtype=theta.dtype)
        use_checkpoint = checkpoint_activations and self.training and torch.is_grad_enabled()
        path = [] if return_path else None
        for k in range(self.steps):
            args = (theta, A, B, identity, (k + 1) / self.steps)
            if use_checkpoint:
                theta = checkpoint(self.flow_step, *args, use_reentrant=False)
            else:
                theta = self.flow_step(*args)
            if path is not None:
                path.append(theta)

        output = {"theta": theta, "scores": theta}
        if path is not None:
            output["path"] = torch.stack(path, dim=1)
        return {key: value[0] for key, value in output.items()} if unbatched else output


def make_custom_model(seed, *, steps, step_size):
    return FusedSingleNetworkFlow(steps=steps, step_size=step_size, seed=seed)


def make_flow_loss(weights):
    """Build an objective from weighted path and soft-assignment losses."""
    path_terms = {"path_reconstruction", "path_nonnegative", "path_supervision"}
    assignment_terms = {"terminal_reconstruction", "terminal_entropy", "terminal_supervision"}
    unknown = weights.keys() - (path_terms | assignment_terms)
    if unknown:
        raise ValueError(f"Unknown loss terms: {sorted(unknown)}")
    weights = {name: float(value) for name, value in weights.items() if value != 0}
    if not weights or any(not math.isfinite(value) or value <= 0 for value in weights.values()):
        raise ValueError("Supply nonnegative finite loss weights with at least one positive term.")
    use_path = bool(weights.keys() & path_terms)
    use_assignment = bool(weights.keys() & assignment_terms)

    def flow_loss(output, batch, temperature):
        parts = {}
        if use_path:
            parts.update(path_losses(output["path"], batch))
        if use_assignment:
            parts.update(assignment_losses(output["scores"], batch, temperature))
        loss = sum(weight * parts[name] for name, weight in weights.items())
        return loss, {name: parts[name].detach() for name in weights}

    flow_loss.requires_path = use_path
    return flow_loss


def opposite_initialization(theta):
    """The exact second start used by the completed benchmark."""
    signs = torch.ones(theta.shape[-1], dtype=theta.dtype, device=theta.device)
    signs[0] = -1
    return theta * signs


def _gpu_sign_targets(P, theta0, odd_automorphism):
    """All label arithmetic stays on the same device as the training tensors."""
    order = P.argmax(dim=-1)
    inversions = torch.triu(order.unsqueeze(-1) > order.unsqueeze(-2), diagonal=1)
    parity = inversions.sum(dim=(-2, -1)).remainder(2)
    target_sign = (1 - 2 * parity).to(theta0.dtype)
    base_sign = torch.linalg.slogdet(theta0).sign
    need_flip = base_sign != target_sign
    either = odd_automorphism.to(torch.bool)
    return (~need_flip | either), (need_flip | either), need_flip.to(theta0.dtype), base_sign


class SignTrainingFlow(nn.Module):
    """Reuse the published flow; A adds only a 32-to-1 sign readout."""

    supports_optional_path = True
    supports_activation_checkpointing = True

    def __init__(self, *, steps, step_size, seed, method):
        super().__init__()
        if method not in {"A", "B"}:
            raise ValueError("The sign treatment must be A or B.")
        self.single = make_custom_model(seed, steps=steps, step_size=step_size)
        self.steps, self.step_size, self.method = steps, step_size, method
        if method == "A":
            width = self.single.flow.weights[-1].shape[-1]
            # No RNG consumption; all flow tensors still start exactly as in the benchmark.
            self.sign_weight = nn.Parameter(torch.zeros(width))
            self.sign_bias = nn.Parameter(torch.zeros(()))

    def activation_memory_estimate(self, batch_elements):
        return 2 * self.single.activation_memory_estimate(batch_elements)

    def predict_flip_logit(self, A, B, theta0):
        flow = self.single.flow
        scaled = math.sqrt(theta0.shape[-1]) * theta0
        H = torch.stack((scaled, scaled.relu(), (-scaled).relu(),
                         torch.zeros_like(theta0)), dim=1)
        # The existing hidden layers are shared, not a second correction network.
        for weight, bias in zip(flow.weights[:-1], flow.biases[:-1]):
            H = flow.activation(flow._aggregate(weight, bias, H, A, B))
        features = H.mean(dim=(-2, -1))
        return (features * self.sign_weight).sum(dim=-1) + self.sign_bias

    def forward(self, A, B, theta0, *, return_path=False, checkpoint_activations=False):
        if return_path:
            raise ValueError("These five experiments use terminal losses only.")
        p = next(self.single.parameters())
        A, B, theta0, unbatched = _batch_inputs(A, B, theta0, p.device, p.dtype)
        reflected = opposite_initialization(theta0)
        logit = self.predict_flip_logit(A, B, theta0) if self.method == "A" else None
        if self.method == "A" and not self.training:
            # Prediction is made before the trajectory, using no target labels.
            flip = logit > 0
            selected = torch.where(flip[:, None, None], reflected, theta0)
            output = self.single(A, B, selected, return_path=False,
                                 checkpoint_activations=False)
            output.update(flip_logit=logit, predicted_flip=flip,
                          chosen_initial_sign=torch.linalg.slogdet(selected).sign)
        else:
            count = len(A)
            output_both = self.single(
                torch.cat((A, A)), torch.cat((B, B)), torch.cat((theta0, reflected)),
                return_path=False, checkpoint_activations=checkpoint_activations)
            base, opposite = output_both["scores"].split(count, dim=0)
            output = dict(scores=base, theta=base, opposite_scores=opposite,
                          opposite_theta=opposite)
            if logit is not None:
                output["flip_logit"] = logit
        return {k: v[0] for k, v in output.items()} if unbatched else output

def _per_pair_parts(scores, batch, temperature, use_orbits):
    A, B, P, unique, denominator = _loss_inputs(batch)
    n = A.shape[-1]
    log_assignment = log_sinkhorn(scores, temperature)
    assignment = log_assignment.exp()
    residual = A - (assignment @ B) @ assignment.transpose(-2, -1)
    reconstruction = .5 * residual.square().sum(dim=(-2, -1)) / denominator
    entropy = -(assignment * log_assignment).sum(dim=(-2, -1)) / (n * math.log(n))
    cross_entropy = -(P * log_assignment).sum(dim=(-2, -1)) / n
    supervision = unique * cross_entropy
    if use_orbits:
        labels = batch["B_orbits"].to(torch.int64)
        target_labels = labels.gather(1, P.argmax(dim=-1))
        allowed = target_labels.unsqueeze(-1) == labels.unsqueeze(1)
        log_mass = torch.logsumexp(log_assignment.masked_fill(~allowed, -torch.inf), dim=-1)
        symmetric = (torch.logsumexp(log_assignment, dim=-1) - log_mass).mean(dim=-1)
        supervision = supervision + (1 - unique) * symmetric
    return dict(terminal_supervision=supervision, terminal_reconstruction=reconstruction,
                terminal_entropy=entropy)


def make_sign_guided_loss(weights, *, method, use_orbits):
    """Mean complete loss over valid signs, plus A's explicit sign-prediction target."""
    weights = dict(weights)

    def sign_guided_loss(output, batch, temperature):
        base = _per_pair_parts(output["scores"], batch, temperature, use_orbits)
        opposite = _per_pair_parts(output["opposite_scores"], batch, temperature, use_orbits)
        base_ok, opposite_ok, flip_target, _ = _gpu_sign_targets(
            batch["P"], batch["T0"], batch["odd_automorphism"])
        base_weight = base_ok.to(output["scores"].dtype)
        opposite_weight = opposite_ok.to(output["scores"].dtype)
        count = base_weight + opposite_weight
        parts = {k: ((base_weight * base[k] + opposite_weight * opposite[k]) / count).mean()
                 for k in weights}
        total = sum(weight * parts[k] for k, weight in weights.items())
        metrics = {k: value.detach() for k, value in parts.items()}
        if method == "A":
            informative = (~batch["odd_automorphism"].to(torch.bool)).to(flip_target.dtype)
            sign_terms = torch.nn.functional.binary_cross_entropy_with_logits(
                output["flip_logit"], flip_target, reduction="none")
            sign_loss = (informative * sign_terms).mean()
            # Fixed coefficient 1; it is the additional target required by treatment A.
            total = total + sign_loss
            metrics["sign_prediction_loss"] = sign_loss.detach()
        metrics["both_signs_valid_fraction"] = batch["odd_automorphism"].float().mean().detach()
        return total, metrics

    sign_guided_loss.requires_path = False
    return sign_guided_loss


@torch.no_grad()
def spectral_matching_scores(A, B, tolerance=1e-7):
    """Continuous graph-only matching scores, with all linear algebra on input device.

    Repeated eigenspaces are handled independently. Dynamic nonzero/eigh/SVD
    may synchronize the host, but no matrix or label is moved to the CPU.
    Eigenvector/SVD choices can differ from NumPy in degenerate cases.
    """
    if A.ndim != 3 or A.shape != B.shape or A.shape[-1] != A.shape[-2]:
        raise ValueError("Spectral inputs require equal batched square adjacency matrices.")
    if A.device != B.device:
        raise ValueError("Both adjacency matrices must be on the same device.")
    batch, n, _ = A.shape
    values_a, U = torch.linalg.eigh(A.detach().to(torch.float64))
    values_b, V = torch.linalg.eigh(B.detach().to(torch.float64))
    left, _, right = torch.linalg.svd(U.abs() @ V.abs().transpose(-2, -1), full_matrices=False)
    seed = left @ right
    coordinates = U.transpose(-2, -1) @ seed @ V
    threshold = tolerance * values_b.abs().amax(dim=-1).clamp_min(1.0)
    # Reproduce the published first-value grouping; adjacent-gap chaining differs.
    start = torch.zeros(batch, dtype=torch.long, device=A.device)
    labels = torch.zeros((batch, n), dtype=torch.long, device=A.device)
    for column in range(1, n):
        first = values_b.gather(1, start[:, None])[:, 0]
        start = torch.where((values_b[:, column] - first).abs() > threshold, column, start)
        labels[:, column] = start
    indices = torch.arange(n, device=A.device)
    masks = labels[:, None, :] == indices[None, :, None]
    sizes = masks.sum(dim=-1)
    column_sizes = sizes.gather(1, labels)
    diagonal_sign = torch.where(coordinates.diagonal(dim1=-2, dim2=-1) < 0, -1.0, 1.0)
    rotation = torch.diag_embed(diagonal_sign.to(torch.float64) * (column_sizes == 1))
    repeated = (sizes > 1).nonzero(as_tuple=False)
    if repeated.shape[0]:
        selected_masks = masks[repeated[:, 0], repeated[:, 1]]
        block_mask = selected_masks[:, :, None] & selected_masks[:, None, :]
        padded = coordinates[repeated[:, 0]] * block_mask
        padded = padded + torch.diag_embed((~selected_masks).to(torch.float64))
        block_left, _, block_right = torch.linalg.svd(padded, full_matrices=False)
        block_rotation = (block_left @ block_right) * block_mask
        # Deterministic accumulation; repeated groups in a pair occupy disjoint blocks.
        owners = torch.nn.functional.one_hot(repeated[:, 0], num_classes=batch).to(torch.float64)
        rotation = rotation + (owners.transpose(0, 1) @ block_rotation.flatten(1)).reshape(batch, n, n)
    scores = U @ rotation @ V.transpose(-2, -1)
    # Like the reference, only equal spectra are meaningful matching features.
    isospectral = torch.isclose(values_a, values_b, rtol=tolerance, atol=tolerance).all(dim=-1)
    scores = torch.where(isospectral[:, None, None], scores, torch.zeros_like(scores))
    return scores.to(dtype=A.dtype)


def spectral_input_channels(theta, step_fraction, spectral_scores):
    scaled = math.sqrt(theta.shape[-1]) * theta
    spectral = math.sqrt(theta.shape[-1]) * spectral_scores
    return torch.stack((scaled, scaled.relu(), (-scaled).relu(),
                        torch.ones_like(theta) * step_fraction,
                        spectral, spectral.relu(), (-spectral).relu()), dim=1)


class SpectralLearnedFlowNetwork(FusedLearnedFlowNetwork):
    """The same correction network, with three additional first-layer inputs."""

    def __init__(self, width=32, depth=3, activation="tanh", seed=0):
        super().__init__(width=width, depth=depth, activation=activation, seed=seed)
        original = self.weights[0]
        expanded = original.detach().new_zeros((7, original.shape[1], 7))
        expanded[:, :, :4].copy_(original.detach())
        self.weights[0] = nn.Parameter(expanded)

    def forward(self, A, B, theta, step_fraction=1.0, *, spectral_scores):
        H = spectral_input_channels(theta, step_fraction, spectral_scores)
        for layer, (weight, bias) in enumerate(zip(self.weights, self.biases)):
            H = self._aggregate(weight, bias, H, A, B)
            if layer + 1 < len(self.weights):
                H = self.activation(H)
        return H[:, 0]


class SpectralSingleNetworkFlow(FusedSingleNetworkFlow):
    """Original Cayley flow, reusing graph-only spectral inputs across every step."""

    def __init__(self, *, steps, step_size, seed, width=32, depth=3):
        super().__init__(steps=steps, step_size=step_size, seed=seed, width=width, depth=depth)
        self.flow = SpectralLearnedFlowNetwork(width=width, depth=depth, seed=2 * int(seed))

    def flow_step(self, theta, A, B, identity, fraction, spectral_scores):
        proposal = A @ theta @ B + self.flow(A, B, theta, fraction, spectral_scores=spectral_scores)
        return cayley_step(theta, self.step_size * proposal, identity)

    def forward(self, A, B, theta0, *, return_path=True, checkpoint_activations=True,
                spectral_scores=None):
        parameter = next(self.parameters())
        A, B, theta, unbatched = _batch_inputs(A, B, theta0, parameter.device, parameter.dtype)
        if spectral_scores is None:
            spectral_scores = spectral_matching_scores(A, B)
        elif (spectral_scores.shape != A.shape or spectral_scores.device != A.device
              or spectral_scores.dtype != A.dtype or spectral_scores.requires_grad):
            raise ValueError("Precomputed spectral inputs must match the batched graph tensors.")
        identity = torch.eye(theta.shape[-1], device=theta.device, dtype=theta.dtype)
        use_checkpoint = checkpoint_activations and self.training and torch.is_grad_enabled()
        path = [] if return_path else None
        for k in range(self.steps):
            args = (theta, A, B, identity, (k + 1) / self.steps, spectral_scores)
            theta = checkpoint(self.flow_step, *args, use_reentrant=False) if use_checkpoint else self.flow_step(*args)
            if path is not None:
                path.append(theta)
        output = {"theta": theta, "scores": theta}
        if path is not None:
            output["path"] = torch.stack(path, dim=1)
        return {k: v[0] for k, v in output.items()} if unbatched else output


class SpectralSignTrainingFlow(SignTrainingFlow):
    """Keep A/B training and inference, sharing spectral inputs with A's readout."""

    def __init__(self, *, steps, step_size, seed, method):
        nn.Module.__init__(self)
        if method not in {"A", "B"}:
            raise ValueError("Sign treatment must be A or B.")
        self.single = SpectralSingleNetworkFlow(steps=steps, step_size=step_size, seed=seed)
        self.steps, self.step_size, self.method = steps, step_size, method
        if method == "A":
            self.sign_weight = nn.Parameter(torch.zeros(self.single.flow.weights[-1].shape[-1]))
            self.sign_bias = nn.Parameter(torch.zeros(()))

    def predict_flip_logit(self, A, B, theta0, spectral_scores=None):
        if spectral_scores is None:
            spectral_scores = spectral_matching_scores(A, B)
        flow = self.single.flow
        H = spectral_input_channels(theta0, 0.0, spectral_scores)
        for weight, bias in zip(flow.weights[:-1], flow.biases[:-1]):
            H = flow.activation(flow._aggregate(weight, bias, H, A, B))
        return (H.mean(dim=(-2, -1)) * self.sign_weight).sum(dim=-1) + self.sign_bias

    def forward(self, A, B, theta0, *, return_path=False, checkpoint_activations=False):
        if return_path:
            raise ValueError("The selected experiments use terminal losses only.")
        p = next(self.single.parameters())
        A, B, theta0, unbatched = _batch_inputs(A, B, theta0, p.device, p.dtype)
        spectral_scores = spectral_matching_scores(A, B)
        reflected = opposite_initialization(theta0)
        logit = self.predict_flip_logit(A, B, theta0, spectral_scores) if self.method == "A" else None
        if self.method == "A" and not self.training:
            flip = logit > 0
            selected = torch.where(flip[:, None, None], reflected, theta0)
            output = self.single(A, B, selected, return_path=False, checkpoint_activations=False,
                                 spectral_scores=spectral_scores)
            output.update(flip_logit=logit, predicted_flip=flip,
                          chosen_initial_sign=torch.linalg.slogdet(selected).sign)
        else:
            count = len(A)
            output_both = self.single(
                torch.cat((A, A)), torch.cat((B, B)), torch.cat((theta0, reflected)),
                return_path=False, checkpoint_activations=checkpoint_activations,
                spectral_scores=torch.cat((spectral_scores, spectral_scores)))
            base, opposite = output_both["scores"].split(count, dim=0)
            output = dict(scores=base, theta=base, opposite_scores=opposite, opposite_theta=opposite)
            if logit is not None:
                output["flip_logit"] = logit
        return {k: v[0] for k, v in output.items()} if unbatched else output



# The settings identify the completed models; decoder settings live in the
# solver adapter. Seed zero is the actual initialization in both protocols.
OPTIMIZED_METHODS = ("optimized_flow_sr", "optimized_flow_sre")
NATIVE_BATCH_POLICIES = {
    "optimized_flow_sr": "separate_forward_per_start",
    "optimized_flow_sre": "concatenated_two_start_batch",
}
OPTIMIZED_LOSS_WEIGHTS = {
    "optimized_flow_sr": {
        "terminal_supervision": 1.0,
        "terminal_reconstruction": 1.0,
    },
    "optimized_flow_sre": {
        "terminal_supervision": 1.0,
        "terminal_reconstruction": 1.0,
        "terminal_entropy": 0.05,
    },
}


def make_optimized_model(name, *, seed=0):
    """Construct the exact architecture for a completed selected checkpoint."""
    if name == "optimized_flow_sr":
        return SpectralSingleNetworkFlow(steps=45, step_size=0.25, seed=seed)
    if name == "optimized_flow_sre":
        return SpectralSignTrainingFlow(steps=45, step_size=0.5, seed=seed, method="B")
    raise ValueError(f"Unknown optimized model: {name}")


def make_optimized_loss(name):
    """Return the original terminal objective, without orbit supervision.

    SRE's training batch also needs T0 and odd_automorphism for its original
    target-sign eligibility rule. These labels never enter inference.
    """
    if name not in OPTIMIZED_LOSS_WEIGHTS:
        raise ValueError(f"Unknown optimized loss: {name}")
    weights = dict(OPTIMIZED_LOSS_WEIGHTS[name])
    if name == "optimized_flow_sre":
        return make_sign_guided_loss(weights, method="B", use_orbits=False)
    return make_flow_loss(weights)


def optimized_native_outputs(model, A, B, theta0, *, spectral_scores=None):
    """Run both starts with the completed model's original batching policy.

    A supplied spectral tensor is used only by the explicit anchor adapter.
    It must already be detached, batched, and on the model's device and dtype.
    A/B remain the original unmarked, normalized graphs in both trajectories.
    With no supplied features the unconditioned SRE call is the original
    model forward; SR evaluates each sign separately, sharing one spectral S.
    """
    if isinstance(model, SpectralSignTrainingFlow):
        if model.method != "B":
            raise ValueError("Only the completed sign-supervised-B model is supported.")
        if spectral_scores is None:
            return model(A, B, theta0, return_path=False, checkpoint_activations=False)
        parameter = next(model.parameters())
        A, B, theta0, unbatched = _batch_inputs(
            A, B, theta0, parameter.device, parameter.dtype)
        if (spectral_scores.shape != A.shape or spectral_scores.device != A.device
                or spectral_scores.dtype != A.dtype or spectral_scores.requires_grad):
            raise ValueError("Precomputed spectral inputs must match the batched graph tensors.")
        count = len(A)
        both = model.single(
            torch.cat((A, A)), torch.cat((B, B)),
            torch.cat((theta0, opposite_initialization(theta0))),
            return_path=False, checkpoint_activations=False,
            spectral_scores=torch.cat((spectral_scores, spectral_scores)))
        base, opposite = both["scores"].split(count, dim=0)
        output = dict(scores=base, theta=base, opposite_scores=opposite,
                      opposite_theta=opposite)
    elif isinstance(model, SpectralSingleNetworkFlow):
        parameter = next(model.parameters())
        A, B, theta0, unbatched = _batch_inputs(
            A, B, theta0, parameter.device, parameter.dtype)
        features = (spectral_matching_scores(A, B)
                    if spectral_scores is None else spectral_scores)
        base = model(A, B, theta0, return_path=False, checkpoint_activations=False,
                     spectral_scores=features)
        opposite = model(
            A, B, opposite_initialization(theta0), return_path=False,
            checkpoint_activations=False, spectral_scores=features)
        output = dict(scores=base["scores"], opposite_scores=opposite["scores"])
    else:
        raise TypeError("Expected a completed SR or SRE spectral flow model.")
    return {key: value[0] for key, value in output.items()} if unbatched else output


