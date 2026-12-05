"""Learned and fixed Cayley flows, including the reference architectures.

`ReferenceLearnedFlow` and `ReferenceScoreNetwork` produced the saved reference
checkpoints. Their identities pin this source: editing it starts unfinished runs of
these models again, so define new models separately.
"""
import math
import operator

import numpy as np
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint


def _positive_integer(value, name):
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be a positive integer.")
    value = operator.index(value)
    if value < 1:
        raise ValueError(f"{name} must be positive.")
    return value


def _batch_inputs(A, B, theta, device=None, dtype=None):
    theta = torch.as_tensor(theta, device=device, dtype=dtype)
    if not theta.is_floating_point():
        theta = theta.float()

    A = torch.as_tensor(A, device=theta.device, dtype=theta.dtype)
    B = torch.as_tensor(B, device=theta.device, dtype=theta.dtype)

    if A.shape != B.shape or A.shape != theta.shape:
        raise ValueError("A, B, and theta0 must have identical shapes.")
    if theta.ndim not in (2, 3) or theta.shape[-2] != theta.shape[-1]:
        raise ValueError("Expected [n,n] or [batch,n,n] square matrices.")
    if theta.shape[-1] < 1:
        raise ValueError("Matrices must be nonempty.")

    unbatched = theta.ndim == 2
    if unbatched:
        A, B, theta = A[None], B[None], theta[None]

    return A, B, theta, unbatched


class LearnedFlowNetwork(nn.Module):
    """Predict an n x n correction matrix from both adjacency matrices,
    the current orthogonal matrix, and the normalized flow step.

    The same architecture is the correction network of `ReferenceLearnedFlow` and
    `ReferenceScoreNetwork`, and, with seven input channels, of the spectral score networks.
    """

    def __init__(self, width=32, depth=3, activation="tanh", seed=0, input_channels=4):
        """Draw the layer weights from `seed` at scale 1/sqrt(7 x input channels); the last layer's scale is multiplied by 0.02.

        Args:
            width: Channels of each hidden layer.
            depth: Number of hidden layers.
            activation: "tanh" or a callable applied between layers, such as torch.relu.
            seed: Seed of the CPU generator that draws the weights.
            input_channels: Feature channels of each vertex pair that `layers` receives.
                `forward` builds four from theta; other models build their own.
        """
        super().__init__()

        width = _positive_integer(width, "width")
        depth = _positive_integer(depth, "depth")
        input_channels = _positive_integer(input_channels, "input_channels")

        self.activation = torch.tanh if activation == "tanh" else activation

        if not callable(self.activation):
            raise TypeError("activation must be 'tanh' or a callable such as torch.relu.")

        dimensions = [input_channels] + [width] * depth + [1]
        generator = torch.Generator(device="cpu").manual_seed(int(seed))

        self.weights = nn.ParameterList()
        self.biases = nn.ParameterList()

        for layer, (input_dim, output_dim) in enumerate(
            zip(dimensions, dimensions[1:])
        ):
            scale = (
                0.02 if layer == len(dimensions) - 2 else 1.0
            ) / math.sqrt(7 * input_dim)

            self.weights.append(nn.Parameter(scale * torch.randn(
                7, output_dim, input_dim,
                generator=generator,
                dtype=torch.float32
            )))

            self.biases.append(nn.Parameter(
                torch.zeros(output_dim, dtype=torch.float32)
            ))

    @staticmethod
    def _aggregate(weight, bias, H, A, B):
        """Combine vertex-pair features with neighboring vertex features
        in both graphs and row, column, and global means.

        H has shape [batch, channels, n, n].
        """

        def mix(W, features):
            return torch.nn.functional.conv2d(
                features, W[:, :, None, None]
            )

        left, right = A[:, None], B[:, None]
        # Each of the seven operations has its own learned channel weights.
        # The first operates on each candidate vertex correspondence independently.
        Z = mix(weight[0], H)

        # Aggregate features from neighboring vertices in graph A, graph B,
        # and both graphs simultaneously.
        Z = Z + left @ mix(weight[1], H)
        Z = Z + mix(weight[2], H) @ right
        Z = Z + left @ mix(weight[3], H) @ right

        # Incorporate information from alternative correspondences involving
        # the same vertex in A, the same vertex in B, and all vertex pairs.
        Z = Z + mix(weight[4], H.mean(dim=-1, keepdim=True))
        Z = Z + mix(weight[5], H.mean(dim=-2, keepdim=True))
        Z = Z + mix(weight[6], H.mean(dim=(-2, -1), keepdim=True))

        return Z + bias[None, :, None, None]

    def forward(self, A, B, theta, step_fraction=1.0):
        scaled = math.sqrt(theta.shape[-1]) * theta

        # Input channels: scaled theta, positive entries,
        # negative-entry magnitudes, and normalized flow step.
        H = torch.stack((
            scaled,
            scaled.relu(),
            (-scaled).relu(),
            torch.ones_like(theta) * step_fraction
        ), dim=1)

        return self.layers(H, A, B)

    def layers(self, H, A, B):
        """Run every layer on vertex-pair features H [batch, input_channels, n, n].

        Returns the single output channel, [batch, n, n].
        """
        for layer, (weight, bias) in enumerate(
            zip(self.weights, self.biases)
        ):
            H = self._aggregate(weight, bias, H, A, B)

            if layer + 1 < len(self.weights):
                H = self.activation(H)

        return H[:, 0]


def cayley_step(theta, proposal, identity=None):
    """Apply a Cayley update to theta, preserving orthogonality
    up to floating-point error.
    """

    if (theta.ndim < 2 or theta.shape != proposal.shape
            or theta.shape[-1] != theta.shape[-2] or theta.shape[-1] == 0):
        raise ValueError("theta and proposal must be equal-shaped square matrices.")

    if identity is None:
        identity = torch.eye(
            theta.shape[-1],
            device=theta.device,
            dtype=theta.dtype
        )

    # Project the proposed movement onto the skew-symmetric generators.
    relative = theta.transpose(-2, -1) @ proposal
    omega = 0.5 * (relative - relative.transpose(-2, -1))

    # I - omega/2 is nonsingular for real skew-symmetric omega.
    # solve_ex avoids a GPU synchronization at each step; training checks for nonfinite values.
    rotation, _ = torch.linalg.solve_ex(
        identity - 0.5 * omega,
        identity + 0.5 * omega
    )

    return theta @ rotation


class ReferenceLearnedFlow(nn.Module):
    """Reference learned isospectral flow followed by a second neural
    network that corrects the final orthogonal matrix before permutation recovery.
    """

    def __init__(self, steps=30, flow_width=32, flow_depth=3,
                 recovery_width=32, recovery_depth=3, seed=0, checkpoint_steps=True,
                 flow_activation="tanh", recovery_activation="tanh"):
        super().__init__()
        self.steps = _positive_integer(steps, "steps")
        self.checkpoint_steps = bool(checkpoint_steps)
        self.flow = LearnedFlowNetwork(flow_width, flow_depth, flow_activation, seed=2 * int(seed))
        self.alpha = nn.Parameter(torch.ones(self.steps, dtype=torch.float32))
        self.beta = nn.Parameter(torch.ones(self.steps, dtype=torch.float32))
        self.recovery = LearnedFlowNetwork(recovery_width, recovery_depth, recovery_activation,
                                    seed=2 * int(seed) + 1)

    def flow_step(self, theta, A, B, identity, alpha, beta, fraction):
        correction = self.flow(A, B, theta, fraction)
        proposal = alpha * (A @ theta @ B) + beta * correction
        return cayley_step(theta, proposal, identity)

    def forward(self, A, B, theta0, return_path=True):
        parameter = next(self.parameters())
        A, B, theta, unbatched = _batch_inputs(A, B, theta0, parameter.device, parameter.dtype)
        identity = torch.eye(theta.shape[-1], device=theta.device, dtype=theta.dtype)
        path = []
        for k in range(self.steps):
            args = (theta, A, B, identity, self.alpha[k], self.beta[k], (k + 1) / self.steps)
            if self.checkpoint_steps and self.training and torch.is_grad_enabled():
                # Recompute hidden activations in backward to reduce GPU memory use.
                theta = checkpoint(self.flow_step, *args, use_reentrant=False,
                                   preserve_rng_state=True)
            else:
                theta = self.flow_step(*args)
            if return_path:
                path.append(theta)
        scores = theta + self.recovery(A, B, theta)
        output = {"theta": theta, "scores": scores}
        if return_path:
            output["path"] = torch.stack(path, dim=1)
        return {name: value[0] for name, value in output.items()} if unbatched else output


class ReferenceScoreNetwork(nn.Module):
    """Recovery-only baseline: the correction network on the starting matrix, without flow steps."""

    def __init__(self, width=32, depth=3, activation="tanh", seed=0):
        super().__init__()
        self.steps = 0
        self.recovery = LearnedFlowNetwork(width, depth, activation, seed=2 * int(seed) + 1)

    def forward(self, A, B, theta0, return_path=True):
        parameter = next(self.parameters())
        A, B, theta, unbatched = _batch_inputs(A, B, theta0, parameter.device, parameter.dtype)
        output = {"theta": theta, "scores": theta + self.recovery(A, B, theta)}
        if return_path:
            output["path"] = theta.new_empty((theta.shape[0], 0, *theta.shape[1:]))
        return {name: value[0] for name, value in output.items()} if unbatched else output


class FixedFlow(nn.Module):
    """Fixed Cayley flow; penalty=0 uses only the graph-matching direction."""

    def __init__(self, steps=30, step_size=1.0, penalty=0.0):
        super().__init__()
        self.steps = _positive_integer(steps, "steps")
        self.step_size, self.penalty = float(step_size), float(penalty)
        if not math.isfinite(self.step_size) or self.step_size <= 0:
            raise ValueError("step_size must be finite and positive.")
        if not math.isfinite(self.penalty) or self.penalty < 0:
            raise ValueError("penalty must be finite and nonnegative.")
        self.register_buffer("_device_anchor", torch.empty(0), persistent=False)

    def forward(self, A, B, theta0, return_path=True):
        A, B, theta, unbatched = _batch_inputs(
            A, B, theta0, self._device_anchor.device, self._device_anchor.dtype)
        identity = torch.eye(theta.shape[-1], device=theta.device, dtype=theta.dtype)
        path = []
        for _ in range(self.steps):
            proposal = self.step_size * (A @ theta @ B - self.penalty * theta.clamp_max(0))
            theta = cayley_step(theta, proposal, identity)
            if return_path:
                path.append(theta)
        output = {"theta": theta, "scores": theta}
        if return_path:
            output["path"] = torch.stack(path, dim=1)
        return {name: value[0] for name, value in output.items()} if unbatched else output
