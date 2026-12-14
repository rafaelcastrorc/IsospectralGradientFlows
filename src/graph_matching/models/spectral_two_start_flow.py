"""The spectral two-start learned flow: a single-network Cayley flow that reads the
spectral scores and runs from two starts of opposite determinant.

A Cayley step keeps the determinant of the orthogonal matrix, so a flow from `T0` reaches
only permutations whose sign equals det(T0). The model therefore also runs from the
opposite start, `T0` with its first column negated, and keeps both final matrices as
scores. Training (`two_start_loss`) supervises each start only where it can reach a correct
permutation. The model recovers its own permutation (`decode`): each start's scores go
through Hungarian within the joint color classes and up to four anchor guesses
(`anchor_guess_match`), and the first permutation that verifies is kept.

Every step applies the same correction network, which receives the current matrix, the
step fraction and the scores of `isospectral_scores` (each with its positive and negative
parts). The spectral scores are computed once per pair and shared by every step and both
starts. Their first-layer weights start at zero, so before training the network
corrects the flow as the four-channel network would.
"""
import math

import numpy as np
import torch
from torch import nn

from ..data.permutations import permutation_matrix
from ..solvers.anchor_search import anchor_guess_match
from ..solvers.spectral import isospectral_scores
from .decoding import DecodingModel
from .flows import LearnedFlowNetwork, _batch_inputs, _positive_integer, cayley_step


class SpectralFlowNetwork(LearnedFlowNetwork):
    """`LearnedFlowNetwork` with three spectral input channels and fused projections."""

    def __init__(self, width=32, depth=3, seed=0):
        """Draw the four-channel network from `seed` and add three zero input columns.

        Args:
            width: Channels of each hidden layer.
            depth: Number of hidden layers.
            seed: Seed of the CPU generator that draws the weights.
        """
        super().__init__(width=width, depth=depth, seed=seed)
        first = self.weights[0].detach()
        expanded = first.new_zeros((7, first.shape[1], 7))
        expanded[:, :, :4] = first
        self.weights[0] = nn.Parameter(expanded)

    @staticmethod
    def _aggregate(weight, bias, H, A, B):
        """`LearnedFlowNetwork._aggregate` with its four full-matrix projections in one
        convolution, the form the trained weights were selected with."""
        batch, channels, n, m = H.shape
        out_channels = weight.shape[1]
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

    def forward(self, A, B, theta, step_fraction, spectral):
        """Correction for the current matrices theta, [batch, n, n].

        Args:
            A: Normalized adjacency matrices, [batch, n, n].
            B: Normalized adjacency matrices of the relabeled graphs, [batch, n, n].
            theta: Current orthogonal matrices, [batch, n, n].
            step_fraction: (k + 1) / steps at step k.
            spectral: `isospectral_scores` of each pair, [batch, n, n].
        """
        scale = math.sqrt(theta.shape[-1])
        t, s = scale * theta, scale * spectral
        H = torch.stack((t, t.relu(), (-t).relu(), torch.ones_like(theta) * step_fraction,
                         s, s.relu(), (-s).relu()), dim=1)
        return self.layers(H, A, B)


class SpectralCayleyFlow(nn.Module):
    """Cayley flow whose every step adds the correction of one `SpectralFlowNetwork`."""

    def __init__(self, *, steps, step_size, seed, width=32, depth=3):
        """Build the flow.

        Args:
            steps: Number of Cayley steps.
            step_size: Multiplier on each step's proposed direction.
            seed: Initialization seed; the correction network is drawn with seed 2 * seed,
                as in the implementation the trained weights come from.
            width: Channels of each hidden layer.
            depth: Number of hidden layers.
        """
        super().__init__()
        self.steps = _positive_integer(steps, "steps")
        self.step_size = float(step_size)
        self.flow = SpectralFlowNetwork(width=width, depth=depth, seed=2 * int(seed))

    def forward(self, A, B, theta, spectral):
        """Final orthogonal matrices of the flow from theta.

        Args:
            A: Normalized adjacency matrices, [batch, n, n].
            B: Normalized adjacency matrices of the relabeled graphs, [batch, n, n].
            theta: Starting orthogonal matrices, [batch, n, n].
            spectral: `isospectral_scores` of each pair, [batch, n, n], read at every step.
        """
        identity = torch.eye(theta.shape[-1], device=theta.device, dtype=theta.dtype)
        for k in range(self.steps):
            proposal = A @ theta @ B + self.flow(A, B, theta, (k + 1) / self.steps, spectral)
            theta = cayley_step(theta, self.step_size * proposal, identity)
        return theta


def opposite_start(theta):
    """`theta` with its first column negated, which reverses the sign of its determinant."""
    signs = torch.ones(theta.shape[-1], dtype=theta.dtype, device=theta.device)
    signs[0] = -1
    return theta * signs


class SpectralTwoStartFlow(DecodingModel):
    """Spectral Cayley flow from `T0` and from its opposite start, with its own decoder.

    Returns {"scores": final matrix from T0, "opposite_scores": final matrix from the
    opposite start}.
    """

    recovery_label = "two_starts_color_classes_anchor_guesses"

    def __init__(self, *, steps=45, step_size=0.5, seed=0, width=32, depth=3, anchor_guesses=4):
        """Build the flow.

        Args:
            steps: Cayley steps per start.
            step_size: Multiplier on each step's proposed direction.
            seed: Initialization seed; the correction network is drawn with seed 2 * seed.
            width: Channels of each hidden layer.
            depth: Number of hidden layers.
            anchor_guesses: Anchor guesses per start in `decode`. Part of the method: the
                trained weights were selected with 4, independently of `ANCHOR_STATES`.
        """
        super().__init__()
        # The trained weights store the flow under "single".
        self.single = SpectralCayleyFlow(steps=steps, step_size=step_size, seed=seed,
                                         width=width, depth=depth)
        self.anchor_guesses = _positive_integer(anchor_guesses, "anchor_guesses")

    def forward(self, A, B, theta0):
        parameter = self.single.flow.biases[0]
        A, B, theta0, unbatched = _batch_inputs(A, B, theta0, parameter.device, parameter.dtype)
        spectral = isospectral_scores(A.detach(), B.detach())
        final = self.single(torch.cat((A, A)), torch.cat((B, B)),
                            torch.cat((theta0, opposite_start(theta0))),
                            torch.cat((spectral, spectral)))
        scores, opposite = final.split(len(A))
        output = {"scores": scores, "opposite_scores": opposite}
        return {key: value[0] for key, value in output.items()} if unbatched else output

    def decode(self, case, output):
        """Permutation of one pair: the first start whose `anchor_guess_match` verifies.

        Args:
            case: The pair, with its binary adjacency matrices A_raw and B_raw.
            output: The model's output for this pair, as NumPy arrays.

        Returns:
            A permutation matrix. When no start verifies, the color-constrained rounding
            of the first start with finite scores; None when neither start is finite.
        """
        fallback = None
        for key in ("scores", "opposite_scores"):
            scores = output[key]
            if not np.isfinite(scores).all():
                continue
            indices, verified = anchor_guess_match(case["A_raw"], case["B_raw"], scores,
                                                   guesses=self.anchor_guesses)
            if verified:
                return permutation_matrix(indices)
            fallback = indices if fallback is None else fallback
        return None if fallback is None else permutation_matrix(fallback)
