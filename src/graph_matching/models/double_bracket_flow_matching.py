"""Double-bracket flow matching: a flow on the orthogonal group trained to follow the
geodesic from its start to the planted permutation.

For an isomorphic pair with planted permutation P and a start Q_0 in the component of
O(n) that contains P, the target path is the geodesic

    Q_t = Q_0 exp(t Omega),    Omega = log(Q_0^T P),

which reaches P at t = 1 and has the same generator Omega at every time. The model's
generator at the state Q and step k is

    Omega_k(Q) = skew(Q^T (gain_k A Q B + F(A, B, Q, (k + 1) / steps, S))).

Its first term is the double bracket, skew(Q^T A Q B) = [Q^T A Q, B] / 2, with one learned
gain per step. F is the correction network of the spectral two-start learned flow
(`SpectralFlowNetwork`), which also reads the spectral scores S of the pair.

Training (`make_flow_matching_loss`) regresses Omega_k(Q_t) on Omega at one step of the
path per pair, t = k / steps. Sampling takes `steps` Cayley steps of size 1 / steps along
Omega_k, from `T0` and from its opposite start, and the model recovers its own permutation
with the decoder of `SpectralTwoStartFlow`.

Every pair is supervised, symmetric graphs included. The planted permutation of a
symmetric graph is drawn uniformly from its correct permutations, and the generator with
the least squared error at Q_t is the mean of their generators, each weighted by how
likely its path is to pass through Q_t. No single one of them is enforced.
"""
import torch
from torch import nn

from ..solvers.spectral import isospectral_scores
from ..training.losses import two_start_loss
from .flows import _positive_integer, cayley_step
from .schrodinger_bridge import skew, so_log
from .spectral_two_start_flow import SpectralFlowNetwork, SpectralTwoStartFlow, opposite_start


class DoubleBracketFlow(nn.Module):
    """Cayley flow along the double bracket with learned gains plus the correction of one
    `SpectralFlowNetwork`.

    Attributes:
        gain: One multiplier of the double bracket per step, each starting at 1.
    """

    def __init__(self, *, steps, seed, width=32, depth=3):
        """Build the flow.

        Args:
            steps: Number of Cayley steps, each of size 1 / steps.
            seed: Initialization seed; the correction network is drawn with seed 2 * seed,
                as in the spectral two-start learned flow.
            width: Channels of each hidden layer.
            depth: Number of hidden layers.
        """
        super().__init__()
        self.steps = _positive_integer(steps, "steps")
        self.flow = SpectralFlowNetwork(width=width, depth=depth, seed=2 * int(seed))
        self.gain = nn.Parameter(torch.ones(self.steps, dtype=torch.float32))

    def proposal(self, A, B, theta, step, spectral):
        """The matrix M whose projection skew(theta^T M) is the generator at `step`.

        Args:
            A: Normalized adjacency matrices, [batch, n, n].
            B: Normalized adjacency matrices of the relabeled graphs, [batch, n, n].
            theta: Current orthogonal matrices, [batch, n, n].
            step: Index of the step, from 0: one integer for the batch, or a [batch] tensor
                with the step of each pair.
            spectral: `isospectral_scores` of each pair, [batch, n, n].
        """
        step = torch.as_tensor(step, device=theta.device).reshape(-1, 1, 1)
        fraction = (step + 1).to(theta.dtype) / self.steps
        return self.gain[step] * (A @ theta @ B) + self.flow(A, B, theta, fraction, spectral)

    def generator(self, A, B, theta, step, spectral):
        """Generator Omega_step(theta): the skew-symmetric matrix the flow moves along at
        `step`, per unit of path time. The arguments are those of `proposal`."""
        return skew(theta.transpose(-2, -1) @ self.proposal(A, B, theta, step, spectral))

    def forward(self, A, B, theta, spectral):
        """Final orthogonal matrices of the flow from theta.

        Args:
            A: Normalized adjacency matrices, [batch, n, n].
            B: Normalized adjacency matrices of the relabeled graphs, [batch, n, n].
            theta: Starting orthogonal matrices, [batch, n, n].
            spectral: `isospectral_scores` of each pair, [batch, n, n], read at every step.
        """
        identity = torch.eye(theta.shape[-1], device=theta.device, dtype=theta.dtype)
        # The step indices are built on the device once, not copied to it at every step.
        for step in torch.arange(self.steps, device=theta.device):
            theta = cayley_step(theta, self.proposal(A, B, theta, step, spectral) / self.steps,
                                identity)
        return theta


class DoubleBracketFlowMatching(SpectralTwoStartFlow):
    """`DoubleBracketFlow` from `T0` and from its opposite start, decoded as the spectral
    two-start learned flow.

    In evaluation mode the forward pass returns {"scores": final matrix from T0,
    "opposite_scores": final matrix from the opposite start}. In training mode it returns
    its inputs, because the target path needs the planted permutation, which `fit` gives
    only to the loss (`make_flow_matching_loss`).
    """

    def __init__(self, *, steps=45, seed=0, width=32, depth=3, anchor_guesses=4):
        """Build the flow.

        Args:
            steps: Cayley steps per start, each of size 1 / steps.
            seed: Initialization seed; the correction network is drawn with seed 2 * seed.
            width: Channels of each hidden layer.
            depth: Number of hidden layers.
            anchor_guesses: Anchor guesses per start in `decode`.
        """
        super().__init__(steps=steps, seed=seed, width=width, depth=depth,
                         anchor_guesses=anchor_guesses)
        # The parent's forward pass and decoder run whichever flow is stored under "single".
        # This flow replaces the one the parent builds, and with it the parent's step size:
        # `DoubleBracketFlow` always takes steps of size 1 / steps.
        self.single = DoubleBracketFlow(steps=steps, seed=seed, width=width, depth=depth)

    def forward(self, A, B, theta0):
        if self.training:
            if A.ndim != 3:
                raise ValueError("Training takes batched [batch, n, n] inputs.")
            return {"A": A, "B": B, "T0": theta0}
        return super().forward(A, B, theta0)


def geodesic_target(T0, P):
    """Start and generator of the geodesic to the planted permutation.

    A geodesic stays in one component of O(n), so a pair whose `T0` and P have
    determinants of opposite sign starts from the opposite start of `T0`.

    Args:
        T0: Starting orthogonal matrices, [batch, n, n].
        P: Planted permutation matrices, [batch, n, n].

    Returns:
        The starts Q_0 and the generators Omega = log(Q_0^T P), so Q_0 exp(Omega) = P.
    """
    other_component = torch.linalg.det(T0) * torch.linalg.det(P) < 0
    Q0 = torch.where(other_component[:, None, None], opposite_start(T0), T0)
    return Q0, so_log(Q0.transpose(-2, -1) @ P)


def make_flow_matching_loss(model):
    """Flow-matching objective of `DoubleBracketFlowMatching`.

    Each training pair draws one step k uniformly. The loss is the squared Frobenius
    distance between the model's generator at Q_t, t = k / steps, and the generator of the
    geodesic (`geodesic_target`), divided by the number of vertices and averaged over the
    batch. The steps come from the global generator of the training device.

    Evaluation outputs, which already contain the final matrices of both starts, are
    measured with `two_start_loss`.

    Args:
        model: The `DoubleBracketFlowMatching` being trained.
    """
    def flow_matching_loss(output, batch, temperature):
        if "scores" in output:
            return two_start_loss(output, batch, temperature)
        A, B = output["A"], output["B"]
        flow = model.single
        Q0, target = geodesic_target(output["T0"], batch["P"])
        step = torch.randint(flow.steps, (len(A),), device=A.device)
        time = (step.to(A.dtype) / flow.steps)[:, None, None]
        Qt = Q0 @ torch.linalg.matrix_exp(time * target)
        spectral = isospectral_scores(A.detach(), B.detach())
        error = flow.generator(A, B, Qt, step, spectral) - target
        vertices = A.shape[-1]
        loss = (error.square().sum(dim=(-2, -1)) / vertices).mean()
        target_norm = (target.square().sum(dim=(-2, -1)) / vertices).mean()
        return loss, {"flow_matching": loss.detach(), "target_generator_norm": target_norm}

    flow_matching_loss.requires_path = False
    return flow_matching_loss
