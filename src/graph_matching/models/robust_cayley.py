"""Two-start learned orthogonal flow with bounded influence from changed edges."""
import math

import numpy as np
import torch

from ..data.permutations import adjacency_mismatches, round_scores
from ..solvers.spectral import isospectral_scores
from .flow_prior import flow_prior
from .flows import _batch_inputs, cayley_step
from .spectral_two_start_flow import SpectralTwoStartFlow, opposite_start


def robust_direction(A, B, theta, delta):
    """Negative half-gradient of the elementwise pseudo-Huber loss on A T - T B.

    A and B are symmetric. A scalar or one [batch, 1, 1] cutoff can be supplied.
    """
    residual = A @ theta - theta @ B
    influence = residual * torch.rsqrt(1 + (residual / delta).square())
    return 0.5 * (influence @ B - A @ influence)


def decode_by_disagreement(case, output):
    """Round each finite start freely and prefer fewer observed edge errors.

    Ties keep the first start. Only observed binary graphs enter the comparison.
    This can also decode the original model's outputs without changing its weights.
    """
    best, minimum = None, math.inf
    for key in ("scores", "opposite_scores"):
        scores = output[key]
        if not np.isfinite(scores).all():
            continue
        candidate = round_scores(scores)
        errors = adjacency_mismatches(case["A_raw"], case["B_raw"], candidate)
        if errors < minimum:
            best, minimum = candidate, errors
    return best


class RobustCayleyFlow(SpectralTwoStartFlow):
    """Reuse the two-start checkpoint and replace the quadratic graph force.

    cutoff is in units of the pooled RMS entry of the two normalized graphs.
    Set cutoff=None for the original quadratic force. Set strict_spectrum=True
    to suppress the spectral input on different spectra as in the original.
    With both controls enabled, forward reproduces the reference trajectories.
    Use original_decoder=True to independently restore its anchor search.
    """

    recovery_label = "two_starts_min_observed_disagreement"

    def __init__(self, *, cutoff=1.0, strict_spectrum=False, original_decoder=False,
                 **kwargs):
        super().__init__(**kwargs)
        if cutoff is not None and (not math.isfinite(cutoff) or cutoff <= 0):
            raise ValueError("cutoff must be finite and positive or None.")
        self.cutoff = cutoff
        self.strict_spectrum = strict_spectrum
        self.original_decoder = original_decoder
        if original_decoder:
            self.recovery_label = SpectralTwoStartFlow.recovery_label

    def _integrate(self, A, B, theta, prior):
        if self.cutoff is None:
            return self.single(A, B, theta, prior)
        energy = 0.5 * (A.square() + B.square()).mean(dim=(-2, -1), keepdim=True)
        delta = (self.cutoff * energy.sqrt()).clamp_min(torch.finfo(A.dtype).eps)
        identity = torch.eye(theta.shape[-1], dtype=theta.dtype, device=theta.device)
        for k in range(self.single.steps):
            force = robust_direction(A, B, theta, delta)
            correction = self.single.flow(A, B, theta, (k + 1) / self.single.steps, prior)
            theta = cayley_step(theta, self.single.step_size * (force + correction), identity)
        return theta

    def forward(self, A, B, theta0):
        param = self.single.flow.biases[0]
        A, B, theta0, single = _batch_inputs(A, B, theta0, param.device, param.dtype)
        score_fn = isospectral_scores if self.strict_spectrum else flow_prior
        prior = score_fn(A.detach(), B.detach())
        starts = torch.cat((theta0, opposite_start(theta0)))
        final = self._integrate(torch.cat((A, A)), torch.cat((B, B)), starts,
                                torch.cat((prior, prior)))
        first, second = final.chunk(2)
        if single:
            first, second = first[0], second[0]
        return {"scores": first, "opposite_scores": second}

    def decode(self, case, output):
        if self.original_decoder:
            return super().decode(case, output)
        return decode_by_disagreement(case, output)
