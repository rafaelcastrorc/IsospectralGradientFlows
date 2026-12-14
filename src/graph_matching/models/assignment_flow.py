"""Learned multiplicative updates of a soft graph correspondence."""
import math

import numpy as np
import torch
from torch import nn

from ..data.permutations import round_scores
from .flow_prior import flow_prior
from ..training.losses import log_sinkhorn
from .decoding import DecodingModel
from .flows import _batch_inputs, _positive_integer


def center(scores):
    """Remove row and column offsets while preserving assignment rankings."""
    rows = scores - scores.mean(dim=-1, keepdim=True)
    return rows - rows.mean(dim=-2, keepdim=True)


def _unit_rms(x):
    return x / x.square().mean(dim=(-2, -1), keepdim=True).clamp_min(1e-8).sqrt()


def _entropy(log_p, dim):
    # The final column normalization can leave row sums a little off one.
    log_p = log_p - torch.logsumexp(log_p, dim=dim, keepdim=True)
    return -(log_p.exp() * log_p).sum(dim=dim, keepdim=True) / math.log(max(2, log_p.size(dim)))


class AssignmentFlow(DecodingModel):
    """Integrate centered logits with neighborhood support and a shared learned velocity.

    The time interval is [0, 1]. Each step recomputes a soft assignment and its
    uncertainty. The spectral start is deterministic, so theta0 is accepted only
    for the benchmark interface. Set learned=False for a graph-only velocity.
    """

    recovery_label = "assignment_flow_hungarian"

    def __init__(self, *, steps=8, width=32, seed=0, iterations=12,
                 temperature=1.0, learned=True):
        super().__init__()
        self.steps = _positive_integer(steps, "steps")
        self.iterations = _positive_integer(iterations, "iterations")
        self.temperature = float(temperature)
        if not math.isfinite(self.temperature) or self.temperature <= 0:
            raise ValueError("temperature must be finite and positive.")
        self.learned = learned
        width = _positive_integer(width, "width")
        # Draw reproducibly without changing the caller's random stream.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(int(seed))
            self.field = nn.Sequential(nn.Linear(7, width), nn.SiLU(),
                                       nn.Linear(width, width), nn.SiLU(),
                                       nn.Linear(width, 1, bias=False), nn.Tanh())

    def velocity(self, A, B, logits, prior, time):
        """Compute one velocity using only the observed pair and its current state."""
        log_p = log_sinkhorn(logits, self.temperature, self.iterations)
        p = log_p.exp()
        left, right = A @ p, p @ B
        support = _unit_rms(center(left @ B))
        if not self.learned:
            return support
        features = torch.stack((
            p, prior, support, _unit_rms(left - right).abs(),
            _entropy(log_p, -1).expand_as(p), _entropy(log_p, -2).expand_as(p),
            torch.full_like(p, time),
        ), dim=-1)
        return support + center(self.field(features).squeeze(-1))

    def forward(self, A, B, theta0):
        param = self.field[0].weight
        A, B, _, single = _batch_inputs(A, B, theta0, param.device, param.dtype)
        # Bound the initial evidence so a large spectral entry can still be revised.
        spectral = flow_prior(A.detach(), B.detach())
        prior = 3 * torch.tanh(math.sqrt(A.shape[-1]) * spectral / 3)
        logits = center(prior)
        for k in range(self.steps):
            logits = logits + self.velocity(A, B, logits, prior, k / self.steps) / self.steps
        return {"scores": logits[0] if single else logits}

    def decode(self, case, output):
        scores = output["scores"]
        return round_scores(scores) if np.isfinite(scores).all() else None
