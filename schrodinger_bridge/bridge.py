"""Run a Schrodinger-bridge sampler through the shared benchmark interface, model(A, B, T0) -> scores."""
import hashlib

import torch
from torch import nn


def load_sampler():
    """Return sample(A, B, T0, steps) -> scores, using the trained weights.

    A, B: [n, n] adjacency matrices divided by their spectral radius, with A = P B P^T. (A > 0) is the binary graph.
    T0: [n, n] random orthogonal start. Ignore it if the bridge draws its own start.
    steps: number of bridge steps.
    scores: [n, n]; a larger scores[i, j] means vertex i of A is more likely vertex j of B.
    One call is one try. The benchmark does the rounding, the repeated tries and the choice of the best try.
    """
    raise NotImplementedError("No trained model yet; use --placeholder to test the pipeline.")


def placeholder_sampler(A, B, T0, steps):
    """Untrained sampler for testing the pipeline."""
    X = T0
    for _ in range(steps):
        X = A @ X @ B + 0.1 * torch.randn_like(X)
    return X


class BridgeModel(nn.Module):
    """Call the sampler one pair at a time, with torch's random seed taken from T0.

    The benchmark creates a new try by changing T0. Seeding from T0 makes each try different even if the sampler
    ignores T0, and makes results reproducible and independent of the batch size.
    """

    def __init__(self, sample, steps):
        super().__init__()
        self.sample, self.steps = sample, steps
        self.register_buffer("_dtype_anchor", torch.empty(0))  # the benchmark reads the input dtype from here

    def forward(self, A, B, T0):
        scores = []
        with torch.random.fork_rng():
            for a, b, t in zip(A, B, T0):
                digest = hashlib.sha256(t.cpu().numpy().tobytes()).digest()
                torch.manual_seed(int.from_bytes(digest[:8], "little") >> 1)
                scores.append(self.sample(a, b, t, self.steps))
        return torch.stack(scores)


def build(steps=(1, 50), placeholder=False):
    """Benchmark registry {name: ("model", model)} with one entry per number of bridge steps."""
    sample = placeholder_sampler if placeholder else load_sampler()
    prefix = "placeholder" if placeholder else "Schrodinger bridge"
    # No ", " in names: the benchmark uses it to append the number of starts.
    return {f"{prefix} {k} step{'s' if k > 1 else ''}": ("model", BridgeModel(sample, k).eval()) for k in steps}
