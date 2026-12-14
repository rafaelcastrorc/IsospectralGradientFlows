"""Adaptive Proximal Coset + Specialist with Structural Repair."""

from pathlib import Path

import numpy as np
import torch

from graph_matching.data.datasets import FrozenDataset

from .consensus import RefinedMatcher
from .runtime import weights

NAME = "adaptive_proximal_coset"
LABEL = "Adaptive Proximal Coset + Specialist with Structural Repair"


class AdaptiveProximalCoset:
    """Predict target indices in source order. All trainable state belongs to the instance."""

    def __init__(self, checkpoint=None, *, device="cpu"):
        self.path = Path(
            checkpoint
            or Path("trained_weights")
            / FrozenDataset.REFERENCE
            / NAME
            / "round_1"
            / "best.pt"
        )
        self.state = torch.load(self.path, map_location="cpu", weights_only=True)
        self.device = torch.device(device)
        token = weights.set(self.state)
        try:
            with torch.random.fork_rng(devices=[]):
                self.proposals = RefinedMatcher(device=self.device)
        finally:
            weights.reset(token)

    @torch.no_grad()
    def __call__(self, A, B, *, T0=None, seed=811, stage="flagship", control="full"):
        """Use observed adjacency only. Optional stage and control arguments reproduce ablations."""
        from . import edits, residual, restart, search

        if stage not in ("incumbent", "residual", "balanced", "restart", "flagship"):
            raise ValueError(f"Unknown adaptive stage {stage}")
        token = weights.set(self.state)
        try:
            a, b = np.asarray(A), np.asarray(B)
            p = self.proposals(a, b, T0=T0, seed=seed)
            if stage == "incumbent":
                return p
            # Use float matrices for the residual and embedding computations.
            a, b = [np.ascontiguousarray(x, dtype=np.float32) for x in (a, b)]
            p = residual.refine(a, b, p, [])[0]
            p = residual.correct(a, b, p)[0]
            p = edits.project(a, b, p)[0]
            if stage == "residual":
                return p
            p = edits.refine(a, b, p)[0]
            if stage == "balanced":
                return p
            p = restart.refine(a, b, p)[0]
            if stage == "restart":
                return p
            return search.refine(a, b, p, control)[0]
        finally:
            weights.reset(token)
