"""Networks that refine spectral correspondence scores.

`SpectralScoreNetwork` starts from the spectral scores of the two graphs instead of
a learned flow. The correction network of the reference models refines them; its
input channels are the spectral scores, the starting matrix `T0` (each with its
positive and negative parts), and a constant channel.

`AnchorSupervisedScoreNetwork` has the same architecture. During training, some
pairs mark between one and ceil(log2 n) true correspondences (anchors) in their
spectral scores, so the network learns to use anchors proposed by the anchor search.
"""
import math

import numpy as np
import torch
from torch import nn

from ..graphs import normalize_adjacency
from ..permutations import permutation_matrix
from ..solvers.anchor_search import anchor_search_permutation
from ..solvers.spectral import anchored_spectral_scores, spectral_scores
from .flows import LearnedFlowNetwork, _batch_inputs


class SpectralScoreNetwork(nn.Module):
    """Correct spectral correspondence scores with the reference correction network."""

    def __init__(self, width=32, depth=3, seed=0):
        """Initialize the correction network as the original spectral score network did.

        Args:
            width: Channels of each hidden layer.
            depth: Number of hidden layers.
            seed: Initialization seed. The correction network is first drawn with seed
                2 * seed + 1, as in `ReferenceScoreNetwork`; its first layer is then
                redrawn from `seed` with seven input channels. The checkpoints were
                trained from this initialization.
        """
        super().__init__()
        self.recovery = LearnedFlowNetwork(width, depth, seed=2 * int(seed) + 1)
        # Seven input channels instead of the flow's four; see `scores_from_seeds`.
        generator = torch.Generator().manual_seed(int(seed))
        self.recovery.weights[0] = nn.Parameter(
            torch.randn(7, width, 7, generator=generator) / math.sqrt(7 * 7))

    def scores_from_seeds(self, A, B, theta, seeds):
        """Refine given spectral scores.

        Args:
            A: Normalized adjacency matrices, [batch, n, n].
            B: Normalized adjacency matrices of the relabeled graphs, [batch, n, n].
            theta: Random orthogonal starting matrices, [batch, n, n].
            seeds: Spectral scores for each pair, [batch, n, n], as a NumPy array or a
                tensor on any device.
        """
        n = A.shape[-1]
        seeds = torch.as_tensor(seeds, dtype=A.dtype, device=A.device)
        s, t = math.sqrt(n) * seeds, math.sqrt(n) * theta
        H = torch.stack((s, s.relu(), (-s).relu(), t, t.relu(), (-t).relu(),
                         torch.ones_like(s)), dim=1)
        network = self.recovery
        for layer, (weight, bias) in enumerate(zip(network.weights, network.biases)):
            H = network._aggregate(weight, bias, H, A, B)
            if layer + 1 < len(network.weights):
                H = network.activation(H)
        return seeds + H[:, 0]

    def anchored_scores(self, A, B, theta, anchors):
        """Scores for one pair after marking the anchors in its spectral scores.

        Args:
            A: Normalized adjacency matrix, [1, n, n].
            B: Normalized adjacency matrix of the relabeled graph, [1, n, n].
            theta: Starting matrix, [1, n, n].
            anchors: (vertex of A, vertex of B) pairs, in the order they were chosen.
        """
        if A.ndim != 3 or A.shape[0] != 1:
            raise ValueError("Anchored scoring takes one pair at a time.")
        seeds = anchored_spectral_scores(A[0].detach().cpu().numpy(),
                                         B[0].detach().cpu().numpy(), anchors)
        return self.scores_from_seeds(A, B, theta, seeds[None])[0]

    def forward(self, A, B, theta0):
        parameter = self.recovery.biases[0]
        A, B, theta, unbatched = _batch_inputs(A, B, theta0, parameter.device, parameter.dtype)
        with torch.no_grad():
            seeds = np.stack([spectral_scores(a, b)
                              for a, b in zip(A.cpu().numpy(), B.cpu().numpy())])
            seeds = torch.as_tensor(seeds, dtype=theta.dtype, device=theta.device)
        output = {"theta": seeds, "scores": self.scores_from_seeds(A, B, theta, seeds)}
        return {key: value[0] for key, value in output.items()} if unbatched else output


class AnchorSupervisedScoreNetwork(SpectralScoreNetwork):
    """Spectral score network trained with true anchors marked in part of each batch.

    Sampling anchors needs the planted permutation, which `fit` gives only to the
    loss. In training mode the forward pass therefore returns its inputs, and the
    loss from `make_anchor_supervised_loss` computes the anchored scores. In
    evaluation mode it scores pairs like `SpectralScoreNetwork`.
    """

    def forward(self, A, B, theta0):
        if not self.training:
            return super().forward(A, B, theta0)
        if A.ndim != 3:
            raise ValueError("Training takes batched [batch, n, n] inputs.")
        return {"A": A, "B": B, "T0": theta0}


@torch.inference_mode()
def network_anchor_search_match(model, A, B, T0, *, max_states):
    """Anchor search scored by a spectral score network, one pair at a time.

    The network's rounded scores are tried first, then the rounded spectral scores it
    started from, then colour-constrained rounding, then the search. Each anchor list
    the search attempts runs the network once.

    Args:
        model: A trained `SpectralScoreNetwork` in evaluation mode.
        A: Binary adjacency matrix of the first graph.
        B: Binary adjacency matrix of the second graph.
        T0: Starting matrix of the pair.
        max_states: Largest number of anchor lists the search may attempt.

    Returns:
        A permutation matrix; it fails verification when no step finds a match.
    """
    if model.training:
        raise ValueError("Put the network in evaluation mode before the anchor search.")
    parameter = model.recovery.biases[0]
    a, b, theta = (torch.as_tensor(x, dtype=parameter.dtype, device=parameter.device)[None]
                   for x in (normalize_adjacency(A), normalize_adjacency(B), T0))
    seeds = spectral_scores(a[0].cpu().numpy(), b[0].cpu().numpy())
    scores = model.scores_from_seeds(a, b, theta, seeds[None])[0].cpu().numpy()

    def anchored_scores(anchors):
        return model.anchored_scores(a, b, theta, anchors).cpu().numpy()

    indices = anchor_search_permutation(A, B, scores, anchored_scores, max_states=max_states,
                                        seed_scores=seeds)
    return permutation_matrix(indices)
