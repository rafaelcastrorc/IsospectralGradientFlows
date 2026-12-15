"""Learned Cayley flow that starts from the anchors and holds them while it moves.

The flow evolves an orthogonal matrix Q, whose rows are the vertices of A and columns the
vertices of B. An anchor (i, j) assumes that vertex i of A corresponds to vertex j of B. The
flow starts from a matrix with 1 at every anchor and, between the other vertices, the
orthogonal matrix closest to that block of `T0`. Every step applies the Cayley map of a skew
generator whose anchored rows and columns are zero, so the anchors stay at 1 for the whole
flow. The final matrix takes the place of `T0` in the input of a spectral score network,
whose spectral scores mark the same anchors.

Without anchors the flow starts from `T0` and moves freely. The anchor search proposes
anchors at inference; training marks true correspondences (`make_anchor_flow_loss`), as for
`AnchorSupervisedScoreNetwork`, which is this model without its flow.
"""
import numpy as np
import torch
from torch import nn

from ..solvers.spectral import anchored_spectral_scores, spectral_scores
from .flows import LearnedFlowNetwork, _batch_inputs, _positive_integer
from .spectral_scores import SpectralScoreNetwork


def anchored_start(T0, anchors):
    """Orthogonal matrix with 1 at the anchors and the polar factor of T0's remaining block.

    Args:
        T0: Orthogonal matrix of one pair, as a NumPy array.
        anchors: (vertex of A, vertex of B) pairs that repeat no vertex.

    Returns:
        (the matrix, [n] array that is 0 at the anchored vertices of B and 1 elsewhere).
    """
    T0 = np.asarray(T0, dtype=np.float64)
    n = len(T0)
    if not anchors:
        return T0, np.ones(n)
    rows, columns = (list(vertices) for vertices in zip(*anchors))
    if len(set(rows)) != len(rows) or len(set(columns)) != len(columns):
        raise ValueError("Anchors must not repeat a vertex.")
    free_rows, free_columns = (np.setdiff1d(np.arange(n), v) for v in (rows, columns))
    start = np.zeros((n, n))
    start[rows, columns] = 1.0
    if len(free_rows):
        left, _, right = np.linalg.svd(T0[np.ix_(free_rows, free_columns)])
        start[np.ix_(free_rows, free_columns)] = left @ right
    free = np.ones(n)
    free[columns] = 0.0
    return start, free


class AnchorFlow(SpectralScoreNetwork):
    """Anchored Cayley flow followed by the spectral score network.

    In training mode the forward pass returns its inputs, and the loss from
    `make_anchor_flow_loss` samples the anchors and runs the flow, because anchors need the
    planted permutation, which `fit` gives only to the loss.
    """

    supports_optional_path = True

    def __init__(self, *, steps=5, seed=0, width=32, depth=3, hold_anchors=True):
        """Build the flow and the spectral score network.

        Args:
            steps: Cayley steps.
            seed: Initialization seed. The flow network is drawn with seed 2 * seed, as in
                `ReferenceLearnedFlow`, and the score network as in `SpectralScoreNetwork`.
            width: Channels of each hidden layer of both networks.
            depth: Number of hidden layers of both networks.
            hold_anchors: Whether the steps keep the anchors fixed. False only starts the
                flow from them, the comparison that measures what holding them adds.
        """
        super().__init__(width=width, depth=depth, seed=seed)
        self.steps = _positive_integer(steps, "steps")
        self.hold_anchors = bool(hold_anchors)
        self.flow = LearnedFlowNetwork(width, depth, seed=2 * int(seed))
        self.alpha = nn.Parameter(torch.ones(self.steps))
        self.beta = nn.Parameter(torch.ones(self.steps))

    def flow_path(self, A, B, theta, anchors):
        """Matrices after every step of the flow, [batch, n, n] each.

        Args:
            A: Normalized adjacency matrices, [batch, n, n].
            B: Normalized adjacency matrices of the relabeled graphs, [batch, n, n].
            theta: Starting matrices before anchoring, [batch, n, n].
            anchors: For each pair, its (vertex of A, vertex of B) anchors.
        """
        if any(anchors):
            starts = [anchored_start(start, pair)
                      for start, pair in zip(theta.detach().cpu().numpy(), anchors)]
            theta, free = (torch.as_tensor(np.stack(values)).to(A) for values in zip(*starts))
            held = free[:, :, None] * free[:, None, :] if self.hold_anchors else None
        else:
            held = None
        identity = torch.eye(A.shape[-1], dtype=A.dtype, device=A.device)
        path = []
        for k in range(self.steps):
            correction = self.flow(A, B, theta, (k + 1) / self.steps)
            proposal = self.alpha[k] * (A @ theta @ B) + self.beta[k] * correction
            relative = theta.transpose(-2, -1) @ proposal
            omega = 0.5 * (relative - relative.transpose(-2, -1))
            if held is not None:
                omega = omega * held
            rotation, _ = torch.linalg.solve_ex(identity - 0.5 * omega, identity + 0.5 * omega)
            theta = theta @ rotation
            path.append(theta)
        return path

    def anchored_output(self, A, B, theta, anchors, *, return_path=False):
        """Final matrix and scores of a batch whose anchors are given.

        Args:
            A: Normalized adjacency matrices, [batch, n, n].
            B: Normalized adjacency matrices of the relabeled graphs, [batch, n, n].
            theta: Starting matrices, [batch, n, n].
            anchors: For each pair, its (vertex of A, vertex of B) anchors, possibly none.
            return_path: Whether to return the matrices after every step too.
        """
        path = self.flow_path(A, B, theta, anchors)
        spectral = anchored_spectral_scores(A, B, anchors)
        output = {"theta": path[-1],
                  "scores": super().refine_spectral_scores(A, B, path[-1], spectral)}
        if return_path:
            output["path"] = torch.stack(path, dim=1)
        return output

    def refine_spectral_scores(self, A, B, theta, spectral):
        """Scores without anchors, from the starting matrices `theta`; the anchor search
        calls this first."""
        path = self.flow_path(A, B, theta, [()] * len(A))
        return super().refine_spectral_scores(A, B, path[-1], spectral)

    def anchored_scores(self, A, B, theta, anchors):
        """Scores of one pair under the anchors that the anchor search proposes."""
        if A.ndim != 3 or A.shape[0] != 1:
            raise ValueError("Anchored scoring takes one pair at a time.")
        return self.anchored_output(A, B, theta, [anchors])["scores"][0]

    def forward(self, A, B, theta0, return_path=True):
        if self.training:
            if A.ndim != 3:
                raise ValueError("Training takes batched [batch, n, n] inputs.")
            return {"A": A, "B": B, "T0": theta0}
        parameter = self.recovery.biases[0]
        A, B, theta, unbatched = _batch_inputs(A, B, theta0, parameter.device, parameter.dtype)
        path = self.flow_path(A, B, theta, [()] * len(A))
        spectral = spectral_scores(A.detach(), B.detach())
        output = {"theta": path[-1],
                  "scores": super().refine_spectral_scores(A, B, path[-1], spectral)}
        if return_path:
            output["path"] = torch.stack(path, dim=1)
        return {key: value[0] for key, value in output.items()} if unbatched else output
