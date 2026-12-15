"""Deep Graph Matching Consensus (Fey, Lenssen, Morris, Masci and Kriege, ICLR 2020).

A first graph network embeds the vertices of both graphs; the inner products of the
embeddings score the correspondences. Each consensus step then draws a random function on
the vertices of A, carries it to B through the current soft assignment, embeds both
functions with a second graph network, and corrects the score of every vertex pair by how
much the two embeddings differ.

The numerics follow the authors' code (github.com/rusty1s/deep-graph-matching-consensus,
MIT License, `solvers/third_party_licenses/DGMC_LICENSE`), dense variant, written for batches of
equally sized graphs. The architecture is that of the paper's experiment on graphs without
vertex features (its Section 4.1): one-hot vertex degrees as input, and for both networks a
graph isomorphism network with three layers of 32 channels and batch normalization. The
consensus runs 10 steps in training and 20 in evaluation.

Two things differ from the paper's experiment because the project's protocol fixes them:
the permutation is the Hungarian assignment of the final scores rather than the largest
score of each row, and the loss (`dgmc_loss`) leaves out symmetric graphs, whose planted
permutation is only one of several correct ones.
"""
import torch
from torch import nn

from .flows import _batch_inputs, _positive_integer
from .schrodinger_bridge import pair_generator


class _GINLayer(nn.Module):
    """One graph isomorphism layer: a two-layer perceptron of (1 + eps) x + sum of the
    neighbors, with a trained eps."""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.eps = nn.Parameter(torch.zeros(1))
        self.first = nn.Linear(in_channels, out_channels)
        self.norm = nn.BatchNorm1d(out_channels)
        self.second = nn.Linear(out_channels, out_channels)

    def forward(self, x, adjacency):
        x = torch.relu(self.first((1 + self.eps) * x + adjacency @ x))
        # One normalization over every vertex of the batch, as in a batch of sparse graphs.
        x = self.norm(x.flatten(0, 1)).view_as(x)
        return self.second(x)


class GIN(nn.Module):
    """Graph isomorphism network: the input and every layer's output, concatenated and
    mapped to `out_channels`."""

    def __init__(self, in_channels, out_channels, layers):
        super().__init__()
        self.layers = nn.ModuleList(
            _GINLayer(in_channels if k == 0 else out_channels, out_channels)
            for k in range(layers))
        self.final = nn.Linear(in_channels + layers * out_channels, out_channels)

    def forward(self, x, adjacency):
        outputs = [x]
        for layer in self.layers:
            outputs.append(layer(outputs[-1], adjacency))
        return self.final(torch.cat(outputs, dim=-1))


class DeepGraphMatchingConsensus(nn.Module):
    """DGMC on binary graphs.

    Returns {"scores": soft assignment after the consensus steps, "initial_scores": soft
    assignment before them}; the rows of both sum to 1. The starting matrix `theta0` is not
    an input of the method: in evaluation its bytes seed the random functions of the pair,
    so that a pair's result is reproducible and does not depend on its batch.
    """

    def __init__(self, *, seed=0, width=32, layers=3, training_steps=10, evaluation_steps=20,
                 max_degree=255):
        """Build both networks.

        Args:
            seed: Seed of the global generator, forked, that draws the network weights.
            width: Channels of every layer, and of the random functions.
            layers: Layers of each graph isomorphism network.
            training_steps: Consensus steps in training mode.
            evaluation_steps: Consensus steps in evaluation mode.
            max_degree: Largest degree with its own input column; larger degrees share it.
                The largest graphs of the benchmarks have 256 vertices.
        """
        super().__init__()
        self.width = _positive_integer(width, "width")
        self.training_steps = _positive_integer(training_steps, "training_steps")
        self.evaluation_steps = _positive_integer(evaluation_steps, "evaluation_steps")
        self.max_degree = _positive_integer(max_degree, "max_degree")
        layers = _positive_integer(layers, "layers")
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(int(seed))
            self.embedding = GIN(self.max_degree + 1, self.width, layers)
            self.consensus = GIN(self.width, self.width, layers)
            self.correction = nn.Sequential(nn.Linear(self.width, self.width), nn.ReLU(),
                                            nn.Linear(self.width, 1))

    def _degrees(self, adjacency):
        degrees = adjacency.sum(-1).long().clamp(max=self.max_degree)
        return nn.functional.one_hot(degrees, self.max_degree + 1).to(adjacency.dtype)

    def _random_functions(self, theta0, steps):
        """Random vertex functions of every consensus step, [steps, batch, n, width]."""
        shape = (theta0.shape[0], steps, theta0.shape[-1], self.width)
        if self.training:
            functions = torch.randn(shape, device=theta0.device, dtype=theta0.dtype)
        else:
            functions = torch.stack([torch.randn(shape[1:], generator=pair_generator(start))
                                     for start in theta0]).to(theta0)
        return functions.transpose(0, 1)

    def forward(self, A, B, theta0):
        parameter = self.correction[0].weight
        A, B, theta0, unbatched = _batch_inputs(A, B, theta0, parameter.device, parameter.dtype)
        # The networks read the binary graphs; normalization only rescales the edges.
        A, B = ((M != 0).to(M.dtype) for M in (A, B))
        embedded_a = self.embedding(self._degrees(A), A)
        embedded_b = self.embedding(self._degrees(B), B)
        logits = embedded_a @ embedded_b.transpose(-1, -2)
        initial = logits.softmax(-1)
        steps = self.training_steps if self.training else self.evaluation_steps
        for function_a in self._random_functions(theta0, steps):
            function_b = logits.softmax(-1).transpose(-1, -2) @ function_a
            difference = (self.consensus(function_a, A).unsqueeze(-2)
                          - self.consensus(function_b, B).unsqueeze(-3))
            logits = logits + self.correction(difference).squeeze(-1)
        output = {"scores": logits.softmax(-1), "initial_scores": initial}
        return {key: value[0] for key, value in output.items()} if unbatched else output
