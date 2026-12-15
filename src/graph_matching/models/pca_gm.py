"""PCA-GM (Wang, Yan and Yang, "Learning Combinatorial Embedding Networks for Deep Graph
Matching", ICCV 2019).

Two graph convolutions embed the vertices. Between them, a cross-graph step mixes every
vertex with the vertices of the other graph, weighted by a Sinkhorn assignment of the
embeddings so far. The scores are a second Sinkhorn assignment, of the final embeddings.

The numerics follow the authors' code as maintained in pygmtools
(github.com/Thinklab-SJTU/pygmtools, Mulan PSL v2,
`solvers/third_party_licenses/PYGMTOOLS_LICENSE`), and the sizes, the Sinkhorn settings, the loss
(`permutation_loss`) and the optimizer are those of the authors' experiments: two layers of
2,048 channels, 20 alternating normalizations at temperature 0.05, and SGD with Nesterov
momentum.

The authors match image keypoints, whose input features come from a convolutional network
on the images. The graphs here have no images, so the input features are the degree and
walk features that the Schrödinger bridge reads (`node_features`), scaled to unit length as
the image features are. Two parts of the training are the project's protocol: the learning
rate decays along `fit`'s cosine rather than in steps, and the loss leaves out symmetric
graphs, whose planted permutation is only one of several correct ones.
"""
import math

import torch
from torch import nn
import torch.nn.functional as F

from ..training.losses import log_sinkhorn
from .flows import _batch_inputs, _positive_integer
from .schrodinger_bridge import N_NODE_FEATS, node_features


class GraphConvolution(nn.Module):
    """Sum of a vertex's own transformed features and the degree-normalized transformed
    features of its neighbors."""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.neighbors = nn.Linear(in_channels, out_channels)
        self.own = nn.Linear(in_channels, out_channels)

    def forward(self, x, adjacency):
        adjacency = F.normalize(adjacency, p=1, dim=-2)
        return adjacency @ F.relu(self.neighbors(x)) + F.relu(self.own(x))


class Affinity(nn.Module):
    """Bilinear scores X W Y^T of the vertex pairs, with W drawn close to the identity."""

    def __init__(self, channels):
        super().__init__()
        bound = 1 / math.sqrt(channels)
        self.weight = nn.Parameter(torch.empty(channels, channels).uniform_(-bound, bound)
                                   + torch.eye(channels))

    def forward(self, x, y):
        return x @ self.weight @ y.transpose(-1, -2)


class PCAGM(nn.Module):
    """PCA-GM on binary graphs; returns {"scores": doubly stochastic matrix}. The starting
    matrix `theta0` is not used."""

    def __init__(self, *, seed=0, width=2048, sinkhorn_iterations=10, temperature=0.05):
        """Build the network.

        Args:
            seed: Seed of the global generator, forked, that draws the network weights.
            width: Channels of both graph convolutions.
            sinkhorn_iterations: Row and column normalizations of each Sinkhorn assignment;
                10 of each are the 20 alternating normalizations of the authors' code.
            temperature: Sinkhorn temperature. Unlike the temperature `fit` anneals for the
                other models, it is part of the method and stays constant.
        """
        super().__init__()
        width = _positive_integer(width, "width")
        self.sinkhorn_iterations = _positive_integer(sinkhorn_iterations, "sinkhorn_iterations")
        self.temperature = float(temperature)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(int(seed))
            self.first = GraphConvolution(N_NODE_FEATS, width)
            self.cross_affinity = Affinity(width)
            self.cross = nn.Linear(2 * width, width)
            self.second = GraphConvolution(width, width)
            self.affinity = Affinity(width)

    def _assignment(self, scores):
        return log_sinkhorn(scores, self.temperature, self.sinkhorn_iterations).exp()

    def forward(self, A, B, theta0):
        parameter = self.cross.weight
        A, B, _, unbatched = _batch_inputs(A, B, theta0, parameter.device, parameter.dtype)
        # The network reads the binary graphs; normalization only rescales the edges.
        A, B = ((M != 0).to(M.dtype) for M in (A, B))
        x, y = (self.first(F.normalize(node_features(M), dim=-1), M) for M in (A, B))
        S = self._assignment(self.cross_affinity(x, y))
        x, y = (self.cross(torch.cat((x, S @ y), dim=-1)),
                self.cross(torch.cat((y, S.transpose(-1, -2) @ x), dim=-1)))
        scores = self._assignment(self.affinity(self.second(x, A), self.second(y, B)))
        return {"scores": scores[0] if unbatched else scores}
