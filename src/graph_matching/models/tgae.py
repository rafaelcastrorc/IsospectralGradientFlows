"""T-GAE (He, Ren, Wang, Lyu and Segarra, "T-GAE: Transferable Graph Autoencoder for Network
Alignment", LoG 2024).

A graph isomorphism network embeds every vertex of each graph separately; the vertices are
matched by the Hungarian algorithm on the Euclidean distances between the embeddings of A and
of B. The network is trained as a graph autoencoder: the inner products of the embeddings,
through a sigmoid, reconstruct the adjacency matrix, with the authors' class-balanced binary
cross-entropy (`tgae_loss`). It never sees the planted permutation.

The architecture and training follow the authors' code (github.com/Jason-Tree/T-GAE, whose
README names the MIT License; it has no license file, and none of its code is copied): the seven NetSimile features of each vertex as
input; a linear projection to 16 channels; eight layers, each a linear map of X + A_hat X
followed by a ReLU, with A_hat = D^(-1/2) (A + I) D^(-1/2) and X the input features next to
the previous layer's output; and a linear map of all nine layer outputs to 8 dimensions. The
authors train with Adam at learning rate 1e-3 and weight decay 5e-4. Their perturbation level
0, the default of their script, reconstructs each training graph from itself; the training
pairs here are those of every model, and both graphs of a pair are reconstructed.

`netsimile_features` computes the features of `netrd.distance.netsimile.feature_extraction`
(netrd), which the authors call, by matrix products instead of ego graphs;
`tests/test_learned_baselines.py` compares the two.
"""
import torch
from torch import nn

from .flows import _batch_inputs, _positive_integer


def netsimile_features(A):
    """The seven NetSimile features of every vertex of binary graphs A [batch, n, n]:
    degree, clustering coefficient, mean degree and mean clustering coefficient of the
    neighbors, edges in the ego network, edges leaving it, and vertices at distance two."""
    degree = A.sum(-1)
    A2 = A @ A
    triangles = (A2 * A).sum(-1) / 2
    pairs = degree * (degree - 1)
    clustering = torch.where(pairs > 0, 2 * triangles / pairs.clamp(min=1), torch.zeros_like(pairs))
    has_neighbors = degree > 0
    per_neighbor = degree.clamp(min=1)
    neighbor_degree = torch.where(has_neighbors, (A @ degree[..., None])[..., 0] / per_neighbor, 0)
    neighbor_clustering = torch.where(has_neighbors,
                                      (A @ clustering[..., None])[..., 0] / per_neighbor, 0)
    ego_edges = degree + triangles
    leaving = (A @ degree[..., None])[..., 0] - degree - 2 * triangles
    eye = torch.eye(A.shape[-1], dtype=torch.bool, device=A.device)
    second = ((A2 > 0) & (A == 0) & ~eye).sum(-1).to(A.dtype)
    return torch.stack((degree, clustering, neighbor_degree, neighbor_clustering, ego_edges,
                        leaving, second), dim=-1)


def gcn_normalized(A):
    """D^(-1/2) (A + I) D^(-1/2), with D the degrees of A + I."""
    A = A + torch.eye(A.shape[-1], dtype=A.dtype, device=A.device)
    scale = A.sum(-1).rsqrt()
    return scale[..., :, None] * A * scale[..., None, :]


class TGAE(nn.Module):
    """T-GAE on binary graphs; returns {"scores": minus the embedding distances, "embeddings_A",
    "embeddings_B"}. The starting matrix `theta0` is not used."""

    def __init__(self, *, seed=0, layers=8, width=16, dimension=8):
        """Build the encoder.

        Args:
            seed: Seed of the global generator, forked, that draws the network weights.
            layers: Graph isomorphism layers after the input projection (the authors' 8).
            width: Channels of the input projection and of every layer (the authors' 16).
            dimension: Dimension of the embeddings (the authors' 8 for Hungarian matching).
        """
        super().__init__()
        layers = _positive_integer(layers, "layers")
        width = _positive_integer(width, "width")
        dimension = _positive_integer(dimension, "dimension")
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(int(seed))
            self.project = nn.Linear(7, width)
            self.layers = nn.ModuleList(nn.Linear(7 + width, width) for _ in range(layers))
            self.output = nn.Linear(width * (layers + 1), dimension)

    def embed(self, A):
        """Embeddings of the vertices of binary graphs A [batch, n, n]."""
        features = netsimile_features(A)
        propagate = gcn_normalized(A)
        x = self.project(features)
        outputs = [x]
        for layer in self.layers:
            x = torch.cat((features, x), dim=-1)
            x = torch.relu(layer(x + propagate @ x))
            outputs.append(x)
        return self.output(torch.cat(outputs, dim=-1))

    def forward(self, A, B, theta0):
        parameter = self.output.weight
        A, B, _, unbatched = _batch_inputs(A, B, theta0, parameter.device, parameter.dtype)
        A, B = ((M != 0).to(M.dtype) for M in (A, B))
        x, y = self.embed(A), self.embed(B)
        output = {"scores": -torch.cdist(x, y), "embeddings_A": x, "embeddings_B": y}
        return {key: value[0] for key, value in output.items()} if unbatched else output
