"""Chained FGNNs for graph alignment (ChFGNN; Lelarge, "Chaining 2-FWL GNNs for Combinatorial
Graph Alignment", 2025).

Each link is a folklore graph network (FGNN, a 2-FWL network) that reads one graph as two
channels on its vertex pairs, the adjacency matrix and a vertex rank on the diagonal, and
embeds its vertices; the inner products of the embeddings of A and B score the
correspondences. The first link sees no ranks. After each link, the Hungarian assignment
of its scores matches the vertices; every vertex of A is ranked by the number of its edges
that the matching maps onto edges of B, and its matched vertex of B gets the same rank. The
next link reads these ranks, so matched vertices carry the same mark into it.

Training (`training_stages`, run by `train_round`) trains the links one after another: link
0 and link 1 start from fresh weights, and every later link from the trained weights of the
one before it; each stage trains only its own link, on the ranks of the trained links before
it, with the cross-entropy of the planted match (`chained_fgnn_loss`).

In evaluation a pair runs the authors' inference loop: the links in order, then up to 80
further passes of the last link, keeping the matching with the most common edges; the loop
stops once 10 passes in a row raise that count by no more than 0.1%. The result is that
matching, or with `faq=True` one FAQ run started from it.

The numerics follow the authors' code (github.com/mlelarge/chaining-gnn-graph-alignment,
Apache License 2.0, `solvers/third_party_licenses/CHFGNN_LICENSE`): the network of their
`fgnn` configuration (width 256, two memory-efficient residual blocks, two-layer
perceptrons), its graph normalization and positional encoding of the ranks, the ranking
rule, and the inference loop with its defaults. Three things differ:

- The authors' code replaces the matches of the first 20 vertices with the planted ones
  before it ranks, in training and also at inference whenever the pairs carry labels,
  although their configuration sets no seeds. Here no planted match enters the ranks.
- Training uses this project's protocol (`REFERENCE_MODELS`): its pairs and validation, in
  float32 rather than mixed precision; each link's checkpoint is selected on validation,
  and the next link is trained on the ranks of the selected weights, where the authors use
  the weights at the end of each link's training.
- The inference loop keeps the best matching of each pair, where the authors keep the link
  with the best mean over the whole test set, so that a pair's result does not depend on
  the other pairs.
"""
import math

import numpy as np
from scipy.optimize import linear_sum_assignment, quadratic_assignment
import torch
from torch import nn

from ..data.permutations import permutation_matrix, round_scores
from .decoding import DecodingModel
from .flows import _batch_inputs, _positive_integer

# Largest batch size times n squared of one forward pass of a link outside training; larger
# batches are split.
_EVALUATION_ELEMENTS = 2 ** 17


def _graph_normalize(x, eps=1e-5):
    """The authors' normalization of every channel of a sample over its last two axes."""
    means = torch.mean(x, dim=(-1, -2), keepdim=True)
    variances = torch.var(x, unbiased=False, dim=(-1, -2), keepdim=True)
    return (x - means) / (2 * torch.sqrt(x.size(-1) * (variances + eps)))


class _GraphNorm(nn.Module):
    """`_graph_normalize` with a trained scale and shift per channel."""

    def __init__(self, channels):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(1, channels, 1, 1))
        self.bias = nn.Parameter(torch.zeros(1, channels, 1, 1))

    def forward(self, x):
        return self.weight * _graph_normalize(x) + self.bias


class _PairPerceptron(nn.Module):
    """Perceptron applied to every vertex pair (1 x 1 convolutions), then normalized."""

    def __init__(self, in_channels, out_channels, depth):
        super().__init__()
        self.convs = nn.ModuleList()
        for _ in range(depth):
            conv = nn.Conv2d(in_channels, out_channels, kernel_size=1, padding=0, bias=True)
            nn.init.xavier_uniform_(conv.weight)
            nn.init.zeros_(conv.bias)
            self.convs.append(conv)
            in_channels = out_channels
        self.gn = _GraphNorm(out_channels)

    def forward(self, x):
        for conv in self.convs[:-1]:
            x = torch.relu(conv(x))
        return self.gn(self.convs[-1](x))


class _Embedding(nn.Module):
    """First layer: one convolution of the two input channels, normalized."""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1, padding=0, bias=True)
        self.gn = _GraphNorm(out_channels)

    def forward(self, x):
        return self.gn(self.conv(x))


class _Block(nn.Module):
    """Memory-efficient residual block: x + mlp3([x @ mlp2(x), x]), the product taken per
    channel over the vertex axes."""

    def __init__(self, channels, depth):
        super().__init__()
        self.mlp2 = _PairPerceptron(channels, channels, depth)
        self.mlp3 = _PairPerceptron(2 * channels, channels, depth)

    def forward(self, x):
        product = torch.matmul(x, self.mlp2(x))
        return x + self.mlp3(torch.cat((product, x), dim=1))


class _RankEncoding(nn.Module):
    """Sinusoidal encoding of each vertex's rank, a two-layer perceptron, normalized."""

    def __init__(self, channels, max_period=1 / 10000):
        super().__init__()
        self.channels = channels
        self.max_period = max_period
        self.pe = nn.Sequential(nn.Linear(channels, channels), nn.SiLU(),
                                nn.Linear(channels, channels))

    def forward(self, ranks):
        half = self.channels // 2
        frequencies = torch.exp(-math.log(self.max_period)
                                * torch.arange(start=0, end=half, dtype=torch.float32) / half
                                ).to(device=ranks.device)
        angles = ranks[:, :, None].float() * frequencies[None, None]
        encoding = torch.cat([torch.cos(angles), torch.sin(angles)], dim=-1)
        if self.channels % 2:
            encoding = torch.cat([encoding, torch.zeros_like(encoding[:, :, :1])], dim=-1)
        return _graph_normalize(self.pe(encoding.to(ranks.dtype)).permute(0, 2, 1))


class FGNNLink(nn.Module):
    """One link: vertex embeddings [batch, 2 * width, n] of graphs given as
    [batch, 2, n, n] (adjacency, ranks on the diagonal)."""

    def __init__(self, width=256, blocks=2, depth=2):
        super().__init__()
        self.emb = _Embedding(2, width)
        self.blocks = nn.ModuleList(_Block(width, depth) for _ in range(blocks))
        self.rank = _RankEncoding(width)

    def forward(self, x):
        h = self.emb(x)
        for block in self.blocks:
            h = block(h)
        ranks = torch.sum(torch.diagonal(x, dim1=-2, dim2=-1), 1)
        return torch.cat((torch.max(h, -1)[0], self.rank(ranks)), dim=1)


def _feedback(log_scores, A, B):
    """The authors' ranking after one link, for one pair.

    Args:
        log_scores: [n, n] float32 log-softmax of the link's scores.
        A: Binary adjacency matrix of the first graph, float32.
        B: Binary adjacency matrix of the second graph, float32.

    Returns:
        (matched vertex of B for each vertex of A, number of common edges, ranks of the
        vertices of A, ranks of the vertices of B).
    """
    columns = linear_sum_assignment(-log_scores)[1]
    common = A * B[columns, :][:, columns]
    order = np.argsort(common.sum(1))
    n = len(columns)
    values = (np.arange(n) / n).astype(np.float32)
    ranks_a, ranks_b = np.zeros(n, dtype=np.float32), np.zeros(n, dtype=np.float32)
    ranks_a[order] = values
    ranks_b[columns[order]] = values
    return columns, float(common.sum() / 2), ranks_a, ranks_b


class ChainedFGNN(DecodingModel):
    """Chained FGNNs on binary graphs.

    In evaluation the forward pass returns {"scores": log-softmax of the scores of the
    matching it keeps}; the decoder rounds them with the Hungarian algorithm, which gives
    that matching, or with `faq=True` runs FAQ from it. While `start_stage(k)` is in effect
    the model is link k of the chain in training: training returns {"raw": scores of link k},
    and evaluation returns link k's log-softmax scores, without the inference loop.
    """

    def __init__(self, *, seed=0, links=10, width=256, blocks=2, depth=2, faq=False,
                 extra_passes=80, patience=10, tolerance=1e-3):
        """Build every link of the chain.

        Args:
            seed: Seed of the global generator, forked, that draws the weights of the links.
            links: Number of links L.
            width: Channels of the pair features of each link.
            blocks: Residual blocks of each link.
            depth: Layers of each perceptron.
            faq: Whether the decoder refines the kept matching with one FAQ run.
            extra_passes: Largest number of passes of the last link after the chain.
            patience: Passes in a row without enough gain that stop the inference loop.
            tolerance: Relative gain in common edges that counts as enough.
        """
        super().__init__()
        self.training_stages = _positive_integer(links, "links")
        self.extra_passes = int(extra_passes)
        self.patience = _positive_integer(patience, "patience")
        self.tolerance = float(tolerance)
        self.faq = bool(faq)
        self.stage = None
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(int(seed))
            self.links = nn.ModuleList(FGNNLink(width, blocks, depth) for _ in range(links))

    @property
    def recovery_label(self):
        return "chain_faq" if self.faq else "chain_hungarian"

    def start_stage(self, stage):
        """Make the model link `stage` of the chain in training, or the whole chain (None).

        From link 2 on, the link starts from the weights of the link before it. Only the
        link of the stage keeps gradients.
        """
        if stage is not None:
            stage = int(stage)
            if not 0 <= stage < self.training_stages:
                raise ValueError(f"Stage must be in 0, ..., {self.training_stages - 1}.")
            if stage >= 2:
                self.links[stage].load_state_dict(self.links[stage - 1].state_dict())
        self.stage = stage
        for index, link in enumerate(self.links):
            link.requires_grad_(index == stage)

    def _scores(self, link, x_a, x_b, *, split):
        """Scores [batch, n, n] of one link, in pieces of `_EVALUATION_ELEMENTS` if `split`."""
        size = max(1, _EVALUATION_ELEMENTS // x_a.shape[-1] ** 2) if split else len(x_a)
        pieces = [torch.matmul(link(x_a[i:i + size]).transpose(1, 2), link(x_b[i:i + size]))
                  for i in range(0, len(x_a), size)]
        return torch.cat(pieces)

    @staticmethod
    def _inputs(M, ranks):
        x = torch.zeros((len(M), 2, *M.shape[1:]), dtype=M.dtype, device=M.device)
        x[:, 0] = M
        x[:, 1] = torch.diag_embed(ranks)
        return x

    def _pass(self, link, A, B, ranks_a, ranks_b, numpy_graphs):
        """One link on every pair: log-softmax scores and the feedback of each pair."""
        scores = self._scores(link, self._inputs(A, ranks_a), self._inputs(B, ranks_b),
                              split=True)
        # As in the authors' code: float32 scores, log-softmax on the CPU.
        log_scores = torch.log_softmax(scores.to(torch.float32).cpu(), -1)
        feedback = [_feedback(weight, a, b) for weight, (a, b)
                    in zip(log_scores.numpy(), numpy_graphs)]
        to_device = lambda values: torch.as_tensor(np.stack(values), dtype=A.dtype,
                                                   device=A.device)
        return (log_scores.to(A.device), [f[0] for f in feedback], [f[1] for f in feedback],
                to_device([f[2] for f in feedback]), to_device([f[3] for f in feedback]))

    def forward(self, A, B, theta0):
        parameter = self.links[0].emb.conv.weight
        A, B, theta0, unbatched = _batch_inputs(A, B, theta0, parameter.device, parameter.dtype)
        # The networks read the binary graphs; normalization only rescales the edges.
        A, B = ((M != 0).to(M.dtype) for M in (A, B))
        graphs = list(zip((A.cpu().numpy() != 0).astype(np.float32),
                          (B.cpu().numpy() != 0).astype(np.float32)))
        ranks_a = ranks_b = torch.zeros(A.shape[:2], dtype=A.dtype, device=A.device)
        if self.stage is not None:
            with torch.no_grad():
                for link in self.links[:self.stage]:
                    *_, ranks_a, ranks_b = self._pass(link, A, B, ranks_a, ranks_b, graphs)
            link = self.links[self.stage]
            if self.training:
                return {"raw": self._scores(link, self._inputs(A, ranks_a),
                                            self._inputs(B, ranks_b), split=False)}
            output = {"scores": self._pass(link, A, B, ranks_a, ranks_b, graphs)[0]}
        else:
            output = {"scores": self._loop(A, B, graphs)}
        return {key: value[0] for key, value in output.items()} if unbatched else output

    @torch.no_grad()
    def _loop(self, A, B, graphs):
        """The authors' inference loop, run for every pair on its own."""
        count = len(A)
        best_common = np.full(count, -np.inf)
        best_scores = torch.zeros_like(A)
        stop = np.full(count, self.patience)
        active = np.ones(count, dtype=bool)
        ranks_a = ranks_b = torch.zeros(A.shape[:2], dtype=A.dtype, device=A.device)
        schedule = list(self.links) + [self.links[-1]] * self.extra_passes
        for index, link in enumerate(schedule):
            log_scores, _, common, new_a, new_b = self._pass(link, A, B, ranks_a, ranks_b, graphs)
            for pair in np.flatnonzero(active):
                gain = common[pair] - best_common[pair]
                if gain > 0:
                    best_common[pair] = common[pair]
                    best_scores[pair] = log_scores[pair].to(A.dtype)
                # The authors' patience rule: a gain counts relative to the best count once
                # that count exceeds the tolerance, and in absolute terms before.
                if best_common[pair] > self.tolerance:
                    enough = gain / best_common[pair] > self.tolerance
                else:
                    enough = gain > self.tolerance
                stop[pair] = self.patience if enough else stop[pair] - 1
                if stop[pair] == 0:
                    active[pair] = False
            # Only pairs that went through every link make the extra passes.
            if not active.any():
                break
            ranks_a, ranks_b = new_a, new_b
        return best_scores

    def decode(self, case, output):
        """Permutation of one pair: the Hungarian assignment of the kept scores, which is the
        kept matching, or with `faq=True` the result of FAQ started from it."""
        scores = output["scores"]
        if not np.isfinite(scores).all():
            return None
        matching = round_scores(scores)
        if not self.faq:
            return matching
        A, B = (np.asarray(case[key], dtype=np.float32) for key in ("A_raw", "B_raw"))
        result = quadratic_assignment(A, -B, method="faq",
                                      options={"P0": np.asarray(matching, dtype=np.float64)})
        return permutation_matrix(result.col_ind)
