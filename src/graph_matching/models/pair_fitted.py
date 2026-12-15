"""Unsupervised matching networks fitted to each pair: SIGMA and GADL.

Both methods train a network on the very pair they match, with an objective that does not
read the planted permutation, and match its vertices from the fitted network. They have no
weights to train beforehand: the model's forward pass fits a fresh network to every pair of
the batch and returns its scores. The networks of a batch are fitted together, each with its
own parameters in a leading pair dimension; the objective is the sum of the pairs' objectives
and Adam treats every entry separately, so a pair is fitted as if it were alone. Each pair's
initial weights and random draws come from generators seeded by the pair's two graphs, so a
pair starts from the same weights and draws in any batch; its scores can still differ in the
last digits between batch sizes, which use other GPU kernels, and SIGMA's hundred steps can
amplify such differences.

SIGMA (Liu, Wang, Saxena, Chen and Hu, "Stochastic Iterative Graph Matching", ICML 2021)
follows the common-graph-matching code of the authors (github.com/lcl-liu/SIGMA, which has no
license; none of it is copied): input features are the degree distribution; a graph
isomorphism network of five layers of 256 tanh units and a 256-unit tanh output, after a batch
normalization of the input, embeds each graph, the input of each of T = 5 rounds weighted by
the previous round's matching; the logits are 50 times the cosine similarities, padded with
zeros for unmatched vertices; Gumbel-Sinkhorn samples them (10 samples, temperature 1, 10
normalizations of each kind); and the objective is the expected number of matched edges,
minus 0.01 times the mismatched ones, over the rounds whose reward improved. Adam runs for
100 steps at learning rate 1e-4 with weight decay 1e-4, and the logits of the best round of a
final evaluation pass, still with Gumbel noise as in the code, are the scores. The batch
normalization keeps the code's statistics: those of each graph while fitting, and running
averages of them in the evaluation pass.

GADL (Behmanesh, Turan and Ovsjanikov, "Graph Alignment via Dual-Pass Spectral Encoding and
Latent Space Communication", 2025) follows the authors' code (github.com/maysambehmanesh/GADL,
which has no license; none of it is copied): two linear graph convolutions, one with the
low-pass operator D^(-1/2) (D + A + I) D^(-1/2) / 2 and one with the high-pass operator
D^(-1/2) (D - A - I) D^(-1/2) / 2 (D the degrees of A + I), embed each graph, with a residual
projection of the input; the objective adds to the graph-autoencoder loss of each graph (as
in `tgae_loss`) two functional maps between the Laplacian eigenbases, learned with the
networks and penalized for not mapping the spectral coefficients of the embeddings, for not
commuting with the eigenvalues, and for not being orthogonal and mutually inverse; and the
vertices are matched by the distances between the normalized embeddings. The settings are
those of the code's ACM-DBLP configuration (one layer, 1,024 channels, residual projection,
50 Adam steps at learning rate 1e-4 with weight decay 5e-4) or its Douban configuration
(three layers, 512 channels, no residual, 100 steps), chosen on the validation pairs. The
code takes 300 eigenvectors of graphs of thousands of vertices; here every graph has fewer
than 300 vertices and uses all of its eigenvectors. Graphs without vertex attributes have no
input features in the code; as in T-GAE, on which GADL builds, they are the seven NetSimile
features (`netsimile_features`).
"""
import hashlib

import torch
from torch import nn
import torch.nn.functional as F

from .flows import _batch_inputs, _positive_integer
from .tgae import netsimile_features

SIGMA_SETTINGS = dict(width=256, rounds=5, temperature=1.0, sinkhorn_iterations=10, samples=10,
                      mismatch=0.01, learning_rate=1e-4, weight_decay=1e-4, steps=100,
                      logit_scale=50.0)
GADL_CONFIGURATIONS = {
    "acm_dblp": dict(layers=1, width=1024, residual=True, steps=50),
    "douban": dict(layers=3, width=512, residual=False, steps=100),
}
GADL_SETTINGS = dict(learning_rate=1e-4, weight_decay=5e-4, eigenvectors=300, alpha=1e-3,
                     beta=1e-2, bijectivity=0.1, orthogonality=0.1)


def pair_generators(A, B, seed, device):
    """A CPU and a device generator for each pair, seeded by the pair's binary graphs."""
    generators = []
    for a, b in zip((A != 0).cpu().numpy(), (B != 0).cpu().numpy()):
        digest = hashlib.sha256(a.tobytes() + b.tobytes() + str(int(seed)).encode()).digest()
        value = int.from_bytes(digest[:8], "little")
        cpu = torch.Generator().manual_seed(value)
        on_device = torch.Generator(device=device).manual_seed(value) if device.type != "cpu" else cpu
        generators.append((cpu, on_device))
    return generators


def _uniform(generators, shape, bound, device):
    """One tensor of `shape` per pair, uniform on [-bound, bound], stacked: [pairs, *shape]."""
    return torch.stack([torch.empty(shape).uniform_(-bound, bound, generator=cpu)
                        for cpu, _ in generators]).to(device)


def _linear(generators, inputs, outputs, device, bias=True, glorot=False):
    """Weights [pairs, inputs, outputs] (and a bias [pairs, 1, outputs]) drawn as PyTorch draws
    those of nn.Linear, or Glorot-uniform with zero bias as PyTorch Geometric's GCNConv."""
    if glorot:
        weight = _uniform(generators, (inputs, outputs), (6 / (inputs + outputs)) ** 0.5, device)
        offset = torch.zeros(len(generators), 1, outputs, device=device)
    else:
        weight = _uniform(generators, (inputs, outputs), inputs ** -0.5, device)
        offset = _uniform(generators, (1, outputs), inputs ** -0.5, device)
    return [weight, offset] if bias else [weight]


def _binary_inputs(module, A, B, theta0):
    """Binary float32 graphs, copied out of inference mode so the fit can take gradients."""
    A, B, _, unbatched = _batch_inputs(A, B, theta0, None, torch.float32)
    return (A != 0).float().clone(), (B != 0).float().clone(), unbatched


def autoencoder_loss(embeddings, adjacency):
    """The graph-autoencoder loss of `tgae_loss` for each pair: [pairs]."""
    entries = adjacency.shape[-1] ** 2
    edges = adjacency.sum(dim=(-2, -1))
    weight = 1 + ((entries - edges) / edges - 1)[:, None, None] * adjacency
    reconstructed = torch.sigmoid(embeddings @ embeddings.transpose(-1, -2))
    entropy = F.binary_cross_entropy(reconstructed, adjacency, weight=weight, reduction="none")
    return entries / (2 * (entries - edges)) * entropy.mean(dim=(-2, -1))


class SIGMA(nn.Module):
    """SIGMA fitted to each pair; returns {"scores": logits of the best round}. The starting
    matrix `theta0` is not used."""

    def __init__(self, *, seed=0, **settings):
        super().__init__()
        unknown = set(settings) - set(SIGMA_SETTINGS)
        if unknown:
            raise ValueError(f"Unknown SIGMA settings: {sorted(unknown)}")
        self.seed = int(seed)
        self.settings = {**SIGMA_SETTINGS, **settings}
        for key in ("width", "rounds", "sinkhorn_iterations", "samples", "steps"):
            _positive_integer(self.settings[key], key)

    def _initial_weights(self, generators, device):
        width = self.settings["width"]
        pairs = len(generators)
        parameters = {"scale": torch.ones(pairs, 1, 1, device=device),
                      "shift": torch.zeros(pairs, 1, 1, device=device)}
        for layer in range(5):
            parameters[f"layer{layer}"] = _linear(generators, 1 if layer == 0 else width, width,
                                                  device)
        parameters["output"] = _linear(generators, width, width, device, bias=False)
        return parameters

    def _embed(self, parameters, statistics, x, adjacency, fitting):
        """The network's embeddings of one graph per pair; updates the normalization's
        running averages while fitting, as a batch normalization in training mode does."""
        if fitting:
            mean, variance = x.mean(dim=1, keepdim=True), x.var(dim=1, keepdim=True, unbiased=False)
            unbiased = variance * x.shape[1] / max(x.shape[1] - 1, 1)
            statistics["mean"] = 0.9 * statistics["mean"] + 0.1 * mean.detach()
            statistics["variance"] = 0.9 * statistics["variance"] + 0.1 * unbiased.detach()
        else:
            mean, variance = statistics["mean"], statistics["variance"]
        x = (x - mean) / torch.sqrt(variance + 1e-5) * parameters["scale"] + parameters["shift"]
        outputs = []
        for layer in range(5):
            weight, offset = parameters[f"layer{layer}"]
            x = torch.tanh((x + adjacency @ x) @ weight + offset)
            outputs.append(x)
        outputs.append(torch.tanh(x @ parameters["output"][0]))
        embedding = torch.cat(outputs, dim=-1)
        return embedding / embedding.norm(dim=-1, keepdim=True)

    def _gumbel_sinkhorn(self, logits, generators):
        settings = self.settings
        samples = logits[:, None].expand(-1, settings["samples"], -1, -1)
        uniform = torch.stack([torch.rand(samples.shape[1:], generator=device_generator,
                                          device=logits.device)
                               for _, device_generator in generators])
        gumbel = -torch.log(-torch.log(uniform + 1e-20) + 1e-20)
        log_alpha = (samples + gumbel) / settings["temperature"]
        for _ in range(settings["sinkhorn_iterations"]):
            log_alpha = log_alpha - torch.logsumexp(log_alpha, -1, keepdim=True)
            log_alpha = log_alpha - torch.logsumexp(log_alpha, -2, keepdim=True)
        return log_alpha.exp()

    def _rounds(self, parameters, statistics, A, B, generators, fitting):
        """The rounds of one forward pass: (loss per pair, logits of each pair's best round)."""
        settings = self.settings
        pairs, n = A.shape[:2]
        features = [M.sum(-1, keepdim=True) / M.sum(dim=(-2, -1), keepdim=True) for M in (A, B)]
        degrees = [M.sum(-1) for M in (A, B)]
        best = torch.full((pairs,), -torch.inf, device=A.device)
        loss = torch.zeros(pairs, device=A.device)
        count = torch.zeros(pairs, device=A.device)
        importance = [torch.ones(pairs, n, 1, device=A.device) for _ in range(2)]
        best_logits = torch.zeros(pairs, 2 * n, 2 * n, device=A.device)
        for _ in range(settings["rounds"]):
            x, y = (self._embed(parameters, statistics[g], features[g] * importance[g], M, fitting)
                    for g, M in enumerate((A, B)))
            logits = F.pad(x @ y.transpose(-1, -2) * settings["logit_scale"], (0, n, 0, n))
            theta = self._gumbel_sinkhorn(logits, generators)[..., :n, :n]
            matched = ((A[:, None] @ theta @ B[:, None].transpose(-1, -2)) * theta).sum(dim=(-2, -1))
            mismatched = ((degrees[0][:, None, :, None] + degrees[1][:, None, None, :]) * theta
                          ).sum(dim=(-2, -1)) - 2 * matched
            reward = (matched - settings["mismatch"] * mismatched).mean(1)
            improved = reward.detach() > best
            best = torch.where(improved, reward.detach(), best)
            loss = loss - torch.where(improved, reward, torch.zeros_like(reward))
            count = count + improved
            previous = theta.mean(1).detach()
            mask = improved[:, None, None]
            importance = [torch.where(mask, previous.sum(-1, keepdim=True), importance[0]),
                          torch.where(mask, previous.sum(-2)[..., None], importance[1])]
            best_logits = torch.where(mask, logits.detach(), best_logits)
        return loss / count, best_logits[:, :n, :n]

    # Gumbel-Sinkhorn entries per fitted chunk: the backward pass keeps every normalization
    # of every round, so a batch of larger graphs is fitted a few pairs at a time.
    chunk_entries = 3 * 2 ** 20

    def forward(self, A, B, theta0):
        A, B, unbatched = _binary_inputs(self, A, B, theta0)
        n = A.shape[-1]
        size = max(1, self.chunk_entries // (self.settings["samples"] * (2 * n) ** 2))
        scores = torch.cat([self._fit(A[start:start + size], B[start:start + size])
                            for start in range(0, len(A), size)])
        return {"scores": scores[0] if unbatched else scores}

    def _fit(self, A, B):
        device = A.device
        with torch.inference_mode(False), torch.enable_grad():
            A, B = A.clone(), B.clone()
            generators = pair_generators(A, B, self.seed, device)
            parameters = self._initial_weights(generators, device)
            leaves = [tensor.requires_grad_() for value in parameters.values()
                      for tensor in (value if isinstance(value, list) else [value])]
            statistics = [dict(mean=torch.zeros(len(A), 1, 1, device=device),
                               variance=torch.ones(len(A), 1, 1, device=device)) for _ in range(2)]
            optimizer = torch.optim.Adam(leaves, lr=self.settings["learning_rate"],
                                         weight_decay=self.settings["weight_decay"])
            for _ in range(self.settings["steps"]):
                loss, _ = self._rounds(parameters, statistics, A, B, generators, fitting=True)
                optimizer.zero_grad()
                loss.sum().backward()
                optimizer.step()
            with torch.no_grad():
                _, scores = self._rounds(parameters, statistics, A, B, generators, fitting=False)
        return scores


def _laplacian_eigenbasis(A):
    """Eigenvalues and eigenvectors of the normalized Laplacian (as SciPy's `laplacian` with
    normed=True, which leaves isolated vertices a zero row)."""
    degree = A.sum(-1)
    scale = torch.where(degree > 0, degree.clamp(min=1).rsqrt(), torch.zeros_like(degree))
    laplacian = torch.diag_embed((degree > 0).to(A.dtype)) - scale[..., :, None] * A * scale[..., None, :]
    return torch.linalg.eigh(laplacian.double())


class GADL(nn.Module):
    """GADL fitted to each pair; returns {"scores": minus the distances between normalized
    embeddings}. The starting matrix `theta0` is not used."""

    def __init__(self, *, seed=0, configuration="acm_dblp", **settings):
        super().__init__()
        if configuration not in GADL_CONFIGURATIONS:
            raise ValueError(f"Unknown GADL configuration: {configuration}")
        unknown = set(settings) - set(GADL_SETTINGS) - set(GADL_CONFIGURATIONS["acm_dblp"])
        if unknown:
            raise ValueError(f"Unknown GADL settings: {sorted(unknown)}")
        self.seed = int(seed)
        self.configuration = configuration
        self.settings = {**GADL_SETTINGS, **GADL_CONFIGURATIONS[configuration], **settings}
        for key in ("layers", "width", "steps", "eigenvectors"):
            _positive_integer(self.settings[key], key)

    def _initial_weights(self, generators, k, device):
        width = self.settings["width"]
        parameters = {}
        for branch in ("low", "high"):
            parameters[f"{branch}_projection"] = _linear(generators, 7, width, device)
            for layer in range(self.settings["layers"]):
                parameters[f"{branch}{layer}"] = _linear(generators, 7 if layer == 0 else width,
                                                         width, device, glorot=True)
        for name in ("map_12", "map_21"):  # nn.Linear(k, k); only the weight is used
            parameters[name] = [_uniform(generators, (k, k), k ** -0.5, device)]
        return parameters

    def _embed(self, parameters, features, operators):
        branches = []
        for branch in ("low", "high"):
            z = features
            weight, offset = parameters[f"{branch}_projection"]
            residual = features @ weight + offset
            for layer in range(self.settings["layers"]):
                weight, offset = parameters[f"{branch}{layer}"]
                z = operators[branch] @ (z @ weight) + offset
                if self.settings["residual"]:
                    z = z + residual
            branches.append(z)
        return torch.cat(branches[::-1], dim=-1)  # the code's order: high pass, then low pass

    def _map_loss(self, z1, z2, basis1, basis2, values1, values2, weight):
        settings = self.settings
        mapped = weight @ (basis1.transpose(-1, -2) @ z1)
        target = basis2.transpose(-1, -2) @ z2
        eye = torch.eye(weight.shape[-1], device=weight.device)
        mapping = (mapped - target).square().sum(dim=(-2, -1))
        orthogonal = (weight.transpose(-1, -2) @ weight - eye).square().sum(dim=(-2, -1))
        commuting = (values2[..., :, None] * weight - weight * values1[..., None, :]
                     ).square().sum(dim=(-2, -1))
        return settings["alpha"] * mapping + settings["beta"] * orthogonal + commuting

    def forward(self, A, B, theta0):
        A, B, unbatched = _binary_inputs(self, A, B, theta0)
        device, settings = A.device, self.settings
        with torch.inference_mode(False), torch.enable_grad():
            A, B = A.clone(), B.clone()
            generators = pair_generators(A, B, self.seed, device)
            k = min(settings["eigenvectors"], A.shape[-1])
            spectra = []
            for M in (A, B):
                values, vectors = _laplacian_eigenbasis(M)
                values, vectors = values[..., :k].float(), vectors[..., :k].float()
                vectors, _ = torch.linalg.qr(vectors)
                spectra.append((vectors, values / (values.max(-1, keepdim=True).values + 1e-8)))
            operators = []
            for M in (A, B):
                tilde = M + torch.eye(M.shape[-1], device=device)
                degree = tilde.sum(-1)
                scale = degree.rsqrt()
                normalize = lambda X: scale[..., :, None] * X * scale[..., None, :]
                operators.append(dict(low=normalize((torch.diag_embed(degree) + tilde) / 2),
                                      high=normalize((torch.diag_embed(degree) - tilde) / 2)))
            features = [netsimile_features(M) for M in (A, B)]
            parameters = self._initial_weights(generators, k, device)
            leaves = [tensor.requires_grad_() for value in parameters.values() for tensor in value]
            optimizer = torch.optim.Adam(leaves, lr=settings["learning_rate"],
                                         weight_decay=settings["weight_decay"])
            eye = torch.eye(k, device=device)
            for step in range(1, settings["steps"] + 1):
                z1, z2 = (self._embed(parameters, features[g], operators[g]) for g in range(2))
                (basis1, values1), (basis2, values2) = spectra
                maps = (parameters["map_12"][0], parameters["map_21"][0])
                functional = (self._map_loss(z1, z2, basis1, basis2, values1, values2, maps[0])
                              + self._map_loss(z2, z1, basis2, basis1, values2, values1, maps[1]))
                square = lambda X: X.square().sum(dim=(-2, -1))
                structure = (settings["bijectivity"] * (square(maps[0] @ maps[1] - eye)
                                                        + square(maps[1] @ maps[0] - eye))
                             + settings["orthogonality"] * (square(maps[0].transpose(-1, -2) @ maps[0] - eye)
                                                            + square(maps[1].transpose(-1, -2) @ maps[1] - eye)))
                weight = max(1.0 - step / settings["steps"], 0.5)
                loss = (autoencoder_loss(z1, A) + autoencoder_loss(z2, B)
                        + weight * (functional + structure))
                optimizer.zero_grad()
                loss.sum().backward()
                optimizer.step()
            with torch.no_grad():
                z1, z2 = (F.normalize(self._embed(parameters, features[g], operators[g]), dim=-1)
                          for g in range(2))
                scores = -torch.cdist(z1.double(), z2.double()).float()
        return {"scores": scores[0] if unbatched else scores}
