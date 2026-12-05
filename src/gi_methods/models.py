"""Anchor-conditioned training with the reference objective."""
import math
import numpy as np
import torch
from .spectral import SpectralScoreNetwork, spectral_seed
from ._reference import reference_score_loss

EPSILON = 0.25

UNMARKED_PROBABILITY = 0.5

def depth_limit(n):
    return int(math.ceil(math.log2(n)))

def seeds_for_anchors(a, b, anchors):
    """Same paired diagonal markers as v1; no labels or oracle solver."""
    aa = np.asarray(a, dtype=np.float64).copy()
    bb = np.asarray(b, dtype=np.float64).copy()
    for depth, (i, j) in enumerate(anchors, 1):
        aa[i, i] += EPSILON * depth
        bb[j, j] += EPSILON * depth
    return spectral_seed(aa, bb)

def scores_from_seeds(model, a, b, t, seeds):
    n = a.shape[-1]
    s = torch.as_tensor(np.asarray(seeds), dtype=a.dtype, device=a.device)
    scaled_s, scaled_t = (math.sqrt(n) * s, math.sqrt(n) * t)
    h = torch.stack((scaled_s, scaled_s.relu(), (-scaled_s).relu(), scaled_t, scaled_t.relu(), (-scaled_t).relu(), torch.ones_like(s)), dim=1)
    net = model.recovery
    for layer, (weight, bias) in enumerate(zip(net.weights, net.biases)):
        h = net._aggregate(weight, bias, h, a, b)
        if layer + 1 < len(net.weights):
            h = net.activation(h)
    return s + h[:, 0]

def conditioned_scores(model, a, b, t, anchors):
    """Single-case inference with proposed anchors; P is not an argument."""
    if a.ndim != 3 or a.shape[0] != 1:
        raise ValueError('Expected batch1 conditional inference')
    seed = seeds_for_anchors(a[0].detach().cpu().numpy(), b[0].detach().cpu().numpy(), anchors)
    return scores_from_seeds(model, a, b, t, seed[None])[0]

class AnchorTrainingNetwork(SpectralScoreNetwork):
    """Same initial tensors/architecture; fit loss builds the supervised state."""

    def forward(self, A, B, theta0):
        if not self.training:
            return super().forward(A, B, theta0)
        if A.ndim != 3:
            raise ValueError('Training uses batched original fit inputs')
        return {'conditional_model': self, 'A': A, 'B': B, 'T0': theta0}

def training_loss(output, batch, temperature):
    """One original objective/one NN pass per sampled original training batch."""
    if 'conditional_model' not in output:
        return reference_score_loss(output, batch, temperature)
    model = output['conditional_model']
    a, b, t = (output[k] for k in ('A', 'B', 'T0'))
    count, n, _ = a.shape
    counts = torch.randint(1, depth_limit(n) + 1, (count,))
    counts = torch.where(torch.rand(count) < UNMARKED_PROBABILITY, 0, counts)
    targets = batch['P'].detach().argmax(-1).cpu().numpy()
    aa, bb = (a.detach().cpu().numpy(), b.detach().cpu().numpy())
    seeds = []
    for k, depth in enumerate(counts.tolist()):
        rows = torch.randperm(n)[:depth].tolist()
        anchors = [(i, int(targets[k, i])) for i in rows]
        seeds.append(seeds_for_anchors(aa[k], bb[k], anchors))
    scores = scores_from_seeds(model, a, b, t, np.stack(seeds))
    loss, metrics = reference_score_loss({'scores': scores}, batch, temperature)
    metrics['training_anchor_depth'] = counts.float().mean()
    metrics['training_unmarked_fraction'] = (counts == 0).float().mean()
    return (loss, metrics)

training_loss.requires_path = False
