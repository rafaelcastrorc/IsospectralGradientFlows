from ._reference import LearnedFlowNetwork, _batch_inputs
import math
import numpy as np
import torch
from torch import nn

def spectral_seed(A, B, tolerance=1e-05):
    A, B = (np.asarray(A, dtype=np.float64), np.asarray(B, dtype=np.float64))
    values_a, U = np.linalg.eigh(A)
    values_b, V = np.linalg.eigh(B)
    left, _, right = np.linalg.svd(np.abs(U) @ np.abs(V).T)
    coordinates = U.T @ (left @ right) @ V
    W = U.copy()
    start = 0
    while start < len(B):
        end = start + 1
        while end < len(B) and abs(values_b[end] - values_b[start]) <= tolerance:
            end += 1
        l, _, r = np.linalg.svd(coordinates[start:end, start:end])
        W[:, start:end] = U[:, start:end] @ (l @ r)
        start = end
    return W @ V.T

class SpectralScoreNetwork(nn.Module):

    def __init__(self, width=32, depth=3, seed=0):
        super().__init__()
        self.recovery = LearnedFlowNetwork(width, depth, seed=2 * int(seed) + 1)
        generator = torch.Generator().manual_seed(int(seed))
        self.recovery.weights[0] = nn.Parameter(torch.randn(7, width, 7, generator=generator) / math.sqrt(7 * 7))

    def forward(self, A, B, theta0):
        A, B, theta, unbatched = _batch_inputs(A, B, theta0, self.recovery.biases[0].device, self.recovery.biases[0].dtype)
        n = theta.shape[-1]
        with torch.no_grad():
            S = np.stack([spectral_seed(a, b) for a, b in zip(A.cpu().numpy(), B.cpu().numpy())])
            S = torch.as_tensor(S, dtype=theta.dtype, device=theta.device)
        s, t = (math.sqrt(n) * S, math.sqrt(n) * theta)
        H = torch.stack((s, s.relu(), (-s).relu(), t, t.relu(), (-t).relu(), torch.ones_like(s)), dim=1)
        net = self.recovery
        for layer, (weight, bias) in enumerate(zip(net.weights, net.biases)):
            H = net._aggregate(weight, bias, H, A, B)
            if layer + 1 < len(net.weights):
                H = net.activation(H)
        scores = S + H[:, 0]
        output = {'theta': S, 'scores': scores}
        return {k: v[0] for k, v in output.items()} if unbatched else output
