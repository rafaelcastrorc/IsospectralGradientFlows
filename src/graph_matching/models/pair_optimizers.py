"""Unsupervised per-instance optimizers. Each call discards the previous parameters."""

import torch as t
from scipy.optimize import linear_sum_assignment
from torch import nn
from torch.nn import functional as F

from .alignment import inputs

METHODS = ["sigma", "gadl"]


def gadl(a, b):
    device = a.device
    n = len(a)
    k = min(300, n)
    eye = t.eye(n, device=device)
    I = eye[:k, :k]

    def prep(g):
        u, x = inputs(g)
        v, h = t.linalg.eigh(eye - u)
        y = g + eye
        w = y.mean().clamp(1e-5, 0.99999)
        return (
            (eye - u) * 0.5,
            (eye + u) * 0.5,
            x,
            h[:, :k],
            v[:k] / v[k - 1].clamp_min(1e-6),
            y,
            w,
        )

    class Branch(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList(
                nn.Linear(512 if j else 7, 512) for j in range(3)
            )

        def forward(self, g, x):
            for j, f in enumerate(self.layers):
                x = f(g @ x)
                if j < 2:
                    x = x.relu()
            return x

    left, right = prep(a), prep(b)
    high, low, st, ts = net = nn.ModuleList(
        [Branch(), Branch(), nn.Linear(k, k), nn.Linear(k, k)]
    ).to(device)
    opt = t.optim.Adam(net.parameters(), lr=0.0001, weight_decay=0.0005)

    def encode(r):
        return t.cat([high(r[0], r[2]), low(r[1], r[2])], -1)

    def reconstruct(z, r):
        y, w = r[-2:]
        return (
            F.binary_cross_entropy_with_logits(z @ z.T, y, pos_weight=(1 - w) / w)
            / 2
            / (1 - w)
        )

    def norm(u):
        return u.square().sum()

    def fmap(z, r, q, h, f, g):
        W = f.weight
        mapped = f((r[3].T @ z).T).T
        return (
            0.001 * norm(mapped - h[3].T @ q)
            + 0.11 * norm(W.T @ W - I)
            + norm((h[4][:, None] - r[4]) * W)
            + 0.1 * norm(W @ g.weight - I)
        )

    for step in range(100):
        z = encode(left)
        q = encode(right)
        reg = fmap(z, left, q, right, st, ts) + fmap(q, right, z, left, ts, st)
        loss = (
            reconstruct(z, left)
            + reconstruct(q, right)
            + max(0.5, 1 - (step + 1) / 100) * reg
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    with t.no_grad():
        return -t.cdist(
            F.normalize(encode(left)).double(), F.normalize(encode(right)).double()
        )


class GIN(nn.Module):
    def __init__(self):
        super().__init__()
        self.bn = nn.BatchNorm1d(1)
        self.layers = nn.ModuleList(nn.Linear(256 if j else 1, 256) for j in range(5))
        self.out = nn.Linear(256, 256, bias=False)

    def forward(self, a, r):
        z = self.bn(a.sum(-1, True) * r)
        states = []
        for f in self.layers:
            z = t.tanh(f(z + a @ z))
            states.append(z)
        return F.normalize(t.cat([*states, self.out(z).tanh()], 1))


def sigma(a, b):
    device = a.device
    n = len(a)
    net = GIN().to(device)
    opt = t.optim.Adam(net.parameters(), lr=0.0001, weight_decay=0.0001)
    deg = a.sum(1)[:, None] + b.sum(1)[None, :]
    for step in range(100):
        u = v = a.new_ones((n, 1))
        best = -float("inf")
        loss = []
        for j in range(2):
            logits = 50 * net(a, u) @ net(b, v).T
            z = (
                F.pad(logits, (0, n, 0, n))
                - t.empty((2, 2 * n, 2 * n), device=device)
                .exponential_()
                .clamp_min(1e-15)
                .log()
            )
            p = (z - z.amax(-1, True)).exp()
            for _ in range(10):
                p = p / p.sum(-1, True).clamp_min(1e-30)
                p = p / p.sum(-2, True).clamp_min(1e-30)
            x = p[:, :n, :n]
            reward = ((1.02 * (a @ x @ b) - 0.01 * deg) * x).sum((-1, -2)).mean()
            if reward.item() > best:
                answer = logits.detach()
                best = reward.item()
                loss.append(-reward)
                r = x.detach().mean(0)
                u = r.sum(1, True)
                v = r.sum(0)[:, None]
        opt.zero_grad(set_to_none=True)
        t.stack(loss).mean().backward()
        opt.step()
    return answer


def predict(k, a, b, seed, device="cpu"):
    t.manual_seed(seed)
    s = {"sigma": sigma, "gadl": gadl}[k](
        t.as_tensor(a, device=device, dtype=t.float),
        t.as_tensor(b, device=device, dtype=t.float),
    )
    return {k: linear_sum_assignment(-s.detach().cpu().numpy())[1]}
