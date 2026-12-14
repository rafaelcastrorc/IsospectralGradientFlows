import math

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment as lap
from torch import nn

from .runtime import state
from .structural import polish


def cent(x):
    return x - x.mean(1, True) - x.mean(2, True) + x.mean((1, 2), True)


def norm(x):
    return x * torch.rsqrt(x.square().mean((1, 2), True) + 1.0e-7)


def zcol(x):
    x = x - x.mean(1, True)
    return x * torch.rsqrt(x.square().mean(1, True) + 1.0e-5)


def prep(a, seed):
    n = a.shape[1]
    # Restrict to the unassigned vertices. Each seed supplies an observed neighbor indicator.
    v = zcol(seed)
    a = a - (1.0 - torch.eye(n)) * a.mean((1, 2), True) * n / (n - 1)
    x = norm(cent(a)) / math.sqrt(n)
    d = zcol(a.sum(2, True))
    b = zcol(x @ v)
    r = torch.cat([d, v, b], -1)
    u = zcol(torch.cat([r, d * d, d * v, d * b, b * v, b * b, d**3 - 3 * d], 2))
    y = zcol(x @ u)
    t = zcol(x @ y - u)
    h = torch.cat(
        [u, y, t, zcol(y * d), zcol(y * v), zcol(y.square()), zcol(x @ zcol(y * d))], 2
    )
    return x, h


class Flow(nn.Module):
    def __init__(self, steps=16):
        super().__init__()
        w = state("residual_400.pt")["w"]
        self.w = nn.Parameter(
            torch.cat([w[:10], w[9:10].repeat(steps - 11, 1), w[-1:]])
        )
        self.f = nn.Parameter(
            torch.tensor(
                [0.85, 0.8, 0.42, 0.19, 0.27, 0.17, 0.15, 0.08, 0.04]
                + [0.35, 0.34, 0.15, 0.085, 0.1, 0.09, 0.085, 0.06, 0.02]
                + [0.09] * 9
                + [0.025] * 36
            )
        )
        self.cost = nn.Parameter(0.46 * self.f.detach().clone())
        self.sharp = nn.Parameter(torch.zeros(steps))

    def forward(self, a, b, h, k):
        x, r = prep(a, h)
        y, t = prep(b, k)
        a.size(1)
        prior = (
            (r * self.f) @ t.mT
            - (r.square() @ self.cost).unsqueeze(2)
            - (t.square() @ self.cost).unsqueeze(1)
        )
        prior = norm(prior - prior.mean((1, 2), True))
        z = prior
        old = torch.zeros_like(z)
        states = []
        for i, (g, m, l, r0, c, j, temp, bias) in enumerate(self.w):
            z = (z * temp).clamp(-20, 16).exp()
            for _ in range(3):
                z = z / (z.sum(1, keepdim=True) + 1.0e-10)
                z = z / (z.sum(2, keepdim=True) + 1.0e-10)
            states.append(z)
            if i + 1 == len(self.w):
                break
            z = norm(cent(z))
            z = z + self.sharp[i] * norm(cent(z.clamp_min(0).square()))
            grad = x @ z @ y
            u = (
                g * grad
                + m * z
                + l * prior
                + r0 * old
                + c * (x @ grad @ y - z)
                + j * (x @ (x @ z) + (z @ y) @ y - 2 * z)
            )
            old = z
            z = norm(u) + bias * norm(grad)
        return states


def features(a, h):
    n = a.size(1)
    x = norm(
        cent(a - (1.0 - torch.eye(n)) * a.mean((1, 2), True) * n / (n - 1))
    ) / math.sqrt(n)
    d = zcol(a.sum(2, True))
    r = zcol(h)
    v = zcol(x @ r)
    t = zcol(x @ v - r)
    f = torch.cat(
        [
            d,
            zcol(d * d),
            zcol(d**3 - 3 * d),
            r,
            v,
            t,
            zcol(d * r),
            zcol(v * r),
            zcol(v * d),
            zcol(v * v),
            zcol(r @ r.mT @ r),
        ],
        2,
    )
    f2 = torch.cat([d, zcol(d * d), zcol(d**3 - 3 * d), r, zcol(d * r), zcol(v * r)], 2)
    return x, torch.cat([f, zcol(x @ f2), zcol(x @ (x @ f2) - f2)], 2)


class Rooted(Flow):
    def __init__(self):
        super().__init__()
        self.load_state_dict(state("seed7401_600.pt"))
        self.f = torch.nn.Parameter(
            torch.tensor(
                [
                    1.7,
                    0.35,
                    0.1,
                    1.4,
                    0.45,
                    0.18,
                    0.4,
                    0.2,
                    0.1,
                    0.1,
                    0.1,
                    0.58,
                    0.2,
                    0.08,
                    0.35,
                    0.2,
                    0.08,
                    0.28,
                    0.09,
                    0.05,
                    0.2,
                    0.08,
                    0.03,
                ]
            )
        )
        self.cost = torch.nn.Parameter(self.f.detach().clone() * 0.315)

    def forward(self, a, b, h, k):
        x, r = features(a, h)
        y, t = features(b, k)
        size = h.size(-1)
        counts = [1] * 3 + [size] * 8 + ([1] * 3 + [size] * 3) * 2
        u = self.f.repeat_interleave(torch.tensor(counts))
        v = self.cost.repeat_interleave(torch.tensor(counts))
        prior = (
            (r * u) @ t.mT
            - (r.square() @ v).unsqueeze(2)
            - (t.square() @ v).unsqueeze(1)
        )
        prior = norm(prior - prior.mean((1, 2), True))
        z = prior
        old = torch.zeros_like(z)
        states = []
        for i, (g, m, l, r0, c, j, temp, bias) in enumerate(self.w):
            z = (z * temp).clamp(-20, 16).exp()
            for _ in range(3):
                z = z / (z.sum(1, keepdim=True) + 1.0e-10)
                z = z / (z.sum(2, keepdim=True) + 1.0e-10)
            states.append(z)
            if i + 1 == len(self.w):
                break
            z = norm(cent(z))
            z = z + self.sharp[i] * norm(cent(z.clamp_min(0).square()))
            grad = x @ z @ y
            u = (
                g * grad
                + m * z
                + l * prior
                + r0 * old
                + c * (x @ grad @ y - z)
                + j * (x @ (x @ z) + (z @ y) @ y - 2 * z)
            )
            old = z
            z = norm(u) + bias * norm(grad)
        return states


def get(path):
    m = Flow()
    if path != "init":
        m.load_state_dict(state(path))
    return m.eval()


def rooted(x):
    n = len(x)

    def std(h):
        u = h - h.mean(0)
        return u / np.sqrt((u * u).mean(0) + 1e-6)

    m = x - x.mean(1)[:, None] - x.mean(0)[None, :] + x.mean()
    m = m / np.sqrt((m * m).sum() / n)
    d = std(x.sum(1)[:, None])
    h = std(np.hstack([d, d**2, d**3 - 3 * d]))
    v = std(m @ h)
    t = std(m @ v - h)
    tri = std(((m @ m) * m).sum(1)[:, None])
    return np.hstack([h, v, t, tri])


def bank(a, b, q=None):
    r, s = rooted(a), rooted(b)
    rho = np.array(
        [0.6, 0.36, 0.20, 0.36, 0.20, 0.12, 0.21, 0.125, 0.07, 0.2], dtype="f"
    )
    w = rho / (1 - rho**2)
    sc = (r * w) @ s.T - 0.5 * (
        ((r * r) @ (w * rho))[:, None] + ((s * s) @ (w * rho))[None, :]
    )
    if q is not None:
        sc[np.arange(len(q)), q] += 0.38
    return np.array(np.unravel_index(np.argsort(-sc.ravel()), sc.shape)).T


def select(x, i):
    n = len(x)
    k = len(i)
    u = np.broadcast_to(np.arange(n), (k, n))
    r = u[u != i[:, None]].reshape(k, n - 1)
    return (
        torch.tensor(x[r[:, :, None], r[:, None, :]]),
        torch.tensor(x[r, i[:, None], None]),
        r,
    )


def err(a, b, p):
    return int(np.count_nonzero(a != b[p][:, p]) // 2)


@torch.inference_mode()
def infer(a, b, p, path="seed7401_600.pt", cap=48):
    net = get(path)
    a, b = [np.ascontiguousarray(z, "f") for z in (a, b)]
    n = len(a)
    d = a.sum() / (n * (n - 1))
    scale = n * (n - 1) * d * (1 - d)
    prior = bank(a, b, p)[:cap]
    best = p
    be = err(a, b, p)
    for i in range(0, len(prior), 8):
        seeds = prior[i : i + 8]
        x, h, u = select(a, seeds[:, 0])
        y, k, v = select(b, seeds[:, 1])
        z = net(x, y, h, k)[-1].numpy()
        for l in np.argsort(-np.square(z).sum((1, 2)))[:2]:
            q = np.empty(n, int)
            q[u[l]] = v[l][lap(-z[l])[1]]
            q[seeds[l, 0]] = seeds[l, 1]
            if err(a, b, q) / scale < 0.64:
                q = polish(a, b, q, 20)[0]
            e = err(a, b, q)
            if e < be:
                best = q
                be = e
        if be < scale * 0.52:
            break
    return best, be, i + len(seeds)
