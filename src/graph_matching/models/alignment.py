"""Independent structure-only learned baselines. Training sees train graphs exclusively."""

from pathlib import Path

import numpy as np
import torch as t
from scipy.optimize import linear_sum_assignment
from torch import nn
from torch.nn import functional as F

from graph_matching.solvers.quadratic_assignment import faq_refine

METHODS = ("tgae", "dgmc", "pcagm", "chfgnn", "chfgnn_faq")


def inputs(a):
    d = a.sum(-1)
    div = d.clamp(min=1)
    twice = ((a @ a) * a).sum(-1)
    cc = twice / (div * (d - 1).clamp(min=1))
    neigh = (a @ d[..., None]).squeeze(-1)
    x = t.stack(
        [
            d,
            cc,
            neigh / div,
            (a @ cc[..., None]).squeeze(-1) / div,
            d + 0.5 * twice,
            neigh - d - twice,
            (((a @ a) > 0) * (1 - a)).sum(-1) - (d > 0).float(),
        ],
        -1,
    )
    r = (1 + d).rsqrt()
    return (a + t.eye(a.size(-1), device=a.device)) * r.unsqueeze(-2) * r.unsqueeze(
        -1
    ), t.log1p(x.clamp(min=0))


def ds(s, steps=8):
    for _ in range(steps):
        s = s - s.logsumexp(-1, True)
        s = s - s.logsumexp(-2, True)
    return s.exp()


def sim(x, y):
    return 20 * F.normalize(x, dim=-1) @ F.normalize(y, dim=-1).mT


class TGAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.start = nn.Linear(7, 16)
        self.gins = nn.ModuleList(nn.Linear(23, 16) for _ in range(8))
        self.last = nn.Linear(144, 8)

    def forward(self, a, x):
        z = [self.start(x)]
        for f in self.gins:
            y = t.cat([x, z[-1]], -1)
            z.append(F.relu(f(y + a @ y)))
        return self.last(t.cat(z, -1))


class Encoder(nn.Module):
    def __init__(self, k, layers=3):
        super().__init__()
        self.f = nn.ModuleList(
            nn.Sequential(
                nn.Linear(2 * (32 if i else k), 32),
                nn.ReLU(),
                nn.Linear(32, 32),
                nn.LayerNorm(32),
            )
            for i in range(layers)
        )

    def forward(self, a, x):
        for f in self.f:
            x = f(t.cat([x, a @ x], -1))
        return x


class DGMC(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = Encoder(7)
        self.probe = Encoder(8, 2)
        self.vote = nn.Sequential(nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, 1))

    def forward(self, a, x, b, y):
        s = sim(self.enc(a, x), self.enc(b, y))
        for _ in range(3):
            r = t.randn(*x.shape[:-1], 8, device=x.device)
            u = self.probe(a, r)
            v = self.probe(b, s.softmax(-1).mT @ r)
            s = s + self.vote((u[:, :, None] - v[:, None]).abs()).squeeze(-1)
        return s


class PCAGM(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = Encoder(7, 2)
        self.cross = nn.Linear(64, 32)
        self.out = Encoder(32, 1)
        self.w = nn.Parameter(t.eye(32))
        self.last = nn.Parameter(t.eye(32))

    def forward(self, a, x, b, y):
        u, v = self.enc(a, x), self.enc(b, y)
        p = ds(sim(u @ self.w, v))

        def update(g, z, h):
            return self.out(g, self.cross(t.cat([z, h], -1)))

        return sim(update(a, u, p @ v) @ self.last, update(b, v, p.mT @ u))


class Link(nn.Module):
    def __init__(self):
        super().__init__()
        self.start = nn.Linear(11, 16)
        self.prod = nn.ModuleList(nn.Linear(16, 32) for _ in range(3))
        self.fuse = nn.ModuleList(
            nn.Sequential(nn.Linear(32, 16), nn.LayerNorm(16), nn.ReLU())
            for _ in range(3)
        )
        self.read = nn.Linear(96, 48)

    def forward(self, a, x, tag):
        diag = t.diag_embed(t.cat([x, tag], -1).mT).movedim(1, -1)
        h = self.start(t.cat([a[..., None], diag], -1))
        states = []
        for f, g in zip(self.prod, self.fuse):
            u, v = f(h).relu().movedim(-1, 1).chunk(2, 1)
            h = g(t.cat([h, (u @ v).movedim(1, -1) / len(a[0]) ** 0.5], -1))
            states.extend([h.diagonal(dim1=1, dim2=2).mT, h.mean(2)])
        return self.read(t.cat(states, -1))


def tags(s, a, b):
    # Transport the same rank to the predicted counterpart. Rank by the number
    # of incident edges preserved under the current Hungarian alignment.
    q = t.as_tensor(
        np.stack([linear_sum_assignment(-z)[1] for z in s.detach().cpu().numpy()]),
        device=s.device,
    )
    i = t.arange(len(s), device=s.device)
    n = s.size(-1)
    eye = t.eye(n, dtype=t.bool, device=s.device)
    common = (
        (a > 0) & ~eye & (b[i[:, None, None], q[:, :, None], q[:, None, :]] > 0)
    ).sum(2)
    r = common.argsort(stable=True).argsort().float() / n
    src = t.stack([r, t.sin(r * 6.2831853), t.cos(r * 6.2831853)], -1)
    return src, src[i[:, None], q.argsort(1)]


def pair(a, x):
    device = a.device
    # Randomly permute target rows, columns and features. Match target positions via inverse.
    n = a.size(1)
    i = t.arange(len(x), device=device)
    q = t.rand(len(x), n, device=device).argsort(-1)
    return (
        a[i[:, None, None], q[:, :, None], q[:, None, :]],
        x[i[:, None], q],
        q,
        q.argsort(-1),
    )


types = dict(tgae=TGAE, dgmc=DGMC, pcagm=PCAGM, chfgnn=Link)


def backbone(name):
    return "chfgnn" if name == "chfgnn_faq" else name


def load(name, folder, device):
    key = backbone(name)
    models = []
    for i in range(10 if key == "chfgnn" else 1):
        model = types[key]().to(device)
        filename = f"link_{i + 1}.pt" if key == "chfgnn" else "best.pt"
        model.load_state_dict(
            t.load(Path(folder) / filename, map_location=device, weights_only=True)
        )
        models.append(model.eval())
    return models


@t.no_grad()
def predict(name, models, A, B, seed):
    k = backbone(name)
    device = next(models[0].parameters()).device
    t.manual_seed(seed)
    net = models[0]
    a, x = inputs(t.tensor(A[None], device=device, dtype=t.float))
    b, y = inputs(t.tensor(B[None], device=device, dtype=t.float))
    if k == "chfgnn":
        u = v = x.new_zeros((1, len(A), 3))
        for i, model in enumerate(models):
            s = sim(model(a, x, u), model(b, y, v))
            if i < 9:
                u, v = tags(s, a, b)
    elif k == "tgae":
        s = -t.cdist(net(a, x), net(b, y))
    else:
        s = net(a, x, b, y)
        if k == "pcagm":
            s = ds(s)
    z = s[0].cpu().numpy()
    if not np.isfinite(z).all():
        raise FloatingPointError(name)
    if name == "chfgnn_faq":
        return faq_refine(A, B, z).argmax(1)
    return linear_sum_assignment(-z)[1]
