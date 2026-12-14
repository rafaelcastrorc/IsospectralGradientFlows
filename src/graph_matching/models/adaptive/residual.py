import itertools
import math

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from scipy.optimize import linear_sum_assignment as lap
from torch import nn

from .runtime import state
from .structural import polish


def norm(x):
    return x * (x.square().mean((1, 2), keepdim=True) + 1.0e-7).rsqrt()


def cent(x):
    return (
        x
        - x.mean(-1, keepdim=True)
        - x.mean(-2, keepdim=True)
        + x.mean((1, 2), keepdim=True)
    )


def feat(a):
    n = a.size(-1)
    x = a - a.mean((1, 2), keepdim=True) * n / (n - 1) * (1 - torch.eye(n))
    d = norm(x.sum(-1, keepdim=True))
    x = norm(cent(x)) / math.sqrt(n)
    v = d
    for i in range(8):
        v = norm(x @ v)
    lam = v.mT @ x @ v / n
    e = (lam.abs() > 2.15).float()
    x = x - e * (v @ v.mT) * lam / n
    h = [d, torch.tanh(d * 2), d.square(), (d**3 - 3 * d).clamp(-4, 4), v * e]
    t = torch.cat(h, 2)

    def std(u):
        u = u - u.mean(1, keepdim=True)
        return u * (u.square().mean(1, keepdim=True) + 0.01).rsqrt()

    r = std(t)
    z = std(x @ r)
    u = std(x @ z - r)
    return x, torch.cat(
        [
            r,
            z,
            u,
            std(z.square()),
            std(u.square()),
            std(z * r),
            std(x @ std(z.square())),
        ],
        2,
    )


class Flow(nn.Module):
    def __init__(self, steps=12):
        super().__init__()
        self.f = nn.Parameter(
            torch.tensor(
                [0.5, 0.2, 0.12, 0.02, 0.0, 0.28, 0.05, 0.14, 0.01, 0.1] + [0.06] * 25
            )
        )
        self.w = nn.Parameter(
            torch.tensor([1.0, 0.5, 0.1, -0.35, 0.1, 0.0, 1.65, 0.0]).repeat(steps, 1)
        )

    def forward(self, a, b):
        x, h = feat(a)
        y, k = feat(b)
        a.size(-1)
        dist = (h * self.f) @ k.mT - 0.5 * (
            (h.square() @ self.f).unsqueeze(2) + (k.square() @ self.f).unsqueeze(1)
        )
        prior = norm(dist.clamp(-20, 20) - dist.mean((1, 2), True))
        z = prior
        old = torch.zeros_like(z)
        states = []
        for i, (g, m, l, r, c, j, temp, bias) in enumerate(self.w):
            z = (z * temp).clamp(-16, 16).exp()
            for _ in range(3):
                z = z / (z.sum(1, keepdim=True) + 1.0e-10)
                z = z / (z.sum(2, keepdim=True) + 1.0e-10)
            states.append(z)
            z = norm(cent(z))
            grad = x @ z @ y
            u = (
                g * grad
                + m * z
                + l * prior
                + r * old
                + c * (x @ grad @ y - z)
                + j * (x @ (x @ z) + (z @ y) @ y - 2 * z)
            )
            old = z
            z = norm(u) + bias * norm(grad)
        return states


def proj(a, h):
    n = a.size(-1)
    off = 1.0 - torch.eye(n)
    link = h @ h.mT
    within = (link >= 0).float() * off
    across = (link < 0).float()

    def residual(mask):
        return mask * (
            a - (a * mask).sum((1, 2), True) / mask.sum((1, 2), True).clamp_min(1)
        )

    w = residual(within) + residual(across)

    def std(z):
        v = z - z.mean(1, True)
        return v * (v.square().mean(1, True) + 1.0e-5).rsqrt()

    r = std(w @ torch.cat((torch.ones_like(h), h), 2))
    # remove all block-mean row and column effects before propagating
    x = cent(w)
    x = x - h @ (h.mT @ x / n)
    x = x - (x @ h / n) @ h.mT
    x = norm(x) / math.sqrt(n)

    def polys(q):
        return torch.cat([q, q.square(), q**3 - 3 * q, q[:, :, :1] * q[:, :, 1:]], 2)

    u = std(polys(r))
    v = std(x @ u)
    t = std(x @ v - u)
    return x, torch.cat(
        [
            u,
            v,
            t,
            std(v * r[:, :, :1]),
            std(v.square()),
            std(x @ std(v.square())),
            std(v * r[:, :, 1:]),
        ],
        2,
    )


class Refine(Flow):
    def __init__(self):
        super().__init__()
        self.f = nn.Parameter(
            torch.tensor(
                [0.75, 0.75, 0.15, 0.15, 0.025, 0.025, 0.25]
                + [0.25, 0.25, 0.1, 0.1, 0.01, 0.01, 0.13]
                + [0.1, 0.1, 0.05, 0.05, 0.01, 0.01, 0.05]
                + [0.02] * 28
            )
        )
        self.cost = nn.Parameter(self.f.detach().clone() * 0.45)

    def forward(self, a, b, h, k):
        x, r = proj(a, h)
        y, t = proj(b, k)
        n = a.size(-1)
        prior = (
            (r * self.f) @ t.mT
            - (r.square() @ self.cost).unsqueeze(2)
            - (t.square() @ self.cost).unsqueeze(1)
        )
        prior = norm(prior - prior.mean((1, 2), True))
        penalty = (h @ k.mT < 0).float() * 10
        z = prior
        old = torch.zeros_like(z)
        states = []
        for i, (g, m, l, r0, c, j, temp, bias) in enumerate(self.w):
            z = (z * temp - penalty).clamp(-20, 16).exp()
            for _ in range(3):
                z = z / (z.sum(1, keepdim=True) + 1.0e-10)
                z = z / (z.sum(2, keepdim=True) + 1.0e-10)
            states.append(z)
            z = norm(cent(z) - h @ k.mT / n)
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


def network(name):
    model = Refine() if name.startswith("residual") else Flow()
    model.load_state_dict(state((name + ".pt")))
    return model.eval()


def blocks(a):
    n = len(a)
    a = a.astype("f")
    w = a - a.mean(0) - a.mean(1)[:, None] + a.mean()
    x = w.sum(1) + a.sum(1) - a.sum() / n
    for _ in range(22):
        x = w @ x
        x /= max(np.linalg.norm(x), 1.0e-6)
    h = np.ones(n, dtype="f")
    h[np.argsort(x)[: n // 2]] = -1
    lam = h @ w @ h / n
    if lam > max(2 * np.sqrt(n * a.mean() * (1 - a.mean())), 0.12 * n):
        for i in range(4):
            r = np.argsort(w @ h)
            h[r[: n // 2]] = -1
            h[r[n // 2 :]] = 1
        return h
    return h * 0


def err(a, b, p):
    return np.count_nonzero(a != b[p][:, p]) // 2


@torch.inference_mode()
def proposals(model, a, b, extend=0):
    x, y = [
        torch.tensor(np.ascontiguousarray(t), dtype=torch.float32)[None] for t in (a, b)
    ]
    if isinstance(model, Refine):
        h, k = blocks(a), blocks(b)
        if not h.any() or not k.any():
            h *= 0
            k *= 0
        h, k = [torch.tensor(v)[None, :, None] for v in (h, k)]
        for sign in [1, -1] if h.any() else [1]:
            yield model(x, y, h, k * sign)[-1][0].numpy()
    else:
        yield model(x, y)[-1][0].numpy()


def centers(a):
    n = len(a)
    w = a.astype("f")
    w = w - w.mean(1)[:, None] - w.mean(0) + w.mean()
    l, v = np.linalg.eigh(w)
    m = n * a.mean() * (1 - a.mean())
    count = int(np.count_nonzero(l > 2.17 * np.sqrt(m)))
    if not 1 <= count <= 3 or n % (count + 1):
        return None
    k = count + 1
    t = v[:, -count:]
    if k == 2:
        h = np.zeros(n, dtype=int)
        h[np.argsort(t[:, 0])[: n // 2]] = 1
    else:
        chosen = [np.argmax((t * t).sum(1))]
        for _ in range(1, k):
            r = ((t[:, None] - t[chosen]) ** 2).sum(2).min(1)
            chosen.append(r.argmax())
        mat = t @ t[chosen].T
        for _ in range(3):
            h = lap(-mat.repeat(n // k, axis=1))[1] // (n // k)
            mat = t @ (t.T @ np.eye(k, dtype="f")[h])
    for _ in range(4):
        z = np.eye(k, dtype="f")[h]
        mat = w @ z + z
        if k == 2:
            hn = np.zeros(n, dtype=int)
            hn[np.argsort(mat[:, 1] - mat[:, 0])[n // 2 :]] = 1
        else:
            hn = lap(-mat.repeat(n // k, axis=1))[1] // (n // k)
        if np.array_equal(h, hn):
            break
        h = hn
    return h


def prepare(a, g):
    n = len(a)
    k = g.max() + 1
    size = n // k
    z = np.eye(k, dtype="f")[g]
    q = z.T @ a.astype("f") @ z / (size * (size - np.eye(k, dtype="f")))
    x = a.astype("f") - z @ q @ z.T
    np.fill_diagonal(x, 0)
    r = x @ z
    y = x - (z @ (z.T @ x) + r @ z.T) / size
    y = torch.tensor(y, dtype=torch.float32)[None]
    u = torch.tensor(r.T.copy(), dtype=torch.float32)

    def std(v):
        v = v - v.mean(1, True)
        return v * (v.square().mean(1, True) + 1e-5).rsqrt()

    def features(s):
        d = torch.stack([u.sum(0), s @ u], 1)[None]
        r = std(d)
        w = norm(y) / np.sqrt(n)
        u0 = std(torch.cat([r, r.square(), r**3 - 3 * r, r[:, :, :1] * r[:, :, 1:]], 2))
        v = std(w @ u0)
        t = std(w @ v - u0)
        return torch.cat(
            [
                u0,
                v,
                t,
                std(v * r[:, :, :1]),
                std(v.square()),
                std(w @ std(v.square())),
                std(v * r[:, :, 1:]),
            ],
            2,
        )

    signs = np.eye(k, dtype="f") * 2 - 1
    if k == 4:
        signs[0:3, 3] = 1
        signs = signs[:3]
    banks = {tuple(s): features(torch.tensor(s)) for s in np.vstack([signs, -signs])}
    return norm(y) / np.sqrt(n), banks, signs


@torch.inference_mode()
def orientations(model, a, b, h, k, limit=24):
    x, r, signs = prepare(a, h)
    y, t, _ = prepare(b, k)
    n = len(a)
    groups = int(max(h)) + 1
    best = []
    for pi in itertools.permutations(range(groups)):
        perm = np.array(pi)
        label = perm[k]
        mask = torch.tensor(h[:, None] == label[None, :], dtype=torch.float32)[None]
        scores = []
        for sign in signs:
            f = r[tuple(sign)]
            g = t[tuple(sign[perm])]
            scores.append(
                (f * model.f) @ g.mT
                - (f.square() @ model.cost)[:, :, None]
                - (g.square() @ model.cost)[:, None, :]
            )
        u = sum(scores) / len(scores)
        prior = norm(u - u.mean())
        v = prior
        old = 0
        for i, (g, m, l, r0, c, j, temp, bias) in enumerate(model.w):
            z = (v * temp - (1 - mask) * 10).clamp(-20, 16).exp()
            for _ in range(3):
                z = z / (z.sum(1, keepdim=True) + 1.0e-10)
                z = z / (z.sum(2, keepdim=True) + 1.0e-10)
            if i == len(model.w) - 1:
                break
            z = norm(z - mask * (groups / n))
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
            v = norm(u) + bias * norm(grad)
        best.append((float(z.square().sum()), z[0].numpy()))
    for _, s in sorted(best, key=lambda p: -p[0])[:limit]:
        yield s


CKPT = "residual_400"


def eligible(a, b, e):
    n = len(a)
    m, t = int(a.sum()) // 2, int(b.sum()) // 2
    # A full embedding in either direction cannot improve. Skip low edit rates.
    lost = (e - abs(m - t)) // 2
    return (
        lost >= 2
        and lost > 0.055 * min(m, t)
        and min(m, t) * 2 >= 3 * n
        and max(m, t) < n * (n - 1) // 2
    )


def proposal(a, b):
    model = network(CKPT)
    h, k = centers(a), centers(b)
    multi = h is not None and k is not None and h.max() == k.max() and h.max() > 1
    if multi:
        scores = orientations(model, a, b, h, k, 2)
        kind = "multiple"
    else:
        scores = proposals(model, a, b)
        kind = "single_or_binary"
    best = None
    error = np.inf
    for s in scores:
        assert np.isfinite(s).all()
        q = polish(a, b, lap(-s)[1], 20)[0]
        e = err(a, b, q)
        if e < error:
            best, error = q, e
    return best, error, kind


def refine(a, b, p, cache):
    e = err(a, b, p)
    if not eligible(a, b, e):
        return p, e, "skip", False
    if not cache:
        cache.append(proposal(a, b))
    q, f, kind = cache[0]
    return (q, f, kind, True) if f < e else (p, e, kind, False)


def split(a):
    n = len(a)
    x = a.astype("f")
    p = x.mean()
    w = x - x.mean(0) - x.mean(1)[:, None] + p
    lam, v = np.linalg.eigh(w)
    # A single, statistically separated positive community mode.
    if lam[-1] < 2.35 * np.sqrt(n * p * (1 - p)) or lam[-2] > 2.12 * np.sqrt(
        n * p * (1 - p)
    ):
        return None
    u = v[:, -1]
    order = np.argsort(u)
    y = u[order]
    min_size = max(4, int(n * 0.12))
    trial = np.arange(min_size, n - min_size + 1)
    if not len(trial):
        return None

    def cut(y):
        num = np.cumsum(y)[trial - 1]
        return trial[np.argmax(num * num / trial + (y.sum() - num) ** 2 / (n - trial))]

    sz = cut(y)
    label = np.ones(n, "f")
    label[order[:sz]] = 0.0
    # Refine using the within- and between-group edge rates with no assumed balance.
    for _ in range(4):
        z = np.stack([1 - label, label], 1)
        m = z.sum(0)
        if m.min() < min_size:
            return None
        rates = (z.T @ x @ z) / (m[:, None] * (m[None, :] - np.eye(2)))
        rates = rates.clip(0.01, 0.99)
        d = x @ z
        odds = d @ np.log(rates).T + (m - z - d) @ np.log1p(-rates).T
        s = odds[:, 1] - odds[:, 0]
        nxt = (s > 0).astype("f")
        if (nxt == label).all():
            break
        label = nxt
    if min(label.sum(), n - label.sum()) < min_size:
        return None
    if label.sum() > n / 2:
        label = 1.0 - label
        s = -s
    return int(label.sum()), s


@torch.inference_mode()
def correct(a, b, p, net=None):
    n = len(a)
    e = err(a, b, p)
    if n < 32 or not eligible(a, b, e):
        return p, 0
    v = split(a)
    if v is None:
        return p, 0
    k, r = v
    if k >= 0.47 * n:
        return p, 0
    u = split(b)
    if u is None or abs(k - u[0]) > max(3, 0.05 * n):
        return p, 0

    def basis(x):
        d = np.zeros(n, dtype="f")
        d[np.argsort(x)[-k:]] = 1
        return torch.tensor((d - d.mean()) / d.std())[None, :, None]

    x, y = [torch.tensor(a0, dtype=torch.float32)[None] for a0 in (a, b)]
    model = network(CKPT) if net is None else net
    s = model(x, y, basis(r), basis(u[1]))[-1][0].numpy()
    q = polish(a, b, linear_sum_assignment(-s)[1], 20)[0]
    return (q, 2) if err(a, b, q) < e else (p, 1)
