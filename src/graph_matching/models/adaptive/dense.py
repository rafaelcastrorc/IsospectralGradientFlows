import numpy as np
import torch

from .rooted import Rooted, err, lap, polish, rooted
from .runtime import state


def load(mode):
    m = Rooted()
    if mode != "initial":
        m.load_state_dict(state(f"root11517_{mode}.pt"))
    return m.eval()


def choose(a, b, p, cap):
    n = len(a)
    r, s = rooted(a), rooted(b)
    rho = np.array(
        [0.55, 0.3, 0.165, 0.3, 0.165, 0.09, 0.165, 0.09, 0.05, 0.165], dtype="f"
    )
    w = rho / (1 - rho**2)
    sc = (r * w) @ s.T - 0.5 * (
        ((r * r) @ (w * rho))[:, None] + ((s * s) @ (w * rho))[None, :]
    )
    sc[np.arange(n), p] += 0.55
    x = (a - a.mean()) / np.sqrt(a.var())
    y = (b - b.mean()) / np.sqrt(b.var())
    v = x @ x.T / np.sqrt(n)
    u = y @ y.T / np.sqrt(n)
    top = np.argsort(-sc.ravel())[: max(cap, 128)]
    i, j = np.unravel_index(top, sc.shape)
    prior = sc[i, j]
    # Compare the observed induced subgraphs and decorrelated two-hop profiles.
    cc = x[i][:, i]
    dd = y[j][:, j]
    z = v[i][:, i]
    t = u[j][:, j]
    pair = (
        np.log(np.maximum(1.0 + 0.5 * cc * dd, 0.05))
        + 0.25 * z * t
        - 0.033 * (z * z + t * t)
    )
    pair[(i[:, None] == i) | (j[:, None] == j)] = -1e5
    val = prior[:, None] + prior[None, :] + pair
    rank = np.argsort(-np.triu(val, 1).ravel())
    a1, a2 = np.unravel_index(rank[: cap * 2], val.shape)
    both = np.stack([a1, a2], 1)
    both = both[(a1 < a2) & (pair[a1, a2] > -10)]
    yield i[both[: cap // 2]], j[both[: cap // 2]]
    unique = set()
    roots = []
    for node in both:
        z = list(node)
        for _ in range(2):
            z.append((prior + pair[z].sum(0)).argmax())
        key = tuple(sorted(z))
        if key in unique or len(set(i[z])) != len(z) or len(set(j[z])) != len(z):
            continue
        unique.add(key)
        roots.append(z)
        if len(roots) >= cap // 2:
            break
    if roots:
        yield i[roots], j[roots]


def select(x, i):
    n = len(x)
    k = len(i)
    u = np.broadcast_to(np.arange(n), (k, n))
    valid = np.ones((k, n), bool)
    valid[np.arange(k)[:, None], i] = False
    r = u[valid].reshape(k, n - i.shape[1])
    return (
        torch.tensor(x[r[:, :, None], r[:, None, :]]),
        torch.tensor(x[r[:, :, None], i[:, None, :]]),
        r,
    )


@torch.inference_mode()
def run(a, b, p, mode="849", cap=96):
    model = load(mode)
    a, b = [np.ascontiguousarray(z, "f") for z in (a, b)]
    n = len(a)
    best = p
    be = err(a, b, p)
    total = int(a.sum())
    count = 0
    for left, right in choose(a, b, p, cap):
        for i in range(0, len(left), 8):
            sa = left[i : i + 8]
            sb = right[i : i + 8]
            x, h, u = select(a, sa)
            y, k, v = select(b, sb)
            z = model(x, y, h, k)[-1].numpy()
            count += len(sa)
            for l in np.argsort(-np.square(z).sum((1, 2)))[:2]:
                q = np.empty(n, int)
                q[u[l]] = v[l][lap(-z[l])[1]]
                q[sa[l]] = sb[l]
                if err(a, b, q) < be * 1.12:
                    q = polish(a, b, q, 24)[0]
                e = err(a, b, q)
                if e < be:
                    best = q
                    be = e
            if be <= 0.215 * total:
                return best, count
    return best, count
