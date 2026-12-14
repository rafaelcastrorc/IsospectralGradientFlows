import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from torch import nn

from graph_matching.models.coset_projected_flow import polar_factor, spectral_frames
from graph_matching.models.proximal_coset_flow import ProximalCosetFlow
from graph_matching.models.spectral_two_start_flow import opposite_start

from . import dynamics as d
from .dynamics import spectra
from .runtime import state
from .schedules import instance_features, load_schedule
from .structural import polish


def peak(x):
    return x / x.abs().amax((-1, -2), keepdim=True).clamp_min(1e-12)


def sink(x, niter):
    # Stable log normalization first. Use scaling on a positive matrix where well-conditioned.
    y = x - x.amax(-1, keepdim=True)
    y = y - torch.logsumexp(y, dim=-1, keepdim=True)
    y = y - torch.logsumexp(y, dim=-2, keepdim=True)
    z = y.clamp_min(-80.0).exp()
    for _ in range(niter - 1):
        z = z / z.sum(-1, keepdim=True).clamp_min(1e-30)
        z = z / z.sum(-2, keepdim=True).clamp_min(1e-30)
    return z


class Hybrid(nn.Module):
    def __init__(self, seed):
        super().__init__()
        self.base = ProximalCosetFlow(train_flow=False)
        self.base.load_state_dict(state("weights/best.pt")["model"])
        self.base.requires_grad_(False).eval()
        self.sched = load_schedule(f"parents/seed{seed}.pt").requires_grad_(False)
        # Independent per-step offsets on the two paths, keeping warm starts intact.
        self.adapter = nn.Sequential(nn.Linear(7, 32), nn.SiLU(), nn.Linear(32, 6 * 13))
        nn.init.zeros_(self.adapter[-1].weight)
        nn.init.zeros_(self.adapter[-1].bias)

    @torch.no_grad()
    def prep(self, f, T):
        A, B = f.A, f.B
        U, V, block, exact = spectral_frames(A, B)
        S = self.base.spectral_inputs(A, B, exact)
        color = self.base.color_masks(A, B, exact)
        double = lambda a: torch.cat([a, a])
        Q = self.base.single(
            double(A), double(B), torch.cat([T, opposite_start(T)]), double(S)
        )
        return U, V, block, exact, S, color, Q

    def forward(self, f, prepared, passes=15):
        U, V, block, exact, S, color, Q = prepared
        N = len(S)
        schedule = self.sched(f)
        offsets = 1.5 * torch.tanh(
            self.adapter(instance_features(f)).reshape(N, 6, 13) / 1.5
        )

        def dup(a):
            return torch.cat((a, a))

        A, B, C, P = map(dup, (f.A, f.B, color, S))
        U, V, block = map(dup, (U, V, block))
        t = lambda a: a.transpose(-2, -1)
        ex = dup(exact)[:, None, None]
        gaps = dup(f.gaps)

        def scalar(a):
            return dup(a)[:, None, None]

        def kernel(eta):
            square = scalar(eta).square()
            return torch.where(ex, block, square / (gaps + square))

        def filt(x, k):
            return (t(U) @ x @ V) * k

        def logit(x):
            return torch.logit(x.clamp(0.001, 0.999))

        soft0 = torch.cat([torch.ones_like(S), S])
        soft_path = []
        ortho_path = []
        O = X = None
        for j in range(13):
            eta = schedule.eta[:, j] * f.scale
            # Retain a wider orthogonal bandwidth to keep nonzero singular directions.
            orth_eta = (eta * self.base.coset.log_bandwidth[j].exp()).sqrt() * offsets[
                :, 0, j
            ].exp()
            soft_eta = eta * offsets[:, 3, j].exp()
            tau = scalar(schedule.temperature[:, j] * offsets[:, 4, j].exp())
            if j == 0:
                Y = C * Q
                L = peak(U @ filt(C * soft0, kernel(soft_eta)) @ t(V))
            else:
                i = j - 1
                orth_step = self.base.coset.proposal(A, B, O, i, P, C)
                blend = scalar(
                    torch.sigmoid(logit(schedule.mix[:, j]) - 2.0 + offsets[:, 1, j])
                )
                grad = A @ O @ B
                # Match RMS before mixing, preserving direction on both paths.
                scale = lambda x: (
                    x.square().mean((-1, -2), keepdim=True).clamp_min(1e-12).sqrt()
                )
                Y = C * (
                    (1 - blend) * orth_step
                    + blend * grad / scale(grad) * scale(orth_step)
                )
                proposal = self.base.stochastic.proposal(A, B, X, i, P, C)
                signal = peak(X.square())
                w = scalar(torch.sigmoid(offsets[:, 5, j] - 1.5))
                Ysoft = C * ((1 - w) * signal + w * peak(proposal))
                spec = peak(U @ filt(Ysoft, kernel(soft_eta)) @ t(V))
                mix = scalar(
                    torch.sigmoid(logit(schedule.mix[:, j]) + offsets[:, 2, j])
                )
                L = (1 - mix) * spec + mix * peak(A @ X @ B)
            O = (
                U
                @ polar_factor(
                    filt(Y, kernel(orth_eta)),
                    torch.where(ex, block, torch.ones_like(block)),
                )
                @ t(V)
            )
            X = sink(L / tau, passes)
            soft_path.append(X)
            ortho_path.append(O)
        return Q, ortho_path, soft_path


def normalize(raw):
    """A matrix divided by its spectral radius, as float32."""
    radius = float(np.abs(np.linalg.eigvalsh(np.asarray(raw, dtype=np.float64))).max())
    if radius == 0:
        raise ValueError("Cannot normalize a zero matrix.")
    return (np.asarray(raw, dtype=np.float64) / radius).astype(np.float32)


def objective(instance, order):
    """trace(A_obj X B_obj X^T) for the permutation `order`; larger is better."""
    B = instance["B_obj"][np.ix_(order, order)]
    return float((instance["A_obj"] * B).sum())


def stack(instances, device, dtype=torch.float32):
    """The normalized matrices of instances of one size as tensors [batch, n, n]."""
    A = torch.as_tensor(
        np.stack([instance["A"] for instance in instances]), dtype=dtype
    )
    B = torch.as_tensor(
        np.stack([instance["B"] for instance in instances]), dtype=dtype
    )
    return A.to(device), B.to(device)


def hungarian(scores):
    """order[i] = column assigned to row i by the assignment maximizing the summed scores."""
    rows, columns = linear_sum_assignment(-scores)
    order = np.empty(len(scores), dtype=np.int64)
    order[rows] = columns
    return order


def best_rounding(instance, states):
    """Round every state and keep the permutation of largest objective.

    Args:
        instance: The instance, for its objective matrices.
        states: Array [states, n, n] of doubly stochastic matrices.

    Returns:
        (order, index of the state it came from, its objective).
    """
    A, B = instance["A_obj"], instance["B_obj"]
    best = (None, -1, -np.inf)
    for index, matrix in enumerate(states):
        order = hungarian(matrix)
        value = float((A * B[np.ix_(order, order)]).sum())
        # A later state wins a tie, so that equal objectives favour the sharpest matrix.
        if value >= best[2]:
            best = (order, index, value)
    return best


def frames_for(instances, device):
    """`Spectra` of a batch of instances of one size."""
    A, B = stack(instances, device)
    return spectra(A, B)


def as_states(paths):
    return torch.cat([torch.stack(p, 1) for p in paths], 1).cpu().numpy()


def both(out):
    q, o, x = out
    return [[v.chunk(2)[k] for v in seq] for seq in [x, o, [q]] for k in range(2)]


def choose(r, pp):
    return max(pp, key=lambda p: objective(r, p))


def improve(r, p):
    return polish(r["A_obj"], r["B_obj"], p)[0]


def signature(f, width):
    # Inner products of local spectral measures with a Lorentzian kernel.
    # Remove the uniform eigenvector energy. Cosine scaling bounds outliers.
    n = f.A.shape[-1]
    U, V = f.U.square() - 1 / n, f.V.square() - 1 / n

    def gram(A, B, gaps):
        a = (width * f.scale[:, None, None]).square()
        return A @ (a / (a + gaps)) @ B.transpose(-1, -2)

    def scale(A, l):
        return (
            gram(A, A, (l[:, :, None] - l[:, None, :]).square())
            .diagonal(dim1=-1, dim2=-2)
            .clamp_min(1.0e-10)
            .rsqrt()
        )

    return (
        gram(U, V, f.gaps)
        * scale(U, f.values_a)[:, :, None]
        * scale(V, f.values_b)[:, None, :]
    )


class Specialist(nn.Module):
    def __init__(self, seed):
        super().__init__()
        self.net = load_schedule(f"parents/seed{seed}.pt")
        self.head = nn.Sequential(nn.Linear(7, 32), nn.SiLU(), nn.Linear(32, 2))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, f):
        s = self.net(f)
        h = torch.tanh(self.head(instance_features(f)))
        width = 2.0 * torch.exp(1.5 * h[:, 0, None, None])
        gain = 1.0 + 0.85 * h[:, 1, None, None]
        x = 1.0 + gain * signature(f, width)
        out = []
        for j in range(13):
            sp = peak(
                d.proximal_step(peak(x.square()) if j else x, f, d.bandwidth(f, s, j))
            )
            if j:
                a = s.mix[:, j, None, None]
                sp = (1 - a) * sp + a * peak(f.A @ x @ f.B)
            x = sink(sp / s.temperature[:, j, None, None], 15)
            out.append(x)
        return out


@torch.no_grad()
def trajectories(f, net, width=2.0, specialist=None):
    s = net(f)
    gain = 1.0
    if specialist is not None:
        from .schedules import instance_features

        third = specialist.net(f)
        h = torch.tanh(specialist.head(instance_features(f)))
        width = 2.0 * torch.exp(1.5 * h[:, 0, None, None])
        gain = 1.0 + 0.85 * h[:, 1, None, None]
    x = torch.stack(
        [d.start_matrices(f, t) for t in d.STARTS] + [1 + gain * signature(f, width)], 1
    )

    def param_fn(fn):
        base = fn(s)
        if specialist is None:
            return base[:, None, None, None]
        return torch.stack([base, base, fn(third)], 1)[:, :, None, None]

    A, B, U, V = [a[:, None] for a in [f.A, f.B, f.U, f.V]]
    UT, VT = U.transpose(-1, -2), V.transpose(-1, -2)
    keep = []
    for j in range(13):
        eta = param_fn(lambda v: d.bandwidth(f, v, j)).square()
        kernel = eta / (eta + f.gaps[:, None])
        y = peak(x.square()) if j else x
        sp = peak(U @ ((UT @ y @ V) * kernel) @ VT)
        if j:
            mix = param_fn(lambda v: v.mix[:, j])
            sp = (1 - mix) * sp + mix * peak(A @ x @ B)
        x = sink(sp / param_fn(lambda v: v.temperature[:, j]), 15)
        if j % 4 == 0:
            keep.append(x)
    return torch.stack(keep, 2).flatten(1, 2).cpu().numpy()


def decode(r, z, extra=False):
    z = z.astype(np.float64)
    p = best_rounding(r, z[:8])[0]
    q = best_rounding(r, z[8:])[0]
    a = improve(r, p)
    b = improve(r, q)
    y = choose(r, [a, b])
    if extra:
        return {
            "sparse": p,
            "sparse_swaps": a,
            "signature_only": b,
            "three_no_swaps": choose(r, [p, q]),
            "three": y,
        }
    return y
