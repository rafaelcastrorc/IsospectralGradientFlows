"""The Schrödinger bridge on the orthogonal group O(n), Zixu Li's model.

The state is an orthogonal matrix Q_t, whose rows are the vertices of A and columns the
vertices of B. The bridge starts from a Haar-random matrix and ends at a signed
isomorphism D P, with D = diag(+-1) and A = P B P^T. The decoder reads Q o Q, which the
signs do not change. Allowing the signs removes the determinant obstruction: for every
start some D P lies in the same component of O(n). The reference process is Brownian
motion on O(n) with variance `EPS`.

`GroupBridgeNet` sees the binary graphs and the current matrix and estimates the signed
target D P (`xhat`). It also returns a gate logit, the confidence that the graphs are
isomorphic. Training (`make_bridge_loss`) regresses `xhat` along geodesic bridges
Q_t = Q_0 exp(t K) exp(sigma_t Xi) toward the signed target closest to Q_0, and trains
the gate on isomorphic pairs and on generated non-isomorphic ones (`negative_pairs`).
Sampling (`run_bridge`) takes geodesic Euler-Maruyama steps toward the polar projection
of `xhat`. The objective is defined here, beside the bridge it samples, rather than in
`training.losses`: the decoder's FAQ start uses `training.losses.log_sinkhorn`.

The functions keep the mathematics of the model notebook
(`schrodinger_bridge/model/Schrodinger_Bridge_On.ipynb` on the branch
`feature/schrodinger-bridge`). The sampler draws its start and step noise from one
generator per pair, so each pair's result does not depend on the other pairs of its
batch.
"""
import hashlib
import math

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from ..data.negatives import negative_pairs
from ..data.permutations import round_scores
from ..solvers.quadratic_assignment import faq_refine
from .decoding import DecodingModel
from .flows import _batch_inputs, _positive_integer

# Variance of the Brownian motion on O(n).
EPS = 0.1
N_NODE_FEATS = 19
N_Q_FEATS = 6


def skew(M):
    """Skew-symmetric part of each matrix."""
    return 0.5 * (M - M.transpose(-1, -2))


def so_log(R):
    """Principal logarithm of a batch of rotations (det +1), real and skew-symmetric.

    The eigenvalues of a rotation R are e^{+-i theta}. Its symmetric part is
    S = V diag(cos theta) V^T, and its skew-symmetric part W commutes with S, so
    log R = W V diag(theta / sin theta) V^T. For each eigenvector v of S, sin theta = |W v|
    and theta = atan2(sin theta, cos theta). This is the logarithm
    V diag(i theta) V^{-1} of the nonsymmetric eigendecomposition of R, computed from
    a symmetric eigendecomposition (`torch.linalg.eigh`), about ten times faster on a CPU
    for 256 vertices. The two agree to about 1e-12 on random rotations. Near an angle of pi,
    where the logarithm itself is ill-conditioned, this one is less accurate, about 1e-9 at
    1e-6 from pi, far less than the effect of the rotation's own float32 rounding there. At
    an eigenvalue -1 the principal logarithm is not unique; this one leaves that plane out.

    Apple's MPS backend has no float64 eigendecomposition, so on MPS the logarithm is
    computed on the CPU.
    """
    work = (R.cpu() if R.device.type == "mps" else R).double()
    cos, V = torch.linalg.eigh(0.5 * (work + work.transpose(-1, -2)))
    WV = skew(work) @ V
    sin = torch.linalg.vector_norm(WV, dim=-2)
    # theta / sin theta tends to 1 as theta tends to 0; where W v vanishes any factor works.
    nonzero = sin > 1e-150
    factor = torch.where(nonzero, torch.atan2(sin, cos) / torch.where(nonzero, sin, 1.0), 1.0)
    L = (WV * factor[..., None, :]) @ V.transpose(-1, -2)
    return skew(L).to(device=R.device, dtype=R.dtype)


def skew_gauss(shape, device="cpu", generator=None):
    """Standard Gaussian skew-symmetric matrices: iid N(0, 1) above the diagonal.

    Args:
        shape: Shape of the batch of matrices.
        device: Device of the draw.
        generator: Generator of the draw; None uses the global generator of `device`.
    """
    G = torch.randn(shape, device=device, generator=generator)
    return (G - G.transpose(-1, -2)) / math.sqrt(2)


def haar(b, n, device="cpu", generator=None):
    """Haar-random orthogonal matrices, from the QR decomposition of Gaussian matrices.

    Args:
        b: Number of matrices.
        n: Size of each matrix.
        device: Device of the draw.
        generator: Generator of the draw; None uses the global generator of `device`.
    """
    Q, R = torch.linalg.qr(torch.randn(b, n, n, device=device, generator=generator))
    return Q * torch.sign(torch.diagonal(R, dim1=1, dim2=2))[:, None, :]


def closest_signed(P, Q0):
    """D P with D = diag(+-1) maximizing <D P, Q0>, subject to det(D P) = det(Q0)."""
    v = torch.diagonal(Q0 @ P.transpose(1, 2), dim1=1, dim2=2)       # <D P, Q0> = sum_i D_i v_i
    D = torch.where(v >= 0, 1.0, -1.0)
    bad = torch.linalg.det(D[:, :, None] * P) * torch.linalg.det(Q0) < 0
    i = v.abs().argmin(1)
    D[bad, i[bad]] *= -1
    return D[:, :, None] * P


def polar_same_component(M, Q):
    """Nearest orthogonal matrix to M (polar factor), forced into the component of Q."""
    U, S, Vh = torch.linalg.svd(M)
    flip = torch.linalg.det(U @ Vh) * torch.linalg.det(Q) < 0
    U = U.clone()
    U[flip, :, -1] *= -1                                   # flip the weakest direction
    return U @ Vh


def node_features(M):
    """Degree and walk features of each vertex of the binary graphs M."""
    b, n, _ = M.shape
    deg = M.sum(-1)
    W = M / deg.clamp(min=1)[..., None]
    feats = [deg / n, torch.log1p(deg)]
    Wk = W
    for _ in range(2, 9):
        Wk = Wk @ W
        feats.append(torch.diagonal(Wk, dim1=1, dim2=2))
    Mk = M
    for k in range(2, 7):
        Mk = Mk @ M
        feats.append(torch.log1p(torch.diagonal(Mk, dim1=1, dim2=2)))
        feats.append(torch.log1p(Mk.sum(-1)) / k)
    return torch.stack(feats, -1)


def q_features(Q, A, B):
    """Features of the current rotation Q (rows: vertices of A, columns: vertices of B).

    S = Q B Q^T is isospectral to A; E = S - A is the Brockett residual, and
    Q skew(Q^T G) is the Riemannian gradient of 1/2||AQ - QB||^2 (G = its Euclidean gradient).
    """
    R = A @ Q - Q @ B
    G = A @ R - R @ B
    rgrad = Q @ skew(Q.transpose(1, 2) @ G)
    E = Q @ B @ Q.transpose(1, 2) - A
    EQ = E @ Q                                              # residual carried to pair indices
    sc = 1.0 / (A.sum(-1).mean(-1) + 1)[:, None, None]
    return torch.stack([Q, Q * Q, R * sc, rgrad * sc ** 2, EQ * sc,
                        (A @ Q @ B) * sc ** 2], -1)


def time_embedding(t, dim=32):
    """Sine and cosine features of the bridge times t."""
    freqs = torch.exp(torch.linspace(0, math.log(1000.0), dim // 2, device=t.device))
    ang = t[:, None] * freqs[None]
    return torch.cat([ang.sin(), ang.cos()], -1)


class NodeLayer(nn.Module):
    """Message passing between the vertices of one graph."""

    def __init__(self, d):
        super().__init__()
        self.ln = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(3 * d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))

    def forward(self, h, M, invdeg):
        x = self.ln(h)
        nb = (M @ x) * invdeg[..., None]
        return h + self.mlp(torch.cat([x, nb, x.mean(1, keepdim=True).expand_as(x)], -1))


class PairLayer(nn.Module):
    """Message passing on the association graph of (A, B)."""

    def __init__(self, d):
        super().__init__()
        self.ln = nn.LayerNorm(d)
        self.t = nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(8 * d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))

    def forward(self, H, A, B, iA, iB, temb):
        h = self.ln(H) + self.t(temb)[:, None, None, :]
        AH = torch.einsum("bik,bkjd->bijd", A, h)
        HB = torch.einsum("bikd,bkj->bijd", h, B)
        AHB = torch.einsum("bik,bkjd->bijd", A, HB)
        AH = AH * iA[:, :, None, None]
        AHB = AHB * (iA[:, :, None] * iB[:, None, :])[..., None]
        HB = HB * iB[:, None, :, None]
        z = torch.cat([h, AH, HB, AHB,
                       h.mean(2, keepdim=True).expand_as(h), h.mean(1, keepdim=True).expand_as(h),
                       h.amax(2, keepdim=True).expand_as(h), h.amax(1, keepdim=True).expand_as(h)], -1)
        return H + self.mlp(z)


class GroupBridgeNet(nn.Module):
    """Equivariant network (t, Q_t, A, B) -> (xhat, gate logit); xhat estimates the signed target D P."""

    def __init__(self, d=64, n_layers=6, n_node_layers=2):
        super().__init__()
        self.node_in = nn.Sequential(nn.Linear(N_NODE_FEATS, d), nn.GELU(), nn.Linear(d, d))
        self.node_layers = nn.ModuleList([NodeLayer(d) for _ in range(n_node_layers)])
        self.temb = nn.Sequential(nn.Linear(32, d), nn.GELU(), nn.Linear(d, d))
        self.pair_nodes = nn.Linear(4 * d, d)
        self.pair_q = nn.Linear(N_Q_FEATS, d)
        self.layers = nn.ModuleList([PairLayer(d) for _ in range(n_layers)])
        self.ln_out = nn.LayerNorm(d)
        self.out = nn.Linear(d, 1)
        self.gate = nn.Sequential(nn.Linear(3 * d, d), nn.GELU(), nn.Linear(d, 1))

    def embed_nodes(self, M):
        inv = 1.0 / M.sum(-1).clamp(min=1)
        h = self.node_in(node_features(M))
        for layer in self.node_layers:
            h = layer(h, M, inv)
        return h

    def forward(self, A, B, Q, t):
        b, n, _ = A.shape
        hA, hB = self.embed_nodes(A), self.embed_nodes(B)
        hi = hA[:, :, None, :].expand(-1, -1, n, -1)
        hj = hB[:, None, :, :].expand(-1, n, -1, -1)
        temb = self.temb(time_embedding(t))
        H = self.pair_nodes(torch.cat([hi, hj, hi * hj, (hi - hj).abs()], -1))
        H = H + self.pair_q(q_features(Q, A, B)) + temb[:, None, None, :]
        iA, iB = 1.0 / (A.sum(-1) + 1), 1.0 / (B.sum(-1) + 1)
        for layer in self.layers:
            H = layer(H, A, B, iA, iB, temb)
        H = self.ln_out(H)
        xhat = torch.tanh(self.out(H).squeeze(-1))          # entries of a signed permutation lie in [-1, 1]
        pooled = torch.cat([H.mean((1, 2)), H.amax((1, 2)), H.amax(2).mean(1)], -1)
        return xhat, self.gate(pooled).squeeze(-1)


def group_bridge_sample(Q0, X1, t, eps=EPS):
    """Approximate Brownian bridge on O(n) from Q0 to X1 (same component): the geodesic
    Q0 exp(t K), K = log(Q0^T X1), perturbed by tangent noise of variance eps t (1 - t).

    The noise comes from the global generator of the device of Q0.
    """
    K = so_log(Q0.transpose(1, 2) @ X1)
    sig = (eps * t * (1 - t)).sqrt()[:, None, None]
    return (Q0 @ torch.linalg.matrix_exp(t[:, None, None] * K)
            @ torch.linalg.matrix_exp(sig * skew_gauss(K.shape, Q0.device)))


def pair_generator(T0):
    """CPU generator of one pair's bridge, seeded from the bytes of its starting matrix T0.

    A new T0 gives a new try, and the result of a pair does not depend on its batch.
    """
    digest = hashlib.sha256(T0.detach().cpu().numpy().tobytes()).digest()
    return torch.Generator().manual_seed(int.from_bytes(digest[:8], "little") >> 1)


@torch.no_grad()
def run_bridge(network, A, B, generators, n_steps=50, eps=EPS):
    """Geodesic Euler-Maruyama on O(n): Q <- Q exp(log(Q^T U) / (1 - t) dt + sqrt(eps dt) Xi),
    with U the polar projection of xhat into the component of Q. The last step lands on U.

    Each pair's Haar start and step noise are drawn on the CPU from its own generator, in
    the order the notebook draws them for a single pair.

    Args:
        network: The `GroupBridgeNet`.
        A: Binary adjacency matrices, [batch, n, n].
        B: Binary adjacency matrices of the relabeled graphs, [batch, n, n].
        generators: One CPU generator per pair.
        n_steps: Number of bridge steps.
        eps: Variance of the Brownian motion on O(n).

    Returns:
        The final matrices Q and the gate logits of the last step.
    """
    b, n, _ = A.shape

    def draw(sample):
        return torch.stack([sample(generator) for generator in generators]).to(A.device, A.dtype)

    Q = draw(lambda generator: haar(1, n, generator=generator)[0])
    ts = torch.linspace(0, 1, n_steps + 1, device=A.device)
    for k in range(n_steps):
        t, dt = ts[k], ts[k + 1] - ts[k]
        xhat, g = network(A, B, Q, t.expand(b))
        U = polar_same_component(xhat, Q)
        if k == n_steps - 1:
            Q = U
        else:
            noise = draw(lambda generator: skew_gauss((n, n), generator=generator))
            V = so_log(Q.transpose(1, 2) @ U) / (1 - t) * dt + (eps * dt).sqrt() * noise
            Q = Q @ torch.linalg.matrix_exp(V)
    return Q, g


class SchrodingerBridge(DecodingModel):
    """The Schrödinger bridge on O(n), with its own decoder.

    In evaluation mode the forward pass runs the bridge once per pair and returns
    {"scores": Q o Q, "gate": gate logit}; the decoder rounds the scores with the Hungarian
    algorithm, or with `faq=True` refines them with one FAQ run (`faq_refine`). In training
    mode it returns its inputs, because the bridge samples need the planted permutation,
    which `fit` gives only to the loss (`make_bridge_loss`).
    """

    def __init__(self, *, steps=50, faq=False, seed=0, width=64, depth=6, node_depth=2, eps=EPS):
        """Build the bridge.

        Args:
            steps: Number of bridge steps of the sampler.
            faq: Whether the decoder refines the scores with one FAQ run.
            seed: Seed of the global generator, forked, that draws the network weights.
            width: Channels of the network.
            depth: Number of pair layers.
            node_depth: Number of node layers per graph.
            eps: Variance of the Brownian motion on O(n).
        """
        super().__init__()
        self.steps = _positive_integer(steps, "steps")
        self.faq = bool(faq)
        self.eps = float(eps)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.network = GroupBridgeNet(d=width, n_layers=depth, n_node_layers=node_depth)

    @property
    def recovery_label(self):
        return "bridge_faq" if self.faq else "bridge_hungarian"

    def forward(self, A, B, theta0):
        if self.training:
            if A.ndim != 3:
                raise ValueError("Training takes batched [batch, n, n] inputs.")
            return {"A": A, "B": B, "T0": theta0}
        parameter = self.network.out.weight
        A, B, theta0, unbatched = _batch_inputs(A, B, theta0, parameter.device, parameter.dtype)
        Q, gate = run_bridge(self.network, (A > 0).to(A.dtype), (B > 0).to(B.dtype),
                             [pair_generator(start) for start in theta0], n_steps=self.steps,
                             eps=self.eps)
        output = {"scores": Q * Q, "gate": gate}
        return {key: value[0] for key, value in output.items()} if unbatched else output

    def decode(self, case, output):
        """Permutation of one pair from Q o Q; None when the scores are not finite.

        Args:
            case: The pair, with its binary adjacency matrices A_raw and B_raw.
            output: The model's output for this pair, as NumPy arrays.
        """
        scores = output["scores"]
        if not np.isfinite(scores).all():
            return None
        if self.faq:
            return faq_refine(case["A_raw"], case["B_raw"], scores)
        return round_scores(scores)


def make_bridge_loss(model, isomorphic_fraction=0.5, hard_fraction=0.8, gate_weight=0.2):
    """Bridge-matching objective of the Schrödinger bridge, with its gate.

    Each training pair becomes non-isomorphic with probability 1 - `isomorphic_fraction`
    (`negative_pairs`). On isomorphic pairs `xhat` regresses the signed target D P closest
    to a Haar start Q_0, at a point Q_t of the bridge from Q_0 to it. A non-isomorphic pair
    has no target on O(n); Q_t is drawn on a bridge toward the planted near-isomorphism,
    and only the gate is trained, with target 0. Evaluation outputs, which already contain
    the scores, measure the gate alone, with target 1, since every evaluation pair is
    isomorphic.

    Args:
        model: The `SchrodingerBridge` being trained.
        isomorphic_fraction: Probability that a training pair stays isomorphic.
        hard_fraction: Probability that a negative keeps the degrees of its graph.
        gate_weight: Weight of the gate's binary cross-entropy.
    """
    def bridge_loss(output, batch, temperature):
        if "scores" in output:
            gate = output["gate"]
            bce = F.binary_cross_entropy_with_logits(gate, torch.ones_like(gate))
            return gate_weight * bce, {"gate_bce": bce.detach()}
        A, B = ((output[key] > 0).to(output[key].dtype) for key in ("A", "B"))
        b, n, _ = A.shape
        B, isomorphic = negative_pairs(B, isomorphic_fraction, hard_fraction)
        t = torch.rand(b, device=A.device) * 0.999
        Q0 = haar(b, n, A.device)
        X1s = closest_signed(batch["P"], Q0)          # for a negative, P is a near-isomorphism
        Qt = group_bridge_sample(Q0, X1s, t, model.eps)
        xhat, g = model.network(A, B, Qt, t)
        w = isomorphic[:, None, None]
        mse = (w * (xhat - X1s) ** 2).sum((1, 2)).div(n).sum() / isomorphic.sum().clamp(min=1)
        bce = F.binary_cross_entropy_with_logits(g, isomorphic)
        return mse + gate_weight * bce, {"bridge_mse": mse.detach(), "gate_bce": bce.detach(),
                                         "training_isomorphic_fraction": isomorphic.mean()}

    bridge_loss.requires_path = False
    return bridge_loss
