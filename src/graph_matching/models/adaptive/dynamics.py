from dataclasses import dataclass

import torch

# Starts of the dynamics. "ones" is the all-ones matrix, whose proximal step is the GRAMPA
# similarity of Fan, Mao, Wu and Xu. "umeyama" is |U| |V|^T, the absolute-eigenvector
# similarity of Umeyama (1988). Both are defined for any pair of symmetric matrices; the
# first carries no information about a regular graph, whose all-ones vector is an
# eigenvector, and the second does.
STARTS = ("ones", "umeyama")
UNITS = ("absolute", "scale", "residual")
# Smallest instance scale, as a fraction of the spectral radius. It keeps a bandwidth in
# scale units positive for a pair with equal spectra and evenly spaced eigenvalues.
_MIN_SCALE = 1e-4


@dataclass
class Spectra:
    """Eigendecompositions of a batch of pairs and the quantities read from them.

    Attributes:
        A: First matrices, normalized to spectral radius 1, [batch, n, n].
        B: Second matrices, normalized the same way, [batch, n, n].
        U: Eigenvectors of A as columns, [batch, n, n].
        V: Eigenvectors of B as columns, [batch, n, n].
        values_a: Eigenvalues of A in ascending order, [batch, n].
        values_b: Eigenvalues of B in ascending order, [batch, n].
        gaps: (values_a[i] - values_b[j])^2, [batch, n, n].
        scale: `instance_scale` of each pair, [batch].
        spacing: Median spacing of values_a, at least the smallest scale, [batch].
    """

    A: torch.Tensor
    B: torch.Tensor
    U: torch.Tensor
    V: torch.Tensor
    values_a: torch.Tensor
    values_b: torch.Tensor
    gaps: torch.Tensor
    scale: torch.Tensor
    spacing: torch.Tensor


def eigenvalue_spacing(values):
    """Median distance between consecutive ascending eigenvalues, [batch]."""
    return torch.diff(values, dim=-1).median(dim=-1).values.clamp_min(_MIN_SCALE)


def instance_scale(values_a, values_b):
    """The spectral scale on which a pair's eigenvector correspondences are uncertain.

    The larger of two quantities, both read from the eigenvalues alone:

    - The root mean square of sorted(values_a) - sorted(values_b). By the Hoffman-Wielandt
      inequality it is at most |A - P B P^T|_F / sqrt(n) for every permutation P, so for
      a corrupted pair it is a lower bound on the typical eigenvalue displacement that
      the corruption causes. It is zero for a clean pair and grows with the corruption.
    - The median spacing of values_a. Eigenvectors whose eigenvalues lie closer than one
      spacing cannot be told apart by the eigenvalues. The spacing shrinks like 1/n, so
      this term carries the size of the graph.

    Args:
        values_a: Ascending eigenvalues of the normalized first matrices, [batch, n].
        values_b: Ascending eigenvalues of the normalized second matrices, [batch, n].

    Returns:
        [batch], on the scale of the normalized eigenvalues.
    """
    displacement = (values_a - values_b).square().mean(dim=-1).sqrt()
    return torch.maximum(displacement, eigenvalue_spacing(values_a))


def normalize_radius(M):
    """Divide each matrix of a batch by its spectral radius, [batch, n, n]."""
    radius = torch.linalg.eigvalsh(M.double()).abs().amax(dim=-1).to(M.dtype)
    return M / radius.clamp_min(torch.finfo(M.dtype).tiny)[:, None, None]


def spectra(A, B):
    """Eigendecompose a batch of pairs of symmetric matrices.

    The decomposition runs in float64 and the results return in the input's dtype: a
    float32 eigensolver on graphs of a few hundred vertices loses the small eigenvalue
    gaps that the kernel weights by.

    Args:
        A: Symmetric first matrices, [batch, n, n], already normalized to radius 1.
        B: Symmetric second matrices, [batch, n, n], normalized the same way.
    """
    values_a, U = torch.linalg.eigh(A.double())
    values_b, V = torch.linalg.eigh(B.double())
    gaps = (values_a[:, :, None] - values_b[:, None, :]).square()
    dtype = A.dtype
    return Spectra(
        A=A,
        B=B,
        U=U.to(dtype),
        V=V.to(dtype),
        values_a=values_a.to(dtype),
        values_b=values_b.to(dtype),
        gaps=gaps.to(dtype),
        scale=instance_scale(values_a, values_b).to(dtype),
        spacing=eigenvalue_spacing(values_a).to(dtype),
    )


def proximal_step(M, frames, eta):
    """prox_eta(M) for a batch, with one bandwidth per pair.

    Args:
        M: Matrices to step from, [batch, n, n].
        frames: `Spectra` of the batch.
        eta: Bandwidth of each pair on the scale of the normalized eigenvalues, [batch].
    """
    squared = eta.square()[:, None, None]
    kernel = squared / (frames.gaps + squared)
    inner = frames.U.transpose(-2, -1) @ M @ frames.V
    return frames.U @ (inner * kernel) @ frames.V.transpose(-2, -1)


def peak_normalized(M):
    """Divide each matrix by its largest absolute entry, so a temperature means the same
    logit gap between the best entry and a zero entry at every size and scale."""
    peak = M.abs().amax(dim=(-2, -1), keepdim=True)
    return M / peak.clamp_min(torch.finfo(M.dtype).tiny)


def log_sinkhorn(logits, iterations):
    """Alternate row and column normalizations in the log domain; returns log X.

    Args:
        logits: [batch, n, n].
        iterations: Row-and-column passes. A finite number leaves the row sums exact and
            the column sums approximate; the decoders round with the Hungarian algorithm,
            which does not need exact sums.
    """
    z = logits
    for _ in range(iterations):
        z = z - torch.logsumexp(z, dim=-1, keepdim=True)
        z = z - torch.logsumexp(z, dim=-2, keepdim=True)
    return z


def start_matrices(frames, start):
    """The starting matrix of each pair for one of `STARTS`, [batch, n, n]."""
    if start == "ones":
        return torch.ones_like(frames.A)
    if start == "umeyama":
        return frames.U.abs() @ frames.V.abs().transpose(-2, -1)
    raise ValueError(f"Unknown start {start!r}; use one of {STARTS}.")


@dataclass
class Steps:
    """The per-step settings of the dynamics for a batch.

    Attributes:
        eta: Bandwidth of every step in `units`, [batch, steps + 1]; column 0 is the
            starting step.
        mix: Weight of the gradient direction A X B in [0, 1], [batch, steps + 1]. The
            starting step ignores it: there is no state yet.
        temperature: Sinkhorn temperature of every step for peak-normalized logits,
            [batch, steps + 1].
        power: Exponent applied to X before its proximal step; 2 in the proximal coset flow.
        units: One of `UNITS`.
    """

    eta: torch.Tensor
    mix: torch.Tensor
    temperature: torch.Tensor
    power: float = 2.0
    units: str = "absolute"


def commutator_residual(frames, S):
    """|A S - S B|_F / (|S|_F sqrt(n)) for each pair, [batch]; see `UNITS` "residual"."""
    n = S.shape[-1]
    residual = (frames.A @ S - S @ frames.B).flatten(1).norm(dim=-1)
    return residual / (
        S.flatten(1).norm(dim=-1).clamp_min(torch.finfo(S.dtype).tiny) * n**0.5
    )


def bandwidth(frames, steps, k, S=None):
    """The bandwidth of step k on the scale of the normalized eigenvalues, [batch].

    Args:
        frames: `Spectra` of the batch.
        steps: `Steps` of the batch.
        k: Step index; 0 is the starting step.
        S: The sharpened state the step's proximal step applies to; needed for k > 0 in
            "residual" units. The residual is detached: it sets the bandwidth as a measured
            quantity, and a gradient through it would reward states with a convenient
            residual instead of a correct answer.
    """
    eta = steps.eta[:, k]
    if steps.units == "absolute":
        return eta
    if steps.units == "scale" or k == 0:
        return eta * frames.scale
    if steps.units == "residual":
        return eta * torch.maximum(
            commutator_residual(frames, S).detach(), frames.spacing
        )
    raise ValueError(f"Unknown units {steps.units!r}; use one of {UNITS}.")
