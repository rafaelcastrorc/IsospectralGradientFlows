"""Orthogonal interpolation and the existing model's angular velocity.

Professor Model A uses Q(t) = Q(0) exp(t Omega), with a *right* generator.
Targets are constructed in float64, without differentiating through their
decompositions. All tensor arithmetic stays on the input device; CUDA inputs
do not take a NumPy/SciPy/CPU geometry path.

The existing rollout evaluates Q_k at feature_time=(k+1)/steps. Its physical
left-end time is k/steps. Training retains that convention: construct the path
at k/steps, then pass (k+1)/steps to effective_generator. The latter does not
silently add a time offset or change the existing network's inputs.
"""

from __future__ import annotations

import math

import torch


def skew(matrix: torch.Tensor) -> torch.Tensor:
    """The real skew-symmetric part, retaining autograd."""
    return 0.5 * (matrix - matrix.transpose(-2, -1))


def _batch_square(matrix: torch.Tensor, name: str):
    if (not isinstance(matrix, torch.Tensor) or matrix.ndim not in (2, 3)
            or matrix.shape[-1] != matrix.shape[-2] or matrix.shape[-1] < 1):
        raise ValueError(f"{name} must have shape [n,n] or [batch,n,n].")
    if matrix.is_complex():
        raise ValueError(f"{name} must be real.")
    unbatched = matrix.ndim == 2
    return (matrix.unsqueeze(0) if unbatched else matrix), unbatched


def _time_tensor(t, batch: int, *, device, dtype):
    value = torch.as_tensor(t, device=device, dtype=dtype)
    if value.numel() == 1:
        value = value.reshape(1, 1, 1).expand(batch, 1, 1)
    elif value.shape == (batch,) or value.shape == (batch, 1, 1):
        value = value.reshape(batch, 1, 1)
    else:
        raise ValueError("Time must be a scalar, [batch], or [batch,1,1].")
    if not bool(torch.isfinite(value).all()) or bool(((value < 0) | (value > 1)).any()):
        raise ValueError("Time must be finite and lie in [0,1].")
    return value


def _check_orthogonal(matrix: torch.Tensor, tolerance: float, name: str):
    if not bool(torch.isfinite(matrix).all()):
        raise ValueError(f"{name} must be finite.")
    eye = torch.eye(matrix.shape[-1], device=matrix.device, dtype=matrix.dtype)
    error = (matrix.transpose(-2, -1) @ matrix - eye).abs().amax()
    if bool(error > tolerance):
        raise ValueError(f"{name} is not orthogonal to tolerance {tolerance:g}.")


@torch.no_grad()
def so_log(rotation: torch.Tensor, *, tolerance: float = 2e-8) -> torch.Tensor:
    """A real skew logarithm of an SO(n) matrix, on its existing device.

    The symmetric part supplies cosine eigenspaces; the skew part supplies
    their orientation. A near-pi subspace is resolved again using a *real*
    SVD of its skew part. This refinement matters when distinct near-pi
    angles have indistinguishable rounded cosines. In the exact -1 space,
    pair orthonormal basis vectors into pi rotations. That logarithm is
    valid but not unique at the cut locus.

    Inputs are checked, not projected: a reflection has no real skew log
    and is rejected. sample_path performs the small float64 polar cleanup
    and component selection appropriate to rounded Haar initial states.
    The output is float64. A reconstruction check prevents accepting a
    numerically invalid branch or a silently truncated complex logarithm.
    """
    if not math.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("tolerance must be finite and positive.")
    r, unbatched = _batch_square(rotation, "rotation")
    r = r.to(dtype=torch.float64)
    _check_orthogonal(r, tolerance, "rotation")
    if bool((torch.linalg.slogdet(r).sign <= 0).any()):
        raise ValueError("A real skew logarithm requires determinant +1 (SO(n)).")

    symmetric = 0.5 * (r + r.transpose(-2, -1))
    sine = skew(r)
    cosines, vectors = torch.linalg.eigh(symmetric)
    cosines = cosines.clamp(-1.0, 1.0)
    sine_sizes = torch.linalg.vector_norm(sine @ vectors, dim=-2)
    near_pi = cosines < -1.0 + 1e-6
    small = 128 * r.shape[-1] * torch.finfo(torch.float64).eps

    angles = torch.atan2(sine_sizes, cosines)
    factors = angles / sine_sizes.clamp_min(small)
    factors = torch.where((sine_sizes <= small) & (cosines > 0),
                          torch.ones_like(factors), factors)
    factors = torch.where(near_pi, torch.zeros_like(factors), factors)
    omega = (vectors * factors.unsqueeze(-2)) @ vectors.transpose(-2, -1) @ sine

    # Batched eigh handles ordinary draws. Only the very small near-cut
    # subspaces require a separate real SVD and possible pi-plane pairing.
    cut_rows = torch.where(near_pi.any(dim=-1))[0]
    for index in cut_rows:
        mask = near_pi[index]
        basis = vectors[index, :, mask]
        dimension = basis.shape[-1]
        if dimension % 2:
            raise RuntimeError("Numerically unresolved odd-dimensional near-pi eigenspace.")
        restricted = skew(basis.transpose(-2, -1) @ sine[index] @ basis)
        left, singular, _ = torch.linalg.svd(restricted, full_matrices=True)
        # Singular values of a real skew matrix occur in equal pairs.
        # Equalizing each pair avoids thresholding just one direction.
        paired = singular.reshape(-1, 2).mean(-1).repeat_interleave(2)
        active = paired > small
        cut_angles = torch.atan2(paired, -(1.0 - paired.square()).clamp_min(0).sqrt())
        cut_factors = torch.where(active, cut_angles / paired.clamp_min(small),
                                  torch.zeros_like(paired))
        cut_omega = (left * cut_factors.unsqueeze(0)) @ left.transpose(-2, -1) @ restricted
        null_basis = left[:, ~active]
        # Any pairing is valid on an exact -I block; a real principal
        # logarithm is not unique there. No imaginary components are used.
        first, second = null_basis[:, 0::2], null_basis[:, 1::2]
        cut_omega = cut_omega + math.pi * (second @ first.transpose(-2, -1)
                                          - first @ second.transpose(-2, -1))
        omega[index] += basis @ skew(cut_omega) @ basis.transpose(-2, -1)

    omega = skew(omega)
    error = (torch.matrix_exp(omega) - r).abs().amax()
    if not bool(torch.isfinite(omega).all()) or not bool(torch.isfinite(error)) or bool(error > tolerance):
        raise RuntimeError("The real SO(n) logarithm failed its exp(log(R)) reconstruction check.")
    return omega[0] if unbatched else omega


@torch.no_grad()
def sample_path(Q0: torch.Tensor, P: torch.Tensor, t):
    """Return (Q(t), Omega), using the original Haar draw and target P.

    A polar decomposition only repairs rounding of Q0. If its determinant
    disagrees with P, reflect its first column, exactly the alternate
    initialization already used by the two-start model. This selects a
    Haar start in the target's connected component; it never alters P.
    Selection uses a training label and must not be used for inference.

    Q0 and P must have matching shapes/devices. t is a scalar, [batch], or
    [batch,1,1]. Outputs have the input shape/device and float64 dtype.
    No random numbers are generated here.
    """
    q, unbatched = _batch_square(Q0, "Q0")
    p, p_unbatched = _batch_square(P, "P")
    if q.shape != p.shape or unbatched != p_unbatched or q.device != p.device:
        raise ValueError("Q0 and P must have identical shapes and devices.")
    q, p = q.to(torch.float64), p.to(torch.float64)
    _check_orthogonal(q, 5e-4, "Q0")
    _check_orthogonal(p, 2e-8, "P")
    times = _time_tensor(t, len(q), device=q.device, dtype=q.dtype)

    left, _, right_t = torch.linalg.svd(q, full_matrices=False)
    q = left @ right_t
    signs = torch.ones(q.shape[:-2] + (q.shape[-1],), device=q.device, dtype=q.dtype)
    signs[:, 0] = torch.linalg.slogdet(q).sign * torch.linalg.slogdet(p).sign
    q = q * signs.unsqueeze(-2)
    omega = so_log(q.transpose(-2, -1) @ p)
    qt = q @ torch.matrix_exp(times * omega)
    return (qt[0], omega[0]) if unbatched else (qt, omega)


def effective_generator(single, A: torch.Tensor, B: torch.Tensor,
                        Qt: torch.Tensor, feature_time, S: torch.Tensor) -> torch.Tensor:
    """Unit-time right generator of the unchanged learned Cayley flow.

    The legacy step uses h * (A Q B + F) as its proposal and applies
    Cayley(skew(Q^T proposal)) on the right. With K steps over unit time,
    Omega_hat = K h skew(Q^T (A Q B + F)). This is 11.25 times the
    unscaled generator for SR and 22.5 times it for SRE (K=45).

    All model/gradient computation keeps the caller's dtype and device.
    feature_time is the existing network input, not an inferred physical
    time: training supplies (k+1)/K when the path state is at k/K.
    """
    q, unbatched = _batch_square(Qt, "Qt")
    a, a_unbatched = _batch_square(A, "A")
    b, b_unbatched = _batch_square(B, "B")
    spectral, s_unbatched = _batch_square(S, "S")
    if any(value.shape != q.shape or value.device != q.device or value.dtype != q.dtype
           for value in (a, b, spectral)) or any(
               value != unbatched for value in (a_unbatched, b_unbatched, s_unbatched)):
        raise ValueError("A, B, Qt, and S must have matching shape, device, and dtype.")
    times = _time_tensor(feature_time, len(q), device=q.device, dtype=q.dtype)
    correction = single.flow(a, b, q, times, spectral_scores=spectral)
    proposal = a @ q @ b + correction
    result = (single.steps * single.step_size) * skew(q.transpose(-2, -1) @ proposal)
    return result[0] if unbatched else result
