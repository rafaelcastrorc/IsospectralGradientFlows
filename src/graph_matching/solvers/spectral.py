"""Spectral alignment: match eigenvectors of A to those of B, then recover a permutation.

The eigenvector signs and bases of repeated eigenvalues are arbitrary. A global
orthogonal alignment of the eigenvector magnitudes gives a first estimate; within
each group of equal eigenvalues a second orthogonal alignment fixes the basis.
The aligned eigenvectors give vertex-correspondence scores.

The alignment runs in float64 PyTorch on the device of the inputs, or on the CPU for
MPS. When an eigenvalue repeats, or |U| |V|^T is singular, the scores depend on the
basis the eigensolver returns, so they can differ between devices and library builds.
Every eigendecomposition goes through `symmetric_eigh`, which uses the CPU's LAPACK
solver for a matrix that the CUDA solver fails to converge on.
"""
import numpy as np
import torch

from ..graphs import normalize_adjacency
from ..permutations import round_scores


def float64_device(device):
    """Device for float64 linear algebra: `device` itself, or the CPU for MPS, which has no float64."""
    device = torch.device(device)
    return torch.device("cpu") if device.type == "mps" else device


def symmetric_eigh(M):
    """Eigenvalues in ascending order and eigenvectors of symmetric matrices, on their device.

    The CUDA solver can fail to converge on a symmetric matrix with many repeated
    eigenvalues, such as an anchor-marked adjacency matrix, where the CPU's LAPACK solver
    converges. Such a matrix is decomposed on the CPU, and the result returns to the
    device of M.

    Args:
        M: Float64 symmetric matrices, [..., n, n].
    """
    try:
        return torch.linalg.eigh(M)
    except torch.linalg.LinAlgError:
        # On the CPU this repeats the failing call, which raises the same error.
        values, vectors = torch.linalg.eigh(M.cpu())
        return values.to(M.device), vectors.to(M.device)


def spectral_alignment(values_b, U, V, thresholds):
    """Spectral matching matrices from the eigenvectors of A (U) and B (V), before rounding.

    The closest orthogonal matrix to |U| |V|^T guesses the correspondence. Each block of
    equal eigenvalues of B then gets the rotation that best aligns its eigenvectors. Every
    input has a leading batch dimension, and the result stays on their device.

    Args:
        values_b: Eigenvalues of B in ascending order, matching the columns of V.
        U: Eigenvectors of A as columns, in the order of their eigenvalues.
        V: Eigenvectors of B as columns.
        thresholds: For each pair, the largest difference from a block's first eigenvalue
            that joins the block.

    Returns:
        [batch, n, n] matrices whose entry (i, j) scores matching vertex i of A to vertex j of B.
    """
    left, _, right = torch.linalg.svd(U.abs() @ V.abs().transpose(-2, -1))
    coordinates = U.transpose(-2, -1) @ (left @ right) @ V
    # The best rotation of a one-eigenvalue block is the sign of its coordinate.
    signs = torch.where(coordinates.diagonal(dim1=-2, dim2=-1) < 0, -1.0, 1.0).to(U.dtype)
    W = U * signs[:, None, :]
    for pair, (values, threshold) in enumerate(zip(values_b.cpu().tolist(), thresholds)):
        start = 0
        while start < len(values):
            end = start + 1
            while end < len(values) and abs(values[end] - values[start]) <= threshold:
                end += 1
            if end - start > 1:
                left, _, right = torch.linalg.svd(coordinates[pair, start:end, start:end])
                W[pair, :, start:end] = U[pair, :, start:end] @ (left @ right)
            start = end
    return W @ V.transpose(-2, -1)


def _pair_alignment(A, B, tolerance, compare_spectra):
    """`spectral_alignment` of one pair with the reference tolerances.

    Args:
        A: Float64 adjacency matrix of the first graph, [1, n, n].
        B: Float64 adjacency matrix of the second graph, [1, n, n].
        tolerance: Relative tolerance for equal spectra and for repeated eigenvalues.
        compare_spectra: Return None when the spectra of A and B differ.

    Returns:
        The [1, n, n] scores, or None.
    """
    values_a, U = symmetric_eigh(A)
    values_b, V = symmetric_eigh(B)
    if compare_spectra and not torch.allclose(values_a, values_b, rtol=tolerance, atol=tolerance):
        return None
    threshold = tolerance * max(1.0, float(values_b.abs().max()))
    return spectral_alignment(values_b, U, V, [threshold])


def spectral_match(A, B, tolerance=1e-7, compare_spectra=True, device="cpu"):
    """Reference heuristic: eigenvector magnitudes, block alignment, then Hungarian.

    Args:
        A: Binary adjacency matrix of the first graph.
        B: Binary adjacency matrix of the second graph.
        tolerance: Relative tolerance for equal spectra and for repeated eigenvalues.
        compare_spectra: Return None when the spectra of A and B differ, which rules out an
            exact match. `spectral_any_spectra` skips the check, because a noisy copy almost
            always has a different spectrum.
        device: Evaluation device; MPS runs on the CPU.
    """
    if np.shape(A) != np.shape(B):
        return None
    device = float64_device(device)
    A, B = (torch.as_tensor(np.asarray(M), dtype=torch.float64, device=device)[None] for M in (A, B))
    scores = _pair_alignment(A, B, tolerance, compare_spectra)
    return None if scores is None else round_scores(scores[0].cpu().numpy())


def isospectral_scores(A, B, tolerance=1e-7):
    """`spectral_match` scores of a batch before rounding, zero for a pair whose spectra differ.

    The spectral two-start learned flow reads these scores. Like `spectral_scores`, each
    pair is decomposed on its own in float64 on the device of A, or on the CPU for MPS, and
    the scores return with the device and dtype of A.

    Args:
        A: Adjacency matrices of the first graphs, [batch, n, n], usually normalized by
            their spectral radius.
        B: Adjacency matrices of the second graphs, normalized the same way.
        tolerance: Relative tolerance for equal spectra and for repeated eigenvalues.
    """
    device = float64_device(A.device)
    # Move before casting: MPS cannot hold float64.
    A64, B64 = A.to(device).double(), B.to(device).double()
    scores = []
    for k in range(len(A64)):
        pair = _pair_alignment(A64[k:k + 1], B64[k:k + 1], tolerance, compare_spectra=True)
        scores.append(torch.zeros_like(A64[k:k + 1]) if pair is None else pair)
    return torch.cat(scores).to(A.device, A.dtype)


def normalized_spectral_match(A, B, device="cpu"):
    """`spectral_match` on the graphs normalized by their spectral radius.

    The learned models receive normalized graphs; this applies the spectral heuristic
    to the same inputs. Normalization changes the eigenvalue tolerance and the
    grouping of eigenspaces, so the result can differ from `spectral_match` on the
    binary graphs.

    Args:
        A: Binary adjacency matrix of the first graph.
        B: Binary adjacency matrix of the second graph.
        device: Evaluation device; MPS runs on the CPU.
    """
    return spectral_match(normalize_adjacency(A), normalize_adjacency(B), device=device)


def spectral_scores(A, B, tolerance=1e-5):
    """Spectral correspondence scores of a batch, without checking that the spectra agree.

    The spectral score networks and the anchor search start from these scores, so a
    pair whose spectra differ still receives scores. They are computed in float64 on
    the device of A, or on the CPU for MPS, and returned with the device and dtype of A.
    Each pair is decomposed on its own: a batched eigendecomposition can return another
    basis for a repeated eigenvalue depending on the pair's position in the batch.

    Args:
        A: Adjacency matrices of the first graphs, [batch, n, n], usually normalized by
            their spectral radius.
        B: Adjacency matrices of the second graphs, normalized the same way.
        tolerance: Absolute gap between eigenvalues of B that joins them in one block.
    """
    device = float64_device(A.device)
    # Move before casting: MPS cannot hold float64.
    A64, B64 = A.to(device).double(), B.to(device).double()
    scores = []
    for k in range(len(A64)):
        _, U = symmetric_eigh(A64[k:k + 1])
        values_b, V = symmetric_eigh(B64[k:k + 1])
        scores.append(spectral_alignment(values_b, U, V, [tolerance]))
    return torch.cat(scores).to(A.device, A.dtype)


def pair_spectral_scores(A, B, device="cpu"):
    """`spectral_scores` of one pair of NumPy matrices, as a NumPy array.

    Args:
        A: Adjacency matrix of the first graph, usually normalized by its spectral radius.
        B: Adjacency matrix of the second graph, normalized the same way.
        device: Evaluation device; MPS runs on the CPU.
    """
    A, B = (torch.as_tensor(np.asarray(M), dtype=torch.float64, device=float64_device(device))[None]
            for M in (A, B))
    return spectral_scores(A, B)[0].cpu().numpy()


def spectral_scores_match(A, B, device="cpu"):
    """Hungarian on the spectral scores that the spectral score networks start from.

    The scores come from the graphs normalized by their spectral radius. Unlike
    `spectral_match`, this returns an assignment even when the spectra differ.

    Args:
        A: Binary adjacency matrix of the first graph.
        B: Binary adjacency matrix of the second graph.
        device: Evaluation device; MPS runs on the CPU.
    """
    return round_scores(pair_spectral_scores(normalize_adjacency(A), normalize_adjacency(B),
                                             device=device))


def anchored_spectral_scores(A, B, anchors, marker_weight=0.25):
    """`spectral_scores` of a batch after marking vertex pairs assumed to correspond.

    The k-th anchor (i, j) of a pair adds k * marker_weight to diagonal entry i of its A
    and diagonal entry j of its B, which separates those vertices from the others in both
    spectra. The marking and the scores are computed in float64 on the device of A, or on
    the CPU for MPS, like the unmarked scores, and returned with the device and dtype of A.

    Args:
        A: Normalized adjacency matrices of the first graphs, [batch, n, n].
        B: Normalized adjacency matrices of the second graphs, [batch, n, n].
        anchors: For each pair, its (vertex of A, vertex of B) anchors in the order they
            were chosen; a pair may have none.
        marker_weight: Diagonal increment per anchor position. Part of the method, not a
            tuning knob: the anchor-supervised score network was trained on scores marked
            with 0.25, so another value changes what its inputs mean.
    """
    device = float64_device(A.device)
    # Move before casting: MPS cannot hold float64.
    marked_a, marked_b = (M.detach().to(device).double().clone() for M in (A, B))
    for k, pair_anchors in enumerate(anchors):
        for position, (i, j) in enumerate(pair_anchors, 1):
            marked_a[k, i, i] += marker_weight * position
            marked_b[k, j, j] += marker_weight * position
    return spectral_scores(marked_a, marked_b).to(A.device, A.dtype)
