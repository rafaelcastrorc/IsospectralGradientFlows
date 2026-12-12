"""Coset-projected flow: a learned Cayley flow followed by learned steps that stay inside
the set of orthogonal matrices carrying B exactly onto A.

For an isomorphic pair A = P B P^T, the orthogonal matrices Q with Q B Q^T = A form the
coset

    S(A, B) = P C_O(B),    C_O(B) = {S orthogonal : S B = B S}.

The double-bracket flow converges to S(A, B) and then stops, because its generator
vanishes there. With eigenvectors A = U diag(lambda) U^T and B = V diag(lambda) V^T the
coset is

    S(A, B) = {U W V^T : W orthogonal and block diagonal over the equal eigenvalues},

so it is known in closed form before any flow runs. For a simple spectrum it is the 2^n
sign patterns U D V^T; for a graph with repeated eigenvalues it is a manifold, a product
of orthogonal groups, on which neither the double bracket nor the spectral scores say
where the permutations are. Every isomorphism of the pair lies in it, and a matrix of S
with no negative entry is an isomorphism.

The model has two stages.

1. The flow of the spectral two-start learned flow (`SpectralCayleyFlow`), unchanged, from
   `T0` and from its opposite start. Its trained weights load into this stage.
2. The coset stage (`CosetStage`): the flow's final matrix is projected onto S(A, B), and
   each of `coset_steps` steps then replaces Q by the point of S that best matches

       M_k(Q) = inertia_k s + sharpen_k relu(s)^power / rms + F(A, B, Q, k, spectral, colors),

   with s = sqrt(n) Q. The second term is the gradient of the fourth-power sum of the
   positive entries, the energy that inside S is largest exactly at the isomorphisms. F is
   a correction network with the architecture of the flow's. The matching point is
   U polar(blocks of U^T M V) V^T, which `coset_projection` computes with one singular
   value decomposition. It is the step Q + h M retracted onto S, so the stage is a flow on
   S with a learned velocity; because the retraction is a projection and not a rotation,
   a step can also change the sign of a one-dimensional block or the determinant of a
   larger one, which no Cayley step can.

Every matrix of the coset stage satisfies Q B Q^T = A to rounding error. A pair whose
spectra differ, such as a noisy pair, has no such coset; its matrices skip the stage and
the model returns the flow's.

The model recovers its own permutation as the spectral two-start learned flow does, from
the coset matrices of both starts and then from the flow's.

This module imports `graph_matching` from the P1_Isospectral_Gradient_Flows checkout and
changes none of it. `COSET_PROJECTED_FLOW` is the model's entry in the form of
`graph_matching.benchmarks.methods.REFERENCE_MODELS`.
"""
from contextlib import contextmanager
from functools import partial
import math

import numpy as np
import torch
from torch import nn

from graph_matching.benchmarks.methods import REFERENCE_TRAINING_SETTINGS, ReferenceModel
from graph_matching.data.permutations import permutation_matrix
from graph_matching.models.flows import _batch_inputs, _positive_integer
from graph_matching.models.spectral_two_start_flow import (
    SpectralFlowNetwork, SpectralTwoStartFlow, opposite_start,
)
from graph_matching.solvers.anchor_search import anchor_guess_match
from graph_matching.solvers.spectral import isospectral_scores
from graph_matching.training.losses import log_sinkhorn, two_start_loss

# Relative tolerance for equal spectra and for repeated eigenvalues, the value the
# spectral scores of the flow use (`graph_matching.solvers.spectral`).
SPECTRUM_TOLERANCE = 1e-7
# Smallest sum of two singular values, relative to the largest singular value, that the
# derivative of the polar factor divides by.
_POLAR_GRADIENT_FLOOR = 1e-2
# Multiple of the identity added before the polar factorization, relative to the typical
# singular value of the matrix.
_TIE_BREAK = 1e-6
# Keys of the model output that `decode` rounds, in the order it tries them.
_DECODED_OUTPUTS = ("scores", "opposite_scores", "flow_scores", "flow_opposite_scores")


@contextmanager
def _one_cpu_thread():
    """Run the enclosed CPU computation on one thread, then restore the thread count.

    The eigendecompositions here are of matrices with at most a few hundred rows, where
    LAPACK's threads gain nothing and, with several training processes on one machine,
    wait on each other.
    """
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(threads)


def spectral_frames(A, B, tolerance=SPECTRUM_TOLERANCE):
    """Eigenvector bases of each pair and the block structure of its coset.

    Each pair is decomposed on its own in float64 on the CPU, as the spectral scores are,
    so a pair's frame depends neither on the device nor on its batch.

    Args:
        A: Adjacency matrices of the first graphs, [batch, n, n], normalized by their
            spectral radius.
        B: Adjacency matrices of the second graphs, normalized the same way.
        tolerance: Relative tolerance for equal spectra and for repeated eigenvalues.

    Returns:
        U: Eigenvectors of A as columns, eigenvalues ascending, [batch, n, n].
        V: Eigenvectors of B, in the same order.
        same_block: [batch, n, n], 1 where eigenvalues i and j of B are equal. An
            orthogonal W commutes with diag(lambda) exactly when it vanishes outside it.
        cospectral: [batch] booleans, whether the spectra of A and B agree. Only such a
            pair has a coset.
        The first three have the device and dtype of A; `cospectral` is on its device.
    """
    A64, B64 = A.detach().cpu().double(), B.detach().cpu().double()
    count, n, _ = A64.shape
    U, V = torch.empty_like(A64), torch.empty_like(B64)
    same_block = torch.zeros_like(A64)
    cospectral = torch.zeros(count, dtype=torch.bool)
    with _one_cpu_thread():
        for k in range(count):
            values_a, U[k] = torch.linalg.eigh(A64[k])
            values_b, V[k] = torch.linalg.eigh(B64[k])
            cospectral[k] = torch.allclose(values_a, values_b, rtol=tolerance, atol=tolerance)
            threshold = tolerance * max(1.0, float(values_b.abs().max()))
            # A block collects the eigenvalues within the threshold of its first one, the
            # grouping of `spectral_alignment`, so both read the same eigenspaces.
            values = values_b.tolist()
            start = 0
            while start < n:
                end = start + 1
                while end < n and abs(values[end] - values[start]) <= threshold:
                    end += 1
                same_block[k, start:end, start:end] = 1.0
                start = end
    return (U.to(A.device, A.dtype), V.to(A.device, A.dtype),
            same_block.to(A.device, A.dtype), cospectral.to(A.device))


def _refined_colors(adjacency):
    """Stable colors of color refinement (one-dimensional Weisfeiler-Leman) on one graph.

    Args:
        adjacency: Binary adjacency matrix, [m, m], as a NumPy array.

    Returns:
        An integer color per vertex. Two vertices share a color exactly when no number of
        refinement rounds distinguishes them.
    """
    colors = np.zeros(len(adjacency), dtype=np.int64)
    count = 1
    while True:
        # A vertex's signature is its color and how many neighbors it has of each color.
        neighbors = adjacency @ np.eye(count, dtype=np.int64)[colors]
        signature = np.concatenate((colors[:, None], neighbors), axis=1)
        _, refined = np.unique(signature, axis=0, return_inverse=True)
        refined = refined.reshape(-1)
        refined_count = int(refined.max()) + 1
        if refined_count == count:
            return refined
        colors, count = refined, refined_count


def joint_color_masks(A, B):
    """Which vertex correspondences color refinement allows, for each pair.

    The colors are refined on the disjoint union of both graphs, as in
    `graph_matching.solvers.anchor_search.joint_color_classes`, so a vertex of A and a
    vertex of B share a color only if refinement never separates them. An isomorphism maps
    every vertex to a vertex of its color.

    Args:
        A: Adjacency matrices of the first graphs, [batch, n, n]; a nonzero entry is an edge.
        B: Adjacency matrices of the second graphs.

    Returns:
        [batch, n, n] with the device and dtype of A: entry (i, j) is 1 when vertex i of A
        and vertex j of B share a color. A pair whose colors have different sizes in the two
        graphs, which no isomorphism can match, gets all ones, so the mask constrains nothing.
    """
    graphs_a = (A.detach() != 0).cpu().numpy().astype(np.int64)
    graphs_b = (B.detach() != 0).cpu().numpy().astype(np.int64)
    count, n, _ = graphs_a.shape
    masks = np.ones((count, n, n), dtype=np.float32)
    for k in range(count):
        union = np.zeros((2 * n, 2 * n), dtype=np.int64)
        union[:n, :n], union[n:, n:] = graphs_a[k], graphs_b[k]
        colors = _refined_colors(union)
        colors_a, colors_b = colors[:n], colors[n:]
        size = int(colors.max()) + 1
        if np.array_equal(np.bincount(colors_a, minlength=size),
                          np.bincount(colors_b, minlength=size)):
            masks[k] = colors_a[:, None] == colors_b[None, :]
    return torch.as_tensor(masks).to(A.device, A.dtype)


def polar_factor(C, support=None):
    """Orthogonal polar factor W of each matrix C = W H, with a derivative that stays finite.

    The derivative of the polar factor is dW = W Omega, where the skew-symmetric Omega
    solves Omega H + H Omega = W^T dC - dC^T W. Differentiating through the singular
    vectors instead divides by differences of singular values, which vanish whenever two
    blocks share one. Here the decomposition is detached and the result carries the
    derivative of the first-order term W Omega(C), which is the one above and divides only
    by sums of singular values. A sum below `_POLAR_GRADIENT_FLOOR` times the largest
    singular value is replaced by that bound, so a nearly singular matrix, whose polar
    factor is nearly undefined, cannot send an unbounded gradient. The sign of a
    one-by-one block has derivative zero.

    Args:
        C: Matrices, [batch, n, n].
        support: [batch, n, n] of zeros and ones when every C is block diagonal with
            these blocks, as in `coset_projection`; the factor is then zero outside them.
            None for full matrices.

    Returns:
        [batch, n, n] orthogonal matrices with the device and dtype of C.
    """
    n = C.shape[-1]
    # The decomposition runs in float64 on the CPU on every device: the matrices have at
    # most a few hundred rows, where LAPACK is faster than a GPU factorization of one small
    # matrix at a time, and MPS has neither float64 nor this factorization.
    work = C.detach().cpu().double()
    # A block that is exactly zero has no polar factor, and the factorization would then
    # pair its singular vectors with another block's. A multiple of the identity far below
    # float32 resolution of the other blocks gives such a block the factor I, which is
    # U_block V_block^T in the coset, and leaves every other block's factor unchanged.
    typical = work.square().sum(dim=(-2, -1), keepdim=True).div(n).sqrt()
    work = work + _TIE_BREAK * typical * torch.eye(n, dtype=work.dtype)
    left, sigma, right_h = torch.linalg.svd(work)
    polar = (left @ right_h).to(C.device, C.dtype)
    if support is not None:
        # Entries outside the blocks are rounding error of the factorization.
        polar = polar * support
    if C.requires_grad:
        right = right_h.transpose(-2, -1).to(C.device, C.dtype)
        sigma = sigma.to(C.device, C.dtype)
        floor = _POLAR_GRADIENT_FLOOR * sigma.amax(dim=-1).clamp_min(torch.finfo(C.dtype).tiny)
        sums = (sigma[..., :, None] + sigma[..., None, :]).clamp_min(floor[..., None, None])
        residual = polar.transpose(-2, -1) @ C - C.transpose(-2, -1) @ polar
        omega = right @ ((right.transpose(-2, -1) @ residual @ right) / sums
                         ) @ right.transpose(-2, -1)
        first_order = polar @ omega
        # Subtracting its own value keeps W exactly the polar factor, so rounding error in
        # the residual never leaves the coset, while the derivative is that of the term.
        polar = polar + (first_order - first_order.detach())
    return polar


def coset_projection(M, U, V, same_block):
    """The point of the coset S(A, B) with the largest inner product with M.

    Over S = {U W V^T}, the inner product <U W V^T, M> = <W, U^T M V> reads only the entries
    of C = U^T M V inside the eigenvalue blocks, and its maximizer is the orthogonal polar
    factor of each block: the sign of a one-by-one block. One decomposition of the masked C
    gives the polar factor of every block at once, because the polar factor of a block
    diagonal matrix is block diagonal. The result is differentiable in M (`polar_factor`).

    Args:
        M: Matrices to project, [batch, n, n].
        U: Eigenvectors of A as columns, [batch, n, n], from `spectral_frames`.
        V: Eigenvectors of B, [batch, n, n].
        same_block: [batch, n, n], 1 where two eigenvalues are equal.

    Returns:
        [batch, n, n] orthogonal matrices Q = U W V^T with W block diagonal, so
        Q B Q^T = A for a pair with equal spectra.
    """
    C = (U.transpose(-2, -1) @ M @ V) * same_block
    return U @ polar_factor(C, same_block) @ V.transpose(-2, -1)


class CosetStageNetwork(SpectralFlowNetwork):
    """`SpectralFlowNetwork` with an eighth input channel for the color mask."""

    def __init__(self, width=32, depth=3, seed=0):
        """Draw the seven-channel network from `seed` and add one zero input column.

        Args:
            width: Channels of each hidden layer.
            depth: Number of hidden layers.
            seed: Seed of the CPU generator that draws the weights.
        """
        super().__init__(width=width, depth=depth, seed=seed)
        first = self.weights[0].detach()
        expanded = first.new_zeros((7, first.shape[1], 8))
        expanded[:, :, :7] = first
        self.weights[0] = nn.Parameter(expanded)

    def forward(self, A, B, theta, step_fraction, spectral, colors):
        """Correction for the current matrices theta, [batch, n, n].

        Args:
            A: Normalized adjacency matrices, [batch, n, n].
            B: Normalized adjacency matrices of the relabeled graphs, [batch, n, n].
            theta: Current orthogonal matrices, [batch, n, n].
            step_fraction: (k + 1) / steps at step k.
            spectral: `isospectral_scores` of each pair, [batch, n, n].
            colors: `joint_color_masks` of each pair, [batch, n, n].
        """
        scale = math.sqrt(theta.shape[-1])
        t, s = scale * theta, scale * spectral
        H = torch.stack((t, t.relu(), (-t).relu(), torch.ones_like(theta) * step_fraction,
                         s, s.relu(), (-s).relu(), colors), dim=1)
        return self.layers(H, A, B)


class CosetStage(nn.Module):
    """Learned steps inside the coset S(A, B), each a projection onto it.

    Attributes:
        sharpen: One multiplier per step of the normalized power of the positive entries,
            each starting at 1.
        inertia: One multiplier per step of the current matrix, each starting at
            `inertia`. It is the reciprocal of the step size: the step is the projection
            of Q + (sharpening + correction) / inertia.
    """

    def __init__(self, *, steps, seed, width=32, depth=3, power=3.0, inertia=0.05,
                 use_color_mask=True):
        """Build the stage.

        Args:
            steps: Number of projected steps.
            seed: Seed of the correction network.
            width: Channels of each hidden layer of the correction network.
            depth: Number of its hidden layers.
            power: Exponent applied to the positive entries of sqrt(n) Q, above 1. The
                default 3 makes the sharpening term the gradient of their fourth-power sum.
            inertia: Starting weight of the current matrix in every step.
            use_color_mask: Zero the entries of each step's matrix that color refinement
                rules out, and give the mask to the correction network.
        """
        super().__init__()
        self.steps = _positive_integer(steps, "steps")
        self.power = float(power)
        if not math.isfinite(self.power) or self.power <= 1:
            raise ValueError("power must be finite and above 1, or the step does not sharpen.")
        self.use_color_mask = bool(use_color_mask)
        self.network = CosetStageNetwork(width=width, depth=depth, seed=int(seed))
        self.sharpen = nn.Parameter(torch.ones(self.steps, dtype=torch.float32))
        self.inertia = nn.Parameter(torch.full((self.steps,), float(inertia), dtype=torch.float32))

    def proposal(self, A, B, theta, step, spectral, colors):
        """The matrix M_k(theta) that step `step` projects onto the coset.

        Args:
            A: Normalized adjacency matrices, [batch, n, n].
            B: Normalized adjacency matrices of the relabeled graphs, [batch, n, n].
            theta: Current matrices in the coset, [batch, n, n].
            step: Index of the step, from 0.
            spectral: `isospectral_scores` of each pair, [batch, n, n].
            colors: `joint_color_masks` of each pair, [batch, n, n].
        """
        scaled = math.sqrt(theta.shape[-1]) * theta
        powered = scaled.relu().pow(self.power)
        # The positive entries of a nearly sharp matrix are near sqrt(n) and their power far
        # larger; dividing by the root mean square keeps the three terms comparable at every
        # sharpness, so the correction can still redirect a matrix that has almost converged.
        rms = powered.square().mean(dim=(-2, -1), keepdim=True).sqrt()
        powered = powered / rms.clamp_min(torch.finfo(theta.dtype).eps)
        correction = self.network(A, B, theta, (step + 1) / self.steps, spectral, colors)
        return self.inertia[step] * scaled + self.sharpen[step] * powered + correction

    def forward(self, A, B, theta, spectral, frames, colors, return_path=False):
        """Matrices after the stage, started from the projection of theta onto the coset.

        Args:
            A: Normalized adjacency matrices, [batch, n, n].
            B: Normalized adjacency matrices of the relabeled graphs, [batch, n, n].
            theta: Orthogonal matrices to start from, [batch, n, n]: the flow's final ones.
            spectral: `isospectral_scores` of each pair, [batch, n, n].
            frames: (U, V, same_block, cospectral) from `spectral_frames`.
            colors: `joint_color_masks` of each pair, [batch, n, n]; all ones when the
                stage does not use the mask.
            return_path: Also return the matrix after every step.

        Returns:
            The final matrices, [batch, n, n]; with `return_path`, also the matrices after
            the starting projection and after each step, [batch, steps + 1, n, n]. A pair
            without equal spectra keeps `theta` throughout.
        """
        U, V, same_block, cospectral = frames
        has_coset = cospectral[:, None, None]
        start = theta
        current = torch.where(has_coset, coset_projection(colors * theta, U, V, same_block), start)
        path = [current]
        for step in range(self.steps):
            proposal = colors * self.proposal(A, B, current, step, spectral, colors)
            current = torch.where(has_coset, coset_projection(proposal, U, V, same_block), start)
            path.append(current)
        if return_path:
            return current, torch.stack(path, dim=1)
        return current


class CosetProjectedFlow(SpectralTwoStartFlow):
    """Spectral Cayley flow from two starts, then `CosetStage` on each final matrix.

    In evaluation mode the forward pass returns {"scores": coset matrix from T0,
    "opposite_scores": coset matrix from the opposite start, "flow_scores" and
    "flow_opposite_scores": the flow's final matrices}. In training mode it adds
    "coset_path" and "opposite_coset_path", the matrices after the starting projection and
    after every coset step, [batch, coset_steps + 1, n, n], which `make_coset_flow_loss`
    supervises.
    """

    recovery_label = "two_starts_coset_color_classes_anchor_guesses"

    def __init__(self, *, steps=45, step_size=0.5, seed=0, width=32, depth=3, anchor_guesses=4,
                 coset_steps=12, coset_width=32, coset_depth=3, power=3.0, inertia=0.05,
                 use_color_mask=True, train_flow=True, decode_flow_matrices=True):
        """Build the model.

        Args:
            steps: Cayley steps of the flow per start.
            step_size: Multiplier on each Cayley step's proposed direction.
            seed: Initialization seed. The flow's correction network is drawn with seed
                2 * seed, as in the spectral two-start learned flow, and the coset stage's
                with 2 * seed + 1.
            width: Channels of each hidden layer of the flow's correction network.
            depth: Number of its hidden layers.
            anchor_guesses: Anchor guesses per matrix in `decode`.
            coset_steps: Projected steps of the coset stage.
            coset_width: Channels of each hidden layer of the coset stage's network.
            coset_depth: Number of its hidden layers.
            power: Exponent of the coset stage's sharpening term.
            inertia: Starting weight of the current matrix in every coset step.
            use_color_mask: Whether the coset stage uses the color-refinement mask.
            train_flow: False freezes the flow: its parameters take no gradient and
                `make_coset_flow_loss` leaves out its objective. Use it with weights
                loaded by `load_flow_weights`, to train the coset stage alone.
            decode_flow_matrices: Whether `decode` also tries the flow's two final matrices
                after the coset stage's two. False gives the decoder the two matrices and
                the number of anchor guesses it has in the spectral two-start learned flow,
                for a comparison at equal decoding effort.
        """
        super().__init__(steps=steps, step_size=step_size, seed=seed, width=width, depth=depth,
                         anchor_guesses=anchor_guesses)
        self.coset = self.build_stage(steps=coset_steps, seed=2 * int(seed) + 1,
                                      width=coset_width, depth=coset_depth, power=power,
                                      inertia=inertia, use_color_mask=use_color_mask)
        self.train_flow = bool(train_flow)
        self.decode_flow_matrices = bool(decode_flow_matrices)
        if not self.train_flow:
            for parameter in self.single.parameters():
                parameter.requires_grad_(False)

    def build_stage(self, **options):
        """The second stage, built from the keyword arguments of `CosetStage`."""
        return CosetStage(**options)

    def spectral_inputs(self, A, B, cospectral):
        """Spectral scores that both stages read, [batch, n, n].

        Args:
            A: Normalized adjacency matrices, [batch, n, n].
            B: Normalized adjacency matrices of the relabeled graphs, [batch, n, n].
            cospectral: [batch] booleans from `spectral_frames`.
        """
        return isospectral_scores(A, B)

    def color_masks(self, A, B, cospectral):
        """Vertex pairs the coset stage may use, [batch, n, n]; all ones without the mask.

        Args:
            A: Normalized adjacency matrices, [batch, n, n].
            B: Normalized adjacency matrices of the relabeled graphs, [batch, n, n].
            cospectral: [batch] booleans from `spectral_frames`.
        """
        return joint_color_masks(A, B) if self.coset.use_color_mask else torch.ones_like(A)

    def extra_outputs(self, A, B, spectral, frames, colors):
        """More [batch, n, n] matrices to return under their own keys; none in this model.

        Args:
            A: Normalized adjacency matrices, [batch, n, n].
            B: Normalized adjacency matrices of the relabeled graphs, [batch, n, n].
            spectral: `spectral_inputs` of each pair, [batch, n, n].
            frames: (U, V, same_block, cospectral) from `spectral_frames`.
            colors: `color_masks` of each pair, [batch, n, n].
        """
        return {}

    def load_flow_weights(self, state):
        """Load trained weights of a spectral two-start learned flow into the flow stage.

        Args:
            state: State dict of a `SpectralTwoStartFlow` with the same steps, width and
                depth, such as the "model" entry of a round's best.pt.
        """
        flow = {key: value for key, value in state.items() if key.startswith("single.")}
        if not flow:
            raise ValueError("The state holds no weights of a spectral two-start learned flow.")
        missing, unexpected = self.load_state_dict(flow, strict=False)
        # Every other stage of the model, and of a subclass, keeps its initialization.
        absent = sorted(key for key in missing if key.startswith("single."))
        if unexpected or absent:
            raise ValueError("The weights do not fit the flow stage: "
                             f"unexpected {sorted(unexpected)}, missing {absent}.")

    def forward(self, A, B, theta0):
        parameter = self.coset.sharpen
        A, B, theta0, unbatched = _batch_inputs(A, B, theta0, parameter.device, parameter.dtype)
        count = len(A)
        frames = spectral_frames(A, B)
        cospectral = frames[-1]
        spectral = self.spectral_inputs(A.detach(), B.detach(), cospectral)
        both_a, both_b = torch.cat((A, A)), torch.cat((B, B))
        both_spectral = torch.cat((spectral, spectral))
        starts = torch.cat((theta0, opposite_start(theta0)))
        with torch.set_grad_enabled(self.train_flow and torch.is_grad_enabled()):
            flow = self.single(both_a, both_b, starts, both_spectral)
        # The coset stage starts from the flow's matrix as a fixed input. The projection
        # onto the coset has no derivative through the sign of a one-by-one block, which for
        # a graph with distinct eigenvalues is every block, so the flow learns from its own
        # objective, as in the spectral two-start learned flow.
        flow_input = flow.detach()
        colors = self.color_masks(A, B, cospectral)
        result = self.coset(both_a, both_b, flow_input, both_spectral,
                            tuple(torch.cat((value, value)) for value in frames),
                            torch.cat((colors, colors)), return_path=self.training)
        refined, path = result if self.training else (result, None)
        scores, opposite = refined.split(count)
        flow_scores, flow_opposite = flow.split(count)
        output = {"scores": scores, "opposite_scores": opposite,
                  "flow_scores": flow_scores, "flow_opposite_scores": flow_opposite}
        if path is not None:
            output["coset_path"], output["opposite_coset_path"] = path.split(count)
        output.update(self.extra_outputs(A, B, spectral, frames, colors))
        return {key: value[0] for key, value in output.items()} if unbatched else output

    def matched_indices(self, case, output):
        """Indices of the first matrix whose `anchor_guess_match` verifies.

        Args:
            case: The pair, with its binary adjacency matrices A_raw and B_raw.
            output: The model's output for this pair, as NumPy arrays.

        Returns:
            (indices, verified): vertex i of A maps to vertex indices[i] of B. When no
            matrix verifies, the color-constrained rounding of the first finite one and
            False; (None, False) when none is finite.
        """
        fallback = None
        keys = _DECODED_OUTPUTS if self.decode_flow_matrices else _DECODED_OUTPUTS[:2]
        for key in keys:
            scores = output[key]
            if not np.isfinite(scores).all():
                continue
            indices, verified = anchor_guess_match(case["A_raw"], case["B_raw"], scores,
                                                   guesses=self.anchor_guesses)
            if verified:
                return indices, True
            fallback = indices if fallback is None else fallback
        return fallback, False

    def decode(self, case, output):
        """Permutation of one pair: the first matrix whose `anchor_guess_match` verifies.

        The coset matrices of both starts are tried first. With `decode_flow_matrices` the
        flow's follow, so the model solves every pair its flow stage alone solves.

        Args:
            case: The pair, with its binary adjacency matrices A_raw and B_raw.
            output: The model's output for this pair, as NumPy arrays.

        Returns:
            A permutation matrix. When no matrix verifies, the color-constrained rounding
            of the first finite one; None when none is finite.
        """
        indices, _ = self.matched_indices(case, output)
        return None if indices is None else permutation_matrix(indices)


def permutation_deficit(theta):
    """How far each orthogonal matrix is from a permutation matrix, in [0, 1].

    The fourth powers of the positive entries of an orthogonal matrix sum to at most n,
    and to n only for a permutation matrix. Inside the coset S(A, B) a permutation matrix
    is an isomorphism, so there this is zero exactly at the correct answers, for a
    symmetric graph at every one of them.

    Args:
        theta: Orthogonal matrices, [..., n, n].

    Returns:
        1 - sum(relu(theta)^4) / n for each matrix.
    """
    return 1 - theta.relu().pow(4).sum(dim=(-2, -1)) / theta.shape[-1]


def _assignment_terms(scores, batch, temperature):
    """Supervision, reconstruction and entropy of the Sinkhorn assignment of each pair.

    The terms of the reference score objective before the mean over the batch, for
    matrices that any start may have produced.

    Args:
        scores: Correspondence scores, [batch, n, n].
        batch: Training batch with A, B, P and unique.
        temperature: Sinkhorn temperature.

    Returns:
        Three [batch] tensors: the cross-entropy with the planted permutation, zero for a
        graph with several correct permutations; half the squared reconstruction error of
        A, relative to the squared norm of B; and the entropy of the assignment relative to
        its largest value.
    """
    A, B, P = batch["A"], batch["B"], batch["P"]
    n = A.shape[-1]
    unique = batch["unique"].reshape(-1).to(dtype=A.dtype, device=A.device)
    denominator = B.square().sum(dim=(-2, -1)).clamp_min(torch.finfo(B.dtype).eps)
    log_assignment = log_sinkhorn(scores, temperature)
    assignment = log_assignment.exp()
    residual = A - (assignment @ B) @ assignment.transpose(-2, -1)
    supervision = unique * -(P * log_assignment).sum(dim=(-2, -1)) / n
    reconstruction = .5 * residual.square().sum(dim=(-2, -1)) / denominator
    entropy = -(assignment * log_assignment).sum(dim=(-2, -1)) / (n * math.log(n))
    return supervision, reconstruction, entropy


def make_coset_flow_loss(model, deficit_weight=1.0):
    """Training objective of `CosetProjectedFlow`.

    The flow stage keeps the objective it has in the spectral two-start learned flow
    (`two_start_loss` on its final matrices), left out when the model's flow is frozen.
    The coset stage adds, for the final matrix of each start, the supervision,
    reconstruction and 0.05 times the entropy of its Sinkhorn assignment, and
    `deficit_weight` times the permutation deficit along its path, later steps weighted in
    proportion to the square of their index.

    Both starts are supervised: a projection onto the coset can change the determinant, so
    unlike a Cayley flow either start can reach the planted permutation. The deficit needs
    no label and is zero at every correct permutation of a symmetric graph, which the
    supervision cannot use.

    Evaluation outputs, which carry no path, are measured on their final matrices.

    Args:
        model: The `CosetProjectedFlow` being trained.
        deficit_weight: Weight of the permutation deficit.
    """
    def coset_flow_loss(output, batch, temperature):
        terms = [_assignment_terms(output[key], batch, temperature)
                 for key in ("scores", "opposite_scores")]
        supervision, reconstruction, entropy = (
            torch.stack(values).mean() for values in zip(*terms))
        if "coset_path" in output:
            paths = torch.cat((output["coset_path"], output["opposite_coset_path"]))
            weights = torch.arange(1, paths.shape[1] + 1, dtype=paths.dtype,
                                   device=paths.device).square()
            deficit = (permutation_deficit(paths) * (weights / weights.sum())).sum(dim=1).mean()
        else:
            deficit = torch.stack([permutation_deficit(output[key])
                                   for key in ("scores", "opposite_scores")]).mean()
        loss = supervision + reconstruction + 0.05 * entropy + deficit_weight * deficit
        metrics = {"coset_supervision": supervision.detach(),
                   "coset_reconstruction": reconstruction.detach(),
                   "coset_entropy": entropy.detach(), "coset_deficit": deficit.detach()}
        if model.train_flow:
            flow_loss, flow_metrics = two_start_loss(
                {"scores": output["flow_scores"],
                 "opposite_scores": output["flow_opposite_scores"]}, batch, temperature)
            loss = loss + flow_loss
            metrics["flow_loss"] = flow_metrics["loss"]
        metrics["loss"] = loss.detach()
        return loss, metrics

    coset_flow_loss.requires_path = False
    return coset_flow_loss


# The flow settings of the spectral two-start learned flow, so its trained weights load
# into the flow stage, and the training settings of every reference model.
COSET_PROJECTED_FLOW = ReferenceModel(
    partial(CosetProjectedFlow, steps=45, step_size=0.5, width=32, depth=3, anchor_guesses=4,
            coset_steps=12, coset_width=32, coset_depth=3),
    make_coset_flow_loss, REFERENCE_TRAINING_SETTINGS, flow=True)
