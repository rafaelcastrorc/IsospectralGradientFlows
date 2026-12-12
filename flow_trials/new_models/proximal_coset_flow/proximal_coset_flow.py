"""Proximal coset flow: the coset-projected flow for pairs whose spectra differ.

The coset-projected flow moves inside S(A, B), the orthogonal matrices with A Q = Q B.
After a few edge swaps the spectra of A and B differ, that set is empty, the coset stage
is skipped, and the flow stage reads spectral scores that are zero for such a pair. Both
learned flows of the repository drop to about 0% correct at one swap for this reason.

This model replaces "A Q = Q B exactly" by "A Q - Q B small". For any matrix M,

    prox_eta(M) = argmin_X |A X - X B|^2 + eta^2 |X - M|^2
                = U [ K * (U^T M V) ] V^T,   K_ij = eta^2 / ((lambda_i - mu_j)^2 + eta^2),

with A = U diag(lambda) U^T and B = V diag(mu) V^T. It is one implicit Euler step, of
size 1 / eta^2 and started at M, of the gradient flow of the commutator energy
|A X - X B|^2, the energy that the isospectral flows descend on the orthogonal group. The
kernel K keeps the part of M that nearly intertwines A and B. With equal spectra and
eta -> 0 it keeps exactly the blocks of equal eigenvalues, and the orthogonal polar
factor of the result is the coset projection. prox_eta of the all-ones matrix is the
GRAMPA similarity of Fan, Mao, Wu and Xu up to scale.

The second stage runs two tracks, each a proximal step followed by a normalization:

    orthogonal         Q <- polar( prox_eta_k( M_k(Q) ) ), from the flow's two matrices;
    doubly stochastic  X <- Sinkhorn( prox_eta_k( M_k(X) ) / tau_k ), from the all-ones
                       matrix and from the spectral scores.

M_k is the proposal of the coset-projected flow (inertia, sharpening, correction network),
and every step has a learned bandwidth eta_k that starts wide and ends narrow. The
orthogonal track keeps the eigenvalue structure and is the stronger one on regular
graphs; the doubly stochastic track started from the all-ones matrix is the stronger one
on irregular graphs at 5% noise and above.

A pair with equal spectra takes the exact coset projection at every orthogonal step, and
its verified answers are decoded as in `CosetProjectedFlow`.

Three more changes carry a pair through noise.

1. The flow stage reads the ungated `spectral_scores` when the spectra differ, in place
   of the zeros of `isospectral_scores`.
2. The color mask is dropped for such a pair: refined colors of a noisy graph say nothing
   about the clean one.
3. In training mode the model swaps edges of B in part of each batch, at the benchmark's
   noise levels, so the objective sees noisy pairs with their planted permutation. The
   trainer samples isomorphic pairs only.

The decoder first tries the matrices as the coset-projected flow does. When none
verifies, which is every noisy pair, it rounds each matrix of both tracks with Hungarian
and keeps the permutation with the fewest mismatched vertex pairs between A and B.

A checkpoint of `CosetProjectedFlow` holds every weight of this model except the
bandwidths and the doubly stochastic track; `load_coset_flow_weights` loads one.
"""
from functools import partial
import math

import numpy as np
import torch
from torch import nn

from graph_matching.benchmarks.methods import REFERENCE_TRAINING_SETTINGS, ReferenceModel
from graph_matching.benchmarks.noise_benchmark import edge_swap_count
from graph_matching.data.permutations import best_assignment, permutation_matrix
from graph_matching.solvers.spectral import isospectral_scores
from graph_matching.models.flow_prior import flow_prior as spectral_scores
from graph_matching.training.losses import log_sinkhorn

from coset_projected_flow import (
    CosetProjectedFlow, CosetStage, _assignment_terms, joint_color_masks,
    make_coset_flow_loss, polar_factor,
)

# Keys of the doubly stochastic track's matrices in the model output: started from the
# all-ones matrix, and from the spectral scores.
_STOCHASTIC_OUTPUTS = ("stochastic_scores", "stochastic_spectral_scores")
# Keys that `decode` rounds when nothing verifies; the first of equally good ones wins.
_ORTHOGONAL_OUTPUTS = ("scores", "opposite_scores")
_FLOW_OUTPUTS = ("flow_scores", "flow_opposite_scores")
# Noise levels of the benchmark that training draws from (`edge_swap_count`).
TRAINING_NOISE_LEVELS = ("1 swap", "2%", "5%", "10%")


def eigenvalue_gaps(A, B, U, V):
    """Squared differences (lambda_i - mu_j)^2 between the eigenvalues of A and of B.

    Args:
        A: Normalized adjacency matrices, [batch, n, n].
        B: Normalized adjacency matrices of the second graphs, [batch, n, n].
        U: Eigenvectors of A as columns, [batch, n, n].
        V: Eigenvectors of B as columns, [batch, n, n].

    Returns:
        [batch, n, n]; entry (i, j) pairs eigenvector i of A with eigenvector j of B.
    """
    # diag(U^T A U): each eigenvalue is its eigenvector's Rayleigh quotient.
    values_a = (U * (A @ U)).sum(dim=-2)
    values_b = (V * (B @ V)).sum(dim=-2)
    return (values_a[:, :, None] - values_b[:, None, :]).square()


def swap_edges(B, levels, generator):
    """A noisy copy of one normalized graph: edges removed and as many nonedges added.

    The construction of `graph_matching.benchmarks.noise_benchmark.make_noisy_cases`: a
    level is drawn from `levels`, that many edges are removed and nonedges added, and the
    result is divided by its spectral radius.

    Args:
        B: Normalized adjacency matrix as a NumPy array, [n, n]; a nonzero entry is an edge.
        levels: Noise levels to draw from, as accepted by `edge_swap_count`.
        generator: NumPy random generator.

    Returns:
        The noisy normalized adjacency matrix as float64, or B unchanged when the graph
        has no nonedge to add or the swaps leave no edge.
    """
    raw = (B != 0).astype(np.float64)
    rows, columns = np.triu_indices(len(raw), 1)
    present = raw[rows, columns] == 1
    edges, nonedges = np.flatnonzero(present), np.flatnonzero(~present)
    if len(edges) == 0 or len(nonedges) == 0:
        return B
    swaps = edge_swap_count(levels[int(generator.integers(len(levels)))], len(edges))
    removed = generator.choice(edges, size=min(swaps, len(edges)), replace=False)
    added = generator.choice(nonedges, size=min(swaps, len(nonedges)), replace=False)
    raw[rows[removed], columns[removed]] = raw[columns[removed], rows[removed]] = 0
    raw[rows[added], columns[added]] = raw[columns[added], rows[added]] = 1
    radius = float(np.abs(np.linalg.eigvalsh(raw)).max())
    return B if radius == 0 else raw / radius


def cauchy_kernel(gaps, bandwidth):
    """K = eta^2 / (gaps + eta^2), the weight the proximal step gives each eigenvector pair.

    Args:
        gaps: Squared eigenvalue differences from `eigenvalue_gaps`, [batch, n, n].
        bandwidth: eta, on the scale of the eigenvalues; a positive scalar tensor or float.
    """
    squared = bandwidth * bandwidth
    return squared / (gaps + squared)


def proximal_step(M, U, V, kernel):
    """argmin_X |A X - X B|^2 + eta^2 |X - M|^2 for the kernel of that eta.

    In the eigenvector bases the objective separates over the entries of C = U^T X V:
    entry (i, j) pays (lambda_i - mu_j)^2 C_ij^2 + eta^2 (C_ij - (U^T M V)_ij)^2, whose
    minimizer is the kernel entry times (U^T M V)_ij.

    Args:
        M: Matrices to step from, [batch, n, n].
        U: Eigenvectors of A as columns, [batch, n, n].
        V: Eigenvectors of B as columns, [batch, n, n].
        kernel: `cauchy_kernel` of the pair, or the indicator of equal eigenvalues for its
            limit eta -> 0, [batch, n, n].
    """
    return U @ ((U.transpose(-2, -1) @ M @ V) * kernel) @ V.transpose(-2, -1)


def _bandwidth_schedule(start, end, count):
    """Logarithms of `count` bandwidths on a geometric schedule from `start` to `end`."""
    if not 0 < end <= start:
        raise ValueError("Use 0 < bandwidth_end <= bandwidth_start.")
    return torch.linspace(math.log(start), math.log(end), count)


class ProximalStage(CosetStage):
    """`CosetStage` whose projection is the polar factor of the proximal step.

    Attributes:
        log_bandwidth: Logarithm of eta for the starting projection and for each step,
            `steps + 1` values, starting on a geometric schedule from `bandwidth_start`
            to `bandwidth_end`. Eigenvalues are those of graphs normalized by their
            spectral radius, so they lie in [-1, 1] and eta is on that scale.
    """

    def __init__(self, *, bandwidth_start=0.2, bandwidth_end=0.02, **options):
        """Build the stage.

        Args:
            bandwidth_start: eta of the starting projection.
            bandwidth_end: eta of the last step.
            **options: Keyword arguments of `CosetStage`.
        """
        super().__init__(**options)
        self.log_bandwidth = nn.Parameter(
            _bandwidth_schedule(bandwidth_start, bandwidth_end, self.steps + 1))

    def forward(self, A, B, theta, spectral, frames, colors, return_path=False):
        """Matrices after the stage, started from the projection of theta.

        Args:
            A: Normalized adjacency matrices, [batch, n, n].
            B: Normalized adjacency matrices of the second graphs, [batch, n, n].
            theta: Orthogonal matrices to start from, [batch, n, n]: the flow's final ones.
            spectral: Spectral scores of each pair, [batch, n, n].
            frames: (U, V, same_block, cospectral) from `spectral_frames`.
            colors: Vertex pairs the stage may use, [batch, n, n]; all ones for a pair
                whose spectra differ.
            return_path: Also return the matrix after every step.

        Returns:
            The final matrices, [batch, n, n]; with `return_path`, also the matrices after
            the starting projection and after each step, [batch, steps + 1, n, n].
        """
        U, V, same_block, cospectral = frames
        exact = cospectral[:, None, None]
        gaps = eigenvalue_gaps(A, B, U, V)
        # The polar factor of a pair with equal spectra is block diagonal; a noisy pair's
        # is a full matrix.
        support = torch.where(exact, same_block, torch.ones_like(same_block))

        def project(M, step):
            # Equal spectra keep the exact blocks at every bandwidth, so those pairs stay
            # in their coset and the model agrees with the coset-projected flow on them.
            kernel = torch.where(exact, same_block,
                                 cauchy_kernel(gaps, self.log_bandwidth[step].exp()))
            C = (U.transpose(-2, -1) @ M @ V) * kernel
            return U @ polar_factor(C, support) @ V.transpose(-2, -1)

        current = project(colors * theta, 0)
        path = [current]
        for step in range(self.steps):
            proposal = colors * self.proposal(A, B, current, step, spectral, colors)
            current = project(proposal, step + 1)
            path.append(current)
        if return_path:
            return current, torch.stack(path, dim=1)
        return current


class StochasticStage(CosetStage):
    """Doubly stochastic track: each step is a proximal step and a Sinkhorn normalization.

    The proposal is that of `CosetStage` with no inertia at the start. The proximal step's
    matrix is divided by its largest absolute entry and by a temperature, and Sinkhorn
    turns it into a doubly stochastic matrix.

    Attributes:
        log_bandwidth: Logarithm of eta for the starting step and for each later step,
            `steps + 1` values, as in `ProximalStage`.
        log_temperature: Logarithm of the Sinkhorn temperature of the same steps.
    """

    def __init__(self, *, bandwidth_start=0.2, bandwidth_end=0.02, temperature=0.05,
                 sinkhorn_iterations=30, **options):
        """Build the stage.

        Args:
            bandwidth_start: eta of the starting step.
            bandwidth_end: eta of the last step.
            temperature: Starting Sinkhorn temperature of every step, for a matrix whose
                largest absolute entry is 1.
            sinkhorn_iterations: Row and column normalizations per step.
            **options: Keyword arguments of `CosetStage`; `inertia` defaults to 0 and
                `power` to 2 here.
        """
        options.setdefault("inertia", 0.0)
        options.setdefault("power", 2.0)
        super().__init__(**options)
        if not temperature > 0:
            raise ValueError("temperature must be positive.")
        self.sinkhorn_iterations = int(sinkhorn_iterations)
        self.log_bandwidth = nn.Parameter(
            _bandwidth_schedule(bandwidth_start, bandwidth_end, self.steps + 1))
        self.log_temperature = nn.Parameter(
            torch.full((self.steps + 1,), math.log(temperature), dtype=torch.float32))

    def forward(self, A, B, start, spectral, frames, colors):
        """Doubly stochastic matrices after the stage, [batch, n, n].

        Args:
            A: Normalized adjacency matrices, [batch, n, n].
            B: Normalized adjacency matrices of the second graphs, [batch, n, n].
            start: Matrices whose proximal step starts the track, [batch, n, n].
            spectral: Spectral scores of each pair, [batch, n, n].
            frames: (U, V, same_block, cospectral) from `spectral_frames`.
            colors: Vertex pairs the stage may use, [batch, n, n]; all ones for a pair
                whose spectra differ.
        """
        U, V, same_block, cospectral = frames
        exact = cospectral[:, None, None]
        gaps = eigenvalue_gaps(A, B, U, V)
        tiny = torch.finfo(A.dtype).tiny

        def project(M, step):
            kernel = torch.where(exact, same_block,
                                 cauchy_kernel(gaps, self.log_bandwidth[step].exp()))
            filtered = proximal_step(M, U, V, kernel)
            # Dividing by the largest entry gives the temperature one meaning at every
            # size and bandwidth: the logit gap between the best entry and a zero entry.
            peak = filtered.abs().amax(dim=(-2, -1), keepdim=True).clamp_min(tiny)
            logits = filtered / (peak * self.log_temperature[step].exp())
            return log_sinkhorn(logits, 1.0, self.sinkhorn_iterations).exp()

        current = project(colors * start, 0)
        for step in range(self.steps):
            proposal = colors * self.proposal(A, B, current, step, spectral, colors)
            current = project(proposal, step + 1)
        return current


class ProximalCosetFlow(CosetProjectedFlow):
    """`CosetProjectedFlow` that also moves a pair whose spectra differ.

    The outputs are those of `CosetProjectedFlow` and the two matrices of the doubly
    stochastic track, `stochastic_scores` and `stochastic_spectral_scores`. In training
    mode the matrices are computed from a batch in which some graphs B carry swapped
    edges; the objective still receives the clean batch and its planted permutations.
    """

    recovery_label = "two_starts_proximal_tracks_anchor_guesses_fewest_mismatches"

    def __init__(self, *, bandwidth_start=0.2, bandwidth_end=0.02, noise_probability=0.5,
                 noise_levels=TRAINING_NOISE_LEVELS, stochastic_steps=12, stochastic_width=32,
                 stochastic_depth=3, stochastic_temperature=0.05, **flow_options):
        """Build the model.

        Args:
            bandwidth_start: eta of the starting step of both tracks.
            bandwidth_end: eta of their last step.
            noise_probability: Share of each training batch whose B gets swapped edges.
                0 trains on isomorphic pairs only.
            noise_levels: Noise levels the training swaps are drawn from.
            stochastic_steps: Steps of the doubly stochastic track.
            stochastic_width: Channels of each hidden layer of its correction network.
            stochastic_depth: Number of its hidden layers.
            stochastic_temperature: Starting Sinkhorn temperature of its steps.
            **flow_options: Keyword arguments of `CosetProjectedFlow`.
        """
        # `build_stage` runs inside the parent's constructor, before attributes of a
        # module can be assigned in the usual way.
        object.__setattr__(self, "_bandwidths", (float(bandwidth_start), float(bandwidth_end)))
        super().__init__(**flow_options)
        if not 0 <= noise_probability <= 1:
            raise ValueError("noise_probability must lie in [0, 1].")
        self.noise_probability = float(noise_probability)
        self.noise_levels = tuple(noise_levels)
        self.stochastic = StochasticStage(
            steps=stochastic_steps, seed=2 * int(flow_options.get("seed", 0)) + 2,
            width=stochastic_width, depth=stochastic_depth,
            bandwidth_start=bandwidth_start, bandwidth_end=bandwidth_end,
            temperature=stochastic_temperature, use_color_mask=self.coset.use_color_mask)

    def build_stage(self, **options):
        start, end = self._bandwidths
        return ProximalStage(bandwidth_start=start, bandwidth_end=end, **options)

    def load_coset_flow_weights(self, state):
        """Load the weights of a trained `CosetProjectedFlow`; the bandwidths keep their start.

        Args:
            state: State dict of a `CosetProjectedFlow` with the same settings.
        """
        missing, unexpected = self.load_state_dict(state, strict=False)
        absent = [key for key in missing
                  if key != "coset.log_bandwidth" and not key.startswith("stochastic.")]
        if unexpected or absent:
            raise ValueError(f"The weights do not fit: unexpected {sorted(unexpected)}, "
                             f"missing {sorted(absent)}.")

    def spectral_inputs(self, A, B, cospectral):
        """`isospectral_scores`, with the ungated `spectral_scores` where spectra differ.

        Pairs with equal spectra keep the scores the trained flow was selected with.
        """
        scores = isospectral_scores(A, B)
        noisy = ~cospectral
        if noisy.any():
            scores = scores.clone()
            scores[noisy] = spectral_scores(A[noisy], B[noisy])
        return scores

    def color_masks(self, A, B, cospectral):
        """The color mask for pairs with equal spectra, all ones for the others."""
        ones = torch.ones_like(A)
        if not self.coset.use_color_mask:
            return ones
        return torch.where(cospectral[:, None, None], joint_color_masks(A, B), ones)

    def extra_outputs(self, A, B, spectral, frames, colors):
        """The doubly stochastic track from the all-ones matrix and from the spectral scores."""
        starts = torch.cat((torch.ones_like(spectral), spectral))
        both = self.stochastic(
            torch.cat((A, A)), torch.cat((B, B)), starts, torch.cat((spectral, spectral)),
            tuple(torch.cat((value, value)) for value in frames), torch.cat((colors, colors)))
        return dict(zip(_STOCHASTIC_OUTPUTS, both.split(len(A))))

    def _with_training_noise(self, B):
        """B with edges swapped in a random `noise_probability` share of the batch."""
        chosen = torch.rand(len(B)) < self.noise_probability
        if not chosen.any():
            return B
        # Both draws come from PyTorch's global generator, so a run that seeds it repeats
        # its noise.
        generator = np.random.default_rng(int(torch.randint(0, 2**31 - 1, (1,))))
        graphs = B.detach().cpu().double().numpy()
        for index in torch.nonzero(chosen).flatten().tolist():
            graphs[index] = swap_edges(graphs[index], self.noise_levels, generator)
        return torch.as_tensor(graphs).to(B.device, B.dtype)

    def forward(self, A, B, theta0):
        if self.training and self.noise_probability > 0 and torch.as_tensor(B).ndim == 3:
            B = self._with_training_noise(torch.as_tensor(B))
        return super().forward(A, B, theta0)

    def decode(self, case, output):
        """Permutation of one pair: a verified one, else the rounding with fewest mismatches.

        Args:
            case: The pair, with its binary adjacency matrices A_raw and B_raw.
            output: The model's output for this pair, as NumPy arrays.

        Returns:
            A permutation matrix: the first that verifies as an isomorphism of A_raw and
            B_raw; when none does, the Hungarian rounding, over the finite matrices of
            both tracks, that leaves the fewest vertex pairs adjacent in one graph and not in
            the other. None when no matrix is finite.
        """
        indices, verified = self.matched_indices(case, output)
        if verified:
            return permutation_matrix(indices)
        A, B = case["A_raw"], case["B_raw"]
        best, fewest = None, None
        keys = _ORTHOGONAL_OUTPUTS + (_FLOW_OUTPUTS if self.decode_flow_matrices else ())
        for key in keys + _STOCHASTIC_OUTPUTS:
            scores = output[key]
            if not np.isfinite(scores).all():
                continue
            # No color classes here: a noisy graph's colors do not constrain the answer.
            rounded = best_assignment(scores)
            mismatches = int(np.count_nonzero(A != B[np.ix_(rounded, rounded)]))
            if fewest is None or mismatches < fewest:
                best, fewest = rounded, mismatches
        return None if best is None else permutation_matrix(best)


def make_proximal_flow_loss(model, deficit_weight=1.0):
    """Training objective of `ProximalCosetFlow`.

    `make_coset_flow_loss` for the flow stage and the orthogonal track, and for each
    matrix of the doubly stochastic track the supervision, reconstruction and 0.05 times
    the entropy of its Sinkhorn assignment. Every term compares with the clean batch: a
    pair whose B the model noised is still asked for the planted permutation of the clean
    graph, which is what the noise benchmark counts as correct.

    Args:
        model: The `ProximalCosetFlow` being trained.
        deficit_weight: Weight of the orthogonal track's permutation deficit.
    """
    coset_flow_loss = make_coset_flow_loss(model, deficit_weight=deficit_weight)

    def proximal_flow_loss(output, batch, temperature):
        loss, metrics = coset_flow_loss(output, batch, temperature)
        terms = [_assignment_terms(output[key], batch, temperature)
                 for key in _STOCHASTIC_OUTPUTS]
        supervision, reconstruction, entropy = (
            torch.stack(values).mean() for values in zip(*terms))
        loss = loss + supervision + reconstruction + 0.05 * entropy
        metrics.update(stochastic_supervision=supervision.detach(),
                       stochastic_reconstruction=reconstruction.detach(),
                       stochastic_entropy=entropy.detach(), loss=loss.detach())
        return loss, metrics

    proximal_flow_loss.requires_path = False
    return proximal_flow_loss


# The settings of `COSET_PROJECTED_FLOW`, whose checkpoints load into this model.
PROXIMAL_COSET_FLOW = ReferenceModel(
    partial(ProximalCosetFlow, steps=45, step_size=0.5, width=32, depth=3, anchor_guesses=4,
            coset_steps=12, coset_width=32, coset_depth=3),
    make_proximal_flow_loss, REFERENCE_TRAINING_SETTINGS, flow=True)
