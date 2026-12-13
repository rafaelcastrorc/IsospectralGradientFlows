"""Checks of the proximal coset flow that run on a CPU in a few seconds."""
import unittest

import networkx as nx
import numpy as np
import torch

from graph_matching.data.pairs import make_case

from graph_matching.models.coset_projected_flow import CosetProjectedFlow, spectral_frames
from graph_matching.models.proximal_coset_flow import (
    ProximalCosetFlow, cauchy_kernel, eigenvalue_gaps, make_proximal_flow_loss, proximal_step,
    swap_edges,
)


def _record(graph, name):
    """A dataset record of one graph, in the form `make_case` reads."""
    raw = nx.to_numpy_array(graph, dtype=np.float32)
    radius = float(np.abs(np.linalg.eigvalsh(raw)).max())
    return dict(n=len(raw), raw=raw, adj=raw / radius, unique=True, family="test", name=name,
                graph_id=name)


def _batch(records, seed=0):
    """Cases of the records and their stacked tensors, as a training batch holds them."""
    rng = np.random.default_rng(seed)
    cases = [make_case(record, rng) for record in records]
    batch = {key: torch.as_tensor(np.stack([case[key] for case in cases]).astype(np.float32))
             for key in ("A", "B", "T0", "P", "unique")}
    return cases, batch


def _noisy(batch, seed=1):
    """The batch's B with one edge swapped in every graph."""
    generator = np.random.default_rng(seed)
    graphs = [swap_edges(graph, ("1 swap",), generator) for graph in batch["B"].double().numpy()]
    return torch.as_tensor(np.stack(graphs), dtype=torch.float32)


RANDOM_20 = _record(nx.gnp_random_graph(20, 0.4, seed=5), "random_20")
PETERSEN = _record(nx.petersen_graph(), "petersen")


class ProximalCosetFlowTests(unittest.TestCase):
    def test_swap_keeps_the_edge_count_and_the_normalization(self):
        B = RANDOM_20["adj"].astype(np.float64)
        noisy = swap_edges(B, ("5%",), np.random.default_rng(2))
        edges = np.count_nonzero(B) // 2
        assert np.count_nonzero(noisy) // 2 == edges
        assert np.array_equal(noisy, noisy.T)
        # Five percent of the edges, rounded: each swap removes one edge and adds one.
        assert np.count_nonzero((noisy != 0) != (B != 0)) // 2 == 2 * max(1, round(0.05 * edges))
        assert np.isclose(np.abs(np.linalg.eigvalsh(noisy)).max(), 1.0)

    def test_gaps_vanish_exactly_on_the_blocks_of_an_isomorphic_pair(self):
        _, batch = _batch([PETERSEN], seed=3)
        A, B = batch["A"].double(), batch["B"].double()
        U, V, same_block, cospectral = spectral_frames(A, B)
        gaps = eigenvalue_gaps(A, B, U, V)
        assert cospectral.all()
        assert ((gaps < 1e-20) == same_block.bool()).all()

    def test_proximal_step_solves_its_minimization(self):
        _, batch = _batch([RANDOM_20], seed=8)
        A, B = batch["A"].double(), _noisy(batch).double()
        U, V, _, cospectral = spectral_frames(A, B)
        assert not cospectral.any()
        M = torch.randn(1, 20, 20, dtype=torch.float64, generator=torch.Generator().manual_seed(0))
        eta = 0.3
        X = proximal_step(M, U, V, cauchy_kernel(eigenvalue_gaps(A, B, U, V), eta))
        # Half the gradient of |A X - X B|^2 + eta^2 |X - M|^2, for symmetric A and B.
        residual = A @ X - X @ B
        gradient = A @ residual - residual @ B + eta**2 * (X - M)
        assert gradient.abs().max() < 1e-10

    def test_wide_proximal_step_of_ones_is_the_grampa_similarity(self):
        _, batch = _batch([RANDOM_20], seed=9)
        A, B = batch["A"].double(), _noisy(batch).double()
        U, V, _, _ = spectral_frames(A, B)
        eta = 0.2
        ones = torch.ones(1, 20, 20, dtype=torch.float64)
        X = proximal_step(ones, U, V, cauchy_kernel(eigenvalue_gaps(A, B, U, V), eta))
        values_a, vectors_a = torch.linalg.eigh(A[0])
        values_b, vectors_b = torch.linalg.eigh(B[0])
        # GRAMPA: sum over eigenpairs of u_i u_i^T J v_j v_j^T / ((lambda_i - mu_j)^2 + eta^2).
        weights = 1 / ((values_a[:, None] - values_b[None, :]) ** 2 + eta**2)
        grampa = vectors_a @ (weights * (vectors_a.T @ ones[0] @ vectors_b)) @ vectors_b.T
        assert torch.allclose(X[0], eta**2 * grampa, atol=1e-10)

    def test_isomorphic_pairs_get_the_coset_projected_flow(self):
        _, batch = _batch([RANDOM_20, RANDOM_20, RANDOM_20], seed=4)
        reference = CosetProjectedFlow(seed=0, steps=5, coset_steps=3).eval()
        model = ProximalCosetFlow(seed=0, steps=5, coset_steps=3).eval()
        model.load_coset_flow_weights(reference.state_dict())
        with torch.no_grad():
            expected = reference(batch["A"], batch["B"], batch["T0"])
            output = model(batch["A"], batch["B"], batch["T0"])
        for key, value in expected.items():
            assert torch.equal(output[key], value)

    def test_flow_stage_loads_the_two_start_weights(self):
        from graph_matching.models.spectral_two_start_flow import SpectralTwoStartFlow
        trained = SpectralTwoStartFlow(steps=5, step_size=0.5, seed=3, width=32, depth=3,
                                       anchor_guesses=4)
        model = ProximalCosetFlow(seed=0, steps=5, coset_steps=3, stochastic_steps=3)
        model.load_flow_weights(trained.state_dict())
        for key, value in trained.state_dict().items():
            assert torch.equal(model.state_dict()[key], value)

    def test_noisy_pairs_go_through_the_second_stage(self):
        _, batch = _batch([RANDOM_20, RANDOM_20], seed=5)
        noisy = _noisy(batch)
        model = ProximalCosetFlow(seed=0, steps=5, coset_steps=3).eval()
        with torch.no_grad():
            output = model(batch["A"], noisy, batch["T0"])
        Q = output["scores"]
        assert torch.isfinite(Q).all()
        assert not torch.allclose(Q, output["flow_scores"], atol=1e-3)
        assert torch.allclose(Q @ Q.transpose(-2, -1), torch.eye(20).expand_as(Q), atol=1e-4)
        # The stage's matrix nearly intertwines A and the noisy B, far more than the flow's.
        def residual(matrix):
            return (batch["A"] @ matrix - matrix @ noisy).square().sum(dim=(-2, -1))
        assert (residual(Q) < residual(output["flow_scores"])).all()
        for key in ("stochastic_scores", "stochastic_spectral_scores"):
            X = output[key]
            assert (X >= 0).all()
            # Sinkhorn ends on a column normalization, so the columns sum to 1 exactly and the
            # rows to within what its 30 iterations leave at a temperature of 0.05.
            assert torch.allclose(X.sum(dim=-2), torch.ones(2, 20), atol=1e-4)
            assert torch.allclose(X.sum(dim=-1), torch.ones(2, 20), atol=0.05)

    def test_decoder_returns_a_permutation_for_a_noisy_pair(self):
        cases, batch = _batch([RANDOM_20], seed=6)
        noisy = _noisy(batch)
        case = dict(cases[0], B=noisy[0].numpy(), B_raw=(noisy[0].numpy() != 0).astype(np.float32))
        model = ProximalCosetFlow(seed=0, steps=5, coset_steps=3).eval()
        with torch.no_grad():
            output = model(batch["A"], noisy, batch["T0"])
        P = model.decode(case, {key: value[0].numpy() for key, value in output.items()})
        assert P.shape == (20, 20)
        assert np.array_equal(P.sum(axis=0), np.ones(20)) and np.array_equal(P.sum(axis=1), np.ones(20))

    def test_decoder_keeps_the_rounding_with_the_fewest_mismatches(self):
        cases, batch = _batch([RANDOM_20], seed=10)
        noisy = _noisy(batch)
        case = dict(cases[0], B=noisy[0].numpy(), B_raw=(noisy[0].numpy() != 0).astype(np.float32))
        planted = cases[0]["P"].astype(np.float32)
        wrong = np.roll(np.eye(20, dtype=np.float32), 1, axis=1)
        model = ProximalCosetFlow(seed=0, steps=5, coset_steps=3, stochastic_steps=3).eval()
        output = {key: wrong for key in ("scores", "opposite_scores", "flow_scores",
                                         "flow_opposite_scores", "stochastic_scores")}
        # One swap leaves the planted permutation with two mismatched vertex pairs, fewer than
        # a cyclic shift of a random graph has.
        output["stochastic_spectral_scores"] = planted
        assert np.array_equal(model.decode(case, output), planted)

    def test_training_noise_reaches_both_tracks(self):
        _, batch = _batch([RANDOM_20] * 4, seed=7)
        torch.manual_seed(0)
        model = ProximalCosetFlow(seed=0, steps=4, coset_steps=3, stochastic_steps=3,
                                  noise_probability=1.0, train_flow=False).train()
        output = model(batch["A"], batch["B"], batch["T0"])
        loss, metrics = make_proximal_flow_loss(model)(output, batch, 0.5)
        loss.backward()
        assert torch.isfinite(loss) and "stochastic_supervision" in metrics
        for stage in (model.coset, model.stochastic):
            gradient = stage.log_bandwidth.grad
            assert torch.isfinite(gradient).all() and gradient.abs().sum() > 0
        assert model.stochastic.log_temperature.grad.abs().sum() > 0
        assert all(parameter.grad is None for parameter in model.single.parameters())
        # Without noise every pair has equal spectra, takes the exact projection, and leaves
        # the bandwidths without a gradient signal.
        model.zero_grad()
        model.noise_probability = 0.0
        output = model(batch["A"], batch["B"], batch["T0"])
        make_proximal_flow_loss(model)(output, batch, 0.5)[0].backward()
        for stage in (model.coset, model.stochastic):
            assert stage.log_bandwidth.grad.abs().sum() == 0
