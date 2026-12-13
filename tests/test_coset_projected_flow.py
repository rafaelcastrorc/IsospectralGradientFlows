"""Checks of the coset-projected flow that run on a CPU in a few seconds."""
import unittest

import networkx as nx
import numpy as np
import torch

from graph_matching.data.pairs import make_case
from graph_matching.models.spectral_two_start_flow import SpectralTwoStartFlow

from graph_matching.models.coset_projected_flow import (
    CosetProjectedFlow, CosetStage, coset_projection, joint_color_masks, make_coset_flow_loss,
    permutation_deficit, spectral_frames,
)


def _record(graph, name):
    """A dataset record of one graph, in the form `make_case` reads."""
    raw = nx.to_numpy_array(graph, dtype=np.float32)
    radius = float(np.abs(np.linalg.eigvalsh(raw)).max())
    return dict(n=len(raw), raw=raw, adj=raw / radius, unique=False, family="test", name=name,
                graph_id=name)


def _batch(records, seed=0):
    """Cases of the records and their stacked tensors, as a training batch holds them."""
    rng = np.random.default_rng(seed)
    cases = [make_case(record, rng) for record in records]
    batch = {key: torch.as_tensor(np.stack([case[key] for case in cases]).astype(np.float32))
             for key in ("A", "B", "T0", "P", "unique")}
    return cases, batch


# The Petersen graph has eigenvalues 3, 1 (five times) and -2 (four times); the cocktail
# party graph on 16 vertices has 14, 0 (eight times) and -2 (seven times). Both cosets are
# products of orthogonal groups, not sign patterns.
PETERSEN = _record(nx.petersen_graph(), "petersen")
COCKTAIL_PARTY = _record(nx.complete_multipartite_graph(*[2] * 8), "cocktail_party_16")
RANDOM_16 = _record(nx.gnp_random_graph(16, 0.4, seed=5), "random_16")
# Vertex transitive, so color refinement gives every vertex one color.
DODECAHEDRON = _record(nx.dodecahedral_graph(), "dodecahedron")


class CosetProjectedFlowTests(unittest.TestCase):
    def test_projection_lands_in_the_coset(self):
        for record in [PETERSEN, RANDOM_16]:
            _, batch = _batch([record, record], seed=1)
            A, B = batch["A"].double(), batch["B"].double()
            U, V, same_block, cospectral = spectral_frames(A, B)
            assert cospectral.all()
            M = torch.randn(A.shape, dtype=torch.float64, generator=torch.Generator().manual_seed(2))
            Q = coset_projection(M, U, V, same_block)
            identity = torch.eye(A.shape[-1], dtype=torch.float64)
            assert torch.allclose(Q @ Q.transpose(-2, -1), identity.expand_as(Q), atol=1e-9)
            assert torch.allclose(Q @ B @ Q.transpose(-2, -1), A, atol=1e-9)
            # Every isomorphism lies in the coset, so the projection keeps the planted one.
            P = batch["P"].double()
            assert torch.allclose(coset_projection(P, U, V, same_block), P, atol=1e-5)

    def test_projection_maximizes_the_inner_product_over_the_coset(self):
        _, batch = _batch([PETERSEN], seed=3)
        A, B = batch["A"].double(), batch["B"].double()
        U, V, same_block, _ = spectral_frames(A, B)
        generator = torch.Generator().manual_seed(4)
        M = torch.randn(A.shape, dtype=torch.float64, generator=generator)
        best = (coset_projection(M, U, V, same_block) * M).sum()
        for _ in range(50):
            other = coset_projection(torch.randn(A.shape, dtype=torch.float64, generator=generator),
                                     U, V, same_block)
            assert (other * M).sum() <= best + 1e-9

    def test_projection_gradient_matches_finite_differences(self):
        _, batch = _batch([PETERSEN], seed=5)
        A, B = batch["A"].double(), batch["B"].double()
        U, V, same_block, _ = spectral_frames(A, B)
        generator = torch.Generator().manual_seed(6)
        # Near a point of the coset every block is well conditioned, so the floor on the sums
        # of singular values stays inactive and the derivative is exact.
        inside = coset_projection(torch.randn(A.shape, dtype=torch.float64, generator=generator),
                                  U, V, same_block)
        M = (inside + 0.2 * torch.randn(A.shape, dtype=torch.float64, generator=generator)
             ).requires_grad_()
        weights = torch.randn(A.shape, dtype=torch.float64, generator=generator)

        def weighted(matrix):
            return (coset_projection(matrix, U, V, same_block) * weights).sum()

        assert torch.autograd.gradcheck(weighted, (M,), eps=1e-6, atol=1e-5, rtol=1e-4)

    def test_step_without_correction_never_lowers_the_energy(self):
        for record in [PETERSEN, COCKTAIL_PARTY, RANDOM_16]:
            _, batch = _batch([record] * 4, seed=16)
            A, B, T0 = (batch[key].double() for key in ("A", "B", "T0"))
            stage = CosetStage(steps=20, seed=1, use_color_mask=False).double()
            with torch.no_grad():
                # A zero last layer turns the correction network off, which leaves the ascent step.
                stage.network.weights[-1].zero_()
                _, path = stage(A, B, T0, torch.zeros_like(A), spectral_frames(A, B),
                                torch.ones_like(A), return_path=True)
            energy = 1 - permutation_deficit(path)
            assert (energy[:, 1:] >= energy[:, :-1] - 1e-10).all()

    def test_color_mask_keeps_the_planted_permutation(self):
        tree = _record(nx.random_labeled_tree(20, seed=7), "tree_20")
        _, batch = _batch([tree, DODECAHEDRON], seed=8)
        masks = joint_color_masks(batch["A"], batch["B"])
        assert ((masks * batch["P"]).sum(dim=(-2, -1)) == 20).all()
        # The tree has vertices of different degrees, so its mask rules some pairs out; the
        # vertex-transitive graph has one color and its mask rules nothing out.
        assert masks[0].sum() < 400
        assert masks[1].sum() == 400


    def test_model_outputs_stay_in_the_coset_and_solve_a_symmetric_graph(self):
        cases, batch = _batch([COCKTAIL_PARTY] * 4, seed=9)
        model = CosetProjectedFlow(seed=0).eval()
        with torch.no_grad():
            output = model(batch["A"], batch["B"], batch["T0"])
        assert set(output) == {"scores", "opposite_scores", "flow_scores", "flow_opposite_scores"}
        for key in ("scores", "opposite_scores"):
            Q = output[key]
            assert torch.allclose(Q @ batch["B"] @ Q.transpose(-2, -1), batch["A"], atol=1e-4)
        for index, case in enumerate(cases):
            single = {key: value[index].numpy() for key, value in output.items()}
            P = model.decode(case, single)
            assert np.array_equal(P @ case["B_raw"] @ P.T, case["A_raw"])

    def test_pair_with_different_spectra_skips_the_coset_stage(self):
        _, batch = _batch([RANDOM_16], seed=10)
        other = torch.as_tensor(_record(nx.gnp_random_graph(16, 0.4, seed=11), "other")["adj"])
        model = CosetProjectedFlow(seed=0, steps=5, coset_steps=3).eval()
        with torch.no_grad():
            output = model(batch["A"], other[None], batch["T0"])
        assert torch.equal(output["scores"], output["flow_scores"])
        assert torch.equal(output["opposite_scores"], output["flow_opposite_scores"])

    def test_flow_stage_loads_the_two_start_flow_weights(self):
        _, batch = _batch([RANDOM_16], seed=12)
        reference = SpectralTwoStartFlow(steps=5, seed=3).eval()
        model = CosetProjectedFlow(steps=5, coset_steps=2, seed=0, train_flow=False).eval()
        model.load_flow_weights(reference.state_dict())
        with torch.no_grad():
            expected = reference(batch["A"], batch["B"], batch["T0"])
            output = model(batch["A"], batch["B"], batch["T0"])
        assert torch.equal(output["flow_scores"], expected["scores"])
        assert torch.equal(output["flow_opposite_scores"], expected["opposite_scores"])

    def test_loss_trains_the_coset_stage(self):
        for train_flow in [False, True]:
            _, batch = _batch([PETERSEN, PETERSEN, PETERSEN, PETERSEN], seed=13)
            model = CosetProjectedFlow(steps=4, coset_steps=3, seed=0, train_flow=train_flow).train()
            loss_fn = make_coset_flow_loss(model)
            output = model(batch["A"], batch["B"], batch["T0"])
            assert output["coset_path"].shape == (4, 4, 10, 10)
            loss, metrics = loss_fn(output, batch, 0.5)
            loss.backward()
            assert torch.isfinite(loss)
            assert ("flow_loss" in metrics) == train_flow
            coset_gradients = [p.grad for p in model.coset.parameters()]
            assert all(g is not None and torch.isfinite(g).all() for g in coset_gradients)
            assert any(g.abs().sum() > 0 for g in coset_gradients)
            flow_gradients = [p.grad for p in model.single.parameters()]
            assert all((g is not None) == train_flow for g in flow_gradients)

    def test_permutation_deficit_is_zero_only_at_permutations(self):
        P = torch.eye(6)[torch.randperm(6, generator=torch.Generator().manual_seed(14))]
        assert permutation_deficit(P) == 0
        rotation = torch.linalg.qr(torch.randn(6, 6, generator=torch.Generator().manual_seed(15)))[0]
        assert permutation_deficit(rotation) > 0.1
