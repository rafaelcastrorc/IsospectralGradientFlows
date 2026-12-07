"""The spectral two-start learned flow: trained weights, decoder, spectral inputs and training objective."""
import contextlib
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

try:
    import torch
except ImportError:
    torch = None
else:
    import networkx as nx

    from graph_matching.benchmarks.evaluation import evaluate_model, evaluate_model_with_recovery
    from graph_matching.data.graphs import has_odd_automorphism, has_unique_correspondence, normalize_adjacency
    from graph_matching.training.losses import two_start_loss
    from graph_matching.benchmarks.methods import REFERENCE_MODELS
    from graph_matching.models.spectral_two_start_flow import SpectralTwoStartFlow, opposite_start
    from graph_matching.data.pairs import haar_orthogonal, make_case
    from graph_matching.data.permutations import round_scores, verify_permutation
    from graph_matching.solvers.anchor_search import anchor_guess_match
    from graph_matching.solvers.spectral import isospectral_scores, spectral_match
    from graph_matching.training.checkpoints import load_checkpoint
    from graph_matching.training.trainer import fit

REPOSITORY = Path(__file__).resolve().parents[1]
# The owner's best model from the feature/new_benchmarks branch, update 29,000, kept here
# unchanged so the tests do not depend on the rounds in trained_weights.
ORIGINAL_WEIGHTS = REPOSITORY / "tests/data/spectral_two_start_flow_original.pt"
# Four reference validation pairs with the scores of the original implementation on the
# feature/new_benchmarks branch, one pair at a time on the CPU.
PAIRS = np.load(REPOSITORY / "tests/data/spectral_two_start_flow_pairs.npz")
# Whether each start verifies with four anchor guesses: pair 0 needs a guess from both
# starts, pair 1 verifies within the color classes from T0, pair 2 needs a second guess
# from T0, and pair 3 has no match from either start.
VERIFIED = [(True, True), (True, True), (True, True), (False, False)]


def adjacency(graph):
    return nx.to_numpy_array(graph, nodelist=range(graph.number_of_nodes()), dtype=np.float32)


def pinned_pair(k):
    keys = ("A", "B", "T0", "A_raw", "B_raw", "scores", "opposite_scores")
    return {key: PAIRS[f"{key}_{k}"] for key in keys}


def original_model():
    """The owner's best model and its checkpoint metadata."""
    return load_checkpoint(REFERENCE_MODELS["spectral_two_start_learned_flow"].build(seed=0),
                           ORIGINAL_WEIGHTS, device="cpu", expected_id="fbfd886f17425bdd",
                           expected_step=29_000)


def pinned_case(k, model):
    """Pinned pair k as an evaluation pair. Its planted permutation, which fills only the
    rows' planted-permutation columns, is the one the decoder verifies."""
    pair = pinned_pair(k)
    case_id = str(PAIRS["case_ids"][k])
    return dict(pair, P=model.decode(pair, pair), case_id=case_id, graph_id=case_id,
                family=case_id.split("-")[1], name=case_id, n=len(pair["A"]),
                unique=has_unique_correspondence(pair["A_raw"]))


def relabeled_case(raw, seed, case_id="pair"):
    record = dict(n=len(raw), adj=normalize_adjacency(raw), raw=raw,
                  unique=has_unique_correspondence(raw), family="test", name=case_id,
                  graph_id=case_id)
    return make_case(record, np.random.default_rng(seed), case_id=case_id)


@unittest.skipIf(torch is None, "PyTorch is required for the spectral two-start learned flow")
class TrainedWeights(unittest.TestCase):
    def test_the_original_weights_reproduce_the_original_scores(self):
        model, _ = original_model()
        self.assertEqual(sum(p.numel() for p in model.parameters()), 16_225)
        with torch.no_grad():
            for k in range(len(PAIRS["case_ids"])):
                pair = pinned_pair(k)
                output = model(*(torch.as_tensor(pair[key]) for key in ("A", "B", "T0")))
                for key in ("scores", "opposite_scores"):
                    with self.subTest(pair=str(PAIRS["case_ids"][k]), start=key):
                        np.testing.assert_allclose(output[key].numpy(), pair[key], rtol=0, atol=1e-3)


@unittest.skipIf(torch is None, "PyTorch is required for the spectral two-start learned flow")
class Decoder(unittest.TestCase):
    def test_each_start_verifies_as_in_the_original_decoder(self):
        for k, expected in enumerate(VERIFIED):
            pair = pinned_pair(k)
            for key, verified in zip(("scores", "opposite_scores"), expected):
                with self.subTest(pair=str(PAIRS["case_ids"][k]), start=key):
                    _, found = anchor_guess_match(pair["A_raw"], pair["B_raw"], pair[key], guesses=4)
                    self.assertEqual(found, verified)

    def test_the_guess_budget_bounds_the_search(self):
        pair = pinned_pair(2)
        for guesses, verified in ((1, False), (2, True)):
            _, found = anchor_guess_match(pair["A_raw"], pair["B_raw"], pair["scores"], guesses=guesses)
            self.assertEqual(found, verified)

    def test_decode_keeps_a_verified_start_or_the_first_rounding(self):
        model = SpectralTwoStartFlow(steps=1, width=2, depth=1)
        for k, expected in enumerate(VERIFIED):
            pair = pinned_pair(k)
            permutation = model.decode(pair, pair)
            self.assertEqual(verify_permutation(pair["A_raw"], pair["B_raw"], permutation), any(expected))
        pair = pinned_pair(3)
        fallback, _ = anchor_guess_match(pair["A_raw"], pair["B_raw"], pair["scores"], guesses=4)
        np.testing.assert_array_equal(model.decode(pair, pair).argmax(axis=1), fallback)
        # A nonfinite start is skipped; the other start still decodes.
        pair = pinned_pair(0)
        broken = dict(pair, scores=np.full_like(pair["scores"], np.nan))
        self.assertTrue(verify_permutation(pair["A_raw"], pair["B_raw"], model.decode(pair, broken)))
        self.assertIsNone(model.decode(pair, dict(broken, opposite_scores=broken["scores"])))

    def test_evaluation_decodes_pairs_that_rounding_gets_wrong(self):
        model, _ = original_model()
        # Pairs 0 and 2: rounding the scores from T0 fails, the decoder verifies.
        cases = [pinned_case(k, model) for k in (0, 2)]
        for case in cases:
            rounded = round_scores(case["scores"])
            self.assertFalse(verify_permutation(case["A_raw"], case["B_raw"], rounded))
        # One pair per batch reproduces the pinned scores, which were computed one pair at a time.
        rows = evaluate_model(model, cases, "cpu", name="flow", batch_size=1)
        self.assertEqual(rows["correct"].tolist(), [True, True])
        rows = evaluate_model_with_recovery(model, cases, "cpu", name="flow", batch_size=1,
                                            recovery_method="sinkhorn")
        self.assertEqual(rows["correct"].tolist(), [True, True])
        self.assertEqual(rows["recovery"].tolist(), [SpectralTwoStartFlow.recovery_label] * 2)


@unittest.skipIf(torch is None, "PyTorch is required for the spectral two-start learned flow")
class SpectralInputs(unittest.TestCase):
    def test_scores_round_to_the_spectral_match_and_vanish_for_other_spectra(self):
        cases = [relabeled_case(adjacency(nx.gnp_random_graph(10, 0.4, seed=seed)), seed=seed)
                 for seed in (1, 2)]
        A, B = (torch.as_tensor(np.stack([case[key] for case in cases])).double() for key in ("A", "B"))
        scores = isospectral_scores(A, B).numpy()
        for k, case in enumerate(cases):
            np.testing.assert_array_equal(round_scores(scores[k]), spectral_match(case["A"], case["B"]))
            # A pair's scores do not depend on its batch.
            alone = isospectral_scores(A[k:k + 1], B[k:k + 1]).numpy()[0]
            np.testing.assert_array_equal(alone, scores[k])
        path, star = (torch.as_tensor(normalize_adjacency(adjacency(graph)))[None]
                      for graph in (nx.path_graph(5), nx.star_graph(4)))
        self.assertFalse(isospectral_scores(path, star).any())

    def test_opposite_start_reverses_the_determinant(self):
        theta = torch.as_tensor(haar_orthogonal(5, np.random.default_rng(0)))
        signs = torch.linalg.slogdet(torch.stack((theta, opposite_start(theta)))).sign
        self.assertEqual(float(signs[0] * signs[1]), -1.0)


@unittest.skipIf(torch is None, "PyTorch is required for the spectral two-start learned flow")
class TrainingObjective(unittest.TestCase):
    def test_odd_automorphisms(self):
        rigid = adjacency(nx.gnp_random_graph(8, 0.5, seed=4))
        self.assertTrue(has_unique_correspondence(rigid))
        # Reversing a path of n vertices swaps floor(n / 2) vertex pairs.
        for raw, odd in ((adjacency(nx.path_graph(4)), False), (adjacency(nx.path_graph(6)), True),
                         (adjacency(nx.star_graph(3)), True), (rigid, False)):
            self.assertEqual(has_odd_automorphism(raw), odd)

    def batch(self, raw, *, flip):
        """A one-pair batch whose T0 has the planted sign, or the other sign with flip."""
        case = relabeled_case(raw, seed=3)
        sign = np.linalg.det(case["P"]) * np.linalg.det(case["T0"])
        if (sign < 0) != flip:
            case["T0"] = opposite_start(torch.as_tensor(case["T0"])).numpy()
        keys = ("A", "B", "T0", "P", "unique")
        return {key: torch.as_tensor(np.asarray(case[key], dtype=np.float32))[None] for key in keys}

    def loss(self, batch, opposite_scale):
        model = SpectralTwoStartFlow(steps=2, width=4, depth=1, seed=0)
        with torch.no_grad():
            output = model(batch["A"], batch["B"], batch["T0"])
            output["opposite_scores"] = opposite_scale * output["opposite_scores"]
            return float(two_start_loss(output, batch, 0.5)[0])

    def test_only_a_start_that_can_reach_a_correct_permutation_is_trained(self):
        no_odd = adjacency(nx.path_graph(4))
        # T0 has the planted sign: the opposite start cannot reach the planted permutation.
        batch = self.batch(no_odd, flip=False)
        self.assertEqual(self.loss(batch, 1.0), self.loss(batch, 3.0))
        # With the other sign, only the opposite start is trained.
        self.assertNotEqual(self.loss(self.batch(no_odd, flip=True), 1.0),
                            self.loss(self.batch(no_odd, flip=True), 3.0))
        # An odd automorphism makes both starts reachable.
        odd = self.batch(adjacency(nx.path_graph(6)), flip=False)
        self.assertNotEqual(self.loss(odd, 1.0), self.loss(odd, 3.0))

    def test_fit_trains_and_selects_the_flow_by_its_decoder(self):
        class PlantedDecoder(SpectralTwoStartFlow):
            """Decodes every pair to its planted permutation, whatever the scores."""

            def decode(self, case, output):
                return case["P"]

        raw = adjacency(nx.gnp_random_graph(10, 0.4, seed=1))
        record = dict(n=10, adj=normalize_adjacency(raw), raw=raw, unique=False, family="test",
                      name="gnp", graph_id="gnp10")
        validation = [make_case(record, np.random.default_rng(k), case_id=f"validation{k}")
                      for k in range(4)]
        with TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
            trained = fit(PlantedDecoder(steps=2, width=4, depth=1, seed=0), two_start_loss,
                          {10: [record]}, validation, device="cpu", output_dir=folder, updates=2,
                          validate_every=1, checkpoint_every=1, log_every=1, batch_max=2)
        self.assertEqual(trained["updates"], 2)
        self.assertIn("both_starts_reachable_fraction", trained["history"])
        # Rounding the untrained scores matches none of these pairs.
        self.assertEqual(trained["best_validation"], 1.0)


if __name__ == "__main__":
    unittest.main()
