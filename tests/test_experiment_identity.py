"""Runs started in the research notebook keep their identity in the shared package."""
import unittest

try:
    import torch
except ImportError:
    torch = None
else:
    from graph_matching.evaluation import evaluate_model, validation_score
    from graph_matching.identity import _fingerprint
    from graph_matching.losses import reference_flow_loss, reference_score_loss
    from graph_matching.models.flows import FixedFlow, ReferenceLearnedFlow, ReferenceScoreNetwork
    from graph_matching.pairs import sample_training_batch
    from graph_matching.training import fit

# Portable fingerprints computed from the definitions in the research notebook before
# they moved into graph_matching. Resuming a run compares these values, so editing a
# function they cover starts new runs instead of resuming existing ones.
NOTEBOOK_TRAINING_IDENTITY = "7214c31e03448e3c02091e5b9fe1d4fd7d4a08676dd5c3553b6fe65881130519"
NOTEBOOK_REFERENCE_LOSS_IDENTITY = "f892d207cb7743866a6d00614a4fa1496850a7f9484f576c020e9f442e966264"
NOTEBOOK_REFERENCE_MODEL_IDENTITY = "3141c41643f4a3c359713cbe8d4812187acb9d973a311c488b10a34ce4484d87"


@unittest.skipIf(torch is None, "PyTorch is required for experiment identities")
class NotebookIdentity(unittest.TestCase):
    def test_trainer_identity_is_unchanged(self):
        identity = _fingerprint(fit, sample_training_batch, evaluate_model, validation_score,
                                portable=True)
        self.assertEqual(identity, NOTEBOOK_TRAINING_IDENTITY)

    def test_reference_loss_identity_is_unchanged(self):
        identity = _fingerprint(reference_flow_loss, reference_score_loss, portable=True)
        self.assertEqual(identity, NOTEBOOK_REFERENCE_LOSS_IDENTITY)

    def test_reference_model_identity_is_unchanged(self):
        models = (ReferenceLearnedFlow(seed=0), ReferenceScoreNetwork(seed=0),
                  FixedFlow(steps=30, step_size=0.25, penalty=0.1))
        self.assertEqual(_fingerprint(*models, portable=True), NOTEBOOK_REFERENCE_MODEL_IDENTITY)


if __name__ == "__main__":
    unittest.main()
