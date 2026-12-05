"""Pinned identities of training runs: changing them stops saved runs from resuming."""
import inspect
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
    from graph_matching.training import _checkpoint_matches_run, fit

# Portable fingerprints of the trainer, the reference losses and the reference models. Resuming
# a run compares these values, so editing a function they cover starts new runs instead of
# resuming existing ones. The trainer is at identity version 5, which added noise and
# assignment-quality columns to evaluation rows; version 4 runs, recorded under the notebook's
# trainer fingerprint, still resume. The reference models changed when `LearnedFlowNetwork`
# gained `layers` and `input_channels`, so their unfinished earlier runs start again.
TRAINING_IDENTITY = "37dd9655d67d5cc53aa6cc39a99e3325c7bb626a746609b361a3d3d14755a1f5"
VERSION_4_TRAINING_IDENTITY = "7214c31e03448e3c02091e5b9fe1d4fd7d4a08676dd5c3553b6fe65881130519"
REFERENCE_LOSS_IDENTITY = "f892d207cb7743866a6d00614a4fa1496850a7f9484f576c020e9f442e966264"
REFERENCE_MODEL_IDENTITY = "0f70446a1714746b0fd337a5e436bdbb9161f3e8fc36af791779ba2f8ed1c28b"


@unittest.skipIf(torch is None, "PyTorch is required for experiment identities")
class ExperimentIdentity(unittest.TestCase):
    def test_trainer_identity_is_unchanged(self):
        identity = _fingerprint(fit, sample_training_batch, evaluate_model, validation_score,
                                portable=True)
        self.assertEqual(identity, TRAINING_IDENTITY)

    def test_version_4_runs_still_resume(self):
        settings = {f"portable_v{v}": {"version": v} for v in (1, 2, 3, 4)}
        settings["portable_resume"] = {"version": 5}
        for version in (1, 2, 3, 4, 5):
            self.assertTrue(_checkpoint_matches_run({"portable_resume": {"version": version}}, settings))
        self.assertFalse(_checkpoint_matches_run({"portable_resume": {"version": 6}}, settings))

    def test_version_4_records_the_notebook_trainer(self):
        source = inspect.getsource(fit)
        self.assertIn(f'"training_fingerprint": "{VERSION_4_TRAINING_IDENTITY}"', source)

    def test_reference_loss_identity_is_unchanged(self):
        identity = _fingerprint(reference_flow_loss, reference_score_loss, portable=True)
        self.assertEqual(identity, REFERENCE_LOSS_IDENTITY)

    def test_reference_model_identity_is_unchanged(self):
        models = (ReferenceLearnedFlow(seed=0), ReferenceScoreNetwork(seed=0),
                  FixedFlow(steps=30, step_size=0.25, penalty=0.1))
        self.assertEqual(_fingerprint(*models, portable=True), REFERENCE_MODEL_IDENTITY)


if __name__ == "__main__":
    unittest.main()
