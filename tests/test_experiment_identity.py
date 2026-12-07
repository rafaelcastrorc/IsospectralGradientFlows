"""Pinned identities of training runs: changing them stops saved runs from resuming."""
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

    from graph_matching.benchmarks.evaluation import evaluate_model, validation_score
    from graph_matching.data.graphs import normalize_adjacency
    from graph_matching.identity import _fingerprint
    from graph_matching.training.losses import reference_flow_loss, reference_score_loss
    from graph_matching.models.flows import FixedFlow, ReferenceLearnedFlow, ReferenceScoreNetwork
    from graph_matching.data.pairs import make_case, sample_training_batch
    from graph_matching.training.trainer import _checkpoint_matches_run, fit

# Portable fingerprints of the trainer, the reference losses and the reference models. Resuming
# a run compares these values, so editing a function they cover starts new runs instead of
# resuming existing ones. VERSION_4_TRAINING_IDENTITY is the trainer fingerprint that version 4
# runs recorded; `fit` accepts it, so a version 4 run resumes under the version 5 trainer when
# its other fingerprints still match.
TRAINING_IDENTITY = "926956551f1bc4c2b1157707efa2e3d2151d03f9ef1a0ca0e204e44646b28955"
VERSION_4_TRAINING_IDENTITY = "7214c31e03448e3c02091e5b9fe1d4fd7d4a08676dd5c3553b6fe65881130519"
REFERENCE_LOSS_IDENTITY = "c9a2c009fc85be9da088a48be2c740e75887825bade950904b5730beb0bb6e42"
REFERENCE_MODEL_IDENTITY = "bef145e5dc8d12811404210a7af51ceddb6b94f1e0caf56091cdc71294b4a1cd"


@unittest.skipIf(torch is None, "PyTorch is required for experiment identities")
class Version4Resume(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # One update of a tiny model. The first `fit` in a process pays about 2 s of one-time
        # setup; the run itself takes about 0.2 s.
        raw = nx.to_numpy_array(nx.path_graph(6), dtype=np.float32)
        record = dict(n=6, adj=normalize_adjacency(raw), raw=raw, unique=False, family="test",
                      name="path", graph_id="path6")
        validation = [make_case(record, np.random.default_rng(0), case_id="validation")]
        with TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
            trained = fit(ReferenceScoreNetwork(width=2, depth=1, seed=0), reference_score_loss,
                          {6: [record]}, validation, device="cpu", output_dir=folder, updates=1,
                          validate_every=1, checkpoint_every=1, log_every=1, batch_max=1)
            cls.settings = torch.load(Path(trained["run_folder"]) / "latest.pt",
                                      weights_only=False)["settings"]

    def test_version_4_runs_of_the_same_experiment_resume(self):
        current = self.settings["portable_resume"]
        # What the version 4 trainer recorded for the same model, loss, data and settings.
        version_4 = {**current, "version": 4, "training_fingerprint": VERSION_4_TRAINING_IDENTITY}
        self.assertEqual(current["version"], 5)
        self.assertTrue(_checkpoint_matches_run({"portable_resume": version_4}, self.settings))
        other_trainer = {**version_4, "training_fingerprint": current["training_fingerprint"]}
        self.assertFalse(_checkpoint_matches_run({"portable_resume": other_trainer}, self.settings))


@unittest.skipIf(torch is None, "PyTorch is required for experiment identities")
class ExperimentIdentity(unittest.TestCase):
    def test_trainer_identity_is_unchanged(self):
        identity = _fingerprint(fit, sample_training_batch, evaluate_model, validation_score,
                                portable=True)
        self.assertEqual(identity, TRAINING_IDENTITY)

    def test_runs_of_versions_1_to_5_resume(self):
        settings = {f"portable_v{v}": {"version": v} for v in (1, 2, 3, 4)}
        settings["portable_resume"] = {"version": 5}
        for version in (1, 2, 3, 4, 5):
            self.assertTrue(_checkpoint_matches_run({"portable_resume": {"version": version}}, settings))
        self.assertFalse(_checkpoint_matches_run({"portable_resume": {"version": 6}}, settings))

    def test_reference_loss_identity_is_unchanged(self):
        identity = _fingerprint(reference_flow_loss, reference_score_loss, portable=True)
        self.assertEqual(identity, REFERENCE_LOSS_IDENTITY)

    def test_reference_model_identity_is_unchanged(self):
        models = (ReferenceLearnedFlow(seed=0), ReferenceScoreNetwork(seed=0),
                  FixedFlow(steps=30, step_size=0.25, penalty=0.1))
        self.assertEqual(_fingerprint(*models, portable=True), REFERENCE_MODEL_IDENTITY)


if __name__ == "__main__":
    unittest.main()
