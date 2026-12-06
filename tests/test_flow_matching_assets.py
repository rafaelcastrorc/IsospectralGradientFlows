"""Integrity and split-isolation checks for the preserved spectral baselines."""

import ast
import hashlib
import io
import json
from pathlib import Path
import pickle
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock
import zipfile

from isospectral_flow_matching import assets

try:
    import torch
except ImportError:
    torch = None


REPO_ROOT = Path(__file__).resolve().parents[1]


class PreservedBaselineAssets(unittest.TestCase):
    def test_archive_preserves_notebooks_and_static_definitions(self):
        raw = (REPO_ROOT / assets.ARCHIVE_NAME).read_bytes()
        self.assertEqual(hashlib.sha256(raw).hexdigest(), assets.ARCHIVE_SHA256)
        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
            self.assertEqual(set(archive.namelist()), set(assets.ASSET_SHA256))
            for name, expected in assets.ASSET_SHA256.items():
                with self.subTest(member=name):
                    self.assertEqual(hashlib.sha256(archive.read(name)).hexdigest(), expected)
            for loss in ("sr", "sre"):
                source = archive.read(f"{loss}/definitions.py")
                self.assertEqual(
                    source, assets._extract_definitions(archive.read(f"{loss}/completed.ipynb"))
                )
                # Definitions/imports/constants are allowed; notebook setup,
                # training loops and top-level calls must not execute on load.
                allowed = (ast.Import, ast.ImportFrom, ast.Assign, ast.AnnAssign,
                           ast.FunctionDef, ast.ClassDef)
                self.assertTrue(all(isinstance(node, allowed) for node in ast.parse(source).body))
                names = {node.name for node in ast.parse(source).body
                         if isinstance(node, (ast.FunctionDef, ast.ClassDef))}
                self.assertTrue({"sample_training_batch", "spectral_model_and_loss",
                                 "evaluate_spectral_protocol", "fit"}.issubset(names))

    @unittest.skipIf(torch is None, "PyTorch is required to verify checkpoint constructors")
    def test_exact_checkpoint_constructors_and_trainable_weights(self):
        policy = torch.are_deterministic_algorithms_enabled()
        with tempfile.TemporaryDirectory() as directory:
            for loss in ("sr", "sre"):
                with self.subTest(loss=loss):
                    baseline = assets.load_baseline(loss, REPO_ROOT, directory, "cpu")
                    self.assertEqual(baseline.loss_name, loss)
                    self.assertEqual(baseline.model.steps, 45)
                    self.assertEqual(baseline.model.step_size, .25 if loss == "sr" else .5)
                    self.assertEqual(sum(p.numel() for p in baseline.model.parameters()), 16225)
                    self.assertTrue(all(p.requires_grad for p in baseline.model.parameters()))
                    expected_type = "SpectralSingleNetworkFlow" if loss == "sr" else "SpectralSignTrainingFlow"
                    self.assertEqual(type(baseline.model).__name__, expected_type)
                    if loss == "sre":
                        self.assertEqual(baseline.model.method, "B")
                    checkpoint = torch.load(baseline.asset_root / "best.pt", map_location="cpu", weights_only=True)
                    self.assertEqual(checkpoint["step"], 7000 if loss == "sr" else 29000)
                    for name, tensor in baseline.model.state_dict().items():
                        self.assertTrue(torch.equal(tensor, checkpoint["model"][name]))
                    self.assertEqual(torch.are_deterministic_algorithms_enabled(), policy)

    @unittest.skipIf(torch is None, "PyTorch is required for the deserialization guard")
    def test_changed_cached_checkpoint_is_rejected_before_torch_load(self):
        with tempfile.TemporaryDirectory() as directory:
            root = assets._materialize_assets(REPO_ROOT, Path(directory))
            checkpoint = root / "sr/best.pt"
            checkpoint.write_bytes(checkpoint.read_bytes() + b"changed")
            with mock.patch.object(torch, "load") as deserialize:
                with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
                    assets.load_baseline("sr", REPO_ROOT, directory, "cpu")
                deserialize.assert_not_called()

    def test_reference_api_preserves_validation_and_excludes_test(self):
        train_record = {"graph_id": "train-id", "n": 2, "family": "random"}
        validation_case = {"case_id": "frozen-validation-id", "T0": [[1, 0], [0, 1]],
                           "P": [[0, 1], [1, 0]]}
        stored = {
            "dataset_id": assets.DATASET_ID,
            "pools": {"train": {2: [train_record]}, "test": {2: [{"secret_test_pool": True}]}},
            "validation_cases": [validation_case],
            "test_cases": [{"secret_test_case": True}],
        }
        raw = pickle.dumps(stored)
        visited = []

        def prepare_sign_metadata(train, validation, cache_file):
            visited.append((train, validation, cache_file))
            self.assertEqual(train, {2: [train_record]})
            self.assertEqual(validation, [validation_case])
            return train, validation

        module = SimpleNamespace(_ASSET_LOSS_KEY="sre", prepare_sign_orbit_metadata=prepare_sign_metadata)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "data.pkl"
            path.write_bytes(raw)
            with mock.patch.object(assets, "DATASET_SHA256", hashlib.sha256(raw).hexdigest()):
                data = assets.load_reference_data(REPO_ROOT, directory, module, dataset_path=path)
        self.assertEqual(len(visited), 1)
        self.assertEqual(data.train_pools, {2: [train_record]})
        self.assertEqual(data.validation_cases, [validation_case])
        self.assertEqual(data.provenance["exposed_splits"], ["train", "validation"])
        self.assertFalse(data.provenance["validation_cases_regenerated"])
        self.assertNotIn("test_cases", vars(data))
        self.assertNotIn("test_pools", vars(data))
        self.assertNotIn("secret_test", repr(vars(data)))

    def test_reference_pickle_is_rejected_before_unpickling_if_hash_differs(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "data.pkl"
            path.write_bytes(b"unexpected pickle contents")
            with mock.patch.object(assets.pickle, "loads") as deserialize:
                with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
                    assets.load_reference_data(REPO_ROOT, directory, SimpleNamespace(), dataset_path=path)
                deserialize.assert_not_called()


if __name__ == "__main__":
    unittest.main()
