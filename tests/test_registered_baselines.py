"""Frozen baseline registration and reuse in main's comparison schema."""
import hashlib
import json
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from gi_methods import _reference as ref, baselines
from gi_methods.solvers import Result, make_model

ROOT = Path(__file__).resolve().parents[1]


class RegisteredBaselines(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def checkpoint(self):
        model, _ = make_model('spectral_nn', seed=3)
        path = self.folder / 'spectral_nn.pt'
        torch.save(dict(model=model.state_dict(), step=17, score=.5, experiment_id='unit-fixture'), path)
        record = dict(file=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest(), best_step=17)
        (self.folder / 'manifest.json').write_text(json.dumps(dict(models={'spectral_nn':record},
            training_dataset_id='unit-fixture-only', train_bases=1, validation_pairs=1, updates=20, seed=3)))
        return path

    def test_shared_checkpoint_freeze_rng_and_change_detection(self):
        self.checkpoint()
        original = baselines.make_model
        def noisy_factory(*args, **kwargs):
            random.random(); np.random.random(); torch.rand(1)
            return original(*args, **kwargs)
        before = ref._fingerprint(ref._random_states())
        with patch.object(baselines, 'make_model', side_effect=noisy_factory) as factory:
            registry = baselines.FrozenRonghanBaselines(self.folder,
                methods=['spectral_nn', 'spectral_nn_deep32'])
            factory.assert_called_once()
        self.assertEqual(before, ref._fingerprint(ref._random_states()))
        model = registry.models['ronghan_spectral_nn']
        self.assertFalse(model.training)
        self.assertTrue(all(not p.requires_grad for p in model.parameters()))
        self.assertIs(registry.checkpoints['ronghan_spectral_nn'], registry.checkpoints['ronghan_spectral_nn_deep32'])
        self.assertEqual(registry.checkpoints['ronghan_spectral_nn']['parameters'], sum(p.numel() for p in model.parameters()))
        self.assertEqual(registry.identity(), registry.identity())
        registry.max_states = 2
        with self.assertRaisesRegex(RuntimeError, 'registration changed'):
            registry.identity()
        registry.max_states = 32
        with torch.no_grad():
            next(model.parameters()).add_(1)
        with self.assertRaisesRegex(RuntimeError, 'Frozen Ronghan model changed'):
            registry.identity()

    def test_missing_inputs_are_explicit_and_corruption_is_rejected(self):
        missing = baselines.FrozenRonghanBaselines(self.folder, methods=['spectral_nn'])
        self.assertFalse(missing.models)
        self.assertIn('ronghan_spectral_nn', missing.unavailable)
        path = self.checkpoint()
        with self.assertRaisesRegex(RuntimeError, 'inputs changed'):
            missing.identity()
        path.write_bytes(path.read_bytes() + b'corruption')
        with self.assertRaisesRegex(ValueError, 'checksum mismatch'):
            baselines.FrozenRonghanBaselines(self.folder, methods=['spectral_nn'])

    def test_solver_rows_keep_exact_inputs_statuses_and_parameter_counts(self):
        self.checkpoint()
        registry = baselines.FrozenRonghanBaselines(self.folder,
            methods=['spectral_nn', 'spectral_nn_deep32', 'grampa'])
        a = np.array([[0,1,0],[1,0,1],[0,1,0]], dtype=np.float32)
        cases = [dict(case_id=str(i), family='fresh', n=3, label=True, unique=False,
            A_raw=a.copy(), B_raw=a.copy(), P=np.eye(3), T0=np.eye(3) * (-1 if i else 1)) for i in range(2)]
        calls = []
        class FakeSolver:
            def __init__(self, method, **kwargs): self.method = method; self.count = 0
            def __enter__(self): return self
            def __exit__(self, *args): self.close()
            def close(self): pass
            def solve(self, a, b, t):
                calls.append((a,b,t)); self.count += 1
                if self.count == 2:
                    if self.method == 'grampa': return Result(None, 'TIMEOUT', 10.)
                    raise RuntimeError('simulated worker error')
                return Result(np.arange(3), 'ISO', .01)
        with patch.object(baselines, 'IsolatedSolver', FakeSolver):
            rows = registry.evaluate_solvers(cases)
        self.assertEqual(len(rows), 4)
        self.assertEqual(rows.status.tolist(), ['ISO','ERROR','ISO','TIMEOUT'])
        for index, values in enumerate(calls):
            for value, key in zip(values, ('A_raw','B_raw','T0')):
                self.assertIs(value, cases[index % 2][key])
        neural = rows[rows.method == 'ronghan_spectral_nn_deep32']
        self.assertTrue((neural.parameters == registry.checkpoints['ronghan_spectral_nn']['parameters']).all())
        self.assertTrue((neural.seed == 3).all())
        self.assertEqual(ref.result_tables(rows)['overall'].pairs.tolist(), [2,2])

    def test_small_published_archive_restores_only_verified_baseline_files(self):
        archive = ROOT / 'ronghan_baselines.zip'
        if not archive.is_file():
            self.skipTest('Published baseline archive is not included in this installation.')
        destination = self.folder / 'restored'
        self.assertEqual(baselines.resolve_weights(archive, destination), destination)
        self.assertEqual(baselines.resolve_weights(destination, self.folder / 'unused'), destination)
        self.assertEqual(len([p for p in destination.rglob('*') if p.is_file()]), 9)
        manifest = json.loads((destination / 'manifest.json').read_text())
        self.assertEqual(set(manifest['models']), baselines.PLAIN_NETWORKS)
        for record in manifest['models'].values():
            self.assertEqual(hashlib.sha256((destination / record['file']).read_bytes()).hexdigest(), record['sha256'])
        baselines.resolve_weights(archive, destination)
        (destination / 'spectral_nn.pt').write_bytes(b'changed')
        with self.assertRaises(FileExistsError):
            baselines.resolve_weights(archive, destination)


if __name__ == '__main__':
    unittest.main()
