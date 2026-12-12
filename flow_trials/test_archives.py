"""Run with PYTHONPATH=src:flow_trials python -m unittest flow_trials.test_archives."""
import hashlib
import json
import unittest

from load_trial import ROOT, FrozenDataset, load_trial


class ArchivedCheckpoints(unittest.TestCase):
    def test_archived_models(self):
        identifiers = dict(robust='robust_cayley_flow', assignment='assignment_flow',
                           quadratic='quadratic_cayley_flow', coset='coset_projected_flow',
                           individual256='individualizing_coset_flow', proximal='proximal_coset_flow')
        for dataset in FrozenDataset:
            for key, method in identifiers.items():
                with self.subTest(dataset=dataset.name, method=method):
                    folder = ROOT.parent / 'benchmark_results' / dataset / 'test' / method
                    identity = json.loads((folder / 'record.json').read_text())['identity']
                    model, step = load_trial(key, dataset.name)
                    self.assertFalse(model.training)
                    self.assertEqual(step, identity['step'])
                    _, end = load_trial(key, dataset.name, final=True)
                    if key in ('coset', 'individual256', 'proximal'):
                        path = ROOT / 'coset_runs' / 'weights' / dataset
                        architecture = identifiers['proximal' if key == 'proximal' else 'coset']
                        checkpoint, = (path / architecture).glob('*/best.pt')
                        self.assertEqual(end, 2000)
                    else:
                        checkpoint = ROOT / 'runs' / dataset.name / key / 'best.pt'
                        self.assertEqual(end, 5000)
                    self.assertEqual(hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                                     identity['checkpoint'])
