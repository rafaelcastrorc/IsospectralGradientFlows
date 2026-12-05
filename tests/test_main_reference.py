"""The add-on uses main's live objects and canonical evaluation definitions."""
import copy
import importlib.util
import json
import os
from pathlib import Path
import queue
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch
import uuid

import networkx as nx
import numpy as np

from gi_methods import _reference as ref, evaluation, spectral
from gi_methods.solvers import Result

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / 'Learned_Isospectral_Flows_Research_Template.ipynb'


class MainReference(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.notebook = json.loads(NOTEBOOK.read_text())

    def bridge(self):
        name = 'gi_methods._reference_test_' + uuid.uuid4().hex
        spec = importlib.util.spec_from_file_location(name, ROOT / 'src/gi_methods/_reference.py')
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        self.addCleanup(sys.modules.pop, name, None)
        spec.loader.exec_module(module)
        return module

    def write_notebook(self, notebook):
        path = self.folder / 'reference.ipynb'
        path.write_text(json.dumps(notebook))
        return path

    def test_loader_skips_setup_data_and_training_cells(self):
        for index in (2, 3, 28, 30, 32, 34, 44, 46):
            self.notebook['cells'][index]['source'] = ["raise AssertionError('workflow cell executed')\n"]
        bridge = self.bridge()
        namespace = bridge.load_reference(self.write_notebook(self.notebook))
        self.assertTrue(callable(namespace['fit']))
        self.assertNotIn('runtime', namespace)
        self.assertNotIn('DEVICE', namespace)
        self.assertNotIn('train_pools', namespace)
        self.assertEqual(len(bridge.reference_identity()['cells']), 13)

    def test_notebook_binding_keeps_identical_function_and_backbone_objects(self):
        canonical = self.bridge().load_reference(NOTEBOOK)
        bound = self.bridge()
        bound.bind_reference(canonical, NOTEBOOK)
        for name in ('fit', 'reference_score_loss', 'result_row', 'LearnedFlowNetwork'):
            self.assertIs(getattr(bound, name), canonical[name])
        with patch.object(spectral, 'ref', bound):
            model = spectral.SpectralScoreNetwork(seed=4)
        self.assertIs(type(model.recovery), canonical['LearnedFlowNetwork'])
        changed = dict(canonical, fit=lambda: None)
        with self.assertRaisesRegex(RuntimeError, 'already in use'):
            bound.bind_reference(changed, NOTEBOOK)
        canonical['fit'] = lambda: None
        with self.assertRaisesRegex(RuntimeError, 'definition changed'):
            bound.reference_identity()

    def test_modified_canonical_source_is_rejected_before_execution(self):
        self.notebook['cells'][26]['source'].append('\nraise AssertionError("must not execute")\n')
        with self.assertRaisesRegex(ValueError, 'Canonical main cell 26 changed'):
            self.bridge().load_reference(self.write_notebook(self.notebook))

    def test_installed_wheel_payload_fallback_uses_the_same_source_identity(self):
        package = self.folder / 'installed' / 'gi_methods'
        package.mkdir(parents=True)
        cells = []
        for index in ref.CANONICAL_CELLS:
            cell = copy.deepcopy(self.notebook['cells'][index])
            cell['metadata'] = {'main_index': index}
            cells.append(cell)
        payload = package / '_reference_notebook.json'
        payload.write_text(json.dumps(dict(cells=cells, metadata=dict(main_commit=ref.MAIN_COMMIT))))
        bridge = self.bridge()
        bridge.__file__ = str(package / '_reference.py')
        with patch.dict(os.environ), patch.object(Path, 'cwd', return_value=self.folder):
            os.environ.pop('GI_REFERENCE_NOTEBOOK', None)
            self.assertEqual(bridge.reference_source_path(), payload)
            self.assertEqual(bridge.reference_identity(), ref.reference_identity())


class CanonicalEvaluation(unittest.TestCase):
    def case(self, name, family='first', *, negative=False):
        a = nx.to_numpy_array(nx.cycle_graph(4), dtype=np.float32)
        b = nx.to_numpy_array(nx.path_graph(4), dtype=np.float32) if negative else a.copy()
        return dict(case_id=name, family=family, n=4, label=not negative,
            A_raw=a, B_raw=b, P=None if negative else np.eye(4), T0=np.eye(4), unique=False)

    def test_positive_metrics_use_main_and_negative_status_remains_separate(self):
        with patch.object(ref, 'result_row', wraps=ref.result_row) as result_row:
            rows = [
                evaluation.metrics(self.case('one'), Result(np.roll(np.arange(4), 1), 'ISO', .1), method='added'),
                evaluation.metrics(self.case('two'), Result(None, 'UNKNOWN', .2), method='added'),
                evaluation.metrics(self.case('three', 'second'), Result(np.arange(4), 'ISO', .3), method='added'),
                evaluation.metrics(self.case('negative', negative=True), Result(None, 'NONISO', .4), method='added'),
            ]
            self.assertEqual(result_row.call_count, 4)
        self.assertEqual(rows[0]['node_acc'], 0.)
        self.assertTrue(rows[0]['correct'])
        self.assertIsNone(rows[3]['node_acc'])
        self.assertIsNone(rows[3]['exact_gi'])
        with patch.object(ref, 'result_tables', wraps=ref.result_tables) as tables, \
                patch.object(ref, 'validation_score', wraps=ref.validation_score) as macro:
            row = evaluation.summary(rows).iloc[0]
            tables.assert_called_once()
            macro.assert_called_once()
        self.assertEqual(row['positive_pairs'], 3)
        self.assertEqual(row['exact_gi_count'], 2)
        self.assertAlmostEqual(row['exact_gi'], 2 / 3)
        self.assertEqual(row['macro_exact_gi'], .75)
        self.assertEqual(row['certified_negative_count'], 1)

    def test_implementation_identity_includes_canonical_source(self):
        self.assertEqual(evaluation.implementation_identity()['canonical_main'], ref.reference_identity())

    def test_startup_failure_reaps_worker_and_broken_stdin_does_not_leak(self):
        for broken_close in (False, True):
            with self.subTest(broken_close=broken_close):
                solver = evaluation.IsolatedSolver('spectral')
                process, messages = MagicMock(), MagicMock()
                messages.get.side_effect = queue.Empty
                if broken_close:
                    process.stdin.close.side_effect = BrokenPipeError('worker exited')
                with patch.object(evaluation.subprocess, 'Popen', return_value=process) as launch, \
                        patch.object(evaluation.threading, 'Thread'), \
                        patch.object(evaluation.queue, 'Queue', return_value=messages):
                    with self.assertRaises(queue.Empty):
                        solver._start()
                process.kill.assert_called_once_with()
                process.wait.assert_called_once_with(timeout=5.)
                process.stdout.close.assert_called_once_with()
                self.assertIsNone(solver.process)
                self.assertEqual(launch.call_args.kwargs['env']['GI_REFERENCE_NOTEBOOK'],
                    str(ref.reference_source_path()))


if __name__ == '__main__':
    unittest.main()
