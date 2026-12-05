"""Main remains authoritative; the unrelated recent networks stay excluded."""
import ast
import hashlib
import json
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]


class IntegrationScope(unittest.TestCase):
    def test_all_original_notebook_sections_are_retained(self):
        record = json.loads((ROOT / 'integration_checks/reference_identity.json').read_text())
        notebook = json.loads((ROOT / 'Learned_Isospectral_Flows_Research_Template.ipynb').read_text())
        self.assertEqual(len(notebook['cells']), len(record['all_original_cells']) + 3)
        for key, expected in record['all_original_cells'].items():
            old_index = int(key)
            index = old_index if old_index < 52 else old_index + 3
            cell = notebook['cells'][index]
            with self.subTest(original_cell=old_index):
                self.assertEqual(cell.get('id'), expected['id'])
                self.assertEqual(cell['cell_type'], expected['cell_type'])
                if key not in record['allowed_existing_cell_changes']:
                    self.assertEqual(hashlib.sha256(''.join(cell.get('source', [])).encode()).hexdigest(),
                        expected['source_sha256'])

    def test_latest_networks_and_checkpoints_are_not_added(self):
        from gi_methods.solvers import METHODS
        excluded = {'optimized_flow_sr', 'optimized_flow_sre',
            'optimized_flow_sr_deep32', 'optimized_flow_sre_deep32'}
        self.assertTrue(excluded.isdisjoint(METHODS))
        for relative in ('checkpoints/optimized40k', 'src/gi_methods/optimized_flow_reference.py',
                         'src/gi_methods/optimized_solver.py',
                         'Integrated_Spectral_Flow_OPC_Anchors.ipynb'):
            self.assertFalse((ROOT / relative).exists(), relative)
        for path in (ROOT / 'src').rglob('*.py'):
            for node in ast.walk(ast.parse(path.read_text(encoding='utf-8'))):
                if isinstance(node, ast.ClassDef):
                    self.assertNotIn(node.name, ('SpectralSingleNetworkFlow', 'SpectralSignTrainingFlow'))

    def test_new_notebook_section_uses_main_trainer_and_defaults_to_skip(self):
        notebook = json.loads((ROOT / 'Learned_Isospectral_Flows_Research_Template.ipynb').read_text())
        source = ''.join(notebook['cells'][53]['source'])
        tree = ast.parse(source)
        calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)]
        self.assertTrue(any(isinstance(node.func, ast.Name) and node.func.id == 'fit' for node in calls))
        self.assertIn('gi_ref.bind_reference(globals())', source)
        values = {node.targets[0].id: ast.literal_eval(node.value)
            for node in tree.body if isinstance(node, ast.Assign)
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id in ('INTEGRATED_MODE', 'EVALUATE_INTEGRATED_TEST')}
        self.assertEqual(values, {'INTEGRATED_MODE': 'skip', 'EVALUATE_INTEGRATED_TEST': False})


if __name__ == '__main__':
    unittest.main()
