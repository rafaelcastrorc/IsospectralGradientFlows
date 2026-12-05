"""Checkpoint selection must preserve method identity and dataset provenance."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from gi_methods.checkpoints import resolve_checkpoints


class CheckpointResolution(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.common = self.root / 'common'
        self.optimized = self.root / 'optimized'

    def write_model(self, folder, name, *, method=None):
        folder.mkdir()
        path = folder / (name + '.pt')
        path.write_bytes(b'checkpoint test payload')
        record = dict(file=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        if method is not None:
            record['method'] = method
        manifest = dict(models={name: record}, training_dataset_id='original-dataset', updates=40000)
        (folder / 'manifest.json').write_text(json.dumps(manifest))
        return path, manifest

    def test_classical_methods_do_not_require_weight_folders(self):
        result = resolve_checkpoints(['spectral', 'spectral_deep32', 'nauty', 'fixed_flow'],
            self.common, self.optimized)
        self.assertTrue(all(item['checkpoint'] is None for item in result.values()))

    def test_optimized_only_accepts_missing_common_folder_and_keeps_metadata(self):
        name = 'optimized_flow_sr'
        path, manifest = self.write_model(self.optimized, name, method=name)
        result = resolve_checkpoints([name, name + '_deep32'], self.common, self.optimized)
        self.assertEqual(result[name]['checkpoint'], path)
        self.assertEqual(result[name + '_deep32']['checkpoint'], path)
        self.assertEqual(result[name]['record'], manifest['models'][name])
        self.assertEqual(result[name]['metadata']['training_dataset_id'], 'original-dataset')
        json.dumps(result[name]['record'])
        json.dumps(result[name]['metadata'])

    def test_common_only_accepts_missing_optimized_folder(self):
        path, _ = self.write_model(self.common, 'spectral_nn')
        result = resolve_checkpoints(['spectral_nn_deep32'], self.common, self.optimized)
        self.assertEqual(result['spectral_nn_deep32']['checkpoint'], path)

    def test_missing_learned_record_and_wrong_model_identity_are_rejected(self):
        self.write_model(self.optimized, 'optimized_flow_sr', method='optimized_flow_sre')
        with self.assertRaisesRegex(ValueError, 'identity mismatch'):
            resolve_checkpoints(['optimized_flow_sr'], self.common, self.optimized)
        with self.assertRaisesRegex(ValueError, 'Missing checkpoint'):
            resolve_checkpoints(['optimized_flow_sre'], self.common, self.optimized)

    def test_modified_checkpoint_is_rejected(self):
        path, _ = self.write_model(self.common, 'learned_flow')
        path.write_bytes(b'changed weights')
        with self.assertRaisesRegex(ValueError, 'checksum mismatch'):
            resolve_checkpoints(['learned_flow'], self.common, self.optimized)

    def test_outside_checkpoint_paths_are_rejected(self):
        _, manifest = self.write_model(self.common, 'learned_flow')
        external = self.root / 'outside.pt'
        external.write_bytes(b'checkpoint test payload')
        (self.common / 'link.pt').symlink_to(external)
        for filename in ('../outside.pt', str(external), 'link.pt'):
            with self.subTest(filename=filename):
                manifest['models']['learned_flow']['file'] = filename
                (self.common / 'manifest.json').write_text(json.dumps(manifest))
                with self.assertRaisesRegex(ValueError, 'inside its manifest folder'):
                    resolve_checkpoints(['learned_flow'], self.common, self.optimized)


if __name__ == '__main__':
    unittest.main()
