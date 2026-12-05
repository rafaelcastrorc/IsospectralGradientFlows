"""A completed validation artifact, not a filename, authorizes transfer settings."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
spec = importlib.util.spec_from_file_location('gi_compare_script', ROOT / 'scripts/compare.py')
compare = importlib.util.module_from_spec(spec)
spec.loader.exec_module(compare)


class ComparisonIntegrity(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.report = Path(self.directory.name) / 'validation.json'
        self.expected = dict(methods=['optimized_flow_sre'], device='cpu', seconds=10., states=32,
                             validation_cohort={'dataset_id': 'original'}, weights={}, implementation={})
        self.settings = dict(self.expected, split='validation', cases=2)

    def save_completed(self):
        pairs, summary = self.report.with_suffix('.jsonl'), self.report.with_suffix('.csv')
        pairs.write_text('{"case_id":"a"}\n{"case_id":"b"}\n')
        summary.write_text('method,positive_pairs\noptimized_flow_sre,2\n')
        self.settings['completion'] = dict(status='completed', rows=2,
            pairs_sha256=hashlib.sha256(pairs.read_bytes()).hexdigest(),
            summary_sha256=hashlib.sha256(summary.read_bytes()).hexdigest())
        self.report.write_text(json.dumps(self.settings))

    def test_empty_csv_cannot_masquerade_as_completed_validation(self):
        self.report.with_suffix('.csv').touch()
        self.report.write_text(json.dumps(self.settings))
        with self.assertRaisesRegex(ValueError, 'did not complete'):
            compare.completed_validation(self.report, self.expected)

    def test_completed_files_are_bound_to_settings_and_cohort(self):
        self.save_completed()
        self.assertEqual(compare.completed_validation(self.report, self.expected)['cases'], 2)
        for changed in ({'states': 16}, {'validation_cohort': {'dataset_id': 'expanded'}},
                        {'methods': ['optimized_flow_sr']}):
            with self.assertRaisesRegex(ValueError, 'changed after validation'):
                compare.completed_validation(self.report, dict(self.expected, **changed))

    def test_changed_artifacts_and_incomplete_pair_counts_are_rejected(self):
        self.save_completed()
        self.report.with_suffix('.jsonl').write_text('changed\n')
        with self.assertRaisesRegex(ValueError, 'missing or changed'):
            compare.completed_validation(self.report, self.expected)
        self.save_completed()
        self.settings['completion']['rows'] = 1
        self.report.write_text(json.dumps(self.settings))
        with self.assertRaisesRegex(ValueError, 'coverage is incomplete'):
            compare.completed_validation(self.report, self.expected)
