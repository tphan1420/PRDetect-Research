import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

from evaluate_v3_quang import sha256
from export_v4_baseline import export_bundle


class ExportBaselineTests(unittest.TestCase):
    def fixture(self, root):
        run, results = root / 'run', root / 'results'
        run.mkdir(); results.mkdir()
        training = dict(model='v4_abla1', args=dict(seed=2026, v3_struct=0, v3_aug='none',
                        v3_readout='pool3', erasure_mode='none', a1_checkpoint=None))
        (run / 'v4_train.json').write_text(json.dumps(training))
        manifest = []
        for name in ('v3_baseline_ema_seed2026.pt', 'a1_seed2026.pt'):
            (run / name).write_bytes(b'fake test weights')
            manifest.append(dict(seed=2026, file=name, sha256=sha256(run / name)))
        (run / 'manifest.json').write_text(json.dumps(manifest))
        for name in ('v3_baseline_dual_seed2026.train.json', 'a1_history.json'):
            (run / name).write_text('{}')
        for name in ('results_by_seed.csv', 'summary.csv', 'ema_results_by_seed.csv'):
            (results / name).write_text('seed,accuracy\n2026,0.99\n')
        scores = results / 'seed2026'; scores.mkdir()
        (scores / 'hc3_test_fusion.json').write_text('{"p_human_fusion": [0.1, 0.9]}')
        return run, results

    def test_bundle_preserves_results_and_reusable_checkpoint_paths(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp); run, results = self.fixture(root)
            path = export_bundle(run, results, root / 'complete.zip', 2026, 'commit123')
            with ZipFile(path) as z:
                self.assertIsNone(z.testzip())
                manifest = json.loads(z.read('checkpoints/seed2026/manifest.json'))
                for record in manifest:
                    name = 'checkpoints/seed2026/' + record['file']
                    self.assertEqual(z.read(name), (run / record['file']).read_bytes())
                    # Fine-tuning notebook locates exactly one checkpoint by basename.
                    self.assertEqual(sum(Path(n).name == record['file'] for n in z.namelist()), 1)
                self.assertIn('results/seed2026/hc3_test_fusion.json', z.namelist())
                self.assertEqual(z.read('code_commit.txt'), b'commit123\n')

    def test_changed_checkpoint_is_rejected(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp); run, results = self.fixture(root)
            (run / 'a1_seed2026.pt').write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError, 'manifest mismatch'):
                export_bundle(run, results, root / 'complete.zip', 2026, 'commit')
            self.assertFalse((root / 'complete.zip').exists())

    def test_reused_a1_or_legacy_configuration_is_rejected(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp); run, results = self.fixture(root)
            path = run / 'v4_train.json'
            training = json.loads(path.read_text())
            for key, value in [('v3_struct', 1), ('a1_checkpoint', '/old/a1.pt')]:
                changed = json.loads(json.dumps(training)); changed['args'][key] = value
                path.write_text(json.dumps(changed))
                with self.assertRaises(ValueError):
                    export_bundle(run, results, root / 'complete.zip', 2026, 'commit')


if __name__ == '__main__':
    unittest.main()
