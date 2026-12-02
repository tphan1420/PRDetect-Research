import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

import run_v4_a1_fusion_pipeline as pipeline


class PipelineTests(unittest.TestCase):
    def pair(self, directory, seed=2026):
        a1 = directory / f'a1_seed{seed}.pt'
        ema = directory / f'v4_ema_seed{seed}.pt'
        return SimpleNamespace(seed=seed, a1=a1, a1_sha256=pipeline.ev.sha256(a1),
                               ema_sha256=pipeline.ev.sha256(ema),
                               config={'checkpoint_paths': {str(seed): str(ema)}})

    def make_pair(self, directory, stage='original'):
        directory.mkdir(parents=True, exist_ok=True)
        torch.save({'weight': torch.ones(1)}, directory / 'v4_ema_seed2026.pt')
        a1 = {'weight': torch.ones(1)} if stage == 'original' else dict(
            format=stage, seed=2026, config={'mode': 'background'})
        torch.save(a1, directory / 'a1_seed2026.pt')
        return self.pair(directory)

    def fake_inspect(self, directory, seed):
        pair = self.pair(Path(directory), seed)
        return pair, torch.load(pair.a1, weights_only=True).get('format', 'original')

    def exercise(self, initial, expected, separate=False, a1_only=False):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            options = ['--output-dir', str(root / 'run'), '--cache-dir', str(root / 'cache')]
            inputs = root / 'input'
            source = None
            if initial:
                source = self.make_pair(inputs, initial)
                options += ['--checkpoint-dir', str(inputs)]
            if a1_only:
                source = self.make_pair(inputs)
                options += ['--a1-checkpoint', str(source.a1)]
            if separate:
                background = root / 'separate.pt'
                torch.save(dict(format='a1_background_v1', seed=2026, config={'mode': 'background'},
                                source_a1_sha256=source.a1_sha256), background)
                options += ['--background-checkpoint', str(background)]
            args = pipeline.parser().parse_args(options)
            scripts = []

            def subprocess_run(command, **kwargs):
                script = command[1]
                scripts.append(script)
                out = Path(command[command.index('--output-dir') + 1])
                if script == 'train_v4.py':
                    out /= 'seed2026'
                    self.make_pair(out)
                    if a1_only:
                        self.assertIn('--a1-checkpoint', command)
                elif script == 'train_v4_a1_background.py':
                    self.make_pair(out, 'a1_background_v1')
                elif script == 'v4_a1_fusion_training.py':
                    checkpoint_dir = Path(command[command.index('--checkpoint-dir') + 1])
                    _, stage = self.fake_inspect(checkpoint_dir, 2026)
                    self.assertEqual(stage, 'a1_background_v1')
                    self.make_pair(out, 'a1_fusion_v1')
                else:
                    self.fail(script)

            with (patch.object(pipeline, 'inspect_pair', side_effect=self.fake_inspect),
                  patch.object(pipeline.AlignedScorer, 'load_a1'),
                  patch.object(pipeline.ev, 'environment', return_value={}),
                  patch.object(pipeline.subprocess, 'check_output', return_value='test-commit'),
                  patch.object(pipeline.subprocess, 'run', side_effect=subprocess_run)):
                pipeline.run(args)
                self.assertEqual(scripts, expected)
                record = json.loads((args.output_dir / 'pipeline.json').read_text())
                self.assertTrue(record['complete'])
                self.assertTrue(all(s['complete'] for s in record['stages']))
                with self.assertRaises(FileExistsError):
                    pipeline.run(args)
            if source:
                self.assertEqual(pipeline.ev.sha256(source.a1), source.a1_sha256)
                self.assertEqual(pipeline.ev.sha256(inputs / 'v4_ema_seed2026.pt'), source.ema_sha256)

    def test_fresh_runs_all_stages(self):
        self.exercise(None, ['train_v4.py', 'train_v4_a1_background.py', 'v4_a1_fusion_training.py'])

    def test_original_pair_skips_baseline(self):
        self.exercise('original', ['train_v4_a1_background.py', 'v4_a1_fusion_training.py'])

    def test_background_skips_both_initial_stages(self):
        self.exercise('a1_background_v1', ['v4_a1_fusion_training.py'])
        self.exercise('original', ['v4_a1_fusion_training.py'], separate=True)

    def test_completed_fusion_does_not_train(self):
        self.exercise('a1_fusion_v1', [])

    def test_original_a1_only_is_forwarded_to_baseline(self):
        self.exercise(None, ['train_v4.py', 'train_v4_a1_background.py', 'v4_a1_fusion_training.py'], a1_only=True)

    def test_bad_background_rejected_before_training_or_creating_run(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            pair = self.make_pair(root / 'input')
            bg = root / 'background.pt'
            args = pipeline.parser().parse_args([
                '--output-dir', str(root / 'out'), '--cache-dir', str(root / 'cache'),
                '--checkpoint-dir', str(root / 'input'), '--background-checkpoint', str(bg)])
            with (patch.object(pipeline, 'inspect_pair', return_value=(pair, 'original')),
                  patch.object(pipeline.subprocess, 'run') as execute):
                for seed, digest in ((2025, pair.a1_sha256), (2026, 'wrong')):
                    torch.save(dict(format='a1_background_v1', seed=seed,
                                    source_a1_sha256=digest, config={'mode': 'background'}), bg)
                    with self.assertRaisesRegex(ValueError, 'must match'):
                        pipeline.run(args)
                    self.assertFalse(args.output_dir.exists())
                execute.assert_not_called()

    def test_inspection_rejects_wrong_seed_and_nonbaseline_ema(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            pair = self.make_pair(directory, 'a1_background_v1')
            ema = dict(args=dict(struct=0, aug='none', readout='pool3'), weight_source='ema')
            with (patch.object(pipeline.CheckpointPair, 'load', return_value=pair),
                  patch.object(pipeline.ev, '_load_model', return_value=(None, ema, None)),
                  patch.object(pipeline.AlignedScorer, 'load_a1')):
                self.assertEqual(pipeline.inspect_pair(directory, 2026)[1], 'a1_background_v1')
                with self.assertRaisesRegex(ValueError, 'seed differs'):
                    pipeline.inspect_pair(directory, 2025)
                ema['args']['struct'] = 1
                with self.assertRaisesRegex(ValueError, 'baseline EMA'):
                    pipeline.inspect_pair(directory, 2026)


if __name__ == '__main__':
    unittest.main()
