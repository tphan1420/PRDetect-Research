import tempfile
import unittest
import json
from types import SimpleNamespace
from unittest.mock import patch
from pathlib import Path
import torch
from model.A1Background import BackgroundReadout
from model.A1Fusion import FusionReadout, backbone_from_state, node_features, objective
from model.RGCN import RGCN2
from v3_a1_fusion import AlignedScorer


class FusionTrainingTests(unittest.TestCase):
    def test_reference_accepts_separate_background_and_rejects_wrong_inputs(self):
        import v4_a1_fusion_training as workflow
        with tempfile.TemporaryDirectory() as directory:
            original = Path(directory)/'original.pt'
            background = Path(directory)/'background.pt'
            torch.save({'weight':torch.ones(1)}, original)
            digest = workflow.ev.sha256(original)
            pair = SimpleNamespace(a1=original, a1_sha256=digest, seed=2025)
            with self.assertRaisesRegex(ValueError, 'background-checkpoint'):
                workflow.load_reference(pair, 'cpu')
            bundle = dict(format='a1_background_v1', seed=2026, source_a1_sha256=digest,
                          signature={'encoder_revision':'test'})
            torch.save(bundle, background)
            with self.assertRaisesRegex(ValueError, 'differs from --seed'):
                workflow.load_reference(pair, 'cpu', background)
            bundle['seed'] = 2025
            bundle['source_a1_sha256'] = 'wrong'
            torch.save(bundle, background)
            with self.assertRaisesRegex(ValueError, 'different original A1'):
                workflow.load_reference(pair, 'cpu', background)
            bundle['source_a1_sha256'] = digest
            torch.save(bundle, background)
            with patch.object(workflow, 'AlignedScorer') as scorer:
                loaded, _ = workflow.load_reference(pair, 'cpu', background)
                scorer.assert_called_once_with(background.resolve(), 'cpu', revision='test')
            self.assertEqual(loaded['seed'],2025)
            self.assertEqual(pair.a1_sha256,workflow.ev.sha256(background))

    def test_training_and_evaluation_entry_points_without_encoder(self):
        import v4_a1_fusion_training as workflow
        backbone, head, base = self.models()
        inputs = (torch.randn(6,3), torch.tensor([[0,1,2,3,4],[1,2,3,4,5]]), torch.tensor([0,1,0,1,0]))
        documents = [dict(inputs=inputs, label=y, teacher=.2 if y==0 else .8, ema=.8) for y in (0,1)]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root/'input'
            source.mkdir()
            background_path = source/'a1_seed2026.pt'
            ema_path = source/'v4_ema_seed2026.pt'
            bundle = dict(format='a1_background_v1', seed=2026, backbone=backbone.state_dict(),
                          config=base.config, readout=base.state_dict(), signature=dict(encoder_revision='test'),
                          source_a1_sha256='original')
            torch.save(bundle, background_path)
            torch.save(dict(args=dict(struct=0, aug='none', readout='pool3'), weight_source='ema'), ema_path)
            pair = SimpleNamespace(a1=background_path, a1_sha256=workflow.ev.sha256(background_path),
                                   ema_sha256=workflow.ev.sha256(ema_path), seed=2026,
                                   config={'checkpoint_paths':{'2026':str(ema_path)}})
            args = SimpleNamespace(seed=2026, device='cpu', checkpoint_dir=source, output_dir=root/'out',
                                   cache_dir=root/'cache', epochs=1, batch_size=2, micro_batch_size=1,
                                   lr=1e-5, fusion_weight=1., keep_weight=.2, hard_strength=2.)
            with (patch.object(workflow.CheckpointPair, 'load', return_value=pair),
                  patch.object(workflow, 'load_reference', return_value=(bundle, None)),
                  patch.object(workflow, 'prepare', return_value=((documents,documents), {})),
                  patch.object(workflow.subprocess, 'check_output', return_value='commit')):
                workflow.train(args)
            trained_path = args.output_dir/'a1_seed2026.pt'
            saved = torch.load(trained_path, weights_only=True)
            self.assertEqual(saved['format'], 'a1_fusion_v1')
            self.assertEqual(len(json.loads((args.output_dir/'history.json').read_text())),2)
            teacher = AlignedScorer.load_a1(background_path, 'cpu')
            student = AlignedScorer.load_a1(trained_path, 'cpu')
            scorer = SimpleNamespace(graph=teacher, load_a1=lambda *a: student,
                                     aligned_graph=lambda doc: inputs,
                                     nlp=SimpleNamespace(pipe=lambda texts, **k:[SimpleNamespace(text=t) for t in texts]))
            trained_pair = SimpleNamespace(a1=trained_path, a1_sha256=workflow.ev.sha256(trained_path),
                                           ema_sha256=pair.ema_sha256, config={})
            evaluation_args = SimpleNamespace(checkpoint_dir=args.output_dir, output_dir=root/'results',
                                               seed=2026, device='cpu', suite='three')
            cases = [SimpleNamespace(suite=t, condition=c, source=s) for t,c,s in
                     [('table2','Original','hc3.json'),('table3','Original','gpt.json'),('table4','Replace 25%','replace.json')]]
            with (patch.object(workflow.CheckpointPair,'load',return_value=trained_pair),
                  patch.object(workflow,'AlignedScorer',return_value=scorer),
                  patch.object(workflow.ev,'benchmark_cases',return_value=cases),
                  patch.object(workflow,'read_source',return_value=[dict(text='a',label=0),dict(text='b',label=1)]),
                  patch.object(workflow,'source_digest',return_value='source'),
                  patch.object(workflow,'ema_scores',return_value={'p_human':[.2,.9]})):
                workflow.evaluate(evaluation_args)
            rows=json.loads((evaluation_args.output_dir/'results.json').read_text())
            self.assertEqual(len(rows),21)
            self.assertEqual(len({r['branch'] for r in rows}),7)
            self.assertTrue((evaluation_args.output_dir/'branches_by_seed.csv').is_file())

    def models(self):
        torch.manual_seed(4)
        backbone = RGCN2(input_dim=3, hidden_dim=4, output_dim=2, num_relations=2, num_bases=1)
        base = BackgroundReadout(input_dim=2, dim=2, components=1)
        base.projection.copy_(torch.eye(2))
        base.means[0].fill_(-1)
        base.means[1].fill_(1)
        head = FusionReadout(**base.config)
        head.initialize(base.state_dict())
        return backbone, head, base

    def test_stable_probability_and_extreme_loss(self):
        _, head, base = self.models()
        h = torch.ones(3,2)
        human, ai = head.log_probabilities(h, torch.tensor(2.))
        self.assertAlmostEqual(float(human.exp()+ai.exp()), 1, places=10)
        self.assertTrue(torch.allclose(human.exp().float(), base(h, torch.tensor(2.)).sigmoid(), atol=1e-6))
        for logit in (-1000., 1000.):
            z = torch.tensor(logit, dtype=torch.float64, requires_grad=True)
            loss = objective(torch.nn.functional.logsigmoid(z), torch.nn.functional.logsigmoid(-z),
                             0, .999, .9, 1.)
            loss.backward()
            self.assertTrue(torch.isfinite(loss) and torch.isfinite(z.grad))

    def test_high_ema_human_score_prioritizes_ai_example(self):
        z = torch.tensor(0., requires_grad=True)
        human, ai = torch.nn.functional.logsigmoid(z), torch.nn.functional.logsigmoid(-z)
        easy = objective(human, ai, 0, .01, .1, 1.)
        hard = objective(human, ai, 0, .99, .1, 1.)
        self.assertGreater(hard.item(), easy.item())

    def test_backbone_and_density_update_and_load(self):
        backbone, head, _ = self.models()
        inputs = (torch.randn(6,3), torch.tensor([[0,1,2,3,4],[1,2,3,4,5]]), torch.tensor([0,1,0,1,0]))
        h = node_features(backbone, inputs)
        human, ai = head.log_probabilities(h, backbone.fc(h).mean())
        loss = objective(human, ai, 0, .95, .3, 1.)
        loss.backward()
        self.assertGreater(backbone.conv1.root.grad.abs().sum().item(), 0)
        self.assertGreater(head.class_means.grad.abs().sum().item(), 0)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'a1.pt'
            torch.save(dict(format='a1_fusion_v1', backbone=backbone.state_dict(),
                            config=head.config, readout=head.state_dict()), path)
            loaded = AlignedScorer.load_a1(path, 'cpu')
            actual = AlignedScorer.a1_logit(loaded, inputs)
            self.assertAlmostEqual(actual, float(human-ai), places=4)
        restored = backbone_from_state(backbone.state_dict())
        self.assertTrue(torch.allclose(node_features(restored, inputs), h))


if __name__ == '__main__':
    unittest.main()
