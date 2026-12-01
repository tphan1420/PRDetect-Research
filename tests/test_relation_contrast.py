"""Training correctness, source isolation and deployment of the contrast experiment."""
import json
from pathlib import Path
import pickle
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import torch

import evaluate_v3_quang as ev
from model.QuangV3 import GraphSet, Net, predict
from model.RelationContrast import RelationContrast
from train_v3 import build_parser, validate_args, training_forward, build_model
from train_v3_dual_best import train_one
import v4_relation_contrast as integration


def example(label=0, index=0):
    return dict(src=torch.tensor([0, 1, 2, 3, 4]), dst=torch.tensor([2, 2, 3, 4, 4]),
                rel=torch.tensor([0, 0, 1, 1, 2]), bidx=torch.zeros(5, dtype=torch.long), B=1,
                y=torch.tensor([float(label)]), sample_ids=torch.tensor([index]), surface=torch.zeros(1, 3))


def args_for(output):
    return build_parser().parse_args([
        '--device', 'cpu', '--epochs', '2', '--seeds', '5', '--struct', '0', '--aug', 'none',
        '--hidden', '8', '--num-bases', '2', '--layers', '1', '--contrast-mode', 'relation_matched',
        '--contrast-positive-distance', '0', '--contrast-negative-distance', '1000',
        '--contrast-memory', '8', '--contrast-dim', '4', '--contrast-ramp-epochs', '1',
        '--select', 'loss', '--select-start-epoch', '2', '--val-aug', 'none', '--batch-size', '2', '--micro-batch-size', '1',
        '--val-batch-size', '4', '--output-dir', str(output)])


class RelationContrastTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_matched_pairs_obey_label_surface_relation_and_identity(self):
        mod = RelationContrast(4, 2, positive_distance=1, negative_distance=.5)
        ids = torch.tensor([0])
        y, surface, valid = torch.tensor([0]), torch.zeros(1, 3), torch.ones(1, 2, dtype=torch.bool)
        # same document, far positive, close negative, far negative, close positive
        memory_ids, memory_y = torch.tensor([0, 1, 2, 3, 4]), torch.tensor([0, 0, 1, 1, 0])
        memory_surface = torch.tensor([[2.] * 3, [2.] * 3, [.2] * 3, [2.] * 3, [.1] * 3])
        memory_valid = torch.ones(5, 2, dtype=torch.bool)
        memory_valid[2, 1] = False
        pos, neg = mod.select_pairs(ids, y, surface, valid, memory_ids, memory_y, memory_surface, memory_valid)
        self.assertEqual(pos[0, 0].nonzero().flatten().tolist(), [1])
        self.assertEqual(neg[0, 0].nonzero().flatten().tolist(), [2])
        self.assertFalse(neg[0, 1].any())
        self.assertFalse(pos[:, :, 0].any())

    def test_summaries_keep_direction_exclude_self_and_separate_graphs(self):
        mod = RelationContrast(2, 3)
        h = torch.arange(10).float().view(5, 2)
        b = example()
        values, mask = mod.summarize(h, b)
        torch.testing.assert_close(values[0, 0], torch.cat((h[:2].mean(0), h[2])))
        self.assertEqual(mask.tolist(), [[True, True, False]])
        two = {**b, 'B': 2, 'bidx': torch.arange(2).repeat_interleave(5),
               'src': torch.cat((b['src'], b['src']+5)), 'dst': torch.cat((b['dst'], b['dst']+5)),
               'rel': b['rel'].repeat(2)}
        mixed, valid = mod.summarize(torch.cat((h, h+100)), two)
        torch.testing.assert_close(mixed[0], values[0])
        torch.testing.assert_close(mixed[1], mod.summarize(h+100, b)[0][0])
        global_mod = RelationContrast(2, 3, scope='global')
        self.assertEqual(sum(p.numel() for p in mod.parameters()), sum(p.numel() for p in global_mod.parameters()))
        global_value = global_mod.summarize(h, b)[0][0, 0]
        torch.testing.assert_close(global_value, torch.cat((h[:4].mean(0), h[b['dst'][:4]].mean(0))))

    def test_micro_batch_one_has_finite_nonzero_gradients_and_detached_memory(self):
        torch.manual_seed(7)
        mod = RelationContrast(4, 3, positive_distance=0, negative_distance=100)
        for i, label in enumerate([0, 1]):
            mod(torch.randn(5, 4), example(label, i))
        h = torch.randn(5, 4, requires_grad=True)
        loss, stats = mod(h, example(0, 2))
        self.assertEqual(stats['contrast_anchor_fraction'], 1)
        loss.backward()  # Also catches enqueue/autograd version-counter errors.
        self.assertGreater(float(h.grad.norm()), 0)
        self.assertGreater(float(mod.project.weight.grad.norm()), 0)
        self.assertTrue(torch.isfinite(h.grad).all())
        self.assertFalse(mod.keys.requires_grad)
        self.assertIsNone(mod.keys.grad_fn)
        self.assertEqual(set(mod.state_dict()), {'project.weight', 'project.bias'})

    def test_empty_support_and_one_class_do_not_create_nan_or_fake_pairs(self):
        mod = RelationContrast(4, 3, positive_distance=0)
        for i in range(4):
            h = torch.randn(5, 4, requires_grad=True)
            loss, stats = mod(h, example(0, i))
            self.assertEqual(float(loss.detach()), 0)
            self.assertEqual(stats['contrast_anchor_fraction'], 0)
            loss.backward()
            self.assertTrue(torch.isfinite(h.grad).all())
        b = example(1, 9)
        b['dst'] = b['src'].clone()
        loss, stats = mod(torch.randn(5, 4), b)
        self.assertEqual(float(loss.detach()), 0)
        self.assertEqual(stats['contrast_anchor_fraction'], 0)

    def test_memory_wrap_reset_and_plain_sampling_preserve_global_rng(self):
        mod = RelationContrast(4, 3, pairing='plain', capacity=3, pairs=1)
        for i in range(5):
            mod(torch.randn(5, 4), example(i % 2, i))
        self.assertEqual(set(mod.sample_ids.tolist()), {2, 3, 4})
        self.assertEqual(mod.size, 3)
        saved_rng = torch.get_rng_state().clone()
        mod.select_pairs(torch.tensor([10]), torch.tensor([0]), torch.zeros(1, 3),
            torch.ones(1, 3, dtype=torch.bool), mod.sample_ids, mod.labels, mod.surface, mod.valid)
        self.assertTrue(torch.equal(saved_rng, torch.get_rng_state()))
        mod.reset_memory()
        self.assertEqual(mod.size, 0)

    def test_source_scaling_fits_only_supplied_training_rows_and_checks_alignment(self):
        with TemporaryDirectory() as tmp:
            source = Path(tmp)/'train.json'
            rows = [dict(text='one two one two', label=0), dict(text='one two three', label=1)]
            source.write_text('\n'.join(json.dumps(row) for row in rows), encoding='utf-8')
            ds = SimpleNamespace(G=2, y=torch.tensor([0., 1.]), nn=torch.tensor([4, 3]))
            tokenizer = SimpleNamespace(make_doc=lambda s: [SimpleNamespace(text=w) for w in s.split()])
            with patch('spacy.load', return_value=tokenizer):
                integration.prepare_source(ds, source)
            torch.testing.assert_close(ds.contrast_surface.mean(0), torch.zeros(3), atol=1e-6, rtol=0)
            self.assertEqual(ds.contrast_metadata['file_sha256'], ev.sha256(source))
            self.assertEqual(ds.contrast_metadata['fitted_on'], 'training_only')
            ds.nn[0] = 100
            with patch('spacy.load', return_value=tokenizer), self.assertRaisesRegex(ValueError, 'token count'):
                integration.prepare_source(ds, source)

    def test_defaults_and_protocol_validation(self):
        defaults = build_parser().parse_args([])
        self.assertEqual((defaults.contrast_mode, defaults.select, defaults.val_aug), ('none', 'lossaug', 'swap'))
        with TemporaryDirectory() as tmp:
            args = args_for(tmp)
            validate_args(args)
            args.val_aug = 'swap'
            with self.assertRaisesRegex(ValueError, 'clean validation'):
                validate_args(args)
            args = args_for(tmp)
            args.epochs = args.contrast_warmup_epochs
            with self.assertRaisesRegex(ValueError, 'warmup'):
                validate_args(args)

    def test_warmup_preserves_baseline_forward_and_auxiliary_initialization_rng(self):
        with TemporaryDirectory() as tmp:
            args = args_for(tmp)
            train = SimpleNamespace(G=1, R=3, contrast_surface=torch.zeros(1, 3))
            model = build_model(args, 'baseline', 3).train()
            b = {**example(), 'x': torch.randn(5, 768), 'st': torch.zeros(5, 3, dtype=torch.long),
                 'gf': torch.zeros(1, 8)}
            state = torch.get_rng_state().clone()
            auxiliary = integration.build(args, train, torch.device('cpu'), 5)
            self.assertTrue(torch.equal(state, torch.get_rng_state()))
            plain, plain_loss, _ = training_forward(model, b, args)
            torch.set_rng_state(state)
            warmup, warmup_loss, stats = training_forward(model, b, args, auxiliary=auxiliary, epoch=1)
            torch.testing.assert_close(plain, warmup, rtol=0, atol=0)
            torch.testing.assert_close(plain_loss, warmup_loss, rtol=0, atol=0)
            self.assertEqual(stats['contrast_weight'], 0)

    def test_auxiliary_loss_stays_float32_under_autocast(self):
        mod = RelationContrast(4, 3, positive_distance=0, negative_distance=100)
        for i in range(3):
            with torch.autocast('cpu', dtype=torch.bfloat16):
                loss, _ = mod(torch.randn(5, 4, requires_grad=True), example(i % 2, i))
            self.assertEqual(loss.dtype, torch.float32)
            loss.backward()
            self.assertTrue(torch.isfinite(mod.project.weight.grad).all())

    def test_training_updates_shared_network_once_and_checkpoint_needs_no_aux_at_inference(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            rng = np.random.default_rng(7)
            b = example()
            payload = dict(all_token_embeddings=[rng.normal(size=(5, 768)).astype('f') for _ in range(8)],
                           all_edge_index=[torch.stack((b['src'], b['dst'])).numpy()]*8,
                           all_edge_type=[b['rel'].numpy()]*8, y=[0, 1]*4)
            graph = root/'tiny.pkl'
            graph.write_bytes(pickle.dumps(payload))
            ds = GraphSet(graph, R=3, mode='low', verbose=False)
            ds.contrast_surface = torch.zeros(8, 3)
            ds.contrast_metadata = dict(fitted_on='training_only', samples=8)
            args = args_for(root)
            validate_args(args)
            calls = []
            original = Net.encode_nodes
            def counted(model, *pos, **kw):
                if model.training:
                    calls.append(1)
                return original(model, *pos, **kw)
            with patch.object(Net, 'encode_nodes', counted):
                train_one(args, 'baseline', 5, ds, ds, 'unit-contrast', {})
            self.assertEqual(len(calls), 16)  # 8 graphs x 2 epochs; micro batch 1.
            record = ev.read_json(root/'v3_baseline_dual_seed5.train.json')
            self.assertTrue(record['complete'])
            self.assertGreaterEqual(record['best_ema_epoch'], args.select_start_epoch)
            self.assertEqual(record['history'][0]['evidence']['contrast_weight'], 0)
            self.assertGreater(record['history'][1]['evidence']['contrast_anchor_fraction'], 0)
            self.assertTrue(all(r['ema_val_swap_loss'] is None for r in record['history']))
            path = root/'v4_contrast_relation_matched_ema_seed5.pt'
            (root/'v3_baseline_ema_seed5.pt').rename(path)
            config = ev.make_config(SimpleNamespace(variant='baseline', weights='ema', train_domain='hc3',
                checkpoint_dir=root, seeds=[5], device='cpu', batch_size=2, struct_mode='low', graph_budget_root=None))
            _, checkpoint, model = ev._load_model(config, 5, 'cpu')
            self.assertIs(type(model), Net)
            self.assertFalse(checkpoint['training_auxiliary']['inference_required'])
            self.assertEqual(set(checkpoint['state']), set(build_model(args, 'baseline', 3).state_dict()))
            report = ev.infer_checkpoint(config, 5, graph, 8, 'unit')
            expected = predict(model, ds, torch.device('cpu'), checkpoint['gm'], checkpoint['gs'], bs=1)
            np.testing.assert_allclose(report['p_human'], expected, atol=1e-6)
            self.assertEqual(report['contrast_mode'], 'relation_matched')
            self.assertEqual(report['model'], 'v4_contrast_relation_matched_ema')
            # Auxiliary training is also supported by the single-checkpoint CLI.
            from train_v3 import train_one as train_single
            train_single(args, 'baseline', 5, ds, ds, 'unit-single', {})
            self.assertTrue(torch.load(root/'v3_baseline_seed5.pt', weights_only=True)['training_complete'])

    def test_v4_wrapper_reuses_a1_and_exports_complete_contrast_archive(self):
        import train_v4
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            a1 = root/'a1_seed2026.pt'
            a1.write_bytes(b'existing A1')
            def command(cmd, **kw):
                args = build_parser().parse_args(cmd[2:])
                validate_args(args)
                self.assertEqual(args.contrast_mode, 'relation_matched')
                self.assertEqual((args.batch_size, args.micro_batch_size), (1, 1))
                ema = args.output_dir/'v3_baseline_ema_seed2026.pt'
                ema.write_bytes(b'EMA')
                (args.output_dir/'v3_baseline_raw_seed2026.pt').write_bytes(b'RAW')
                ev.write_json(args.output_dir/'v3_baseline_dual_seed2026.train.json',
                    dict(complete=True, checkpoint_sha256={'ema': ev.sha256(ema)},
                         provenance={'config': {k: v for k, v in vars(args).items() if not isinstance(v, Path)}}))
            argv = ['train_v4.py', '--output-dir', str(root/'out'), '--feature-cache', str(root/'cache'),
                    '--a1-checkpoint', str(a1), '--contrast-mode', 'relation_matched',
                    '--v3-select', 'loss', '--v3-select-start-epoch', '2', '--v3-val-aug', 'none']
            with patch('sys.argv', argv), patch.object(train_v4.torch.cuda, 'is_available', return_value=True), \
                 patch.object(train_v4.AutoConfig, 'from_pretrained', return_value=SimpleNamespace(_commit_hash='unit')), \
                 patch.object(train_v4.AlignedScorer, 'load_a1'), \
                 patch.object(train_v4, 'prepare_graphs', return_value=root) as graphs, \
                 patch.object(train_v4, 'fit_a1') as fit, \
                 patch.object(train_v4.subprocess, 'run', side_effect=command):
                train_v4.main()
            fit.assert_not_called()
            self.assertFalse(graphs.call_args.kwargs['prepare_a1'])
            prefix = 'v4_contrast_relation_matched'
            dest = root/'out/seed2026'
            with ZipFile(dest/f'{prefix}_hc3_seed2026.zip') as z:
                self.assertEqual(z.read(f'{prefix}_ema_seed2026.pt'), b'EMA')
                self.assertEqual(z.read('a1_seed2026.pt'), b'existing A1')
                self.assertIn('v3_baseline_dual_seed2026.train.json', z.namelist())


if __name__ == '__main__':
    unittest.main()
