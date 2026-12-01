"""Numerical and pipeline checks for the clean-source edge interaction experiment."""
import copy
import itertools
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
from model.EdgeCovariance import EdgeCovariance, EdgeCovarianceNet
from model.QuangV3 import GraphSet, Net, predict
from train_v3 import build_parser, validate_args
from train_v3_dual_best import train_one


def batch():
    generator = torch.Generator().manual_seed(19)
    src = torch.tensor([0, 1, 2, 3, 4, 4, 5, 6, 7, 8, 9, 9])
    dst = torch.tensor([1, 2, 3, 4, 0, 4, 6, 7, 8, 9, 5, 9])
    return dict(x=torch.randn(10, 12, generator=generator), src=src, dst=dst,
                rel=torch.tensor([0, 0, 0, 1, 1, 2] * 2), bidx=torch.arange(2).repeat_interleave(5),
                B=2, st=torch.zeros(10, 3, dtype=torch.long), gf=torch.zeros(2, 8), y=torch.tensor([0., 1.]))


def split(b, i):
    keep = b['bidx'][b['src']] == i
    return dict(x=b['x'][i*5:(i+1)*5], src=b['src'][keep]-i*5, dst=b['dst'][keep]-i*5,
                rel=b['rel'][keep], bidx=torch.zeros(5, dtype=torch.long), B=1,
                st=b['st'][i*5:(i+1)*5], gf=b['gf'][i:i+1], y=b['y'][i:i+1])


class InteractionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_zero_gate_preserves_base_initialization_rng_and_forward(self):
        kwargs = dict(in_dim=12, d=8, nb=2, L=2, p=.2, p_in=.1, edge_drop=.1,
                      use_struct=False, use_gfeat=False)
        torch.manual_seed(71)
        base = Net(3, **kwargs)
        rng = torch.get_rng_state()
        torch.manual_seed(71)
        model = EdgeCovarianceNet(3, edgecov_rank=4, **kwargs)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        for key, value in base.state_dict().items():
            self.assertTrue(torch.equal(value, model.state_dict()[key]), key)
        b = batch()
        for train in (False, True):
            base.train(train)
            model.train(train)
            torch.manual_seed(32)
            expected = base(b)
            torch.manual_seed(32)
            torch.testing.assert_close(expected, model(b), rtol=0, atol=0)

    def test_centered_channel_cancels_documentwise_additive_feature_shift(self):
        torch.manual_seed(7)
        mod = EdgeCovariance(12, 3, rank=5)
        mod.gain.data.fill_(.7)
        b = batch()
        shift = torch.randn(2, 12) * 3
        args = [b[k] for k in ('src', 'dst', 'rel', 'bidx', 'B')]
        expected = mod(b['x'], *args)
        actual = mod(b['x'] + shift[b['bidx']], *args)
        self.assertGreater(float(expected.detach().abs().max()), 1e-4)
        torch.testing.assert_close(expected, actual, atol=3e-6, rtol=1e-4)
        # The ablation keeps the same parameters but removes this property.
        mod.centered = False
        self.assertGreater(float((mod(b['x'], *args)-mod(b['x']+shift[b['bidx']], *args)).detach().abs().max()), 1e-4)

    def test_pairing_signal_has_zero_expectation_under_endpoint_permutations(self):
        mod = EdgeCovariance(2, 1, rank=1)
        with torch.no_grad():
            mod.source.weight.copy_(torch.tensor([[1., 0.]]))
            mod.target.weight.copy_(torch.tensor([[0., 1.]]))
        h = torch.tensor([[1., 0.], [2., 0.], [4., 0.], [7., 0.],
                          [0., 1.], [0., 3.], [0., 4.], [0., 8.]])
        src, dst, rel, bidx = torch.arange(4), torch.arange(4, 8), torch.zeros(4, dtype=torch.long), torch.zeros(8, dtype=torch.long)
        values = []
        for perm in itertools.permutations(dst.tolist()):
            interaction, _, _ = mod.edge_statistics(h, src, torch.tensor(perm), rel, bidx, 1)
            values.append(interaction.mean())
        self.assertGreater(float(values[0].detach()), .1)
        self.assertAlmostEqual(float(torch.stack(values).detach().mean()), 0., places=6)

    def test_minibatch_and_microbatch_do_not_change_statistics_or_gradients(self):
        torch.manual_seed(5)
        model = EdgeCovarianceNet(3, in_dim=12, d=8, nb=2, L=2, p=0, p_in=0,
                                  use_struct=False, edgecov_rank=4).eval()
        for mod in model.edge_interactions:
            mod.gain.data.fill_(.5)
        separate = copy.deepcopy(model)
        b = batch()
        full = model(b)
        singles = torch.cat([separate(split(b, i)) for i in range(2)])
        torch.testing.assert_close(full, singles, rtol=1e-5, atol=1e-6)
        torch.nn.functional.binary_cross_entropy_with_logits(full, b['y']).backward()
        for i in range(2):
            item = split(b, i)
            (torch.nn.functional.binary_cross_entropy_with_logits(separate(item), item['y']) / 2).backward()
        for (name, param), other in zip(model.named_parameters(), separate.parameters()):
            torch.testing.assert_close(param.grad, other.grad, atol=2e-6, rtol=2e-4, msg=name)

    def test_node_permutation_equivariance(self):
        torch.manual_seed(3)
        model = EdgeCovarianceNet(3, in_dim=12, d=8, nb=2, L=1, p=0, p_in=0,
                                  use_struct=False, edgecov_rank=4).eval()
        model.edge_interactions[0].gain.data.fill_(.4)
        b = batch()
        permutation = torch.tensor([4, 2, 1, 0, 3, 8, 7, 9, 5, 6])
        inverse = permutation.argsort()
        moved = {**b, 'x': b['x'][permutation], 'bidx': b['bidx'][permutation],
                 'src': inverse[b['src']], 'dst': inverse[b['dst']]}
        torch.testing.assert_close(model(b), model(moved), atol=1e-6, rtol=1e-5)

    def test_empty_singleton_and_self_edges_have_finite_zero_correction(self):
        mod = EdgeCovariance(8, 3, rank=4)
        mod.gain.data.fill_(1)
        h = torch.randn(3, 8, requires_grad=True)
        for source, target, types in (([], [], []), ([0], [1], [0]), ([0, 1], [0, 1], [0, 0]),
                                     ([0, 1], [1, 2], [0, 1])):
            args = [torch.tensor(v, dtype=torch.long) for v in (source, target, types)]
            result = mod(h, *args, torch.zeros(3, dtype=torch.long), 1)
            self.assertTrue(torch.equal(result, torch.zeros_like(h)))
            result.sum().backward()
        self.assertTrue(torch.isfinite(h.grad).all())

    def test_bounded_correction_and_trainable_new_parameters(self):
        torch.manual_seed(23)
        mod = EdgeCovariance(12, 3, rank=4)
        b = batch()
        args = [b[k] for k in ('src', 'dst', 'rel', 'bidx', 'B')]
        opt = torch.optim.Adam(mod.parameters(), lr=.01)
        initial = mod.source.weight.detach().clone()
        for _ in range(4):
            opt.zero_grad()
            output = mod(b['x'], *args)
            (output - torch.ones_like(output)).square().mean().backward()
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in mod.parameters()))
            opt.step()
        self.assertFalse(torch.equal(initial, mod.source.weight))
        self.assertLessEqual(float(mod(b['x'], *args).detach().abs().max()), mod.max_gain)
        with torch.autocast('cpu', dtype=torch.bfloat16):
            self.assertTrue(torch.isfinite(mod(b['x'], *args)).all())

    def test_clean_training_save_load_and_prediction_roundtrip(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            rng = np.random.default_rng(5)
            payload = dict(all_token_embeddings=[rng.normal(size=(5, 768)).astype('f') for _ in range(4)],
                           all_edge_index=[np.array([[0, 1, 2, 3, 4], [1, 2, 3, 4, 4]])] * 4,
                           all_edge_type=[np.array([0, 0, 1, 1, 2])] * 4, y=[0, 1, 0, 1])
            graph = root / 'tiny.pkl'
            graph.write_bytes(pickle.dumps(payload))
            ds = GraphSet(graph, R=3, mode='low', verbose=False)
            args = build_parser().parse_args([
                '--device', 'cpu', '--epochs', '2', '--seeds', '5', '--struct', '0', '--aug', 'none',
                '--hidden', '8', '--num-bases', '2', '--layers', '1', '--message-mode', 'edgecov',
                '--edgecov-rank', '4', '--val-aug', 'none', '--select', 'loss',
                '--batch-size', '2', '--micro-batch-size', '1', '--val-batch-size', '2', '--output-dir', temp])
            validate_args(args)

            def clean_only(*positional, **kw):
                self.assertFalse(kw.get('aug_mode'))
                return predict(*positional, **kw)

            with patch('model.QuangV3.predict', side_effect=clean_only):
                train_one(args, 'baseline', 5, ds, ds, 'unit', {})
            record = json.loads((root/'v3_baseline_dual_seed5.train.json').read_text())
            self.assertTrue(record['complete'])
            self.assertTrue(all(r['ema_val_swap_loss'] is None for r in record['history']))
            saved = root / 'v4_edgecov_ema_seed5.pt'
            (root / 'v3_baseline_ema_seed5.pt').rename(saved)
            config = ev.make_config(SimpleNamespace(
                variant='baseline', weights='ema', train_domain='hc3', checkpoint_dir=root,
                seeds=[5], device='cpu', batch_size=2, struct_mode='low', graph_budget_root=None))
            _, checkpoint, model = ev._load_model(config, 5, 'cpu')
            self.assertIsInstance(model, EdgeCovarianceNet)
            self.assertEqual(checkpoint['args']['message_mode'], 'edgecov')
            self.assertTrue(checkpoint['training_complete'])
            expected = predict(model, ds, torch.device('cpu'), checkpoint['gm'], checkpoint['gs'], bs=1)
            actual = ev.infer_checkpoint(config, 5, graph, 4, 'unit')
            np.testing.assert_allclose(expected, actual['p_human'], atol=1e-6)
            self.assertEqual(actual['model'], 'v4_edgecov_ema')
            self.assertEqual(actual['message_mode'], 'edgecov')
            # The standalone trainer also supports clean validation, including
            # its history/console path when there is no swap loss to format.
            from train_v3 import train_one as train_single
            args.epochs = 1
            with patch('model.QuangV3.predict', side_effect=clean_only):
                train_single(args, 'baseline', 5, ds, ds, 'unit-single', {})
            single = torch.load(root/'v3_baseline_seed5.pt', weights_only=True)
            self.assertTrue(single['training_complete'])

    def test_invalid_validation_protocol_is_rejected_and_defaults_unchanged(self):
        defaults = build_parser().parse_args([])
        self.assertEqual((defaults.message_mode, defaults.val_aug, defaults.select),
                         ('standard', 'swap', 'lossaug'))
        with self.assertRaisesRegex(ValueError, 'lossaug'):
            validate_args(build_parser().parse_args(['--val-aug', 'none']))
        with self.assertRaisesRegex(ValueError, 'pool3'):
            validate_args(build_parser().parse_args(['--message-mode', 'edgecov', '--readout', 'evidence']))
        for bad in ('0', '-1', 'nan'):
            with self.assertRaises(ValueError):
                validate_args(build_parser().parse_args(['--edgecov-shrinkage', bad]))

    def test_v4_wrapper_reuses_a1_forwards_clean_protocol_and_exports_named_checkpoint(self):
        import train_v4
        for mode in ('edgecov', 'uncentered', 'standard'):
            with self.subTest(mode=mode), TemporaryDirectory() as tmp:
                root = Path(tmp)
                a1 = root / 'a1_seed2026.pt'
                a1.write_bytes(b'existing A1')

                def command(command, **kwargs):
                    args = build_parser().parse_args(command[2:])
                    validate_args(args)
                    self.assertEqual((args.message_mode, args.select, args.val_aug, args.aug, args.struct),
                                     (mode, 'loss', 'none', 'none', 0))
                    ema = args.output_dir / 'v3_baseline_ema_seed2026.pt'
                    ema.write_bytes(b'EMA')
                    (args.output_dir / 'v3_baseline_raw_seed2026.pt').write_bytes(b'RAW')
                    ev.write_json(args.output_dir / 'v3_baseline_dual_seed2026.train.json',
                                  dict(complete=True, checkpoint_sha256={'ema': ev.sha256(ema)},
                                       provenance={'config': {k: v for k, v in vars(args).items()
                                                              if not isinstance(v, Path)}}))

                argv = ['train_v4.py', '--output-dir', str(root/'out'), '--feature-cache', str(root/'cache'),
                        '--a1-checkpoint', str(a1), '--message-mode', mode,
                        '--v3-select', 'loss', '--v3-val-aug', 'none']
                with patch('sys.argv', argv), patch.object(train_v4.torch.cuda, 'is_available', return_value=True), \
                     patch.object(train_v4.AutoConfig, 'from_pretrained', return_value=SimpleNamespace(_commit_hash='unit')), \
                     patch.object(train_v4.AlignedScorer, 'load_a1'), \
                     patch.object(train_v4, 'prepare_graphs', return_value=root) as graphs, \
                     patch.object(train_v4, 'fit_a1') as fit, \
                     patch.object(train_v4.subprocess, 'run', side_effect=command):
                    train_v4.main()
                fit.assert_not_called()
                self.assertFalse(graphs.call_args.kwargs['prepare_a1'])
                dest = root / 'out/seed2026'
                public_name = 'v4_ema_seed2026.pt' if mode == 'standard' else f'v4_{mode}_ema_seed2026.pt'
                model_name = 'v4_abla1' if mode == 'standard' else f'v4_{mode}'
                with ZipFile(dest/f'{model_name}_hc3_seed2026.zip') as z:
                    self.assertEqual(z.read('a1_seed2026.pt'), b'existing A1')
                    self.assertEqual(z.read(public_name), b'EMA')
                    self.assertIn('v4_train.json', z.namelist())
                manifest = json.loads((dest/'manifest.json').read_text())
                self.assertEqual({r['file'] for r in manifest}, {public_name, a1.name})


if __name__ == '__main__':
    unittest.main()
