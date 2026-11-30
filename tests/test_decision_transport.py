import copy
import random
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import spacy
import torch

from decision_transport import align_spans, collate, edit_text, transport_loss
from model.QuangV3 import Net
from train_v4_decision_transport import fit, load_teacher, teacher_targets, initialize_student


class TransportTests(unittest.TestCase):
    def test_provenance_survives_repetition_and_deletion(self):
        nlp = spacy.blank('en')
        doc = nlp('same same words stay here.')
        for kind in ('replace', 'delete', 'insert', 'repeat'):
            edited, spans = edit_text(doc, ['other'], kind, .4, random.Random(3))
            new = nlp(edited)
            pairs = align_spans(new, spans)
            self.assertEqual(len(set(pairs[:,0].tolist())), len(pairs))
            self.assertEqual(len(set(pairs[:,1].tolist())), len(pairs))
            for a,b in pairs.tolist():
                self.assertEqual(doc[a].text, new[b].text)
            if kind in ('replace','delete'):
                self.assertLess(len(pairs), len(doc))
            else:
                self.assertEqual(len(pairs), len(doc))

    def test_only_decision_direction_is_penalized(self):
        h = torch.tensor([[0.,3.]], requires_grad=True)
        t = torch.zeros_like(h, requires_grad=True)
        g = torch.tensor([[1.,0.]], requires_grad=True)
        pairs = torch.tensor([[0,0]])
        loss = transport_loss(h,t,g,pairs,'decision')
        self.assertEqual(loss.item(),0)
        self.assertGreater(transport_loss(h,t,g,pairs,'full').item(),0)
        loss.backward()
        self.assertIsNone(t.grad); self.assertIsNone(g.grad)
        self.assertEqual(transport_loss(h,t,g,torch.empty(0,2,dtype=torch.long),'decision').item(),0)

    def test_gradient_points_back_to_teacher_and_ignores_unmatched_nodes(self):
        h = torch.tensor([[2.,3.],[8.,8.]], requires_grad=True)
        loss = transport_loss(h,torch.zeros(1,2),torch.tensor([[1.,0.]]),torch.tensor([[0,0]]),'decision')
        loss.backward()
        self.assertGreater(h.grad[0,0].item(),0)
        self.assertEqual(h.grad[0,1].item(),0)
        self.assertTrue(torch.equal(h.grad[1],torch.zeros(2)))

    def test_microbatch_accumulation_matches_full_batch(self):
        torch.manual_seed(1)
        net = Net(2,d=8,nb=2,L=1,p=0,p_in=0,use_struct=False)
        graphs = [dict(x=torch.randn(3,768),src=torch.arange(3),dst=torch.tensor([0,0,1]),
                       rel=torch.tensor([0,1,0]),y=float(i%2)) for i in range(3)]
        b,_ = collate(graphs,'cpu')
        torch.nn.functional.binary_cross_entropy_with_logits(net(b),b['y']).backward()
        full = net.proj.weight.grad.clone()
        net.zero_grad()
        for group in (graphs[:2],graphs[2:]):
            b,_ = collate(group,'cpu')
            (torch.nn.functional.binary_cross_entropy_with_logits(net(b),b['y'],reduction='sum')/3).backward()
        self.assertTrue(torch.allclose(full,net.proj.weight.grad,atol=1e-6,rtol=1e-4))

    def test_training_and_checkpoint_roundtrip(self):
        torch.manual_seed(4)
        torch.set_num_threads(1)
        net = Net(3,d=8,nb=2,L=1,p=0,p_in=0,use_struct=False)
        records = []
        for i in range(8):
            g = dict(x=torch.randn(4,768),src=torch.arange(4),dst=torch.tensor([0,0,1,2]),
                     rel=torch.tensor([0,1,2,0]),y=float(i%2))
            noisy = copy.deepcopy(g); noisy['x'] += .1
            records.append(dict(clean=g,edited=noisy,pairs=torch.tensor([[j,j] for j in range(4)]),
                                kind=('replace','delete','insert','repeat')[i%4]))
        targets = teacher_targets(net,records,'cpu')
        b,_ = collate([r['clean'] for r in records[:2]],'cpu')
        self.assertTrue(torch.equal(net(b),net.read_nodes(net.encode_nodes(b),b)))
        before = copy.deepcopy(net.state_dict())
        a = dict(seeds=[2026],train_file='hc3_train',struct=0,gfeat=0,readout='pool3',aug='none',
                 hidden=8,num_bases=2,layers=1,dropout=0.,in_dropout=0.,edge_drop=0.)
        ck = dict(args=a,R=3,gm=torch.zeros(8),gs=torch.ones(8),struct_mode='low',
                  state=before,weight_source='ema',training_complete=True)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); teacher = root/'teacher.pt'; torch.save(ck,teacher)
            args = SimpleNamespace(seed=2026,epochs=1,batch_size=3,micro_batch_size=2,
                                   val_batch_size=3,lr=.001,ema_decay=.5,mode='decision',
                                   transport_weight=.1,teacher_checkpoint=teacher,initialization='finetune')
            fit(args,ck,net,records,records,targets,'cpu',root)
            self.assertTrue(torch.equal(before['mlp.0.weight'],net.state_dict()['mlp.0.weight']))
            self.assertTrue(torch.equal(before['gate.weight'],net.state_dict()['gate.weight']))
            self.assertFalse(torch.equal(before['proj.weight'],net.state_dict()['proj.weight']))
            saved, restored = load_teacher(root/'v3_baseline_ema_seed2026.pt',2026,'cpu')
            self.assertTrue(saved['training_complete'])
            self.assertTrue(torch.isfinite(restored(b)).all())
            with self.assertRaises(ValueError):
                load_teacher(teacher,2025,'cpu')

            # Fresh student: custom RGCN bases and the readout must be random,
            # independent of teacher weights; all layers train together.
            fixed_teacher = copy.deepcopy(net).eval().requires_grad_(False)
            snapshot = copy.deepcopy(fixed_teacher.state_dict())
            student = initialize_student(fixed_teacher, 'scratch', 90)
            same = initialize_student(fixed_teacher, 'scratch', 90)
            self.assertTrue(all(p.requires_grad for p in student.parameters()))
            for key in ('proj.weight', 'layers.0.V', 'mlp.0.weight', 'gate.weight'):
                self.assertFalse(torch.equal(snapshot[key], student.state_dict()[key]))
                self.assertTrue(torch.equal(same.state_dict()[key], student.state_dict()[key]))
            fresh = copy.deepcopy(student.state_dict())
            scratch_dir = root / 'scratch'; scratch_dir.mkdir()
            args.initialization = 'scratch'
            fit(args,ck,student,records,records,targets,'cpu',scratch_dir)
            for key in ('proj.weight', 'layers.0.V', 'mlp.0.weight', 'gate.weight'):
                self.assertFalse(torch.equal(fresh[key],student.state_dict()[key]))
            for key, value in fixed_teacher.state_dict().items():
                self.assertTrue(torch.equal(value,snapshot[key]))
            saved, _ = load_teacher(scratch_dir/'v3_baseline_ema_seed2026.pt',2026,'cpu')
            self.assertGreater(saved['best_epoch'],0)
            self.assertEqual(saved['transport_config']['initialization'],'scratch')


if __name__ == '__main__':
    unittest.main()
