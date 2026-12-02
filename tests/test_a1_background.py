import tempfile
import unittest
from pathlib import Path

import torch

from model.A1Background import BackgroundReadout


class BackgroundTests(unittest.TestCase):
    def head(self):
        head = BackgroundReadout(input_dim=2, dim=2, components=1)
        head.projection.copy_(torch.eye(2))
        head.means[0].fill_(-1)
        head.means[1].fill_(1)
        return head

    def test_density_matches_distribution(self):
        head = self.head()
        h = torch.tensor([[0.4, 0.1]])
        logs, background = head.density_logs(h)
        expected = torch.distributions.Normal(head.means[1, 0], torch.ones(2)).log_prob(h).sum()
        self.assertTrue(torch.allclose(logs[0, 1], expected))
        expected_background = torch.distributions.StudentT(3, torch.zeros(2), torch.ones(2)*2).log_prob(h).sum()
        self.assertTrue(torch.allclose(background[0], expected_background))

    def test_unknown_evidence_falls_back(self):
        head = self.head()
        evidence, coverage = head.summarize(torch.full((5, 2), 10000.0))
        self.assertLess(abs(evidence.item()), 1e-5)
        self.assertLess(coverage.item(), 1e-5)
        original = torch.tensor(2.0)
        self.assertTrue(torch.allclose(head.probability(evidence, coverage, original), original.sigmoid()))

    def test_symmetric_and_bounded(self):
        head = self.head()
        a, c = head.summarize(torch.ones(5, 2))
        b, d = head.summarize(-torch.ones(5, 2))
        self.assertTrue(torch.allclose(a, -b))
        self.assertTrue(torch.allclose(c, d))
        self.assertLessEqual(abs(a.item()), 5)

    def test_training_and_checkpoint_roundtrip(self):
        from model.RGCN import RGCN2
        from v3_a1_fusion import AlignedScorer
        backbone = RGCN2(input_dim=2, hidden_dim=3, output_dim=2, num_relations=2, num_bases=1)
        head = self.head()
        head.probability(torch.tensor(1.), torch.tensor(.8), torch.tensor(0.)).backward()
        self.assertTrue(torch.isfinite(head.bias.grad))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "a1.pt"
            torch.save(dict(format="a1_background_v1", backbone=backbone.state_dict(),
                            config=head.config, readout=head.state_dict()), path)
            graph = AlignedScorer.load_a1(path, "cpu")
            inputs = (torch.ones(4, 2), torch.tensor([[0,1,2],[1,2,3]]), torch.tensor([0,1,0]))
            value = AlignedScorer.a1_logit(graph, inputs)
            self.assertTrue(torch.isfinite(torch.tensor(value)))
            h = graph.conv2(graph.conv1(*inputs).relu(), *inputs[1:]).relu()
            expected = graph.background_readout(h, graph.fc(h).mean()).item()
            self.assertAlmostEqual(value, expected, places=5)


if __name__ == "__main__":
    unittest.main()
