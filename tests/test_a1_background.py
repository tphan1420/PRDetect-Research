import tempfile
import unittest
import json
from types import SimpleNamespace
from unittest.mock import patch
from pathlib import Path

import torch

from model.A1Background import BackgroundReadout


class BackgroundTests(unittest.TestCase):
    def test_evaluation_writes_all_branches_from_list_predictions(self):
        import evaluate_v4_a1_background as evaluation
        # Exercise metrics + JSON/CSV export without models, downloads or graphs.
        readout = SimpleNamespace(summarize=lambda h: (h.mean(), torch.tensor(1.0)),
                                 probability=lambda value, support, original: original.sigmoid())
        graph = SimpleNamespace(conv1=lambda x, *args: x, conv2=lambda x, *args: x,
                                fc=lambda h: h, background_readout=readout)
        scorer = SimpleNamespace(graph=graph, nlp=SimpleNamespace(
            pipe=lambda texts, **kwargs: [SimpleNamespace(text=t) for t in texts]),
            aligned_graph=lambda doc: (torch.tensor([[0.0 if doc.text == "ai" else 2.0]]), None, None))
        cases = [SimpleNamespace(suite=suite, condition=condition, source=source) for suite, condition, source in
                 [("table2", "Original", "hc3.json"), ("table3", "Original", "gpt.json"),
                  ("table4", "Replace 25%", "replace.json")]]
        pair = SimpleNamespace(a1=Path("a1.pt"), config={}, a1_sha256="new", ema_sha256="ema")
        bundle = dict(format="a1_background_v1", signature=dict(encoder_revision="revision"),
                      source_a1_sha256="original")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            args = SimpleNamespace(checkpoint_dir=root, output_dir=root / "results", seed=2026,
                                   device="cpu", batch_size=1, suite="three")
            with (patch.object(evaluation.CheckpointPair, "load", return_value=pair),
                  patch.object(evaluation.torch, "load", return_value=bundle),
                  patch.object(evaluation, "AlignedScorer", return_value=scorer),
                  patch.object(evaluation, "read_source", return_value=[dict(text="ai", label=0), dict(text="human", label=1)]),
                  patch.object(evaluation, "source_digest", return_value="source"),
                  patch.object(evaluation.ev, "REPO", root),
                  patch.object(evaluation.ev, "benchmark_cases", return_value=cases),
                  patch.object(evaluation.ev, "infer_checkpoint", return_value=dict(y_true=[0, 1], p_human=[0.2, 0.9])),
                  patch.object(evaluation.subprocess, "run")):
                evaluation.evaluate(args)
            results = json.loads((args.output_dir / "results.json").read_text())
            self.assertEqual(len(results), 15)
            self.assertEqual({r["branch"] for r in results},
                             {"ema", "a1_original", "a1_background", "v4_original", "v4_background"})
            self.assertTrue((args.output_dir / "branches_by_seed.csv").is_file())
            predictions = json.loads((args.output_dir / "hc3_predictions.json").read_text())["probabilities"]
            self.assertAlmostEqual(predictions["v4_background"][0], 0.1)
            self.assertEqual(next(r for r in results if r["branch"] == "a1_background")["accuracy"], 0.5)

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
