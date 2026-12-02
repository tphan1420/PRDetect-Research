"""Compare original and background A1 using the same EMA and graph per split."""
import argparse
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

import evaluate_v3_quang as ev
from v3_a1_fusion import AlignedScorer, labels_from, read_source, source_digest
from v4 import CheckpointPair, write_csv


def evaluate(args):
    pair = CheckpointPair.load(args.checkpoint_dir, args.seed, args.device, args.batch_size)
    bundle = torch.load(pair.a1, map_location="cpu", weights_only=True)
    if bundle.get("format") != "a1_background_v1":
        raise ValueError("Expected a trained background readout checkpoint")
    scorer = AlignedScorer(pair.a1, args.device, revision=bundle["signature"]["encoder_revision"])
    graph_model = scorer.graph
    if not hasattr(graph_model, "background_readout"):
        raise ValueError("Expected a trained background readout checkpoint")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    cases = ev.benchmark_cases("full", "hc3")
    if args.suite == "three":
        cases = [c for c in cases if (c.suite, c.condition) in
                 {("table2", "Original"), ("table3", "Original"), ("table4", "Replace 25%")}]
    results = []
    for relative in dict.fromkeys(c.source for c in cases):
        source = ev.REPO / relative
        rows = read_source(source)
        truth = labels_from(rows)
        old, new, coverage, evidence = [], [], [], []
        texts = list(dict.fromkeys(r["text"] for r in rows))
        scores = {}
        for i, doc in enumerate(scorer.nlp.pipe(texts, batch_size=16), 1):
            with torch.inference_mode():
                x, edges, relations = scorer.aligned_graph(doc)
                h = graph_model.conv2(graph_model.conv1(x, edges, relations).relu(), edges, relations).relu()
                original = graph_model.fc(h).mean()
                value, support = graph_model.background_readout.summarize(h)
                probability = graph_model.background_readout.probability(value, support, original)
                scores[doc.text] = tuple(float(t) for t in (original.sigmoid(), probability, support, value))
            if i % 100 == 0:
                print(f"{source.stem}: {i}/{len(texts)}", flush=True)
        for row in rows:
            a, b, c, d = scores[row["text"]]
            old.append(a)
            new.append(b)
            coverage.append(c)
            evidence.append(d)
        with TemporaryDirectory(dir=args.output_dir) as temporary:
            local = ev.REPO / "roberta-base"
            if (local / "vocab.json").is_file():
                (Path(temporary) / "roberta-base").symlink_to(local, target_is_directory=True)
            subprocess.run([sys.executable, str(ev.REPO / "building_graph.py"), "--file", str(source)],
                           cwd=temporary, check=True)
            ema = ev.infer_checkpoint(pair.config, args.seed, Path(temporary) / "graph_data" / f"{source.stem}.pkl",
                                      len(rows), source_digest(source))
        if not np.array_equal(truth, ema["y_true"]):
            raise ValueError("EMA and A1 labels differ")
        # EMA reports and collected A1 scores are Python lists. Metrics require
        # elementwise array comparisons, including for the three solo branches.
        ema_probability = np.asarray(ema["p_human"], dtype=np.float64)
        old_probability = np.asarray(old, dtype=np.float64)
        new_probability = np.asarray(new, dtype=np.float64)
        predictions = dict(ema=ema_probability, a1_original=old_probability, a1_background=new_probability,
                           v4_original=old_probability * ema_probability,
                           v4_background=new_probability * ema_probability)
        for case in [c for c in cases if c.source == relative]:
            for branch, probability in predictions.items():
                results.append(dict(table=case.suite, condition=case.condition, seed=args.seed, branch=branch,
                                    **ev.score_probabilities(truth, probability, 0.5)))
        ev.write_json(args.output_dir / f"{source.stem}_predictions.json", dict(seed=args.seed,
                      source_sha256=source_digest(source), ema_sha256=pair.ema_sha256, a1_sha256=pair.a1_sha256,
                      original_a1_sha256=bundle["source_a1_sha256"],
                      y_true=truth.tolist(), probabilities={k: list(map(float, v)) for k,v in predictions.items()},
                      coverage=coverage, evidence=evidence, threshold=0.5))
        write_csv(args.output_dir / "branches_by_seed.csv", results)
        ev.write_json(args.output_dir / "results.json", results)
    ev.write_json(args.output_dir / "evaluation_config.json", dict(ema_config=pair.config, suite=args.suite,
                  a1_sha256=pair.a1_sha256, threshold=0.5))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--suite", choices=("three", "full"), default="three")
    evaluate(p.parse_args())
