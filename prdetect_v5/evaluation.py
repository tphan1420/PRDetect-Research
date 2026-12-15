"""Full Table 2/3/4 evaluation, no model or threshold selection on test."""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score, recall_score, roc_auc_score

from evaluate_v3_quang import benchmark_cases
from v3_a1_fusion import source_digest
from .checkpoints import read_full, save_json
from .training import predict


def metrics(y, z):
    if not np.isfinite(z).all():
        raise FloatingPointError('Non-finite logits')
    pred = z >= 0
    return dict(accuracy=accuracy_score(y, pred), auc=roc_auc_score(y, z),
                f1_human=f1_score(y, pred, zero_division=0), recall_ai=recall_score(y, pred, pos_label=0),
                recall_human=recall_score(y, pred, pos_label=1))


def evaluate(legacy_store, head_store, builder, repo, out, seeds, batch_size=8, reference=None):
    repo, out = Path(repo), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rows, cache, predictions, provenance = [], {}, {s: {} for s in seeds}, {}
    for case in benchmark_cases('full', 'hc3'):
        source = repo / case.source
        split = source.stem
        digest = source_digest(source)
        if split not in cache:
            cache[split] = {}
            with builder.temporary(source) as graphs:
                for seed in seeds:
                    model, revision, entry = read_full(legacy_store, head_store, seed, builder.device)
                    if revision != builder.revision:
                        raise ValueError('Feature/model encoder revision mismatch')
                    provenance[seed] = entry
                    y, legacy, aligned = predict(model, graphs, builder.device, batch_size, full=True)
                    scores = dict(legacy=legacy, aligned=aligned, full=np.minimum(legacy, aligned))
                    cache[split][seed] = (y, scores)
                    predictions[seed][split] = dict(y=y.tolist(), source_sha256=digest,
                        **{name + '_logit': z.tolist() for name, z in scores.items()})
                    save_json(out / f'seed{seed}/predictions.json', predictions[seed])
                    del model
                # Drop caller's reference as well as GraphBuilder's reference.
                del graphs
            if builder.device.type == 'cuda':
                torch.cuda.empty_cache()
        for seed in seeds:
            y, scores = cache[split][seed]
            common = dict(seed=seed, table=case.suite, condition=case.condition, split=split,
                          source_sha256=digest, samples=len(y))
            for name, z in scores.items():
                rows.append(dict(**common, model=name, **metrics(y, z)))
            if reference is not None:
                expected = reference['test_hashes'][split]
                if expected != digest:
                    raise ValueError('PRDetect reference source mismatch')
                value = reference['accuracy'][f'{seed}|{case.suite}|{case.condition}']
                rows.append(dict(**common, model='prdetect_retrained', accuracy=value))
        pd.DataFrame(rows).to_csv(out / 'results_by_seed.csv', index=False)
    frame = pd.DataFrame(rows)
    columns = ['accuracy', 'f1_human', 'auc', 'recall_ai', 'recall_human']
    summary = frame.groupby(['table', 'condition', 'model'])[columns].agg(['mean', 'std', 'count'])
    eligible = frame[~((frame.table == 'table4') & (frame.condition == 'Original'))]
    by_seed = eligible.groupby(['seed', 'table', 'model'])[columns].mean().reset_index()
    by_seed.to_csv(out / 'table_average_by_seed.csv', index=False)
    table_summary = by_seed.groupby(['table', 'model'])[columns].agg(['mean', 'std', 'count'])
    for result in (summary, table_summary):
        for metric in columns:
            result[(metric, 'mean')] *= 100
            result[(metric, 'std')] *= 100
    summary.to_csv(out / 'summary_metrics_percent.csv')
    table_summary.to_csv(out / 'table_average_metrics_percent.csv')
    save_json(out / 'manifest.json', dict(seeds=list(seeds), checkpoints=provenance,
        revision=builder.revision, decision='min(zL,zA) >= 0', preprocessing='none',
        table4_average_excludes_original=True))
    return frame
