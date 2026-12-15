"""Shared notebook-16 suites: stream graph chunks, retain only predictions."""

import io
import json
import random
from collections import Counter
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

from evaluate_v3_quang import TRAINING_DOMAINS, benchmark_cases
from model.GCN2 import GCN2
from v3_a1_fusion import labels_from, read_source, source_digest

from .checkpoints import ArtifactStore, read_full, save_json, sha256
from .config import ROBERTA_REVISION, SEEDS
from .data import GraphBuilder
from .evaluation import metrics
from .training import predict

DATA = Path('data')
GPT = DATA / 'original_text/benchmarks/gpt35_mixed'
MATCHED = DATA / 'perturbed_text/matched/lexical_synonym'
RAID = DATA / 'original_text/benchmarks/raid'
SHORT_BINS = ((10, 20), (20, 40), (40, 60), (60, 80), (80, 100))


@dataclass(frozen=True)
class StudyCase:
    group: str
    condition: str
    source: Path
    domain: str
    exclude_source_overlap: bool = False
    parent_sha256: str | None = None
    paper_accuracy: float | None = None

    @property
    def id(self):
        return f'{self.group}__{self.source.stem}'


def normalize(text):
    return ' '.join(text.split())


def source_exclusions(repo):
    return {
        normalize(row['text'])
        for domain in TRAINING_DOMAINS.values()
        for key in ('train_source', 'val_source')
        for row in read_source(repo / domain[key])
    }


def build_short_cases(repo, out, excluded, *, per_label=100, selection_seed=1604):
    """Use the same held-out parent documents in every bin, not filenames as lengths."""
    source = repo / GPT / 'gpt3.5_mixed_test_split.json'
    rows = read_source(source)
    rng = random.Random(selection_seed)
    parents = {0: [], 1: []}
    seen = set()
    for index, (row, label) in enumerate(zip(rows, labels_from(rows))):
        text = normalize(row['text'])
        if text not in excluded and text not in seen and len(text.split()) >= SHORT_BINS[-1][1] - 1:
            parents[int(label)].append((index, text.split()))
            seen.add(text)
    if min(map(len, parents.values())) < per_label:
        raise ValueError('Not enough unique, held-out long documents per class')
    parents = [(label, index, words, rng.randrange(len(words) - 98))
               for label, candidates in parents.items()
               for index, words in rng.sample(candidates, per_label)]
    digest = source_digest(source)
    out.mkdir(parents=True, exist_ok=True)
    cases = []
    for low, high in SHORT_BINS:
        path = out / f'gpt35_short_verified_{low}_{high}.jsonl'
        records = []
        for label, index, words, start in parents:
            length = rng.randrange(low, high)
            text = ' '.join(words[start:start + length])
            records.append(dict(text=text, label=label, parent_index=index,
                                start=start, whitespace_words=length))
        path.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in records),
                        encoding='utf-8')
        cases.append(StudyCase('short_verified', f'[{low}, {high})', path, 'gpt35', True, digest))
    return cases


def study_cases(suite, repo, out, *, hc3_matched_original=None, raid_extras=()):
    repo, out = Path(repo), Path(out)
    cases, unavailable = [], []
    if suite == 'transfer_matched':
        published = ((.9656, .9630, .9632, .9656, .9638),
                     (.877, .878, .873, .869, .870))
        for case, accuracy in zip(benchmark_cases('table2_table3', 'gpt35'), sum(published, ())):
            cases.append(StudyCase(case.suite + '_gpt_train', case.condition,
                                   repo / case.source, 'gpt35', paper_accuracy=accuracy))
        if hc3_matched_original:
            cases.append(StudyCase('matched_hc3', 'Original', Path(hc3_matched_original),
                                   'hc3', True, paper_accuracy=.9338))
        else:
            unavailable.append('matched_hc3 Original: exact author file not supplied')
        cases.append(StudyCase('matched_gpt35', 'Original',
                               repo / DATA / 'original_text/derived/matched/matched_gpt3.5_mixed_test_split.json',
                               'gpt35', True, paper_accuracy=.954))
        for rate, hc3, gpt35 in ((5, .9190, .955), (30, .9022, .956)):
            cases += [
                StudyCase('matched_hc3', f'Synonym {rate}%',
                          repo / MATCHED / f'matched_hc3_test_adj_{rate}_synonym_replace.json',
                          'hc3', True, paper_accuracy=hc3),
                StudyCase('matched_gpt35', f'Synonym {rate}%',
                          repo / MATCHED / f'matched_gpt3.5_mixed_test_adj_{rate}_synonym_replace.json',
                          'gpt35', True, paper_accuracy=gpt35),
            ]
    elif suite in ('raid_short', 'raid', 'short'):
        if suite != 'short':
            for name in ('raid_llama_greedy_test', 'raid_llama_sampling_test', 'raid_mistral_test'):
                cases.append(StudyCase('raid_local_subset', name, repo / RAID / f'{name}.json', 'hc3', True))
            for source in raid_extras:
                source = Path(source)
                cases.append(StudyCase('raid_extra_subset', source.stem, source, 'hc3', True))
        if suite != 'raid':
            cases.append(StudyCase('short_author_files', 'Original', repo / GPT / 'gpt3.5_mixed_test_split.json',
                                   'gpt35', paper_accuracy=.961))
            for (low, high), accuracy in zip(SHORT_BINS, (.585, .685, .690, .670, .675)):
                cases.append(StudyCase('short_author_files', f'Published file {low}_{high}',
                                       repo / GPT / f'gpt3.5_mixed_test_{low}_{high}.json',
                                       'gpt35', paper_accuracy=accuracy))
            cases.extend(build_short_cases(repo, out / 'short_sources', source_exclusions(repo)))
    else:
        raise ValueError(f'Unknown suite: {suite}')
    if len({case.id for case in cases}) != len(cases):
        raise ValueError('Duplicate benchmark case IDs')
    return cases, unavailable


def clean_case_rows(case, excluded):
    rows = read_source(case.source)
    labels = labels_from(rows)
    kept, indices, seen = [], [], {}
    removed = Counter()
    for index, (row, label) in enumerate(zip(rows, labels)):
        key = normalize(row['text'])
        if case.exclude_source_overlap and key in excluded:
            removed['train_or_validation_exact_overlap'] += 1
            continue
        if case.exclude_source_overlap and key in seen:
            if seen[key] != label:
                raise ValueError(f'Conflicting labels in {case.source} row {index}')
            removed['duplicate_within_case'] += 1
            continue
        if not key:
            raise ValueError(f'Empty text in {case.source} row {index}')
        kept.append(row)
        indices.append(index)
        seen[key] = label
    if len(set(labels_from(kept))) != 2:
        raise ValueError(f'Need both classes in {case.source}')
    return kept, indices, dict(removed)


def load_gcn(store, domain, seeds):
    if store is None:
        return {}, {}
    models, provenance = {}, {}
    for entry in store.json('gcn_index.json'):
        seed = entry['seed']
        if entry['train_domain'] != domain or seed not in seeds:
            continue
        if seed in models:
            raise ValueError(f'Duplicate GCN checkpoint: {domain}/{seed}')
        blob = store.read(entry['path'])
        if sha256(blob) != entry['sha256']:
            raise ValueError(f'GCN checkpoint hash mismatch: {domain}/{seed}')
        model = GCN2(768, 256, 64)
        model.load_state_dict(torch.load(io.BytesIO(blob), map_location='cpu', weights_only=True), strict=True)
        models[seed] = model.eval()
        provenance[seed] = entry
    return models, provenance


@torch.inference_mode()
def gcn_scores(model, graphs, batch_size, device):
    inputs = [Data(x=g.x_gcn, edge_index=g.edge_index, num_nodes=g.num_nodes) for g in graphs]
    probs = [model(batch.to(device)).flatten().cpu().numpy()
             for batch in DataLoader(inputs, batch_size=batch_size, shuffle=False)]
    # p(Human) - 0.5 preserves both ranking and PRDetect's threshold.
    return np.concatenate(probs) - .5


def score_case(case, graphs_builder, models, baselines, batch_size, chunk_docs, excluded, out):
    rows, indices, removed = clean_case_rows(case, excluded)
    y = labels_from(rows)
    device = graphs_builder.device
    predictions = {seed: {method: [] for method in ('rgm', 'afh', 'v5_full')}
                   for seed in models}
    for seed in baselines:
        predictions[seed]['prdetect_retrained'] = []
    for start in range(0, len(rows), chunk_docs):
        part = rows[start:start + chunk_docs]
        graphs = list(graphs_builder.iter_graphs(part, with_gcn=bool(baselines)))
        for seed, model in baselines.items():
            predictions[seed]['prdetect_retrained'].extend(gcn_scores(model, graphs, batch_size, device).tolist())
        if baselines:
            for graph in graphs:
                del graph.x_gcn
            del graph
        for seed, model in models.items():
            target, legacy, aligned = predict(model, graphs, device, batch_size, full=True)
            if not np.array_equal(target, y[start:start + len(part)]):
                raise ValueError('Graph labels/order changed')
            for method, scores in (('rgm', legacy), ('afh', aligned),
                                   ('v5_full', np.minimum(legacy, aligned))):
                predictions[seed][method].extend(scores.tolist())
        del graphs
        print(f'{case.id}: {start + len(part)}/{len(rows)}', flush=True)
    lengths = [len(normalize(row['text']).split()) for row in rows]
    for scores_by_method in predictions.values():
        if any(len(scores) != len(y) for scores in scores_by_method.values()):
            raise ValueError('Incomplete prediction vector')
    meta = dict(case=case.id, group=case.group, condition=case.condition, train_domain=case.domain,
                source=str(case.source), source_sha256=source_digest(case.source),
                parent_sha256=case.parent_sha256, samples=len(y), removed=removed,
                n_ai=int(sum(y == 0)), n_human=int(sum(y == 1)),
                actual_words_min=min(lengths), actual_words_max=max(lengths),
                actual_words_mean=float(np.mean(lengths)))
    save_json(out / 'predictions' / f'{case.id}.json',
              dict(**meta, row_indices=indices, y=y.tolist(), scores_by_seed=predictions,
                   score_space='V5 logits; GCN p(Human)-0.5; decision >= 0'))
    return [dict(**meta, seed=seed, model=method, **metrics(y, np.asarray(scores)))
            for seed, scores_by_method in predictions.items() for method, scores in scores_by_method.items()]


def export_results(out, rows):
    frame = pd.DataFrame(rows)
    frame.to_csv(out / 'results_by_seed.csv', index=False)
    keys = ['group', 'case', 'condition', 'train_domain']
    columns = ['accuracy', 'auc', 'f1_human', 'recall_ai', 'recall_human']
    scaled = frame.assign(**{metric: frame[metric] * 100 for metric in columns})
    summary = scaled.groupby(keys + ['model'])[columns].agg(['mean', 'std', 'count'])
    summary.columns = [f'{metric}_{stat}' for metric, stat in summary.columns]
    summary.reset_index().to_csv(out / 'summary_percent.csv', index=False)
    v5 = scaled[scaled.model == 'v5_full']
    gcn = scaled[scaled.model == 'prdetect_retrained']
    paired = v5.merge(gcn, on=keys + ['seed'], suffixes=('_v5', '_prdetect'))
    paired['delta_accuracy_pp'] = paired.accuracy_v5 - paired.accuracy_prdetect
    paired[keys + ['seed', 'accuracy_v5', 'accuracy_prdetect', 'delta_accuracy_pp']].to_csv(
        out / 'paired_accuracy_pp.csv', index=False)
    paired.groupby(keys).delta_accuracy_pp.agg(['mean', 'std', 'count']).reset_index().to_csv(
        out / 'paired_summary_pp.csv', index=False)
    core = scaled[scaled.group.isin(('table2_gpt_train', 'table3_gpt_train'))]
    if not core.empty:
        table = core.groupby(['group', 'train_domain', 'model', 'seed'])
        per_seed = table[columns].mean().join(table.case.nunique().rename('conditions')).reset_index()
        per_seed = per_seed[per_seed.conditions == 5]
        per_seed.to_csv(out / 'table_averages_by_seed_percent.csv', index=False)
        per_seed.groupby(['group', 'train_domain', 'model'])[columns].agg(['mean', 'std', 'count']).to_csv(
            out / 'table_averages_percent.csv')


def evaluate_study(suite, repo, out, inputs, seeds=SEEDS, *, gcn_input=None,
                   batch_size=4, chunk_docs=64, device='cuda',
                   hc3_matched_original=None, raid_extras=()):
    """inputs maps each training domain to a (RGM store, AFH store) pair."""
    repo, out = Path(repo).resolve(), Path(out).resolve()
    if not seeds or len(set(seeds)) != len(seeds) or not set(seeds) <= set(SEEDS):
        raise ValueError(f'Seeds must be distinct members of {SEEDS}')
    if min(batch_size, chunk_docs) < 1:
        raise ValueError('Batch and graph chunk sizes must be positive')
    if (out / 'manifest.json').exists():
        raise FileExistsError(f'Choose a new result folder instead of mixing runs: {out}')
    out.mkdir(parents=True, exist_ok=True)
    cases, unavailable = study_cases(suite, repo, out, hc3_matched_original=hc3_matched_original,
                                     raid_extras=raid_extras)
    missing = [str(case.source) for case in cases if not case.source.is_file()]
    if missing:
        raise FileNotFoundError('Missing benchmark data: ' + ', '.join(missing))
    excluded = source_exclusions(repo)
    refs = pd.DataFrame([dict(case=c.id, group=c.group, condition=c.condition,
                              published_accuracy_percent=100 * c.paper_accuracy,
                              comparable_rows='published only; verify protocol and source')
                         for c in cases if c.paper_accuracy is not None])
    refs.to_csv(out / 'prdetect_paper_reference_separate.csv', index=False)
    builder = GraphBuilder(out / 'unused_graph_cache', device, ROBERTA_REVISION)
    records, provenance = [], {}
    manifest = dict(suite=suite, seeds=list(seeds), encoder_revision=ROBERTA_REVISION,
                    graph_disk_cache=False, batch_size=batch_size, chunk_docs=chunk_docs,
                    unavailable=unavailable, completed_cases=[], provenance=provenance)
    try:
        with ExitStack() as stack:
            gcn = stack.enter_context(ArtifactStore(gcn_input, 'gcn_index.json')) if gcn_input else None
            # Keep only one training domain's checkpoints on GPU at a time.
            for domain in dict.fromkeys(case.domain for case in cases):
                legacy_input, head_input = inputs[domain]
                domain_hash = source_digest(repo / TRAINING_DOMAINS[domain]['train_source'])
                with ArtifactStore(legacy_input, 'checkpoint_index.json') as legacy, \
                        ArtifactStore(head_input, 'head_index.json') as heads:
                    models, entries = {}, {}
                    for seed in seeds:
                        model, revision, entry = read_full(legacy, heads, seed, builder.device,
                                                           expected_train_hash=domain_hash)
                        if revision != builder.revision:
                            raise ValueError('Feature/model encoder revision mismatch')
                        models[seed], entries[seed] = model, entry
                    del model
                baselines, gcn_entries = load_gcn(gcn, domain, seeds)
                for model in baselines.values():
                    model.to(builder.device)
                if baselines:
                    del model
                provenance[domain] = dict(train_sha256=domain_hash, v5=entries, gcn=gcn_entries)
                print(f'{domain}: V5 seeds {list(models)}; PRDetect retrained seeds {list(baselines)}', flush=True)
                save_json(out / 'manifest.json', manifest)
                for case in (c for c in cases if c.domain == domain):
                    records.extend(score_case(case, builder, models, baselines, batch_size,
                                              chunk_docs, excluded, out))
                    export_results(out, records)
                    manifest['completed_cases'].append(case.id)
                    save_json(out / 'manifest.json', manifest)
                del models, baselines
                if builder.device.type == 'cuda':
                    torch.cuda.empty_cache()
    finally:
        builder.park_encoder()
    return out / 'summary_percent.csv'
