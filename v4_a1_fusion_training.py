"""Fine-tune A1 on clean HC3 with frozen EMA fusion supervision."""
import argparse
import gc
import hashlib
import json
import random
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

import evaluate_v3_quang as ev
from model.A1Fusion import FusionReadout, backbone_from_state, node_features, objective, log1mexp
from train_v4_a1_background import save
from v3_a1_fusion import AlignedScorer, labels_from, read_source, source_digest
from v4 import CheckpointPair, write_csv


def ema_scores(pair, source, working):
    rows = read_source(source)
    with TemporaryDirectory(dir=working) as temporary:
        local = ev.REPO / 'roberta-base'
        if (local / 'vocab.json').is_file():
            (Path(temporary) / 'roberta-base').symlink_to(local, target_is_directory=True)
        subprocess.run([sys.executable, str(ev.REPO / 'building_graph.py'), '--file', str(source)],
                       cwd=temporary, check=True)
        result = ev.infer_checkpoint(pair.config, pair.seed,
                    Path(temporary) / 'graph_data' / f'{source.stem}.pkl', len(rows), source_digest(source))
    if not np.array_equal(result['y_true'], labels_from(rows)):
        raise ValueError('EMA labels differ from source')
    return result


def load_reference(pair, device, background_checkpoint=None):
    path = Path(background_checkpoint).resolve() if background_checkpoint else pair.a1
    bundle = torch.load(path, map_location='cpu', weights_only=True)
    if bundle.get('format') != 'a1_background_v1':
        raise ValueError(
            f'{path} is not an A1 Background checkpoint (format={bundle.get("format", "original A1")}). '
            f'Use checkpoints/a1_seed{pair.seed}.pt from '
            f'a1_background_three_tests_seed{pair.seed}_complete.zip. '
            'Set --background-checkpoint to that file, or --checkpoint-dir to its checkpoints folder.')
    if bundle.get('seed') != pair.seed:
        raise ValueError(f'Background checkpoint seed={bundle.get("seed")} differs from --seed={pair.seed}: {path}')
    digest = ev.sha256(path)
    if digest != pair.a1_sha256:
        current = torch.load(pair.a1, map_location='cpu', weights_only=True)
        original_digest = current.get('source_a1_sha256', pair.a1_sha256)
        if bundle.get('source_a1_sha256') != original_digest:
            raise ValueError('Background checkpoint was fitted from a different original A1 checkpoint')
    pair.a1 = path
    pair.a1_sha256 = digest
    scorer = AlignedScorer(pair.a1, device, revision=bundle['signature']['encoder_revision'])
    return bundle, scorer


def prepare(args, pair, bundle, scorer):
    sources = [ev.REPO / f'data/original_text/benchmarks/hc3/hc3_{s}.json' for s in ('train', 'val')]
    signature = dict(a1=pair.a1_sha256, ema=pair.ema_sha256, device=args.device,
                     revision=bundle['signature']['encoder_revision'], environment=ev.environment(),
                     code={n: ev.sha256(ev.REPO / n) for n in ('v4_a1_fusion_training.py',
                           'v3_a1_fusion.py', 'building_graph.py', 'dep_vocab.json')})
    key = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()
    cache = args.cache_dir / key
    cache.mkdir(parents=True, exist_ok=True)
    datasets = []
    for source in sources:
        metadata = dict(signature=signature, source_sha256=source_digest(source))
        path = cache / f'{source.stem}.pt'
        if path.exists():
            stored = torch.load(path, map_location='cpu', weights_only=True)
            if stored['metadata'] != metadata:
                raise ValueError('Feature cache metadata mismatch')
            datasets.append(stored['documents'])
            continue
        ema = ema_scores(pair, source, cache)
        rows = read_source(source)
        documents = []
        for i, (doc, label) in enumerate(zip(scorer.nlp.pipe([r['text'] for r in rows], batch_size=16), labels_from(rows))):
            with torch.no_grad():
                inputs = scorer.aligned_graph(doc)
                h = node_features(scorer.graph, inputs)
                teacher = scorer.graph.background_readout(h, scorer.graph.fc(h).mean()).double().sigmoid().item()
                documents.append(dict(inputs=tuple(t.detach().cpu().clone() for t in inputs),
                                      label=int(label), teacher=teacher, ema=ema['p_human'][i]))
            if (i+1) % 100 == 0:
                print(f'Cache {source.stem}: {i+1}/{len(rows)}', flush=True)
        save(path, dict(metadata=metadata, documents=documents))
        datasets.append(documents)
    return datasets, signature


def forward(backbone, head, document, device):
    inputs = tuple(t.to(device) for t in document['inputs'])
    h = node_features(backbone, inputs)
    return head.log_probabilities(h, backbone.fc(h).mean())


def validate(backbone, head, documents, device):
    backbone.eval()
    head.eval()
    losses, probabilities = [], []
    with torch.no_grad():
        for doc in documents:
            log_human, _ = forward(backbone, head, doc, device)
            fused = log_human + np.log(max(doc['ema'], 1e-12))
            losses.append(float(-fused if doc['label'] else -log1mexp(fused)))
            probabilities.append(float(fused.exp()))
    truth = np.array([d['label'] for d in documents])
    return dict(fusion_bce=float(np.mean(losses)),
                accuracy=float(np.mean((np.array(probabilities) >= .5) == truth)))


def train(args):
    if min(args.epochs, args.batch_size, args.micro_batch_size) < 1 or args.micro_batch_size > args.batch_size:
        raise ValueError('Use positive counts and micro batch <= batch size')
    if args.lr <= 0 or min(args.fusion_weight, args.keep_weight, args.hard_strength) < 0:
        raise ValueError('Invalid optimization parameters')
    if (args.output_dir / 'manifest.json').exists():
        raise FileExistsError('Use a new RUN_TAG for another training run')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    pair = CheckpointPair.load(args.checkpoint_dir, args.seed, args.device, 1)
    ema_path = Path(pair.config['checkpoint_paths'][str(args.seed)])
    checkpoint = torch.load(ema_path, map_location='cpu', weights_only=False)
    settings = checkpoint['args']
    if (settings['struct'] or settings.get('gfeat', 0) or settings['aug'] != 'none'
            or settings['readout'] != 'pool3' or checkpoint.get('weight_source') != 'ema'
            or settings.get('message_mode', 'standard') != 'standard'
            or settings.get('contrast_mode', 'none') != 'none'):
        raise ValueError('Use the current V4 baseline EMA')
    del checkpoint
    bundle, scorer = load_reference(pair, args.device, getattr(args, 'background_checkpoint', None))
    (training, validation), signature = prepare(args, pair, bundle, scorer)
    del scorer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    backbone = backbone_from_state(bundle['backbone']).to(args.device)
    head = FusionReadout(**bundle['config']).to(args.device)
    head.initialize(bundle['readout'])
    parameters = list(backbone.parameters()) + list(head.parameters())
    optimizer = torch.optim.AdamW(parameters, lr=args.lr, weight_decay=1e-4)
    hardness_mean = float(np.mean([1 + args.hard_strength * d['ema'] for d in training if d['label'] == 0]))
    history = []
    best = float('inf')
    for epoch in range(args.epochs + 1):
        if epoch:
            backbone.train()
            head.train()
            order = np.random.permutation(len(training))
            for start in range(0, len(order), args.batch_size):
                indexes = order[start:start + args.batch_size]
                optimizer.zero_grad(set_to_none=True)
                for offset in range(0, len(indexes), args.micro_batch_size):
                    losses = []
                    for index in indexes[offset:offset + args.micro_batch_size]:
                        doc = training[index]
                        human, ai = forward(backbone, head, doc, args.device)
                        losses.append(objective(human, ai, doc['label'], doc['ema'], doc['teacher'], hardness_mean,
                                                args.fusion_weight, args.keep_weight, args.hard_strength))
                    loss = torch.stack(losses).sum() / len(indexes)
                    if not torch.isfinite(loss):
                        raise FloatingPointError('Nonfinite training loss')
                    loss.backward()
                torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
                optimizer.step()
        metrics = validate(backbone, head, validation, args.device)
        history.append(dict(epoch=epoch, **metrics))
        print(f'Epoch {epoch}: {metrics}', flush=True)
        if metrics['fusion_bce'] < best:
            best = metrics['fusion_bce']
            save(args.output_dir / f'a1_seed{args.seed}.pt', dict(format='a1_fusion_v1', seed=args.seed,
                 backbone={k:v.detach().cpu().clone() for k,v in backbone.state_dict().items()},
                 config=head.config, readout={k:v.detach().cpu().clone() for k,v in head.state_dict().items()},
                 epoch=epoch, signature=bundle['signature'], training_signature=signature,
                 source_a1_sha256=bundle['source_a1_sha256'], background_sha256=pair.a1_sha256))
        ev.write_json(args.output_dir / 'history.json', history)
    shutil.copyfile(pair.a1, args.output_dir / f'a1_background_seed{args.seed}.pt')
    shutil.copyfile(ema_path, args.output_dir / f'v4_ema_seed{args.seed}.pt')
    files = [args.output_dir / f'a1_seed{args.seed}.pt', args.output_dir / f'v4_ema_seed{args.seed}.pt']
    ev.write_json(args.output_dir / 'manifest.json', [dict(seed=args.seed, file=p.name, sha256=ev.sha256(p)) for p in files])
    ev.write_json(args.output_dir / 'training.json', dict(signature=signature, hardness_mean=hardness_mean,
                  arguments={k:str(v) if isinstance(v, Path) else v for k,v in vars(args).items()},
                  commit=subprocess.check_output(['git','rev-parse','HEAD'], cwd=ev.REPO, text=True).strip()))


def evaluate(args):
    pair = CheckpointPair.load(args.checkpoint_dir, args.seed, args.device, 1)
    bundle = torch.load(pair.a1, map_location='cpu', weights_only=True)
    if bundle.get('format') != 'a1_fusion_v1':
        raise ValueError('Expected fusion-trained A1')
    reference = pair.a1.with_name(f'a1_background_seed{args.seed}.pt')
    if ev.sha256(reference) != bundle['background_sha256']:
        raise ValueError('Reference Background checkpoint hash mismatch')
    scorer = AlignedScorer(reference, args.device, revision=bundle['signature']['encoder_revision'])
    student = scorer.load_a1(pair.a1, args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    cases = ev.benchmark_cases('full', 'hc3')
    if args.suite == 'three':
        cases = [c for c in cases if (c.suite,c.condition) in
                 {('table2','Original'),('table3','Original'),('table4','Replace 25%')}]
    results = []
    for relative in dict.fromkeys(c.source for c in cases):
        source = ev.REPO / relative
        rows = read_source(source)
        truth = labels_from(rows)
        unique = dict.fromkeys(r['text'] for r in rows)
        scores = {}
        for i, doc in enumerate(scorer.nlp.pipe(unique, batch_size=16), 1):
            with torch.inference_mode():
                inputs = scorer.aligned_graph(doc)
                h = node_features(scorer.graph, inputs)
                original = scorer.graph.fc(h).mean().double()
                evidence, support = scorer.graph.background_readout.summarize(h)
                bg = scorer.graph.background_readout
                # Float64 avoids the float32 sigmoid saturation in previous exports.
                background_p = bg.probability(evidence.double(), support.double(), original).clamp(1e-15, 1-1e-15)
                student_h = node_features(student, inputs)
                human, ai = student.background_readout.log_probabilities(student_h, student.fc(student_h).mean())
                scores[doc.text] = [float(original), float(torch.logit(background_p)), float(human-ai)]
            if i % 100 == 0:
                print(f'{source.stem}: {i}/{len(unique)}', flush=True)
        logits = np.array([scores[r['text']] for r in rows], dtype=np.float64)
        ema = ema_scores(pair, source, args.output_dir)
        ema_p = np.array(ema['p_human'], dtype=np.float64)
        probabilities = {'ema':ema_p}
        rank_scores = {}
        for j, name in enumerate(('a1_original', 'a1_background', 'a1_fusion')):
            log_probability = -np.logaddexp(0, -logits[:,j])
            probabilities[name] = np.exp(log_probability)
            rank_scores[name] = logits[:,j]
            fusion = name.replace('a1_', 'v4_')
            probabilities[fusion] = probabilities[name] * ema_p
            rank_scores[fusion] = log_probability + np.log(np.clip(ema_p, 1e-300, 1))
        for case in [c for c in cases if c.source == relative]:
            for name, probability in probabilities.items():
                metrics = ev.score_probabilities(truth, probability, .5)
                metrics['auc'] = float(roc_auc_score(truth, rank_scores.get(name, probability)))
                results.append(dict(seed=args.seed, table=case.suite, condition=case.condition, branch=name, **metrics))
        ev.write_json(args.output_dir / f'{source.stem}_predictions.json', dict(source_sha256=source_digest(source),
                      y_true=truth.tolist(), logits=logits.tolist(), logit_columns=['a1_original','a1_background','a1_fusion'],
                      probabilities={k:v.tolist() for k,v in probabilities.items()}, threshold=.5,
                      a1_sha256=pair.a1_sha256, background_sha256=bundle['background_sha256'],
                      original_a1_sha256=bundle['source_a1_sha256'], ema_sha256=pair.ema_sha256))
        write_csv(args.output_dir / 'branches_by_seed.csv', results)
        ev.write_json(args.output_dir / 'results.json', results)
    ev.write_json(args.output_dir / 'evaluation_config.json', pair.config)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', choices=('train','evaluate'))
    p.add_argument('--checkpoint-dir', type=Path, required=True)
    p.add_argument('--background-checkpoint', type=Path,
                   help='Optional separate A1 Background .pt file when checkpoint-dir contains original V4 checkpoints')
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--cache-dir', type=Path, default=Path('a1_fusion_cache'))
    p.add_argument('--seed', type=int, default=2026)
    p.add_argument('--device', choices=('cpu','cuda'), default='cuda')
    p.add_argument('--epochs', type=int, default=5)
    p.add_argument('--batch-size', type=int, default=4)
    p.add_argument('--micro-batch-size', type=int, default=1)
    p.add_argument('--lr', type=float, default=1e-5)
    p.add_argument('--fusion-weight', type=float, default=1.0)
    p.add_argument('--keep-weight', type=float, default=.2)
    p.add_argument('--hard-strength', type=float, default=2.0)
    p.add_argument('--suite', choices=('three','full'), default='three')
    args = p.parse_args()
    (train if args.command == 'train' else evaluate)(args)


if __name__ == '__main__':
    main()
