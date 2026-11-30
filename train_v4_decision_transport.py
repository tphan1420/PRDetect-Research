"""Source-only V4 training with cached edit-aligned teacher directions.

Student initialization defaults to random, training encoder and pool3 head.
Legacy fine-tuning is available explicitly. A1 is reused, never optimized here.
One sampled view per document/update keeps all four controls at equal step counts.
Repeat is a held-out edit family, reported but excluded from model selection.
"""
import argparse
import copy
import hashlib
import json
import random
import shutil
import subprocess
import time
from importlib.metadata import version
from pathlib import Path

import torch
import torch.nn.functional as F

from decision_transport import align_spans, collate, edit_text, transport_loss
from evaluate_v3_quang import REPO, TRAINING_DOMAINS, sha256, write_json, human95_threshold
from model.QuangV3 import Net, set_seed
from train_v3 import atomic_save, configure_determinism
from v3_a1_fusion import read_source, labels_from, AlignedScorer


def load_teacher(path, seed, device):
    ck = torch.load(path, map_location='cpu', weights_only=True)
    a = ck['args']
    if (a['seeds'] != [seed] or a['train_file'] != 'hc3_train' or
            a['struct'] or a['gfeat'] or a['readout'] != 'pool3' or
            a.get('aug', 'none') != 'none' or ck.get('weight_source') != 'ema' or
            not ck.get('training_complete') or ck.get('struct_mode') != 'low'):
        raise ValueError('Teacher must be a completed same-seed V4 Abla1 EMA (pool3, no struct/swap).')
    net = Net(ck['R'], d=a['hidden'], nb=a['num_bases'], L=a['layers'],
              p=a['dropout'], p_in=a['in_dropout'], edge_drop=a['edge_drop'],
              use_struct=False, use_gfeat=False, readout='pool3', aug='none', mode='low')
    net.load_state_dict(ck['state'], strict=True)
    return ck, net.to(device).eval()


def subset(rows, limit, rng):
    if limit == 0 or limit >= len(rows):
        return rows
    ys = labels_from(rows)
    selected = []
    for label in (0, 1):
        ids = [i for i, y in enumerate(ys) if y == label]
        count = limit // 2 + (limit % 2 if label == 1 else 0)
        if len(ids) < count:
            raise ValueError('Not enough examples for the requested balanced subset')
        selected.extend(rng.sample(ids, count))
    return [rows[i] for i in sorted(selected)]


def initialize_student(teacher, initialization, seed):
    """Reset all trainable student weights; never reset or update the teacher."""
    set_seed(seed)
    if initialization == 'scratch':
        # Construct a fresh Net so custom basis tensors, not just Linear layers,
        # also receive their original random initialization.
        student = Net(teacher.R, in_dim=teacher.proj.in_features, d=teacher.d,
                      nb=teacher.layers[0].nb, L=len(teacher.layers),
                      p=teacher.drop.p, p_in=teacher.drop_in.p, edge_drop=teacher.edge_drop,
                      use_struct=False, use_gfeat=False, readout='pool3', aug='none', mode='low')
    else:
        student = copy.deepcopy(teacher).cpu()
    student.requires_grad_(True)
    return student


def prepare_pairs(args, R):
    import building_graph as bg
    from dep_vocab import get_default_vocab
    from transformers import AutoConfig
    sources = [REPO / TRAINING_DOMAINS['hc3'][k] for k in ('train_source', 'val_source')]
    recipe = dict(sources=[sha256(p) for p in sources], samples=[args.train_samples, args.val_samples],
                  edit_seed=args.edit_seed, rate=args.edit_rate, R=R, deterministic=args.deterministic,
                  encoder_revision=AutoConfig.from_pretrained('roberta-base')._commit_hash,
                  versions={k: version(k) for k in ('torch', 'transformers', 'spacy', 'en-core-web-sm')},
                  code=[sha256(REPO / p) for p in ('decision_transport.py',
                        'train_v4_decision_transport.py', 'model/QuangV3.py',
                        'building_graph.py', 'dep_vocab.py', 'dep_vocab.json')])
    key = hashlib.sha256(json.dumps(recipe, sort_keys=True).encode()).hexdigest()
    args.cache.mkdir(parents=True, exist_ok=True)
    cache = args.cache / f'pairs_{key}.pt'
    if cache.exists():
        data = torch.load(cache, map_location='cpu', weights_only=True)
        return data['train'], data['val'], recipe, key
    bg.init_models()
    bg.model.eval()
    if getattr(bg.model.config, '_commit_hash', None) != recipe['encoder_revision']:
        raise ValueError('Encoder revision differs from cache recipe; remove local roberta override.')
    vocab = get_default_vocab()
    rng = random.Random(args.edit_seed)
    train_rows = subset(read_source(sources[0]), args.train_samples, rng)
    val_rows = subset(read_source(sources[1]), args.val_samples, rng)
    # Vocabulary comes exclusively from the selected source TRAIN partition.
    train_docs = list(bg.nlp.pipe([r['text'] for r in train_rows], batch_size=16))
    donors = sorted({t.text for doc in train_docs for t in doc if t.is_alpha and 2 <= len(t.text) <= 20})
    if not donors:
        raise ValueError('Empty source-training donor vocabulary')

    def encode(doc, y):
        if not len(doc):
            raise ValueError('Empty graph; do not silently drop paired examples')
        tokens = [t.text for t in doc]
        vectors = []
        for start in range(0, len(tokens), 512):
            ids = bg.tokenizer.convert_tokens_to_ids(tokens[start:start + 512])
            with torch.no_grad():
                vectors.append(bg.model(torch.tensor([ids], device=bg.device)).last_hidden_state[0].cpu().half())
        return dict(x=torch.cat(vectors), src=torch.arange(len(doc)),
                    dst=torch.tensor([t.head.i for t in doc]),
                    rel=torch.tensor([min(vocab.encode(t.dep_), R - 1) for t in doc]), y=float(y))

    sets = []
    for split, rows, docs in [('train', train_rows, train_docs),
                              ('val', val_rows, bg.nlp.pipe([r['text'] for r in val_rows], batch_size=16))]:
        records = []
        kinds = ('replace', 'delete', 'insert') if split == 'train' else ('replace', 'delete', 'insert', 'repeat')
        labels = labels_from(rows)
        assignments = {}
        for label in (0, 1):
            indices = [i for i, y in enumerate(labels) if y == label]
            rng.shuffle(indices)
            for j, i in enumerate(indices):
                assignments[i] = kinds[j % len(kinds)]
        for i, (doc, y) in enumerate(zip(docs, labels)):
            kind = assignments[i]
            edited, spans = edit_text(doc, donors, kind, args.edit_rate, rng)
            newdoc = bg.nlp(edited)
            records.append(dict(clean=encode(doc, y), edited=encode(newdoc, y),
                                pairs=align_spans(newdoc, spans), kind=kind))
            if (i + 1) % 32 == 0:
                print(f'{split} paired graphs: {i+1}/{len(rows)}', flush=True)
        sets.append(records)
    atomic_save(dict(train=sets[0], val=sets[1], recipe=recipe), cache)
    bg.model = None; bg.tokenizer = None; bg.nlp = None
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return *sets, recipe, key


def teacher_targets(teacher, records, device):
    targets = []
    teacher.eval()
    for record in records:
        b, _ = collate([record['clean']], device)
        with torch.no_grad():
            h = teacher.encode_nodes(b)
        h = h.detach().requires_grad_(True)
        z = teacher.read_nodes(h, b)
        gradient, = torch.autograd.grad(z.sum(), h)
        targets.append(dict(h=h.detach().cpu(), g=gradient.detach().cpu(),
                            correct=bool((z.detach()[0] >= 0) == (b['y'][0] >= .5))))
        if len(targets) % 64 == 0:
            print(f'Teacher targets: {len(targets)}/{len(records)}', flush=True)
    return targets


def validation(net, records, device, bs):
    net.eval()
    values = {k: [] for k in ('clean', 'replace', 'delete', 'insert', 'repeat')}
    truth, scores = [], []
    with torch.no_grad():
        for view in ('clean', 'edited'):
            for start in range(0, len(records), bs):
                chunk = records[start:start + bs]
                b, _ = collate([r[view] for r in chunk], device)
                z = net(b)
                losses = F.binary_cross_entropy_with_logits(z, b['y'], reduction='none').cpu().tolist()
                for r, loss in zip(chunk, losses):
                    values['clean' if view == 'clean' else r['kind']].append(loss)
                if view == 'clean':
                    truth.extend(b['y'].cpu().tolist()); scores.extend(z.sigmoid().cpu().tolist())
    means = {k: sum(v) / len(v) for k, v in values.items() if v}
    score = sum(means[k] for k in ('clean', 'replace', 'delete', 'insert')) / 4
    return score, means, truth, scores


def fit(args, ck, student, train, val, targets, device, out):
    freeze_head = args.initialization == 'finetune'
    for module in (student.gate, student.mlp):
        module.requires_grad_(not freeze_head)
    ema = copy.deepcopy(student).eval().requires_grad_(False)
    opt = torch.optim.AdamW([p for p in student.parameters() if p.requires_grad], lr=args.lr)
    history, best, best_epoch = [], float('inf'), 0
    rng = random.Random(args.seed)
    path = out / f'v3_baseline_ema_seed{args.seed}.pt'
    for epoch in range(args.epochs + 1):
        ce_total = aux_total = 0.
        edited_count = aligned_count = 0
        if epoch:
            student.train()
            if freeze_head:
                student.mlp.eval(); student.gate.eval()
            ids = list(range(len(train))); rng.shuffle(ids)
            for start in range(0, len(ids), args.batch_size):
                group = ids[start:start + args.batch_size]
                opt.zero_grad(set_to_none=True)
                for micro in range(0, len(group), args.micro_batch_size):
                    chosen = group[micro:micro + args.micro_batch_size]
                    # Draw views for every mode so RNG/order stays matched across controls.
                    flags = [rng.random() < .5 for _ in chosen]
                    flags = [f and args.mode != 'clean' for f in flags]
                    b, offsets = collate([train[i]['edited' if flag else 'clean']
                                          for i, flag in zip(chosen, flags)], device)
                    h = student.encode_nodes(b)
                    z = student.read_nodes(h, b)
                    ce = F.binary_cross_entropy_with_logits(z, b['y'], reduction='sum')
                    aux = h.sum() * 0
                    for j, (i, flag) in enumerate(zip(chosen, flags)):
                        edited_count += int(flag)
                        if flag and args.mode in ('decision', 'full') and targets[i]['correct']:
                            aux = aux + transport_loss(h[offsets[j]:offsets[j+1]], targets[i]['h'],
                                                       targets[i]['g'], train[i]['pairs'], args.mode)
                            aligned_count += len(train[i]['pairs'])
                    loss = (ce + args.transport_weight * aux) / len(group)
                    if not torch.isfinite(loss):
                        raise FloatingPointError('Non-finite training objective')
                    loss.backward()
                    ce_total += ce.item(); aux_total += aux.item()
                torch.nn.utils.clip_grad_norm_(student.parameters(), 1.)
                opt.step()
                with torch.no_grad():
                    for ep, p in zip(ema.parameters(), student.parameters()):
                        ep.lerp_(p, 1 - args.ema_decay)
        score, metrics, truth, probabilities = validation(ema, val, device, args.val_batch_size)
        if not torch.isfinite(torch.tensor(score)):
            raise FloatingPointError('Non-finite validation objective')
        history.append(dict(epoch=epoch, train_bce=ce_total/max(1,len(train)),
                            transport_loss=aux_total/max(1,len(train)), edited_documents=edited_count,
                            aligned_nodes=aligned_count, selection_bce=score, validation_bce=metrics))
        if score < best and (epoch > 0 or freeze_head):
            best, best_epoch = score, epoch
            payload = {k: copy.deepcopy(ck[k]) for k in ('args', 'R', 'gm', 'gs', 'struct_mode')}
            payload['args'].update(lr=args.lr, epochs=args.epochs,
                                   batch_size=args.batch_size, micro_batch_size=args.micro_batch_size)
            payload.update(state={k: v.detach().cpu().clone() for k,v in ema.state_dict().items()},
                           method='v3_baseline', weight_source='ema', training_complete=False,
                           experiment='edit_aligned_decision_transport', best_epoch=epoch, thr=.5,
                           human95_threshold=human95_threshold(truth, probabilities),
                           transport_config={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
                           teacher_sha256=sha256(args.teacher_checkpoint))
            atomic_save(payload, path)
        write_json(out / 'transport_history.json', dict(best_epoch=best_epoch, history=history))
        print(f'Epoch {epoch}: selection BCE={score:.5f}; validation={metrics}; best={best_epoch}', flush=True)
    payload = torch.load(path, weights_only=True, map_location='cpu')
    payload['training_complete'] = True
    atomic_save(payload, path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--teacher-checkpoint', type=Path, required=True)
    p.add_argument('--a1-checkpoint', type=Path, required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--cache', type=Path, required=True)
    p.add_argument('--seed', type=int, default=2026)
    p.add_argument('--mode', choices=('clean','augment','full','decision'), default='decision')
    p.add_argument('--initialization', choices=('scratch', 'finetune'), default='scratch')
    p.add_argument('--epochs', type=int, default=10)
    p.add_argument('--batch-size', type=int, default=1)
    p.add_argument('--micro-batch-size', type=int, default=1)
    p.add_argument('--val-batch-size', type=int, default=32)
    p.add_argument('--train-samples', type=int, default=0, help='Balanced pilot subset; 0 uses all source train')
    p.add_argument('--val-samples', type=int, default=0, help='0 uses all source validation')
    p.add_argument('--edit-seed', type=int, default=1701)
    p.add_argument('--edit-rate', type=float, default=.15)
    p.add_argument('--transport-weight', type=float, default=.1)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--ema-decay', type=float, default=.99)
    p.add_argument('--deterministic', action='store_true')
    p.add_argument('--device', default='cuda')
    args = p.parse_args()
    if (min(args.epochs,args.batch_size,args.micro_batch_size,args.val_batch_size) < 1 or
            args.micro_batch_size > args.batch_size or not 0 < args.edit_rate < .5 or
            min(args.train_samples,args.val_samples,args.transport_weight) < 0 or args.lr <= 0 or
            not 0 <= args.ema_decay < 1 or (0 < args.val_samples < 8)):
        p.error('Invalid training sizes, rate, weight, learning rate or EMA decay')
    if args.a1_checkpoint.name != f'a1_seed{args.seed}.pt':
        p.error('A1 filename must match the selected seed')
    if args.device.startswith('cuda') and not torch.cuda.is_available():
        p.error('Enable a CUDA GPU or specify --device cpu for a small diagnostic run')
    AlignedScorer.load_a1(args.a1_checkpoint, 'cpu')
    configure_determinism(args.deterministic)
    ck, teacher = load_teacher(args.teacher_checkpoint, args.seed, 'cpu')
    teacher.requires_grad_(False)
    out = args.output_dir / f'seed{args.seed}'
    out.mkdir(parents=True, exist_ok=False)
    started = time.time()
    train, val, recipe, key = prepare_pairs(args, ck['R'])
    prepared = time.time()
    set_seed(args.seed)
    target_path = args.cache / f'targets_{key}_{sha256(args.teacher_checkpoint)}.pt'
    targets = None
    if args.mode in ('decision','full'):
        if target_path.exists():
            targets = torch.load(target_path, map_location='cpu', weights_only=True)
        else:
            teacher.to(args.device)
            targets = teacher_targets(teacher, train, args.device)
            atomic_save(targets, target_path)
    teacher.cpu()
    student = initialize_student(teacher, args.initialization, args.seed).to(args.device)
    del teacher
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    target_done = time.time()
    fit(args, ck, student, train, val, targets, args.device, out)
    fit_done = time.time()
    shutil.copyfile(args.a1_checkpoint, out / args.a1_checkpoint.name)
    write_json(out / 'transport_run.json', dict(
        args={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
        cache_recipe=recipe, teacher_sha256=sha256(args.teacher_checkpoint),
        a1_sha256=sha256(args.a1_checkpoint), total_seconds=time.time()-started,
        preparation_seconds=prepared-started, teacher_seconds=target_done-prepared,
        fitting_seconds=fit_done-target_done,
        train_documents=len(train), validation_documents=len(val), held_out_edit='repeat',
        code_commit=subprocess.check_output(['git','rev-parse','HEAD'], cwd=REPO, text=True).strip()))


if __name__ == '__main__':
    main()
