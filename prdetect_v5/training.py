"""Two-stage selected recipe. No model search, EMA selection or experimental backbones."""
import gc
import math
import random
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

from v3_a1_fusion import source_digest
from .checkpoints import save_checkpoint, save_json, sha256
from .config import CONFIG_ID, legacy_config
from .models import RGM, V5Full


def reset_rng(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def weighted_bce(logits, labels, weight=1.3):
    losses = F.binary_cross_entropy_with_logits(logits, labels.float(), reduction='none')
    weights = torch.where(labels == 0, weight, 1.)
    return (losses * weights).sum() / weights.sum()


@torch.no_grad()
def predict(model, graphs, device, batch_size=8, full=False):
    model.eval()
    labels, legacy_scores, aligned_scores = [], [], []
    for batch in DataLoader(graphs, batch_size=batch_size, shuffle=False):
        batch = batch.to(device)
        output = model(batch)
        legacy, aligned = output if full else (output, output)
        labels.extend(batch.y.cpu().tolist())
        legacy_scores.extend(legacy.cpu().tolist())
        aligned_scores.extend(aligned.cpu().tolist())
    return np.asarray(labels, dtype=int), np.asarray(legacy_scores), np.asarray(aligned_scores)


def validate(model, validation, device, batch_size, full=False):
    details = []
    for name, graphs in validation.items():
        y, legacy, aligned = predict(model, graphs, device, batch_size, full)
        z = np.minimum(legacy, aligned) if full else legacy
        if not np.isfinite(z).all():
            raise FloatingPointError('Non-finite validation logits')
        details.append(dict(split=name, accuracy=float(np.mean((z >= 0) == y)),
                            bce=float(np.mean(np.logaddexp(0, z) - y * z))))
    score = (min(r['accuracy'] for r in details), float(np.mean([r['accuracy'] for r in details])),
             -float(np.mean([r['bce'] for r in details])))
    return score, details


@torch.no_grad()
def cache_nodes(model, graphs, device, batch_size):
    model.eval()
    cached, offset = [], 0
    for batch in DataLoader(graphs, batch_size=batch_size, shuffle=False):
        batch = batch.to(device)
        nodes, legacy = model.rgm.features_and_logit(batch)
        nodes, legacy = nodes.cpu(), legacy.cpu()
        ptr = batch.ptr.cpu().tolist()
        for i in range(batch.num_graphs):
            original = graphs[offset]
            cached.append(Data(x_aligned=original.x_aligned, h_legacy=nodes[ptr[i]:ptr[i + 1]],
                               z_legacy=legacy[i:i + 1], y=original.y, num_nodes=original.num_nodes))
            offset += 1
    return cached


def fit(stage, model, train, validation, seed, cfg, path, metadata, device):
    """Caller resets RNG before model creation, preserving historical initialization."""
    full = stage == 'afh'
    params = model.afh.parameters() if full else model.parameters()
    optimizer = torch.optim.AdamW(params, lr=cfg.head_lr if full else cfg.legacy_lr,
                                  weight_decay=cfg.weight_decay)
    epochs = cfg.head_epochs if full else cfg.legacy_epochs
    total_steps = math.ceil(len(train) / cfg.batch_size) * epochs
    warm = max(1, int(total_steps * .05))
    scheduler = None
    if not full:
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: (s + 1) / warm if s < warm else
            .05 + .95 * .5 * (1 + math.cos(math.pi * (s - warm) / max(1, total_steps - warm))))
    best, history = None, []
    generator = torch.Generator().manual_seed(seed)
    for epoch in range(1, epochs + 1):
        model.train()
        if not full:
            torch.manual_seed(seed + 10000 + epoch)
            torch.cuda.manual_seed_all(seed + 10000 + epoch)
            generator = torch.Generator().manual_seed(seed + 20000 + epoch)
        loader = DataLoader(train, batch_size=cfg.batch_size, shuffle=True, generator=generator)
        for batch in loader:
            batch = batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            output = model(batch)
            logits = output[1] if full else output
            loss = weighted_bce(logits, batch.y, cfg.ai_weight)
            if not torch.isfinite(loss):
                raise FloatingPointError('Non-finite training loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.afh.parameters() if full else model.parameters(), 1.)
            optimizer.step()
            if scheduler:
                scheduler.step()
        score, details = validate(model, validation, device, cfg.batch_size, full)
        history.append(dict(epoch=epoch, score=score, validation=details))
        if best is None or score > best:
            best = score
            module = model.afh if full else model
            state = {k: v.detach().cpu().clone() for k, v in module.state_dict().items()}
            payload = dict(state=state, epoch=epoch, validation_score=score, **metadata)
            save_checkpoint(path, payload)
        save_json(Path(path).with_suffix('.history.json'), history)
        print(stage, seed, epoch, score, flush=True)
    return torch.load(path, map_location='cpu', weights_only=True)


def train_selected(train, validation, train_source, sources, out, seeds, cfg, device, revision, legacy_store=None):
    from .checkpoints import read_rgm
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    indexes, heads = [], []
    hashes = {name: source_digest(path) for name, path in sources.items()}
    for seed in seeds:
        directory = out / CONFIG_ID / f'seed{seed}'
        directory.mkdir(parents=True, exist_ok=True)
        legacy_path = directory / 'raw_robust.pt'
        if legacy_store is None:
            reset_rng(seed)
            rgm = RGM().to(device)
            recipe = dict(config=legacy_config(), seed=seed, revision=revision,
                          train_hash=source_digest(train_source), validation=hashes, training=asdict(cfg))
            checkpoint = fit('rgm', rgm, train, validation, seed, cfg, legacy_path,
                             dict(recipe=recipe, state_type='raw', policy='robust'), device)
        else:
            rgm, checkpoint, _ = read_rgm(legacy_store, seed)
            recipe = checkpoint['recipe']
            if recipe['train_hash'] != source_digest(train_source) or recipe['validation'] != hashes or recipe['revision'] != revision:
                raise ValueError('Imported RGM data/revision mismatch')
            # Preserve original bytes/hash so existing AFH associations remain meaningful.
            entry = next(r for r in legacy_store.json('checkpoint_index.json') if r['config_id'] == CONFIG_ID and
                         r['seed'] == seed and r['state'] == 'raw' and r['policy'] == 'robust')
            legacy_path.write_bytes(legacy_store.read(entry['path']))
        rgm.load_state_dict(checkpoint['state'], strict=True)
        rgm.to(device)
        # Reset after RGM construction to match notebook 14's common head initialization.
        reset_rng(seed)
        model = V5Full(rgm, cfg.head_dropout).to(device)
        if cfg.cache_nodes:
            head_train = cache_nodes(model, train, device, cfg.batch_size)
            head_val = {name: cache_nodes(model, g, device, cfg.batch_size) for name, g in validation.items()}
            model.rgm.to('cpu')
        else:
            head_train, head_val = train, validation
        head_path = directory / 'aligned_head.pt'
        head_recipe = dict(config_id=CONFIG_ID, seed=seed, legacy_sha256=sha256(legacy_path.read_bytes()),
                           revision=revision, dropout=cfg.head_dropout, train_hash=source_digest(train_source),
                           validation_sources=hashes, training=asdict(cfg), schema='v5_edge_twenty_main_v1')
        fit('afh', model, head_train, head_val, seed, cfg, head_path, dict(recipe=head_recipe), device)
        indexes.append(dict(config_id=CONFIG_ID, seed=seed, state='raw', policy='robust',
                            path=str(legacy_path.relative_to(out)), sha256=sha256(legacy_path.read_bytes())))
        heads.append(dict(config_id=CONFIG_ID, seed=seed, path=str(head_path.relative_to(out)),
                          sha256=sha256(head_path.read_bytes()), recipe=head_recipe))
        save_json(out / 'checkpoint_index.json', indexes)
        save_json(out / 'head_index.json', heads)
        save_json(out / 'experiment_configs.json', [legacy_config()])
        del rgm, model, checkpoint, head_train, head_val
        gc.collect()
        if torch.device(device).type == 'cuda':
            torch.cuda.empty_cache()
