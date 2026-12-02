"""Run the complete V4 A1-fusion recipe, or reuse completed checkpoint stages."""
import argparse
import shutil
import subprocess
import sys
from pathlib import Path

import torch

import evaluate_v3_quang as ev
from v3_a1_fusion import AlignedScorer
from v4 import CheckpointPair


REPO = Path(__file__).resolve().parent


def inspect_pair(directory, seed):
    """Validate before starting expensive work; never load a text encoder here."""
    pair = CheckpointPair.load(directory, seed, 'cpu', 1)
    _, ema, model = ev._load_model(pair.config, seed, torch.device('cpu'))
    settings = ema['args']
    if (settings['struct'] or settings.get('gfeat', 0) or settings['aug'] != 'none'
            or settings['readout'] != 'pool3' or ema.get('weight_source') != 'ema'
            or settings.get('message_mode', 'standard') != 'standard'
            or settings.get('contrast_mode', 'none') != 'none'):
        raise ValueError('Expected current V4 baseline EMA: no struct, no train swap, pool3')
    del ema, model
    bundle = torch.load(pair.a1, map_location='cpu', weights_only=True)
    stage = bundle.get('format', 'original')
    if stage not in ('original', 'a1_background_v1', 'a1_fusion_v1'):
        raise ValueError(f'Unsupported A1 format: {stage}')
    if stage != 'original':
        if bundle.get('seed') != seed:
            raise ValueError('A1 checkpoint seed differs from requested seed')
        if bundle['config']['mode'] != 'background':
            raise ValueError('This recipe requires the Background readout, not its no_background ablation')
    AlignedScorer.load_a1(pair.a1, 'cpu')
    if stage == 'a1_fusion_v1':
        reference = pair.a1.with_name(f'a1_background_seed{seed}.pt')
        if ev.sha256(reference) != bundle['background_sha256']:
            raise ValueError('Fusion reference Background checkpoint hash mismatch')
        if bundle['training_signature']['ema'] != pair.ema_sha256:
            raise ValueError('Fusion was trained with a different EMA checkpoint')
    return pair, stage


def snapshot(pair, destination):
    """Keep reused files and their hashes in the run, without changing inputs."""
    destination.mkdir(parents=True, exist_ok=False)
    ema = Path(pair.config['checkpoint_paths'][str(pair.seed)])
    files = ((ema, f'v4_ema_seed{pair.seed}.pt'), (pair.a1, f'a1_seed{pair.seed}.pt'))
    records = []
    for source, name in files:
        target = destination / name
        shutil.copyfile(source, target)
        records.append(dict(seed=pair.seed, file=name, sha256=ev.sha256(target)))
    for name in (f'a1_background_seed{pair.seed}.pt', f'a1_original_seed{pair.seed}.pt',
                 'training.json', 'history.json', 'v4_train.json', 'a1_history.json',
                 f'v3_baseline_dual_seed{pair.seed}.train.json'):
        source = pair.a1.parent / name
        if source.is_file():
            shutil.copyfile(source, destination / name)
    ev.write_json(destination / 'manifest.json', records)


def run(args):
    counts = [v for k, v in vars(args).items() if k.endswith('epochs') or k.endswith('batch_size')]
    if min(counts) < 1 or args.lr <= 0:
        raise ValueError('Epoch counts, batch sizes and learning rate must be positive')
    for batch, micro in ((args.batch_size, args.micro_batch_size),
                         (args.ema_batch_size, args.ema_micro_batch_size),
                         (args.background_batch_size, args.background_micro_batch_size)):
        if micro > batch:
            raise ValueError('Micro batch size must not exceed its batch size')
    if args.a1_checkpoint and args.checkpoint_dir:
        raise ValueError('Use --a1-checkpoint only when there is no reusable EMA/A1 pair')
    if args.background_checkpoint and not args.checkpoint_dir:
        raise ValueError('--background-checkpoint requires the matching original EMA/A1 pair')
    root = args.output_dir.resolve()
    record_path = root / 'pipeline.json'
    if record_path.exists():
        raise FileExistsError('Use a fresh RUN_TAG; reuse a completed stage via --checkpoint-dir')
    pair, stage = inspect_pair(args.checkpoint_dir, args.seed) if args.checkpoint_dir else (None, None)
    if args.background_checkpoint:
        if stage != 'original':
            raise ValueError('Separate Background input requires the original A1 pair')
        background = torch.load(args.background_checkpoint, map_location='cpu', weights_only=True)
        if (background.get('format') != 'a1_background_v1' or background.get('seed') != args.seed
                or background.get('source_a1_sha256') != pair.a1_sha256
                or background['config']['mode'] != 'background'):
            raise ValueError('Background must match the original A1 hash, seed and Background mode')
        AlignedScorer.load_a1(args.background_checkpoint, 'cpu')
    if args.a1_checkpoint:
        if args.a1_checkpoint.name != f'a1_seed{args.seed}.pt':
            raise ValueError('Original A1 filename must match the requested seed')
        if 'format' in torch.load(args.a1_checkpoint, map_location='cpu', weights_only=True):
            raise ValueError('--a1-checkpoint expects original A1 weights')
        AlignedScorer.load_a1(args.a1_checkpoint, 'cpu')
    root.mkdir(parents=True, exist_ok=True)
    record = dict(seed=args.seed, complete=False,
                  commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=REPO, text=True).strip(),
                  arguments={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                  source_sha256={s: ev.sha256(REPO / f'data/original_text/benchmarks/hc3/hc3_{s}.json')
                                 for s in ('train', 'val')},
                  environment=ev.environment(), stages=[])

    def persist():
        ev.write_json(record_path, record)

    def execute(name, script, options):
        command = [sys.executable, script, *map(str, options)]
        entry = dict(stage=name, action='train', command=command, complete=False)
        record['stages'].append(entry)
        persist()
        print(f'\nTRAIN {name}', flush=True)
        subprocess.run(command, cwd=REPO, check=True)
        entry['complete'] = True
        persist()

    persist()
    if pair:
        current = root / ('checkpoints' if stage == 'a1_fusion_v1' else 'reused_checkpoints')
        snapshot(pair, current)
        record['stages'].append(dict(stage=stage, action='reuse', complete=True,
                                     source=str(pair.a1.parent), ema_sha256=pair.ema_sha256,
                                     a1_sha256=pair.a1_sha256))
        print(f'REUSE {stage}: {pair.a1.parent}', flush=True)
        persist()
    else:
        options = ['--seed', args.seed, '--output-dir', root / 'baseline',
                   '--feature-cache', args.cache_dir / 'baseline', '--v3-epochs', args.ema_epochs,
                   '--a1-epochs', args.a1_epochs, '--v3-struct', 0, '--v3-aug', 'none',
                   '--v3-readout', 'pool3', '--v3-select', 'lossaug', '--v3-val-aug', 'swap',
                   '--batch-size', args.ema_batch_size, '--micro-batch-size', args.ema_micro_batch_size,
                   '--val-batch-size', 64, '--a1-batch', args.a1_batch_size, '--a1-lr', 1e-4,
                   '--serial']
        if args.a1_checkpoint:
            options.extend(['--a1-checkpoint', args.a1_checkpoint.resolve()])
            record['reused_original_a1'] = dict(path=str(args.a1_checkpoint.resolve()),
                                              sha256=ev.sha256(args.a1_checkpoint))
        execute('V4 baseline', 'train_v4.py', options)
        current, stage = root / 'baseline' / f'seed{args.seed}', 'original'
        inspect_pair(current, args.seed)
    if stage == 'original':
        if args.background_checkpoint:
            original_pair, _ = inspect_pair(current, args.seed)
            original_pair.a1 = args.background_checkpoint.resolve()
            original_pair.a1_sha256 = ev.sha256(original_pair.a1)
            current = root / 'background'
            snapshot(original_pair, current)
            record['stages'].append(dict(stage='a1_background_v1', action='reuse', complete=True,
                                         source=str(original_pair.a1), a1_sha256=original_pair.a1_sha256))
            persist()
        else:
            execute('Background readout', 'train_v4_a1_background.py', [
                '--checkpoint-dir', current, '--output-dir', root / 'background',
                '--cache-dir', args.cache_dir / 'background', '--seed', args.seed,
                '--epochs', args.background_epochs, '--batch-size', args.background_batch_size,
                '--micro-batch-size', args.background_micro_batch_size, '--device', 'cuda'])
            current = root / 'background'
        stage = 'a1_background_v1'
        inspect_pair(current, args.seed)
    if stage == 'a1_background_v1':
        execute('Fusion-aware A1', 'v4_a1_fusion_training.py', [
            'train', '--checkpoint-dir', current, '--output-dir', root / 'checkpoints',
            '--cache-dir', args.cache_dir / 'fusion', '--seed', args.seed,
            '--epochs', args.fusion_epochs, '--batch-size', args.batch_size,
            '--micro-batch-size', args.micro_batch_size, '--lr', args.lr, '--device', 'cuda'])
    final, _ = inspect_pair(root / 'checkpoints', args.seed)
    record.update(complete=True, final_ema_sha256=final.ema_sha256, final_a1_sha256=final.a1_sha256)
    persist()
    print(f'Final checkpoints: {root / "checkpoints"}', flush=True)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--cache-dir', type=Path, required=True)
    p.add_argument('--checkpoint-dir', type=Path, help='Existing original, Background, or Fusion EMA/A1 pair')
    p.add_argument('--background-checkpoint', type=Path, help='Separate Background file matching the original pair')
    p.add_argument('--a1-checkpoint', type=Path, help='Original A1 only: train the missing EMA')
    for name, default in (('seed', 2026), ('ema-epochs', 10), ('a1-epochs', 10),
                          ('background-epochs', 30), ('fusion-epochs', 5),
                          ('ema-batch-size', 1), ('ema-micro-batch-size', 1), ('a1-batch-size', 4),
                          ('background-batch-size', 64), ('background-micro-batch-size', 64),
                          ('batch-size', 4), ('micro-batch-size', 1)):
        p.add_argument('--' + name, type=int, default=default)
    p.add_argument('--lr', type=float, default=1e-5)
    return p


if __name__ == '__main__':
    run(parser().parse_args())
