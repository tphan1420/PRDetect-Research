"""python -m prdetect_v5 {train,evaluate}."""
import argparse
import json
from contextlib import ExitStack
from pathlib import Path

import torch

import evaluate_v3_quang as ev
from .checkpoints import ArtifactStore
from .config import SEEDS, ROBERTA_REVISION, TrainingConfig
from .data import GraphBuilder, validation_sources
from .evaluation import evaluate
from .training import train_selected


def main():
    parser = argparse.ArgumentParser(description='Selected V5 edge_twenty Raw + robust, no experimental branches')
    commands = parser.add_subparsers(dest='command', required=True)
    for name in ('train', 'evaluate'):
        command = commands.add_parser(name)
        command.add_argument('--output', type=Path, required=True)
        command.add_argument('--cache', type=Path, required=True)
        command.add_argument('--repo', type=Path, default=Path(__file__).resolve().parents[1])
        command.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
        command.add_argument('--seeds', type=int, nargs='+', default=list(SEEDS))
        command.add_argument('--batch-size', type=int, default=8)
        command.add_argument('--legacy-input', type=Path, required=name == 'evaluate')
    train = commands.choices['train']
    train.add_argument('--legacy-epochs', type=int, default=15)
    train.add_argument('--head-epochs', type=int, default=15)
    train.add_argument('--no-node-cache', action='store_true')
    train.add_argument('--train-domain', choices=tuple(ev.TRAINING_DOMAINS), default='hc3')
    train.add_argument('--no-disk-graphs', action='store_true',
                       help='Keep training graphs in RAM without serializing graph files')
    run = commands.choices['evaluate']
    run.add_argument('--head-input', type=Path, required=True)
    run.add_argument('--reference', type=Path)
    args = parser.parse_args()
    if not args.seeds or len(set(args.seeds)) != len(args.seeds) or not set(args.seeds) <= set(SEEDS):
        parser.error('Use distinct supported seeds: 2020 2022 2024 2025 2026')
    if args.batch_size < 1:
        parser.error('batch-size must be positive')
    args.output.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        legacy = stack.enter_context(ArtifactStore(args.legacy_input, 'checkpoint_index.json')) if args.legacy_input else None
        revision = ROBERTA_REVISION
        builder = GraphBuilder(args.cache, args.device, revision)
        if args.command == 'evaluate':
            heads = stack.enter_context(ArtifactStore(args.head_input, 'head_index.json'))
            reference = json.loads(args.reference.read_text(encoding='utf-8')) if args.reference else None
            evaluate(legacy, heads, builder, args.repo, args.output, args.seeds, args.batch_size, reference)
        else:
            # Refuse a nonempty run to avoid silently overwriting selected checkpoints.
            if any(args.output.iterdir()):
                raise FileExistsError('Use a new output directory; existing checkpoints are not overwritten')
            cfg = TrainingConfig(legacy_epochs=args.legacy_epochs, head_epochs=args.head_epochs,
                                 batch_size=args.batch_size, cache_nodes=not args.no_node_cache)
            train_graphs, validation = None, None
            try:
                domain = ev.TRAINING_DOMAINS[args.train_domain]
                source = args.repo / domain['train_source']
                val = args.repo / domain['val_source']
                paths = validation_sources(source, val, args.output / 'validation_sources', builder.encoder().nlp)
                train_graphs = builder.build(source, persist=not args.no_disk_graphs)
                validation = {name: builder.build(path, persist=not args.no_disk_graphs)
                              for name, path in paths.items()}
                builder.park_encoder()
                train_selected(train_graphs, validation, source, paths, args.output, args.seeds,
                               cfg, args.device, revision, legacy)
            finally:
                train_graphs, validation = None, None
                builder.remove(builder.files)
                builder.park_encoder()


if __name__ == '__main__':
    main()
