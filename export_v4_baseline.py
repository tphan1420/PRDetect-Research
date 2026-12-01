"""Export baseline checkpoints and evaluation into one unambiguous ZIP."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZIP_DEFLATED

from evaluate_v3_quang import sha256


def export_bundle(run_dir, results_dir, archive, seed, commit):
    run_dir, results_dir, archive = map(Path, (run_dir, results_dir, archive))
    training = json.loads((run_dir / 'v4_train.json').read_text(encoding='utf-8'))
    args = training['args']
    if (training['model'] != 'v4_abla1' or args['seed'] != seed or
            args['v3_struct'] != 0 or args['v3_aug'] != 'none' or
            args['v3_readout'] != 'pool3' or args['erasure_mode'] != 'none' or
            args.get('message_mode', 'standard') != 'standard' or
            args.get('v3_select', 'lossaug') != 'lossaug' or args.get('v3_val_aug', 'swap') != 'swap' or
            args.get('a1_checkpoint') is not None):
        raise ValueError('Expected current V4 baseline, with both branches trained from scratch')
    names = [f'v4_ema_seed{seed}.pt', f'a1_seed{seed}.pt']
    manifest = json.loads((run_dir / 'manifest.json').read_text(encoding='utf-8'))
    for name in names:
        expected = [r['sha256'] for r in manifest if r['seed'] == seed and r['file'] == name]
        if expected != [sha256(run_dir / name)]:
            raise ValueError(f'Checkpoint/manifest mismatch: {name}')
    required = ['v4_train.json', 'manifest.json', f'v3_baseline_dual_seed{seed}.train.json', 'a1_history.json']
    for name in required:
        if not (run_dir / name).is_file():
            raise FileNotFoundError(run_dir / name)
    for name in ('results_by_seed.csv', 'summary.csv', 'ema_results_by_seed.csv'):
        if not (results_dir / name).is_file():
            raise FileNotFoundError(results_dir / name)
    archive.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=archive.parent) as tmp:
        staged = Path(tmp) / 'bundle.zip'
        with ZipFile(staged, 'w', ZIP_DEFLATED) as z:
            for name in names + required:
                z.write(run_dir / name, f'checkpoints/seed{seed}/{name}')
            for path in sorted(results_dir.rglob('*')):
                if path.is_file() and path.suffix.lower() != '.zip':
                    z.write(path, 'results/' + path.relative_to(results_dir).as_posix())
            z.writestr('code_commit.txt', commit + '\n')
            z.writestr('README.txt',
                f'V4 baseline HC3 seed {seed}: RGCN EMA x A1.\n'
                'Both graph classifiers trained from scratch; pretrained RoBERTa frozen.\n'
                'struct=0; training swap=none; pool3; no new experimental mechanism.\n'
                'Original validation selection uses clean + swap validation BCE.\n'
                'Fusion: product of human probabilities, threshold 0.5.\n'
                f'V4 EMA: checkpoints/seed{seed}/{names[0]}\n'
                f'A1: checkpoints/seed{seed}/{names[1]}\n'
                'Reuse this entire ZIP as input to the decision transport notebook,\n'
                'or extract checkpoints/ and evaluate with v4.py.\n')
        with ZipFile(staged) as z:
            if z.testzip() is not None:
                raise ValueError('Exported ZIP failed CRC validation')
        staged.replace(archive)
    return archive
