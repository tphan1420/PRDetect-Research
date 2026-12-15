"""Read historical ablation/notebook-14 artifacts without extracting whole ZIPs."""
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import torch

from .config import CONFIG_ID, legacy_config
from .models import RGM, V5Full


def sha256(blob):
    return hashlib.sha256(blob).hexdigest()


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    staged = path.with_suffix(path.suffix + '.tmp')
    staged.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    staged.replace(path)


def save_checkpoint(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    staged = path.with_suffix('.pt.tmp')
    torch.save(value, staged)
    staged.replace(path)


class ArtifactStore:
    def __init__(self, path, marker):
        self.path = Path(path)
        self.archive = ZipFile(self.path) if self.path.is_file() else None
        self.prefix = ''
        names = self.archive.namelist() if self.archive else []
        matches = ([n for n in names if PurePosixPath(n).name == marker] if self.archive else
                   list(self.path.rglob(marker)))
        if len(matches) != 1:
            self.close()
            raise ValueError(f'Expected exactly one {marker} in {path}')
        if self.archive:
            self.prefix = str(matches[0])[:-len(marker)]
        else:
            self.path = matches[0].parent

    def read(self, name):
        name = str(name).replace('\\', '/')
        member = PurePosixPath(name)
        if member.is_absolute() or '..' in member.parts or ':' in name:
            raise ValueError(f'Unsafe artifact member: {name}')
        if self.archive:
            return self.archive.read(self.prefix + name)
        return (self.path / name).read_bytes()

    def json(self, name):
        return json.loads(self.read(name))

    def close(self):
        if self.archive:
            self.archive.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def read_rgm(store, seed):
    entries = [r for r in store.json('checkpoint_index.json') if
               r['config_id'] == CONFIG_ID and r['seed'] == seed and
               r['state'] == 'raw' and r['policy'] == 'robust']
    if len(entries) != 1:
        raise ValueError(f'Missing/ambiguous {CONFIG_ID} Raw + robust seed {seed}')
    entry = entries[0]
    blob = store.read(entry['path'])
    if sha256(blob) != entry['sha256']:
        raise ValueError('RGM checkpoint hash mismatch')
    ck = torch.load(io.BytesIO(blob), map_location='cpu', weights_only=True)
    if (ck['recipe']['config'] != legacy_config() or ck['recipe']['seed'] != seed or
            ck['state_type'] != 'raw' or ck['policy'] != 'robust'):
        raise ValueError('Checkpoint is not the selected V5 recipe')
    model = RGM()
    model.load_state_dict(ck['state'], strict=True)
    return model, ck, entry


def read_full(legacy_store, head_store, seed, device='cpu', *, expected_train_hash=None):
    rgm, legacy, entry = read_rgm(legacy_store, seed)
    rows = [r for r in head_store.json('head_index.json') if r['config_id'] == CONFIG_ID and r['seed'] == seed]
    if len(rows) != 1:
        raise ValueError(f'Missing/ambiguous AFH seed {seed}')
    record = rows[0]
    blob = head_store.read(record['path'])
    if sha256(blob) != record['sha256'] or record['recipe']['legacy_sha256'] != entry['sha256']:
        raise ValueError('AFH hash or RGM association mismatch')
    ck = torch.load(io.BytesIO(blob), map_location='cpu', weights_only=True)
    if ck['recipe'] != record['recipe']:
        raise ValueError('AFH recipe mismatch')
    if legacy['recipe']['revision'] != ck['recipe']['revision']:
        raise ValueError('Encoder revision mismatch')
    if expected_train_hash is not None and (
        legacy['recipe']['train_hash'] != expected_train_hash or
        ck['recipe'].get('train_hash') != expected_train_hash
    ):
        raise ValueError(f'RGM/AFH seed {seed} do not match the requested training split')
    model = V5Full(rgm, ck['recipe']['dropout'])
    model.afh.load_state_dict(ck['state'], strict=True)
    return model.to(device).eval(), legacy['recipe']['revision'], dict(legacy=entry, head=record)
