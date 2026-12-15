"""Feature cache with explicit ownership and per-source test cleanup."""
import gc
import json
import random
from contextlib import contextmanager
from pathlib import Path

import spacy
import torch
from torch_geometric.data import Data

from v3_a1_fusion import AlignedScorer, labels_from, read_source, source_digest
from .checkpoints import sha256
from .config import ROBERTA_REVISION


class GraphBuilder:
    def __init__(self, cache, device='cpu', revision=ROBERTA_REVISION):
        self.cache = Path(cache).resolve()
        self.cache.mkdir(parents=True, exist_ok=True)
        self.device = torch.device(device)
        self.revision = revision
        self.scorer = None
        self.files = set()

    def encoder(self):
        if self.scorer is None:
            self.scorer = AlignedScorer(None, self.device, revision=self.revision)
        self.scorer.encoder.to(self.device).eval()
        return self.scorer

    def park_encoder(self):
        if self.scorer is not None:
            self.scorer.encoder.to('cpu')
        if self.device.type == 'cuda':
            torch.cuda.empty_cache()

    def iter_graphs(self, rows, *, with_gcn=False, progress=None):
        """Encode once, keeping unrounded legacy features only for the GCN comparison."""
        scorer = self.encoder()
        labels = labels_from(rows)
        for i, (doc, label) in enumerate(zip(scorer.nlp.pipe((r['text'] for r in rows), batch_size=16), labels), 1):
            if not len(doc):
                raise ValueError(f'Empty document at row {i} ({progress or "benchmark"})')
            aligned, edges, rel = scorer.aligned_graph(doc)
            words = [t.text for t in doc]
            chunks = []
            with torch.inference_mode():
                for start in range(0, len(words), 512):
                    ids = scorer.tokenizer.convert_tokens_to_ids(words[start:start + 512])
                    inputs = torch.tensor([ids], dtype=torch.long, device=self.device)
                    hidden = scorer.encoder(input_ids=inputs).last_hidden_state[0]
                    chunks.append(hidden.float().cpu() if with_gcn else hidden.float().cpu().half())
            legacy = torch.cat(chunks)
            if legacy.shape != aligned.shape or int(rel.max()) >= 60:
                raise ValueError('Incompatible feature/edge schema')
            graph = Data(x_legacy=legacy.half(), x_aligned=aligned.cpu().half(),
                         edge_index=edges.cpu(), edge_type=rel.cpu(), num_nodes=len(doc),
                         y=torch.tensor([int(label)], dtype=torch.float32))
            if with_gcn:
                graph.x_gcn = legacy
            if progress and (i % 100 == 0 or i == len(rows)):
                print(progress, i, '/', len(rows), flush=True)
            yield graph

    def build(self, source, *, persist=True):
        source = Path(source)
        rows = read_source(source)
        if not persist:
            return list(self.iter_graphs(rows, progress=source.stem))
        labels = labels_from(rows)
        recipe = dict(schema='v5_edge_twenty_dual_v1', source_sha256=source_digest(source),
                      revision=self.revision, spacy=spacy.__version__, torch=str(torch.__version__),
                      spacy_model=spacy.util.get_package_version('en_core_web_sm'),
                      implementation=sha256(Path(__file__).read_bytes()))
        root = Path(__file__).resolve().parents[1]
        recipe['dependencies'] = {name: sha256((root / name).read_bytes()) for name in
                                  ('v3_a1_fusion.py', 'building_graph.py', 'dep_vocab.json')}
        key = sha256(json.dumps(recipe, sort_keys=True).encode())
        path = self.cache / f'{source.stem}_{key}.pt'
        self.files.add(path)
        if path.exists():
            saved = torch.load(path, map_location='cpu', weights_only=False)
            if saved['recipe'] != recipe:
                raise ValueError('Feature cache recipe mismatch')
            graphs = saved['graphs']
        else:
            graphs = list(self.iter_graphs(rows, progress=source.stem))
            staged = path.with_suffix('.tmp')
            torch.save(dict(recipe=recipe, graphs=graphs), staged)
            staged.replace(path)
        if len(graphs) != len(labels) or [int(g.y.item()) for g in graphs] != labels.tolist():
            raise ValueError('Feature cache label/order mismatch')
        return graphs

    def remove(self, paths):
        for path in paths:
            path = Path(path).resolve()
            if path.parent != self.cache or path.suffix != '.pt':
                raise ValueError('Refusing cleanup outside owned cache')
            for candidate in (path, path.with_suffix('.tmp')):
                size = candidate.stat().st_size if candidate.exists() else 0
                candidate.unlink(missing_ok=True)
                if size:
                    print(f'Deleted graph cache: {candidate.name} ({size / 2**20:.1f} MiB)', flush=True)

    @contextmanager
    def temporary(self, source):
        before = set(self.files)
        graphs = None
        try:
            graphs = self.build(source)
            self.park_encoder()
            yield graphs
        finally:
            graphs = None
            self.park_encoder()
            self.remove(self.files - before)
            self.files = before
            gc.collect()


def validation_sources(train_source, val_source, work, nlp):
    """Keep the notebook's deduplication/serialization and repeat-corruption recipe."""
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    text_key = lambda text: sha256(' '.join(text.split()).encode('utf-8'))
    train_keys = {text_key(r['text']) for r in read_source(Path(train_source))}
    retained = {}
    for row in read_source(Path(val_source)):
        key = text_key(row['text'])
        if key in train_keys:
            continue
        if key in retained and labels_from([row])[0] != labels_from([retained[key]])[0]:
            raise ValueError('Duplicate validation text with conflicting labels')
        retained.setdefault(key, row)
    rows = list(retained.values())
    sources = {}
    for name, corruption in [('clean', None), ('repeat25_3101', 3101), ('repeat25_3102', 3102)]:
        output = rows
        if corruption is not None:
            rng = random.Random(corruption)
            output = []
            for row in rows:
                doc = nlp(row['text'])
                eligible = [i for i, token in enumerate(doc) if token.is_alpha]
                selected = set(rng.sample(eligible, int(len(eligible) * .25)))
                words = []
                for i, token in enumerate(doc):
                    words.append(token.text)
                    if i in selected:
                        words.append(token.text)
                output.append(dict(row, text=' '.join(words)))
        path = work / (name + '.json')
        path.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in output), encoding='utf-8')
        sources[name] = path
    return sources
