import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pytest
import torch
from torch_geometric.data import Batch, Data

from prdetect_v5.checkpoints import ArtifactStore, read_full
from prdetect_v5.config import TrainingConfig, ROBERTA_REVISION
from prdetect_v5.models import RGM, V5Full
from prdetect_v5.training import cache_nodes, fit, reset_rng, train_selected

ROOT = Path(__file__).resolve().parents[1]


def graphs():
    return [Data(x_legacy=torch.randn(5, 768), x_aligned=torch.randn(5, 768),
                 edge_index=torch.tensor([[0, 1, 2, 3, 4], [1, 2, 3, 4, 4]]),
                 edge_type=torch.tensor([1, 2, 3, 4, 5]), num_nodes=5,
                 y=torch.tensor([float(y)])) for y in (0, 1)]


def test_full_freezes_rgm_and_cached_nodes_preserve_logits():
    torch.set_num_threads(2)
    model = V5Full(RGM()).eval()
    data = graphs()
    batch = Batch.from_data_list(data)
    with torch.no_grad():
        expected = model(batch)
        actual = model(Batch.from_data_list(cache_nodes(model, data, 'cpu', 8)))
    for a, b in zip(actual, expected):
        torch.testing.assert_close(a, b)
    model.train()
    assert not model.rgm.training and model.afh.training
    model(batch)[1].sum().backward()
    assert all(p.grad is None for p in model.rgm.parameters())
    assert model.afh[-1].weight.grad is not None


def test_train_both_stages_and_reload_raw_and_head():
    data = graphs()
    validation = dict(clean=data, repeat=data)
    cfg = TrainingConfig(legacy_epochs=1, head_epochs=1, batch_size=2)
    with TemporaryDirectory() as tmp:
        reset_rng(2020)
        rgm = RGM()
        ck = fit('rgm', rgm, data, validation, 2020, cfg, Path(tmp)/'rgm.pt', {}, 'cpu')
        rgm.load_state_dict(ck['state'])
        model = V5Full(rgm)
        head = fit('afh', model, data, validation, 2020, cfg, Path(tmp)/'head.pt', {}, 'cpu')
        model.afh.load_state_dict(head['state'], strict=True)
        assert head['epoch'] == 1
        assert all(p.grad is None for p in model.rgm.parameters())


def test_store_rejects_traversal():
    with TemporaryDirectory() as tmp:
        Path(tmp, 'index.json').write_text('{}')
        with ArtifactStore(tmp, 'index.json') as store:
            with pytest.raises(ValueError):
                store.read('../weights.pt')


def test_train_pipeline_indexes_can_reload_full(tmp_path):
    torch.set_num_threads(2)
    data = graphs()
    source = tmp_path / 'data.json'
    source.write_text('{"text":"a","label":0}\n{"text":"b","label":1}\n')
    out = tmp_path / 'run'
    cfg = TrainingConfig(legacy_epochs=1, head_epochs=1, batch_size=2)
    train_selected(data, {'clean': data}, source, {'clean': source}, out, [2020], cfg,
                   'cpu', ROBERTA_REVISION)
    with ArtifactStore(out, 'checkpoint_index.json') as ls, ArtifactStore(out, 'head_index.json') as hs:
        model, revision, provenance = read_full(ls, hs, 2020)
        assert revision == ROBERTA_REVISION
        assert provenance['head']['recipe']['legacy_sha256'] == provenance['legacy']['sha256']
        with torch.no_grad():
            assert model.full_logit(Batch.from_data_list(data)).shape == (2,)


def test_evaluation_streams_sources_and_reports_seed_std(tmp_path, monkeypatch):
    from contextlib import contextmanager
    from types import SimpleNamespace
    from prdetect_v5 import evaluation
    cases = []
    for table in ('table2', 'table3', 'table4'):
        for i in range(5):
            # Table 2/4 Original share a source, as in the real benchmark.
            stem = f'{"table2" if table == "table4" and i == 0 else table}_{i}'
            path = tmp_path / (stem + '.json')
            path.write_text('fixture')
            cases.append(SimpleNamespace(source=path.name, suite=table, condition='Original' if i == 0 else str(i)))
    class FakeBuilder:
        device = torch.device('cpu')
        revision = ROBERTA_REVISION
        built = 0
        active = False

        @contextmanager
        def temporary(self, source):
            assert not self.active
            self.active = True
            self.built += 1
            cache = tmp_path / 'graph.pt'
            cache.write_text('graph')
            try:
                yield graphs()
            finally:
                cache.unlink()
                self.active = False

    class FakeFull(torch.nn.Module):
        def __init__(self, seed):
            super().__init__()
            self.seed = seed

        def forward(self, batch):
            z = (batch.y * 2 - 1) if self.seed == 2020 else torch.ones_like(batch.y)
            return z, z

    monkeypatch.setattr(evaluation, 'benchmark_cases', lambda *_: cases)
    monkeypatch.setattr(evaluation, 'read_full', lambda _, __, seed, ___: (FakeFull(seed), ROBERTA_REVISION, {}))
    builder = FakeBuilder()
    frame = evaluation.evaluate(None, None, builder, tmp_path, tmp_path / 'out', [2020, 2022])
    assert builder.built == 14 and not builder.active
    assert not (tmp_path / 'graph.pt').exists()
    assert len(frame) == 15 * 2 * 3
    summary = evaluation.pd.read_csv(tmp_path / 'out/table_average_metrics_percent.csv',
                                     header=[0, 1], index_col=[0, 1])
    row = summary.loc[('table4', 'full')]
    assert row[('accuracy', 'mean')] == 75
    assert row[('accuracy', 'std')] == pytest.approx(np.std([100, 50], ddof=1))


def test_real_checkpoints_match_notebook14_forward():
    checkpoint = ROOT/'result/v5/edge_twenty/checkpoints/edge_twenty_hc3_5seeds.zip'
    notebook = ROOT/'notebooks/kaggle/v5/14_v5_full_six_legacy_configs_hc3.ipynb'
    if not (checkpoint.exists() and notebook.exists()):
        pytest.skip('Local historical checkpoint fixtures are not distributed with source code')
    from torch import nn
    from torch.nn import functional as F
    from torch_geometric.nn import GCNConv, global_mean_pool, global_max_pool
    from model.RGCNBackbone import Net, seg_softmax
    from model.GCN2 import GCN2
    ns = dict(torch=torch, nn=nn, F=F, np=np, Net=Net, GCN2=GCN2,
              GCNConv=GCNConv, global_mean_pool=global_mean_pool, global_max_pool=global_max_pool,
              seg_softmax=seg_softmax, HEAD_DROPOUT=.1)
    cells = json.loads(notebook.read_text(encoding='utf-8'))['cells']
    exec(''.join(cells[3]['source']), ns)
    with ArtifactStore(checkpoint, 'checkpoint_index.json') as ls, ArtifactStore(checkpoint, 'head_index.json') as hs:
        for seed in (2020, 2022, 2024, 2025, 2026):
            model, _, provenance = read_full(ls, hs, seed)
            ck = torch.load(io.BytesIO(ls.read(provenance['legacy']['path'])), map_location='cpu', weights_only=True)
            hc = torch.load(io.BytesIO(hs.read(provenance['head']['path'])), map_location='cpu', weights_only=True)
            old = ns['SelectedFull'](ck).eval()
            old.aligned_head.load_state_dict(hc['state'], strict=True)
            batch = Batch.from_data_list(graphs())
            with torch.no_grad():
                for actual, expected in zip(model(batch), old(batch)):
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
