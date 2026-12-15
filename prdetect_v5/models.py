"""Only the selected RGM and AFH; checkpoint parameter names are preserved."""
import torch
from torch import nn
from torch_geometric.nn import global_mean_pool

from model.RGCNBackbone import Net


class RGM(nn.Module):
    def __init__(self):
        super().__init__()
        # Preserve the initialization RNG sequence of LegacyExperiment.
        _ = nn.Linear(768, 768, bias=False)
        self.projection = nn.Linear(768, 768, bias=False)
        nn.init.eye_(self.projection.weight)
        self.backbone = Net(R=60, in_dim=768, d=384, nb=12, L=2, p=.2,
                            p_in=0., edge_drop=.2, use_struct=False, use_gfeat=False,
                            readout='pool3', aug='none', mode='low')

    def features_and_logit(self, batch):
        graph = dict(x=.5 * self.projection(batch.x_legacy.float()), src=batch.edge_index[0],
                     dst=batch.edge_index[1], rel=batch.edge_type, bidx=batch.batch, B=batch.num_graphs)
        nodes = self.backbone.encode_nodes(graph)
        return nodes, self.backbone.read_nodes(nodes, graph)

    def forward(self, batch):
        return self.features_and_logit(batch)[1]


class AFH(nn.Sequential):
    """Keep numeric layer keys 0/1/4 to read notebook-14 head checkpoints."""
    def __init__(self, dropout=.1):
        super().__init__(nn.LayerNorm(1152), nn.Linear(1152, 192), nn.GELU(),
                         nn.Dropout(dropout), nn.Linear(192, 1))


class V5Full(nn.Module):
    def __init__(self, rgm, head_dropout=.1):
        super().__init__()
        self.rgm = rgm.requires_grad_(False).eval()
        # A freshly trained stage-1 module can still hold its last gradients.
        self.rgm.zero_grad(set_to_none=True)
        self.afh = AFH(head_dropout)

    def train(self, mode=True):
        super().train(mode)
        self.rgm.eval()
        return self

    def forward(self, batch):
        if hasattr(batch, 'h_legacy'):
            nodes, legacy = batch.h_legacy.float(), batch.z_legacy
        else:
            with torch.no_grad():
                nodes, legacy = self.rgm.features_and_logit(batch)
        features = torch.cat((batch.x_aligned.float(), nodes), dim=1)
        aligned = global_mean_pool(self.afh(features), batch.batch, size=batch.num_graphs).squeeze(-1)
        return legacy, aligned

    def full_logit(self, batch):
        legacy, aligned = self(batch)
        return torch.minimum(legacy, aligned)
