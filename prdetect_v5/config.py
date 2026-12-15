"""The selected recipe, not an ablation/search configuration."""
from dataclasses import dataclass

CONFIG_ID = 'edge_twenty'
SEEDS = (2020, 2022, 2024, 2025, 2026)
ROBERTA_REVISION = 'e2da8e2f811d1448a5b465c236feacd80ffbac7b'


def legacy_config():
    """Historical checkpoint metadata kept for strict compatibility."""
    return dict(name=CONFIG_ID, backbone='rgcn', readout='pool3', ai_weight=1.3,
                input=0., edge=.2, hidden=.2, scale=.5, projection='learned',
                relations='typed', reverse=False, graph_edges=True)


@dataclass(frozen=True)
class TrainingConfig:
    legacy_epochs: int = 15
    head_epochs: int = 15
    batch_size: int = 8
    legacy_lr: float = 3e-4
    head_lr: float = 1e-4
    weight_decay: float = .01
    ai_weight: float = 1.3
    head_dropout: float = .1
    cache_nodes: bool = True

    def __post_init__(self):
        if min(self.legacy_epochs, self.head_epochs, self.batch_size) < 1:
            raise ValueError('Epoch and batch counts must be positive')
