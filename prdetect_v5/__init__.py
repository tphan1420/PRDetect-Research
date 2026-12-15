"""Canonical PRDetect V5: edge_twenty Raw + robust, with an hL-conditioned AFH."""

from .config import CONFIG_ID, SEEDS, TrainingConfig
from .models import AFH, RGM, V5Full

__all__ = ['AFH', 'RGM', 'V5Full', 'CONFIG_ID', 'SEEDS', 'TrainingConfig']
