from __future__ import annotations

from .config import DomainReadoutConfig
from .trainer import run_training


def run_domain_readout_workspace(config: DomainReadoutConfig):
    return run_training(config)
