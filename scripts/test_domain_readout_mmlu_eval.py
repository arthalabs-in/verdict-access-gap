from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from manifold_pipeline.workspaces.domain_readout.eval_mmlu import _adapter_metadata_from_bundle


def test_adapter_metadata_from_bundle_extracts_rank_and_gate_settings() -> None:
    bundle = {
        "state_dict": {
            "lora_a.weight": torch.zeros((8, 1024), dtype=torch.float32),
            "lora_b.weight": torch.zeros((151936, 8), dtype=torch.float32),
        },
        "selected_layer": 16,
        "risk_threshold": 0.5,
        "gate_scale": 12.0,
    }
    meta = _adapter_metadata_from_bundle(bundle)
    assert meta["rank"] == 8
    assert meta["selected_layer"] == 16
    assert meta["risk_threshold"] == 0.5
    assert meta["gate_scale"] == 12.0
