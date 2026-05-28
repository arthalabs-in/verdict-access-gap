from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from manifold_pipeline.workspaces.domain_readout.chat import apply_domain_readout_adapter, trim_chat_history
from manifold_pipeline.workspaces.domain_readout.modeling import GatedReadoutLoRA


def test_trim_chat_history_keeps_latest_turns() -> None:
    history = [
        {"role": "user", "content": "u1"},
        {"role": "assistant", "content": "a1"},
        {"role": "user", "content": "u2"},
        {"role": "assistant", "content": "a2"},
        {"role": "user", "content": "u3"},
        {"role": "assistant", "content": "a3"},
    ]
    trimmed = trim_chat_history(history, max_history_turns=2)
    assert trimmed == history[-4:]


def test_apply_domain_readout_adapter_changes_logits_when_gate_is_active() -> None:
    adapter = GatedReadoutLoRA(hidden_size=3, vocab_size=4, rank=2, dropout_p=0.0)
    with torch.no_grad():
        adapter.lora_a.weight.copy_(
            torch.tensor(
                [
                    [1.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0],
                ],
                dtype=torch.float32,
            )
        )
        adapter.lora_b.weight.copy_(
            torch.tensor(
                [
                    [1.0, 0.0],
                    [0.0, 1.0],
                    [0.5, 0.5],
                    [0.0, 0.0],
                ],
                dtype=torch.float32,
            )
        )

    hidden = torch.tensor([[2.0, 3.0, 0.0]], dtype=torch.float32)
    logits = torch.tensor([[0.1, 0.2, 0.3, 0.4]], dtype=torch.float32)
    adapted_logits, delta = apply_domain_readout_adapter(adapter, hidden, logits, gate=torch.tensor([0.5]))

    expected_delta = torch.tensor([[2.0, 3.0, 2.5, 0.0]], dtype=torch.float32)
    expected_logits = logits + (0.5 * expected_delta)
    assert torch.allclose(delta, expected_delta)
    assert torch.allclose(adapted_logits, expected_logits)
