from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from manifold_pipeline.workspaces.domain_readout.datasets import build_assistant_target_mask
from manifold_pipeline.workspaces.domain_readout.modeling import FrozenCorrectnessProbe, gate_from_risk
from manifold_pipeline.workspaces.domain_readout.trainer import round_robin_domains


class _FakeTokenizer:
    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
        assert tokenize
        out: list[int] = [101]
        for idx, message in enumerate(messages):
            role = 11 if str(message["role"]) == "user" else 22
            content = str(message["content"])
            out.append(role)
            out.extend([1000 + idx * 100 + pos for pos, _ in enumerate(content.split(), start=1)])
            out.append(99)
        if add_generation_prompt:
            out.append(77)
        return out


def test_build_assistant_target_mask_marks_only_assistant_tokens() -> None:
    tokenizer = _FakeTokenizer()
    messages = [
        {"role": "user", "content": "alpha beta"},
        {"role": "assistant", "content": "gamma delta epsilon"},
        {"role": "user", "content": "zeta"},
    ]
    token_ids, target_mask = build_assistant_target_mask(tokenizer, messages, max_input_tokens=64)
    assert len(token_ids) >= 7
    assert len(target_mask) == len(token_ids) - 1
    assert int(np.sum(target_mask.astype(np.int32))) == 5


def test_frozen_probe_and_gate_raise_risk_when_probe_predicts_incorrect() -> None:
    probe = FrozenCorrectnessProbe(
        coef=np.asarray([2.0, 0.0], dtype=np.float32),
        intercept=-1.0,
        selected_layer=16,
    )
    hidden = np.asarray(
        [
            [2.0, 0.0],
            [-2.0, 0.0],
        ],
        dtype=np.float32,
    )
    correctness_prob, risk_prob = probe.score_numpy(hidden)
    gate = gate_from_risk(risk_prob, threshold=0.5, scale=12.0)
    assert correctness_prob[0] > correctness_prob[1]
    assert risk_prob[1] > risk_prob[0]
    assert gate[1] > gate[0]


def test_round_robin_domains_cycles_evenly() -> None:
    order = round_robin_domains(["instruct", "science", "code"], 8)
    assert order == ["instruct", "science", "code", "instruct", "science", "code", "instruct", "science"]
