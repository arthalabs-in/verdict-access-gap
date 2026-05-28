from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

try:
    import torch
except Exception:  # pragma: no cover
    torch = None


@dataclass
class FrozenCorrectnessProbe:
    coef: np.ndarray
    intercept: float
    selected_layer: int

    @classmethod
    def load(cls, path: str | Path) -> "FrozenCorrectnessProbe":
        with np.load(path) as data:
            return cls(
                coef=np.asarray(data["coef"], dtype=np.float32),
                intercept=float(np.asarray(data["intercept"]).reshape(-1)[0]),
                selected_layer=int(np.asarray(data["selected_layer"]).reshape(-1)[0]),
            )

    def score_numpy(self, hidden: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        score = hidden.astype(np.float64) @ self.coef.astype(np.float64) + float(self.intercept)
        correctness_prob = 1.0 / (1.0 + np.exp(-score))
        risk_prob = 1.0 - correctness_prob
        return correctness_prob.astype(np.float32), risk_prob.astype(np.float32)

    def score_torch(self, hidden: "torch.Tensor") -> tuple["torch.Tensor", "torch.Tensor"]:
        if torch is None:
            raise RuntimeError("Torch is unavailable.")
        coef = torch.from_numpy(self.coef).to(device=hidden.device, dtype=hidden.dtype)
        score = hidden @ coef + float(self.intercept)
        correctness_prob = torch.sigmoid(score)
        risk_prob = 1.0 - correctness_prob
        return correctness_prob, risk_prob


def gate_from_risk(risk, threshold: float, scale: float):
    if torch is not None and isinstance(risk, torch.Tensor):
        return torch.sigmoid(float(scale) * (risk - float(threshold)))
    risk_np = np.asarray(risk, dtype=np.float32)
    return 1.0 / (1.0 + np.exp(-float(scale) * (risk_np - float(threshold))))


class GatedReadoutLoRA(torch.nn.Module):
    def __init__(self, hidden_size: int, vocab_size: int, rank: int, dropout_p: float):
        super().__init__()
        self.dropout = torch.nn.Dropout(float(dropout_p))
        self.lora_a = torch.nn.Linear(int(hidden_size), int(rank), bias=False)
        self.lora_b = torch.nn.Linear(int(rank), int(vocab_size), bias=False)
        torch.nn.init.normal_(self.lora_a.weight, mean=0.0, std=0.02)
        torch.nn.init.zeros_(self.lora_b.weight)

    def forward(self, hidden: "torch.Tensor", base_logits: "torch.Tensor", gate: "torch.Tensor") -> tuple["torch.Tensor", "torch.Tensor"]:
        delta = self.lora_b(self.lora_a(self.dropout(hidden)))
        adapted = base_logits + (gate.unsqueeze(-1) * delta)
        return adapted, delta
