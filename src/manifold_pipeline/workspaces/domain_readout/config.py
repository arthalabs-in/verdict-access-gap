from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass
class DomainSourceConfig:
    name: str
    source_path: str
    source_format: str
    train_split: str
    eval_split: str
    max_train_examples: int = 0
    max_eval_examples: int = 0


@dataclass
class DomainReadoutConfig:
    experiment_name: str
    model_config: str
    probe_state_path: str
    output_dir: str
    seed: int = 20260420
    rank: int = 8
    batch_size: int = 1
    train_steps: int = 200
    learning_rate: float = 0.0005
    weight_decay: float = 0.0001
    hidden_dropout: float = 0.0
    gate_scale: float = 12.0
    risk_threshold: float = 0.5
    ce_weight_floor: float = 0.25
    kl_weight: float = 0.02
    delta_weight: float = 0.0005
    entropy_floor: float = 4.0
    entropy_weight: float = 0.02
    max_input_tokens: int | None = None
    eval_every: int = 10
    unified_name: str = "unified"
    domains: list[DomainSourceConfig] | None = None
    log_level: str = "INFO"


def load_domain_readout_config(path: str | Path) -> DomainReadoutConfig:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    domains = [
        DomainSourceConfig(
            name=str(item["name"]),
            source_path=str(item["source_path"]),
            source_format=str(item["source_format"]),
            train_split=str(item["train_split"]),
            eval_split=str(item["eval_split"]),
            max_train_examples=int(item.get("max_train_examples", 0)),
            max_eval_examples=int(item.get("max_eval_examples", 0)),
        )
        for item in raw.get("domains", [])
    ]
    return DomainReadoutConfig(
        experiment_name=str(raw["experiment_name"]),
        model_config=str(raw["model_config"]),
        probe_state_path=str(raw["probe_state_path"]),
        output_dir=str(raw["output_dir"]),
        seed=int(raw.get("seed", 20260420)),
        rank=int(raw.get("rank", 8)),
        batch_size=int(raw.get("batch_size", 1)),
        train_steps=int(raw.get("train_steps", 200)),
        learning_rate=float(raw.get("learning_rate", 0.0005)),
        weight_decay=float(raw.get("weight_decay", 0.0001)),
        hidden_dropout=float(raw.get("hidden_dropout", 0.0)),
        gate_scale=float(raw.get("gate_scale", 12.0)),
        risk_threshold=float(raw.get("risk_threshold", 0.5)),
        ce_weight_floor=float(raw.get("ce_weight_floor", 0.25)),
        kl_weight=float(raw.get("kl_weight", 0.02)),
        delta_weight=float(raw.get("delta_weight", 0.0005)),
        entropy_floor=float(raw.get("entropy_floor", 4.0)),
        entropy_weight=float(raw.get("entropy_weight", 0.02)),
        max_input_tokens=int(raw["max_input_tokens"]) if raw.get("max_input_tokens", None) is not None else None,
        eval_every=int(raw.get("eval_every", 10)),
        unified_name=str(raw.get("unified_name", "unified")),
        domains=domains,
        log_level=str(raw.get("log_level", "INFO")),
    )
