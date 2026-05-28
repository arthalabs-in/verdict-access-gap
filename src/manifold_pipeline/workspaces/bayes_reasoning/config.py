from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd
import yaml


@dataclass
class DetectorConfig:
    artifact_path: str = "artifacts/detectors/halubench_layer17_logistic_v1.npz"
    metadata_path: str | None = "artifacts/detectors/halubench_layer17_logistic_v1.json"
    gate_layer: int = 17
    tau: float = 0.2191637183224948


@dataclass
class PromptConfig:
    prompt_family_name: str = "structured_reasoning_v1"
    section_order: list[str] = field(default_factory=lambda: ["Evidence", "Unsupported", "Tentative"])
    section_max_tokens: dict[str, int] = field(
        default_factory=lambda: {"Evidence": 32, "Unsupported": 24, "Tentative": 8}
    )
    final_label_choices: list[str] = field(default_factory=lambda: ["A", "B"])
    early_verdict_markers: list[str] = field(default_factory=lambda: ["A", "B"])
    max_prompt_tokens: int = 256


@dataclass
class ParticleConfig:
    particles: int = 4
    branch_factor: int = 3
    temperature: float = 0.8
    top_p: float = 0.9
    ess_fraction: float = 0.5
    risk_penalty_lambda: float = 1.0
    entropy_bonus: dict[str, float] = field(default_factory=lambda: {"Evidence": 0.2, "Unsupported": 0.1, "Tentative": 0.0})
    final_abstain_low: float = 0.4
    final_abstain_high: float = 0.6


@dataclass
class RiskModelConfig:
    max_iter: int = 4000
    c: float = 1.0
    calibration_method: str = "sigmoid"


@dataclass
class EvaluationConfig:
    target_coverages: list[float] = field(default_factory=lambda: [0.25, 0.50, 0.75])
    curve_points: int = 50
    self_consistency_samples: int = 6
    matched_coverage_floor: float = 0.40


@dataclass
class BayesReasoningWorkspaceConfig:
    experiment_config: str
    source_output: str
    evidence_output: str
    output_dir: str = "outputs/bayes_reasoning_workspace"
    seed: int = 20260321
    detector: DetectorConfig = field(default_factory=DetectorConfig)
    prompt: PromptConfig = field(default_factory=PromptConfig)
    particle: ParticleConfig = field(default_factory=ParticleConfig)
    risk_model: RiskModelConfig = field(default_factory=RiskModelConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)


@dataclass
class BayesReasoningArtifacts:
    summary: dict[str, Any]
    per_input: pd.DataFrame
    prompt_manifest: pd.DataFrame
    particle_traces: pd.DataFrame
    step_metrics: pd.DataFrame
    curve: pd.DataFrame


def _coerce_dict(raw: dict[str, Any] | None) -> dict[str, Any]:
    return dict(raw or {})


def load_workspace_config(path: str | Path) -> BayesReasoningWorkspaceConfig:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return BayesReasoningWorkspaceConfig(
        experiment_config=str(raw["experiment_config"]),
        source_output=str(raw["source_output"]),
        evidence_output=str(raw["evidence_output"]),
        output_dir=str(raw.get("output_dir", "outputs/bayes_reasoning_workspace")),
        seed=int(raw.get("seed", 20260321)),
        detector=DetectorConfig(**_coerce_dict(raw.get("detector"))),
        prompt=PromptConfig(**_coerce_dict(raw.get("prompt"))),
        particle=ParticleConfig(**_coerce_dict(raw.get("particle"))),
        risk_model=RiskModelConfig(**_coerce_dict(raw.get("risk_model"))),
        evaluation=EvaluationConfig(**_coerce_dict(raw.get("evaluation"))),
    )
