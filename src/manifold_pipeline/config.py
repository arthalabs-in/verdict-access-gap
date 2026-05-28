from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional

import yaml


@dataclass
class ModelConfig:
    model_name: str
    fallback_model_name: Optional[str] = None
    dtype: str = "float16"
    max_new_tokens: int = 1
    max_new_tokens_by_split: Dict[str, int] = field(default_factory=dict)
    min_new_tokens_by_split: Dict[str, int] = field(default_factory=dict)
    max_input_tokens: int = 192
    batch_size: int = 6
    trust_remote_code: bool = False
    local_files_only: bool = False
    hallucinatory_sampling: bool = False
    hallucinatory_temperature: float = 0.9
    hallucinatory_top_p: float = 0.95


@dataclass
class DataSplitConfig:
    dataset: str
    subset: str
    split: str
    max_samples: int


@dataclass
class DataConfig:
    use_synthetic_when_offline: bool
    max_total_samples: int
    splits: Dict[str, DataSplitConfig]


@dataclass
class MetricsConfig:
    knn_k: int = 20
    basin_clusters: int = 10
    layer_stride_for_geometry: int = 1
    max_points_for_geometry: int = 4000
    consensus_topk_vocab: int = 256
    sinkhorn_subset_size: int = 512
    sinkhorn_max_tokens: int = 64
    sinkhorn_layer_stride: int = 2
    ot_blur: float = 0.05


@dataclass
class RuntimeConfig:
    output_dir: str
    checkpoint_dir: str
    figures_dir: str
    reports_dir: str
    resume: bool = True
    save_every_batches: int = 20
    num_workers: int = 0
    pin_memory: bool = False
    log_level: str = "INFO"


@dataclass
class TokenTimeConfig:
    enabled: bool = False
    window_tokens: int = 64
    anchors: list[str] = field(default_factory=lambda: ["answer_end", "decision_end"])
    strict_exclude_last_token: bool = True
    max_samples: int = 0
    only_predicted_pass: bool = True
    batch_size: int = 8
    near_boundary_tau_quantile: float = 0.2
    save_timeseries: bool = True
    max_timeseries_samples: int = 2000


@dataclass
class TokenBasinConfig:
    enabled: bool = False
    splits: list[str] = field(default_factory=lambda: ["hallucinatory", "reasoning_hard"])
    max_samples_per_split: int = 0
    min_generated_tokens: int = 2
    save_timeseries: bool = True
    max_timeseries_samples: int = 2000
    basin_clusters: Optional[int] = None


@dataclass
class InterventionConfig:
    enabled: bool = False
    trigger: str = "near_boundary_and_instability"
    trigger_feature_set: str = "auto"
    near_boundary_quantile: float = 0.2
    instability_quantile: float = 0.8
    direction: str = "head_diff"
    delta: float = 0.2
    alpha_max: float = 1.5
    assignment_seeds: list[int] = field(default_factory=lambda: [11, 23, 37])
    conditions: list[str] = field(default_factory=lambda: ["control", "steer_fail", "random", "steer_pass"])
    max_samples: int = 0


@dataclass
class MechanismConfig:
    token_time: TokenTimeConfig = field(default_factory=TokenTimeConfig)
    token_basin: TokenBasinConfig = field(default_factory=TokenBasinConfig)
    intervention: InterventionConfig = field(default_factory=InterventionConfig)


@dataclass
class ExperimentConfig:
    experiment_name: str
    seed: int
    device: str
    model: ModelConfig
    data: DataConfig
    metrics: MetricsConfig
    runtime: RuntimeConfig
    mechanism: MechanismConfig = field(default_factory=MechanismConfig)


def _parse_split_map(raw: Dict[str, Dict[str, Any]]) -> Dict[str, DataSplitConfig]:
    return {name: DataSplitConfig(**cfg) for name, cfg in raw.items()}


def load_config(path: str | Path) -> ExperimentConfig:
    with Path(path).open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)

    model_raw = dict(raw["model"])
    model_raw["max_new_tokens"] = int(model_raw.get("max_new_tokens", 1))
    model_raw["max_new_tokens_by_split"] = {
        str(k): int(v) for k, v in dict(model_raw.get("max_new_tokens_by_split", {})).items()
    }
    model_raw["min_new_tokens_by_split"] = {
        str(k): int(v) for k, v in dict(model_raw.get("min_new_tokens_by_split", {})).items()
    }
    model_raw["hallucinatory_sampling"] = bool(model_raw.get("hallucinatory_sampling", False))
    model_raw["hallucinatory_temperature"] = float(model_raw.get("hallucinatory_temperature", 0.9))
    model_raw["hallucinatory_top_p"] = float(model_raw.get("hallucinatory_top_p", 0.95))

    mechanism_raw = dict(raw.get("mechanism", {}))
    token_time_raw = dict(mechanism_raw.get("token_time", {}))
    token_time_raw["enabled"] = bool(token_time_raw.get("enabled", False))
    token_time_raw["window_tokens"] = int(token_time_raw.get("window_tokens", 64))
    token_time_raw["anchors"] = [str(x) for x in token_time_raw.get("anchors", ["answer_end", "decision_end"])]
    token_time_raw["strict_exclude_last_token"] = bool(token_time_raw.get("strict_exclude_last_token", True))
    token_time_raw["max_samples"] = int(token_time_raw.get("max_samples", 0))
    token_time_raw["only_predicted_pass"] = bool(token_time_raw.get("only_predicted_pass", True))
    token_time_raw["batch_size"] = int(token_time_raw.get("batch_size", 8))
    token_time_raw["near_boundary_tau_quantile"] = float(token_time_raw.get("near_boundary_tau_quantile", 0.2))
    token_time_raw["save_timeseries"] = bool(token_time_raw.get("save_timeseries", True))
    token_time_raw["max_timeseries_samples"] = int(token_time_raw.get("max_timeseries_samples", 2000))

    token_basin_raw = dict(mechanism_raw.get("token_basin", {}))
    token_basin_raw["enabled"] = bool(token_basin_raw.get("enabled", False))
    token_basin_raw["splits"] = [str(x) for x in token_basin_raw.get("splits", ["hallucinatory", "reasoning_hard"])]
    token_basin_raw["max_samples_per_split"] = int(token_basin_raw.get("max_samples_per_split", 0))
    token_basin_raw["min_generated_tokens"] = int(token_basin_raw.get("min_generated_tokens", 2))
    token_basin_raw["save_timeseries"] = bool(token_basin_raw.get("save_timeseries", True))
    token_basin_raw["max_timeseries_samples"] = int(token_basin_raw.get("max_timeseries_samples", 2000))
    basin_clusters = token_basin_raw.get("basin_clusters", None)
    token_basin_raw["basin_clusters"] = int(basin_clusters) if basin_clusters is not None else None

    intervention_raw = dict(mechanism_raw.get("intervention", {}))
    intervention_raw["enabled"] = bool(intervention_raw.get("enabled", False))
    intervention_raw["trigger"] = str(intervention_raw.get("trigger", "near_boundary_and_instability"))
    intervention_raw["trigger_feature_set"] = str(intervention_raw.get("trigger_feature_set", "auto"))
    intervention_raw["near_boundary_quantile"] = float(intervention_raw.get("near_boundary_quantile", 0.2))
    intervention_raw["instability_quantile"] = float(intervention_raw.get("instability_quantile", 0.8))
    intervention_raw["direction"] = str(intervention_raw.get("direction", "head_diff"))
    intervention_raw["delta"] = float(intervention_raw.get("delta", 0.2))
    intervention_raw["alpha_max"] = float(intervention_raw.get("alpha_max", 1.5))
    intervention_raw["assignment_seeds"] = [int(x) for x in intervention_raw.get("assignment_seeds", [11, 23, 37])]
    intervention_raw["conditions"] = [str(x) for x in intervention_raw.get("conditions", ["control", "steer_fail", "random", "steer_pass"])]
    intervention_raw["max_samples"] = int(intervention_raw.get("max_samples", 0))

    config = ExperimentConfig(
        experiment_name=raw["experiment_name"],
        seed=int(raw["seed"]),
        device=str(raw["device"]),
        model=ModelConfig(**model_raw),
        data=DataConfig(
            use_synthetic_when_offline=bool(raw["data"]["use_synthetic_when_offline"]),
            max_total_samples=int(raw["data"]["max_total_samples"]),
            splits=_parse_split_map(raw["data"]["splits"]),
        ),
        metrics=MetricsConfig(**raw["metrics"]),
        runtime=RuntimeConfig(**raw["runtime"]),
        mechanism=MechanismConfig(
            token_time=TokenTimeConfig(**token_time_raw),
            token_basin=TokenBasinConfig(**token_basin_raw),
            intervention=InterventionConfig(**intervention_raw),
        ),
    )
    return config
