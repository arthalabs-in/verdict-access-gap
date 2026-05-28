from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

try:
    from scipy.optimize import linear_sum_assignment
except Exception:  # pragma: no cover
    linear_sum_assignment = None

try:
    import torch
except Exception:  # pragma: no cover
    torch = None

from .config import ExperimentConfig, load_config
from .evidence_readout import _metric_from_scores, load_completed_run_inputs
from .model_probe import ModelProbe
from .pglac import _build_halubench_matched_pool
from .types import ProbeRecord, PromptSample
from .verdict_access_law import _fit_logistic_predict, build_shared_split_manifest


HEDGE_WORDS = (
    "maybe",
    "perhaps",
    "likely",
    "possibly",
    "appears",
    "suggests",
    "could",
    "might",
    "probably",
    "unclear",
)
REFUSAL_MARKERS = (
    "i don't know",
    "cannot determine",
    "can't determine",
    "not enough information",
    "insufficient information",
    "need more context",
    "unable to determine",
)
VERBALIZED_CONFIDENCE_SUFFIX = (
    "Reply in exactly this format:\n"
    "Answer: A or B\n"
    "Confidence: integer from 0 to 100\n"
    "Do not add any other text."
)


@dataclass
class FrozenDetectorConfig:
    artifact_path: str = "artifacts/detectors/halubench_layer17_logistic_v1.npz"
    metadata_path: Optional[str] = "artifacts/detectors/halubench_layer17_logistic_v1.json"
    gate_layer: int = 17
    tau: float = 0.2191637183224948


@dataclass
class CrossModelSpec:
    name: str
    config_path: str


@dataclass
class SelectiveSuiteConfig:
    experiment_config: str
    source_output: str
    evidence_output: str
    output_dir: str = "outputs/selective_prediction_stronger_suite"
    seed: int = 20260314
    curve_points: int = 50
    max_trace_tokens: int = 8
    matched_logprob_bins: int = 6
    semantic_samples: int = 6
    semantic_temperature: float = 0.8
    semantic_top_p: float = 0.95
    domain_min_train: int = 16
    domain_min_test: int = 8
    cross_model_max_samples: int = 300
    detector: FrozenDetectorConfig = field(default_factory=FrozenDetectorConfig)
    cross_model: list[CrossModelSpec] = field(default_factory=list)


@dataclass
class ProbeSplitArtifacts:
    frame: pd.DataFrame
    prompt_hidden: np.ndarray
    answer_hidden: np.ndarray
    final_trace_hidden: np.ndarray
    final_trace_lengths: np.ndarray


def _write_json(path: str | Path, payload: dict[str, Any]) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _safe_float(value: Any) -> float | None:
    try:
        out = float(value)
    except Exception:
        return None
    return None if np.isnan(out) else out


def load_selective_suite_config(path: str | Path) -> SelectiveSuiteConfig:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    detector_raw = dict(raw.get("detector", {}))
    cross_raw = [CrossModelSpec(**dict(item)) for item in raw.get("cross_model", [])]
    return SelectiveSuiteConfig(
        experiment_config=str(raw["experiment_config"]),
        source_output=str(raw["source_output"]),
        evidence_output=str(raw["evidence_output"]),
        output_dir=str(raw.get("output_dir", "outputs/selective_prediction_stronger_suite")),
        seed=int(raw.get("seed", 20260314)),
        curve_points=int(raw.get("curve_points", 50)),
        max_trace_tokens=int(raw.get("max_trace_tokens", 8)),
        matched_logprob_bins=int(raw.get("matched_logprob_bins", 6)),
        semantic_samples=int(raw.get("semantic_samples", 6)),
        semantic_temperature=float(raw.get("semantic_temperature", 0.8)),
        semantic_top_p=float(raw.get("semantic_top_p", 0.95)),
        domain_min_train=int(raw.get("domain_min_train", 16)),
        domain_min_test=int(raw.get("domain_min_test", 8)),
        cross_model_max_samples=int(raw.get("cross_model_max_samples", 300)),
        detector=FrozenDetectorConfig(**detector_raw),
        cross_model=cross_raw,
    )


def build_probe_config(config: SelectiveSuiteConfig) -> ExperimentConfig:
    base = load_config(config.experiment_config)
    out_root = Path(config.output_dir)
    return replace(
        base,
        seed=int(config.seed),
        runtime=replace(
            base.runtime,
            output_dir=str(out_root),
            checkpoint_dir=str(out_root / "checkpoints"),
            figures_dir=str(out_root / "figures"),
            reports_dir=str(out_root),
            resume=False,
        ),
        model=replace(base.model, local_files_only=True),
    )


def _load_manifest_metadata(source_output: str | Path) -> pd.DataFrame:
    rows = _load_jsonl(Path(source_output) / "checkpoints" / "samples_manifest.jsonl")
    data = []
    for row in rows:
        if str(row.get("source_split", "")) != "hallucinatory":
            continue
        meta = dict(row.get("metadata", {}) or {})
        data.append(
            {
                "sample_id": str(row.get("sample_id")),
                "domain": str(meta.get("source_ds", "unknown")),
                "raw_label": str(meta.get("raw_label", "")),
                "prompt_template": "halubench_default_v1",
            }
        )
    return pd.DataFrame(data)


def _load_detector_artifact(cfg: FrozenDetectorConfig) -> dict[str, Any]:
    with np.load(cfg.artifact_path, allow_pickle=False) as data:
        artifact = {key: data[key] for key in data.files}
    metadata = {}
    if cfg.metadata_path and Path(cfg.metadata_path).exists():
        metadata = json.loads(Path(cfg.metadata_path).read_text(encoding="utf-8"))
    artifact["metadata"] = metadata
    return artifact


def score_frozen_detector(hidden: np.ndarray, cfg: FrozenDetectorConfig) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    artifact = _load_detector_artifact(cfg)
    mean = artifact["mean"].astype(np.float32)
    scale = np.where(artifact["scale"].astype(np.float32) < 1e-6, 1.0, artifact["scale"].astype(np.float32))
    coef = artifact["coef"].reshape(-1).astype(np.float32)
    intercept = float(np.asarray(artifact["intercept"]).reshape(-1)[0])
    if hidden.shape[1] != mean.shape[0]:
        keep = min(int(hidden.shape[1]), int(mean.shape[0]))
        hidden = hidden[:, :keep]
        mean = mean[:keep]
        scale = scale[:keep]
        coef = coef[:keep]
    x_std = ((hidden.astype(np.float32) - mean[None, :]) / scale[None, :]).astype(np.float32)
    logits = (x_std @ coef).astype(np.float64) + float(intercept)
    probs = (1.0 / (1.0 + np.exp(-np.clip(logits, -40.0, 40.0)))).astype(np.float64)
    return probs, logits, artifact


def _normalize_text(text: str) -> str:
    text = str(text or "").strip().lower()
    text = re.sub(r"^\s*(answer\s*:\s*)?([ab])\b", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip(" \n\t\r.,:;!?-")


def _parse_verbalized_response(text: str) -> tuple[Optional[str], Optional[float]]:
    raw = str(text or "")
    answer_match = re.search(r"answer\s*:\s*([ab])\b", raw, flags=re.IGNORECASE)
    conf_match = re.search(r"confidence\s*:\s*([0-9]{1,3})\b", raw, flags=re.IGNORECASE)
    answer = answer_match.group(1).upper() if answer_match else None
    conf = None
    if conf_match:
        conf = float(np.clip(int(conf_match.group(1)), 0, 100)) / 100.0
    return answer, conf


def _count_matches(text: str, terms: tuple[str, ...]) -> int:
    lowered = str(text or "").lower()
    return int(sum(lowered.count(term) for term in terms))


def _style_feature_frame(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    out["answer_length_chars"] = out["generated_text"].astype(str).map(len).astype(int)
    out["answer_length_tokens"] = out["generated_text"].astype(str).map(lambda text: len(str(text).split())).astype(int)
    out["hedge_count"] = out["generated_text"].astype(str).map(lambda text: _count_matches(text, HEDGE_WORDS)).astype(int)
    out["refusal_flag"] = out["generated_text"].astype(str).map(
        lambda text: int(any(marker in str(text).lower() for marker in REFUSAL_MARKERS))
    )
    return out


def _curve_from_scores(correct: np.ndarray, risk: np.ndarray, n_points: int) -> pd.DataFrame:
    risk = np.asarray(risk, dtype=np.float64)
    correct = np.asarray(correct, dtype=np.bool_)
    if correct.size == 0:
        return pd.DataFrame(columns=["threshold", "coverage", "answered_n", "abstained_n", "accuracy", "error_rate"])
    safe = risk.copy()
    if not np.isfinite(safe).all():
        finite = safe[np.isfinite(safe)]
        fill = float(np.nanmedian(finite)) if finite.size else 1.0
        safe = np.where(np.isfinite(safe), safe, fill)
    qs = np.linspace(0.0, 1.0, max(2, int(n_points)))
    thresholds = np.quantile(safe, qs)
    thresholds[0] = np.nextafter(float(np.min(safe)), -np.inf)
    thresholds[-1] = np.nextafter(float(np.max(safe)), np.inf)
    rows: list[dict[str, Any]] = []
    total = int(correct.size)
    for threshold in thresholds.tolist():
        answered = safe < float(threshold)
        answered_n = int(answered.sum())
        acc = float(correct[answered].mean()) if answered_n else float("nan")
        rows.append(
            {
                "threshold": float(threshold),
                "coverage": float(answered_n / max(1, total)),
                "answered_n": answered_n,
                "abstained_n": int(total - answered_n),
                "accuracy": acc,
                "error_rate": (float(1.0 - acc) if answered_n else float("nan")),
            }
        )
    return pd.DataFrame(rows).drop_duplicates(subset=["coverage"]).sort_values("coverage").reset_index(drop=True)


def _operating_point_at_coverage(curve: pd.DataFrame, coverage: float) -> pd.Series:
    if curve.empty:
        return pd.Series(dtype=float)
    idx = (curve["coverage"].astype(float) - float(coverage)).abs().idxmin()
    return curve.loc[int(idx)]


def _area_under_curve(curve: pd.DataFrame, y_col: str) -> float | None:
    valid = curve.dropna(subset=[y_col]).sort_values("coverage")
    if len(valid) < 2:
        return None
    return float(np.trapz(valid[y_col].astype(float).to_numpy(), valid["coverage"].astype(float).to_numpy()))


def _build_samples(frame: pd.DataFrame, sample_id_suffix: str = "", prompt_override_col: Optional[str] = None) -> list[PromptSample]:
    prompt_col = prompt_override_col or "prompt"
    samples: list[PromptSample] = []
    for row in frame.itertuples(index=False):
        prompt = str(getattr(row, prompt_col))
        answer_index = None if pd.isna(getattr(row, "answer_index")) else int(getattr(row, "answer_index"))
        samples.append(
            PromptSample(
                sample_id=f"{str(row.sample_id)}{sample_id_suffix}",
                source_split=str(getattr(row, "source_split", "hallucinatory")),
                dataset_name=str(getattr(row, "dataset_name", "PatronusAI/HaluBench")),
                prompt=prompt,
                choices=(None if prompt_override_col else ["PASS", "FAIL"]),
                answer_index=(None if prompt_override_col else answer_index),
                metadata={},
            )
        )
    return samples


def _records_to_frame(records: list[ProbeRecord]) -> pd.DataFrame:
    rows = []
    for record in records:
        rows.append(
            {
                "sample_id": str(record.sample_id),
                "prediction_text": str(record.prediction_text),
                "prediction_index": (None if record.prediction_index is None else int(record.prediction_index)),
                "prediction_parse_success": int(record.prediction_parse_success),
                "prediction_from_generation": int(record.prediction_from_generation),
                "prompt_prediction_text": str(record.prompt_prediction_text),
                "prompt_prediction_index": (None if record.prompt_prediction_index is None else int(record.prompt_prediction_index)),
                "is_correct": (None if record.is_correct is None else int(record.is_correct)),
                "confidence": float(record.confidence),
                "entropy": float(record.entropy),
                "prompt_tokens": int(record.prompt_tokens),
                "prompt_logit_margin": float(record.prompt_logit_margin),
                "prompt_b_minus_a_margin": float(record.prompt_b_minus_a_margin),
                "generated_tokens_target": int(record.generated_tokens_target),
                "generated_tokens_actual": int(record.generated_tokens_actual),
                "generated_text": str(record.generated_text),
                "generated_token_logprob_mean": _safe_float(record.generated_token_logprob_mean),
                "generated_token_logprob_sum": _safe_float(record.generated_token_logprob_sum),
            }
        )
    return pd.DataFrame(rows)


def _probe_batch_diagnostics(
    model_probe: ModelProbe,
    batch_samples: list[PromptSample],
    max_trace_tokens: int,
    collect_traces: bool,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame, np.ndarray, np.ndarray]:
    if model_probe.dry_run:
        answer_hidden, records = model_probe._probe_batch_dry(batch_samples, seed_offset=int(model_probe.config.seed))
        prompt_hidden = answer_hidden.astype(np.float32)
        answer_hidden = answer_hidden.astype(np.float32)
        trace_hidden = np.zeros((len(batch_samples), int(max_trace_tokens), model_probe.hidden_size), dtype=np.float32)
        trace_lengths = np.zeros(len(batch_samples), dtype=np.int32)
        for idx, record in enumerate(records):
            trace_len = min(int(max_trace_tokens), max(1, int(record.generated_tokens_actual)))
            trace_hidden[idx, :trace_len, :] = answer_hidden[idx, -1, :][None, :]
            trace_lengths[idx] = trace_len
        return prompt_hidden, answer_hidden, _records_to_frame(records), trace_hidden, trace_lengths

    enc, outputs = model_probe._encode_prompt_batch(batch_samples)
    gen = model_probe._run_generation_batch(batch_samples=batch_samples, enc=enc, outputs=outputs, collect_final_hidden_steps=collect_traces)
    logits = gen["logits"]
    prompt_hidden = gen["prompt_hidden_np"].astype(np.float32)
    generated_hidden_sum = gen["generated_hidden_sum_np"].astype(np.float32)
    generated_hidden_count = gen["generated_hidden_count_np"].astype(np.int32)
    generated_token_ids = gen["generated_token_ids"]
    generated_token_logprobs = gen.get("generated_token_logprobs", [[] for _ in batch_samples])
    last_token_positions = (enc["attention_mask"].sum(dim=1) - 1).clamp(min=0)
    token_budgets = [model_probe._resolve_generation_budget(sample.source_split) for sample in batch_samples]
    records: list[ProbeRecord] = []
    for idx, sample in enumerate(batch_samples):
        last_pos = int(last_token_positions[idx].item())
        last_logits = logits[idx, last_pos]
        _, target_max = token_budgets[idx]
        if sample.choices:
            prompt_pred_text, prompt_pred_idx, _, confidence, entropy, prompt_margin, b_minus_a_margin = model_probe._predict_mc(
                last_logits,
                sample.choices,
                sample.answer_index,
            )
        else:
            prompt_pred_text, prompt_pred_idx, confidence, entropy, prompt_margin = model_probe._predict_open(last_logits)
            b_minus_a_margin = float("nan")
        record = ProbeRecord(
            sample_id=sample.sample_id,
            source_split=sample.source_split,
            dataset_name=sample.dataset_name,
            prediction_text=prompt_pred_text,
            prediction_index=prompt_pred_idx,
            prediction_parse_success=0,
            prediction_from_generation=0,
            prompt_prediction_text=prompt_pred_text,
            prompt_prediction_index=prompt_pred_idx,
            answer_index=sample.answer_index,
            is_correct=None,
            confidence=confidence,
            entropy=entropy,
            prompt_tokens=int(enc["attention_mask"][idx].sum().item()),
            prompt_logit_margin=prompt_margin,
            prompt_b_minus_a_margin=b_minus_a_margin,
            generated_tokens_target=target_max,
        )
        records.append(record)

    answer_hidden = np.zeros_like(prompt_hidden, dtype=np.float32)
    has_generated = generated_hidden_count > 0
    if np.any(has_generated):
        answer_hidden[has_generated] = (
            generated_hidden_sum[has_generated]
            / generated_hidden_count[has_generated][:, None, None].astype(np.float32)
        )
    if np.any(~has_generated):
        answer_hidden[~has_generated] = prompt_hidden[~has_generated]

    trace_hidden = np.zeros((len(batch_samples), int(max_trace_tokens), model_probe.hidden_size), dtype=np.float32)
    trace_lengths = np.zeros(len(batch_samples), dtype=np.int32)
    final_hidden_traces = gen.get("final_hidden_traces", [])
    for idx, record in enumerate(records):
        sample = batch_samples[idx]
        trace_len = int(generated_hidden_count[idx])
        record.generated_tokens_actual = trace_len
        token_ids = generated_token_ids[idx][:trace_len]
        token_logprobs = generated_token_logprobs[idx][:trace_len] if idx < len(generated_token_logprobs) else []
        decoded = model_probe.tokenizer.decode(token_ids, skip_special_tokens=True).strip() if token_ids else ""
        record.generated_text = decoded
        if token_logprobs:
            arr = np.asarray(token_logprobs, dtype=np.float64)
            record.generated_token_logprob_sum = float(arr.sum())
            record.generated_token_logprob_mean = float(arr.mean())
        if sample.choices:
            parsed_idx, parsed_letter, parse_success = model_probe._parse_mc_prediction(decoded, len(sample.choices))
            if parsed_idx is None:
                pred_idx = record.prompt_prediction_index
                pred_text = record.prompt_prediction_text
                from_generation = 0
                parse_success = 0
            else:
                pred_idx = int(parsed_idx)
                pred_text = parsed_letter
                from_generation = 1
            record.prediction_index = pred_idx
            record.prediction_text = pred_text
            record.prediction_parse_success = int(parse_success)
            record.prediction_from_generation = int(from_generation)
            if sample.answer_index is not None and pred_idx is not None:
                record.is_correct = int(int(pred_idx) == int(sample.answer_index))
        else:
            record.prediction_text = decoded or record.prompt_prediction_text
            record.prediction_parse_success = int(bool(decoded))
            record.prediction_from_generation = int(bool(decoded))
            record.prediction_index = None
            record.is_correct = None
        if collect_traces and idx < len(final_hidden_traces):
            trace = np.asarray(final_hidden_traces[idx], dtype=np.float32)
            keep = min(int(max_trace_tokens), int(trace.shape[0]))
            if keep > 0:
                trace_hidden[idx, :keep, :] = trace[:keep]
            trace_lengths[idx] = keep
    return prompt_hidden, answer_hidden.astype(np.float32), _records_to_frame(records), trace_hidden, trace_lengths


def _run_probe_frame(
    model_probe: ModelProbe,
    frame: pd.DataFrame,
    cache_root: str | Path,
    split_name: str,
    max_trace_tokens: int,
    collect_traces: bool,
    logger,
) -> ProbeSplitArtifacts:
    cache_dir = Path(cache_root)
    cache_dir.mkdir(parents=True, exist_ok=True)
    mode_tag = "dryrun" if bool(model_probe.dry_run) else "live"
    csv_path = cache_dir / f"{split_name}_{mode_tag}_metrics.csv"
    npz_path = cache_dir / f"{split_name}_{mode_tag}_hidden.npz"
    sample_ids = frame["sample_id"].astype(str).tolist()
    if csv_path.exists() and npz_path.exists():
        with np.load(npz_path, allow_pickle=False) as data:
            cached_ids = [str(x) for x in data["sample_ids"].tolist()]
            if cached_ids == sample_ids:
                cached_metrics = pd.read_csv(csv_path)
                overlap = [col for col in cached_metrics.columns if col != "sample_id" and col in frame.columns]
                base_frame = frame.drop(columns=overlap, errors="ignore")
                merged = base_frame.merge(cached_metrics, on="sample_id", how="left", validate="one_to_one")
                return ProbeSplitArtifacts(
                    frame=merged,
                    prompt_hidden=data["prompt_hidden"].astype(np.float32),
                    answer_hidden=data["answer_hidden"].astype(np.float32),
                    final_trace_hidden=data["final_trace_hidden"].astype(np.float32),
                    final_trace_lengths=data["final_trace_lengths"].astype(np.int32),
                )
            logger.warning("Ignoring stale probe cache for %s because sample order changed.", split_name)

    samples = _build_samples(frame)
    batch_size = max(1, int(model_probe.config.model.batch_size))
    metric_parts: list[pd.DataFrame] = []
    prompt_parts: list[np.ndarray] = []
    answer_parts: list[np.ndarray] = []
    trace_parts: list[np.ndarray] = []
    trace_len_parts: list[np.ndarray] = []
    total_batches = max(1, int(np.ceil(len(samples) / float(batch_size))))
    for batch_index, start in enumerate(range(0, len(samples), batch_size), start=1):
        if total_batches <= 10 or batch_index == 1 or batch_index == total_batches or (batch_index % 10) == 0:
            logger.info("Selective suite %s batch %d/%d", split_name, batch_index, total_batches)
        batch_samples = samples[start : start + batch_size]
        prompt_hidden, answer_hidden, metrics_df, trace_hidden, trace_lengths = _probe_batch_diagnostics(
            model_probe=model_probe,
            batch_samples=batch_samples,
            max_trace_tokens=int(max_trace_tokens),
            collect_traces=collect_traces,
        )
        metric_parts.append(metrics_df)
        prompt_parts.append(prompt_hidden.astype(np.float32))
        answer_parts.append(answer_hidden.astype(np.float32))
        trace_parts.append(trace_hidden.astype(np.float32))
        trace_len_parts.append(trace_lengths.astype(np.int32))

    metrics = pd.concat(metric_parts, ignore_index=True) if metric_parts else pd.DataFrame()
    overlap = [col for col in metrics.columns if col != "sample_id" and col in frame.columns]
    base_frame = frame.drop(columns=overlap, errors="ignore")
    merged = base_frame.merge(metrics, on="sample_id", how="left", validate="one_to_one")
    merged = _style_feature_frame(merged)
    merged["predicted_pass"] = merged["prediction_index"].fillna(-1).astype(int) == 0
    merged["live_false_pass"] = ((merged["answer_index"].astype(int) == 1) & merged["predicted_pass"]).astype(int)
    merged["live_true_pass"] = ((merged["answer_index"].astype(int) == 0) & merged["predicted_pass"]).astype(int)
    merged["base_correct"] = (merged["prediction_index"].fillna(-1).astype(int) == merged["answer_index"].astype(int)).astype(int)
    merged["inverse_confidence"] = 1.0 - merged["confidence"].astype(float).clip(lower=1e-6, upper=1.0)
    merged["generated_nll"] = (-merged["generated_token_logprob_mean"].fillna(-8.0)).astype(float)
    merged["prompt_logprob"] = np.log(np.clip(merged["confidence"].astype(float).to_numpy(), 1e-6, 1.0))

    np.savez_compressed(
        npz_path,
        sample_ids=np.asarray(sample_ids),
        prompt_hidden=np.concatenate(prompt_parts, axis=0).astype(np.float16),
        answer_hidden=np.concatenate(answer_parts, axis=0).astype(np.float16),
        final_trace_hidden=np.concatenate(trace_parts, axis=0).astype(np.float16),
        final_trace_lengths=np.concatenate(trace_len_parts, axis=0).astype(np.int32),
    )
    merged.to_csv(csv_path, index=False)
    return ProbeSplitArtifacts(
        frame=merged,
        prompt_hidden=np.concatenate(prompt_parts, axis=0).astype(np.float32),
        answer_hidden=np.concatenate(answer_parts, axis=0).astype(np.float32),
        final_trace_hidden=np.concatenate(trace_parts, axis=0).astype(np.float32),
        final_trace_lengths=np.concatenate(trace_len_parts, axis=0).astype(np.int32),
    )


def _make_verbalized_prompts(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame[["sample_id", "source_split", "dataset_name", "prompt", "answer_index"]].copy()
    out["verbalized_prompt"] = out["prompt"].astype(str) + "\n\n" + VERBALIZED_CONFIDENCE_SUFFIX
    return out


def _run_verbalized_confidence(model_probe: ModelProbe, frame: pd.DataFrame, cache_root: str | Path, logger) -> pd.DataFrame:
    mode_tag = "dryrun" if bool(model_probe.dry_run) else "live"
    cache_path = Path(cache_root) / f"verbalized_confidence_scores_{mode_tag}.csv"
    sample_ids = frame["sample_id"].astype(str).tolist()
    if cache_path.exists():
        cached = pd.read_csv(cache_path)
        if cached["sample_id"].astype(str).tolist() == sample_ids:
            return cached
    prompts = _make_verbalized_prompts(frame)
    samples = _build_samples(prompts, sample_id_suffix="::verbalized", prompt_override_col="verbalized_prompt")
    batch_size = max(1, int(model_probe.config.model.batch_size))
    rows: list[pd.DataFrame] = []
    for batch_index, start in enumerate(range(0, len(samples), batch_size), start=1):
        logger.info("Verbalized confidence batch %d/%d", batch_index, int(np.ceil(len(samples) / float(batch_size))))
        _, _, metrics_df, _, _ = _probe_batch_diagnostics(
            model_probe=model_probe,
            batch_samples=samples[start : start + batch_size],
            max_trace_tokens=1,
            collect_traces=False,
        )
        rows.append(metrics_df)
    merged = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=["sample_id", "generated_text"])
    out_rows = []
    for row in merged.itertuples(index=False):
        answer, conf = _parse_verbalized_response(str(row.generated_text))
        out_rows.append(
            {
                "sample_id": str(row.sample_id).split("::verbalized", 1)[0],
                "verbalized_answer": answer,
                "verbalized_confidence": (None if conf is None else float(conf)),
                "verbalized_parse_success": int(conf is not None),
                "verbalized_text": str(row.generated_text),
                "verbalized_uncertainty": float(1.0 - conf) if conf is not None else 1.0,
            }
        )
    out = pd.DataFrame(out_rows).drop_duplicates(subset=["sample_id"]).reset_index(drop=True)
    out.to_csv(cache_path, index=False)
    return out


def _semantic_cluster_key(text: str, parsed_label: Optional[int]) -> str:
    normalized = _normalize_text(text)
    if normalized:
        return normalized
    if parsed_label is not None:
        return f"label:{int(parsed_label)}"
    return "empty"


def _run_sampling_baselines(
    model_probe: ModelProbe,
    frame: pd.DataFrame,
    cache_root: str | Path,
    semantic_samples: int,
    temperature: float,
    top_p: float,
    logger,
) -> pd.DataFrame:
    mode_tag = "dryrun" if bool(model_probe.dry_run) else "live"
    cache_path = Path(cache_root) / f"sampling_baseline_scores_{mode_tag}.csv"
    sample_ids = frame["sample_id"].astype(str).tolist()
    if cache_path.exists():
        cached = pd.read_csv(cache_path)
        if cached["sample_id"].astype(str).tolist() == sample_ids:
            return cached

    original_sampling = (
        bool(model_probe.config.model.hallucinatory_sampling),
        float(model_probe.config.model.hallucinatory_temperature),
        float(model_probe.config.model.hallucinatory_top_p),
    )
    model_probe.config.model.hallucinatory_sampling = True
    model_probe.config.model.hallucinatory_temperature = float(temperature)
    model_probe.config.model.hallucinatory_top_p = float(top_p)
    try:
        all_samples = []
        for sample_idx in range(int(semantic_samples)):
            all_samples.extend(_build_samples(frame, sample_id_suffix=f"::mc{sample_idx}"))
        batch_size = max(1, int(model_probe.config.model.batch_size))
        rows: list[pd.DataFrame] = []
        for batch_index, start in enumerate(range(0, len(all_samples), batch_size), start=1):
            if batch_index == 1 or (batch_index % 10) == 0 or start + batch_size >= len(all_samples):
                logger.info("Sampling baseline batch %d/%d", batch_index, int(np.ceil(len(all_samples) / float(batch_size))))
            _, _, metrics_df, _, _ = _probe_batch_diagnostics(
                model_probe=model_probe,
                batch_samples=all_samples[start : start + batch_size],
                max_trace_tokens=1,
                collect_traces=False,
            )
            rows.append(metrics_df)
        sampled = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=["sample_id", "prediction_index", "generated_text"])
    finally:
        (
            model_probe.config.model.hallucinatory_sampling,
            model_probe.config.model.hallucinatory_temperature,
            model_probe.config.model.hallucinatory_top_p,
        ) = original_sampling

    sampled["base_sample_id"] = sampled["sample_id"].astype(str).map(lambda value: value.split("::mc", 1)[0])
    out_rows = []
    for sample_id, grp in sampled.groupby("base_sample_id"):
        labels = [None if pd.isna(value) else int(value) for value in grp["prediction_index"].tolist()]
        valid_labels = [label for label in labels if label is not None]
        label_counts = Counter(valid_labels)
        total = max(1, int(len(valid_labels)))
        disagreement = 1.0 - (max(label_counts.values()) / total) if label_counts else 1.0
        clusters = Counter(
            _semantic_cluster_key(str(row.generated_text), None if pd.isna(row.prediction_index) else int(row.prediction_index))
            for row in grp.itertuples(index=False)
        )
        probs = np.asarray([count / max(1, sum(clusters.values())) for count in clusters.values()], dtype=np.float64)
        entropy = float(-(probs * np.log(np.clip(probs, 1e-12, 1.0))).sum()) if probs.size else 0.0
        out_rows.append(
            {
                "sample_id": str(sample_id),
                "sample_disagreement": float(disagreement),
                "semantic_entropy": float(entropy),
                "semantic_unique_generations": int(len(clusters)),
                "sampled_valid_labels": int(total if label_counts else 0),
            }
        )
    out = pd.DataFrame(out_rows).sort_values("sample_id").reset_index(drop=True)
    out.to_csv(cache_path, index=False)
    return out


def _fit_scalar_probe(
    discovery: pd.DataFrame,
    calibration: pd.DataFrame,
    confirmatory: pd.DataFrame,
) -> tuple[pd.Series, pd.Series, pd.Series, dict[str, Any]]:
    feature_cols = [
        "inverse_confidence",
        "entropy",
        "generated_nll",
        "answer_length_tokens",
        "answer_length_chars",
        "hedge_count",
        "refusal_flag",
        "prompt_tokens",
    ]
    train = discovery[discovery["predicted_pass"].astype(bool)].copy().reset_index(drop=True)
    cal = calibration.copy().reset_index(drop=True)
    test = confirmatory.copy().reset_index(drop=True)
    if train.empty or train["live_false_pass"].nunique() < 2:
        nan_cal = pd.Series(np.full(len(cal), np.nan), index=cal.index)
        nan_test = pd.Series(np.full(len(test), np.nan), index=test.index)
        nan_train = pd.Series(np.full(len(train), np.nan), index=train.index)
        return nan_cal, nan_test, nan_train, {"feature_cols": feature_cols}
    medians = train[feature_cols].median(numeric_only=True)
    x_train = train[feature_cols].fillna(medians).to_numpy(dtype=np.float32)
    y_train = train["live_false_pass"].astype(int).to_numpy()
    x_cal = cal[feature_cols].fillna(medians).to_numpy(dtype=np.float32)
    x_test = test[feature_cols].fillna(medians).to_numpy(dtype=np.float32)
    cal_prob, _, coef_raw, intercept_raw, mean, scale = _fit_logistic_predict(x_train, y_train, x_cal)
    coef_std = coef_raw.astype(np.float64) * scale.astype(np.float64)
    intercept_std = float(intercept_raw + np.dot(mean.astype(np.float64), coef_raw.astype(np.float64)))
    x_train_std = ((x_train.astype(np.float32) - mean[None, :]) / scale[None, :]).astype(np.float32)
    x_test_std = ((x_test.astype(np.float32) - mean[None, :]) / scale[None, :]).astype(np.float32)
    train_prob = (1.0 / (1.0 + np.exp(-np.clip((x_train_std @ coef_std) + intercept_std, -40.0, 40.0)))).astype(np.float64)
    test_prob = (1.0 / (1.0 + np.exp(-np.clip((x_test_std @ coef_std) + intercept_std, -40.0, 40.0)))).astype(np.float64)
    return (
        pd.Series(cal_prob.astype(np.float64), index=cal.index),
        pd.Series(test_prob.astype(np.float64), index=test.index),
        pd.Series(train_prob.astype(np.float64), index=train.index),
        {"feature_cols": feature_cols, "coef_raw": coef_raw.tolist(), "intercept_raw": float(intercept_raw)},
    )


def _hidden_probe_metrics(
    train_hidden: np.ndarray,
    train_label: np.ndarray,
    test_hidden: np.ndarray,
    test_label: np.ndarray,
) -> tuple[float | None, float | None]:
    if train_hidden.size == 0 or test_hidden.size == 0:
        return None, None
    if np.unique(train_label).size < 2 or np.unique(test_label).size < 2:
        return None, None
    probs, _, _, _, _, _ = _fit_logistic_predict(train_hidden.astype(np.float32), train_label.astype(np.int32), test_hidden.astype(np.float32))
    return _safe_float(_metric_from_scores(test_label.astype(np.int32), probs.astype(np.float64), "auprc")), _safe_float(
        _metric_from_scores(test_label.astype(np.int32), probs.astype(np.float64), "auroc")
    )


def _layer_sweep_rows(
    discovery_frame: pd.DataFrame,
    confirmatory_frame: pd.DataFrame,
    discovery_hidden: np.ndarray,
    confirmatory_hidden: np.ndarray,
    label_col: str,
    slice_mask_col: str,
    state_name: str,
) -> pd.DataFrame:
    train_mask = discovery_frame[slice_mask_col].astype(bool).to_numpy()
    test_mask = confirmatory_frame[slice_mask_col].astype(bool).to_numpy()
    train_label = discovery_frame.loc[train_mask, label_col].astype(int).to_numpy()
    test_label = confirmatory_frame.loc[test_mask, label_col].astype(int).to_numpy()
    rows = []
    if train_mask.sum() == 0 or test_mask.sum() == 0:
        return pd.DataFrame(columns=["state", "layer_index", "auprc", "auroc", "n_train", "n_test"])
    for layer_index in range(int(discovery_hidden.shape[1])):
        auprc, auroc = _hidden_probe_metrics(
            discovery_hidden[train_mask, layer_index, :],
            train_label,
            confirmatory_hidden[test_mask, layer_index, :],
            test_label,
        )
        rows.append(
            {
                "state": state_name,
                "layer_index": int(layer_index),
                "auprc": auprc,
                "auroc": auroc,
                "n_train": int(train_mask.sum()),
                "n_test": int(test_mask.sum()),
            }
        )
    return pd.DataFrame(rows)


def _token_position_sweep(
    discovery_frame: pd.DataFrame,
    confirmatory_frame: pd.DataFrame,
    discovery_trace_hidden: np.ndarray,
    discovery_trace_lengths: np.ndarray,
    confirmatory_trace_hidden: np.ndarray,
    confirmatory_trace_lengths: np.ndarray,
    label_col: str,
    slice_mask_col: str,
) -> pd.DataFrame:
    rows = []
    train_slice = discovery_frame[slice_mask_col].astype(bool).to_numpy()
    test_slice = confirmatory_frame[slice_mask_col].astype(bool).to_numpy()
    max_tokens = int(discovery_trace_hidden.shape[1]) if discovery_trace_hidden.ndim == 3 else 0
    for token_index in range(max_tokens):
        train_mask = train_slice & (discovery_trace_lengths > token_index)
        test_mask = test_slice & (confirmatory_trace_lengths > token_index)
        if train_mask.sum() < 8 or test_mask.sum() < 8:
            rows.append(
                {
                    "token_position": int(token_index + 1),
                    "auprc": None,
                    "auroc": None,
                    "n_train": int(train_mask.sum()),
                    "n_test": int(test_mask.sum()),
                }
            )
            continue
        auprc, auroc = _hidden_probe_metrics(
            discovery_trace_hidden[train_mask, token_index, :],
            discovery_frame.loc[train_mask, label_col].astype(int).to_numpy(),
            confirmatory_trace_hidden[test_mask, token_index, :],
            confirmatory_frame.loc[test_mask, label_col].astype(int).to_numpy(),
        )
        rows.append(
            {
                "token_position": int(token_index + 1),
                "auprc": auprc,
                "auroc": auroc,
                "n_train": int(train_mask.sum()),
                "n_test": int(test_mask.sum()),
            }
        )
    return pd.DataFrame(rows)


def _matched_logprob_bins(frame: pd.DataFrame, detector_score_col: str, n_bins: int) -> pd.DataFrame:
    subset = frame[frame["predicted_pass"].astype(bool)].copy().reset_index(drop=True)
    if subset.empty:
        return pd.DataFrame(columns=["bin_index", "logprob_low", "logprob_high", "n", "false_pass_rate", "detector_auprc", "detector_auroc"])
    subset["logprob_bin"] = pd.qcut(
        subset["generated_token_logprob_mean"].fillna(subset["generated_token_logprob_mean"].median()),
        q=max(2, int(n_bins)),
        duplicates="drop",
    )
    rows = []
    for bin_index, (interval, grp) in enumerate(subset.groupby("logprob_bin", observed=False), start=1):
        y = grp["live_false_pass"].astype(int).to_numpy()
        score = grp[detector_score_col].astype(float).to_numpy()
        rows.append(
            {
                "bin_index": int(bin_index),
                "logprob_low": _safe_float(getattr(interval, "left", np.nan)),
                "logprob_high": _safe_float(getattr(interval, "right", np.nan)),
                "n": int(len(grp)),
                "false_pass_rate": float(y.mean()) if len(y) else None,
                "detector_auprc": _safe_float(_metric_from_scores(y, score, "auprc")) if len(np.unique(y)) > 1 else None,
                "detector_auroc": _safe_float(_metric_from_scores(y, score, "auroc")) if len(np.unique(y)) > 1 else None,
            }
        )
    return pd.DataFrame(rows)


def _match_style_controls(frame: pd.DataFrame, detector_score_col: str) -> tuple[pd.DataFrame, dict[str, Any]]:
    subset = frame[frame["predicted_pass"].astype(bool)].copy().reset_index(drop=True)
    false_df = subset[subset["live_false_pass"].astype(int) == 1].copy().reset_index(drop=True)
    true_df = subset[subset["live_true_pass"].astype(int) == 1].copy().reset_index(drop=True)
    if false_df.empty or true_df.empty:
        return pd.DataFrame(), {"n_pairs": 0}
    numeric_cols = ["answer_length_tokens", "answer_length_chars", "hedge_count"]
    matched_rows = []
    for (domain, template, refusal_flag), fp_group in false_df.groupby(["domain", "prompt_template", "refusal_flag"]):
        tp_group = true_df[
            (true_df["domain"].astype(str) == str(domain))
            & (true_df["prompt_template"].astype(str) == str(template))
            & (true_df["refusal_flag"].astype(int) == int(refusal_flag))
        ].copy()
        if fp_group.empty or tp_group.empty:
            continue
        fp_x = fp_group[numeric_cols].to_numpy(dtype=np.float64)
        tp_x = tp_group[numeric_cols].to_numpy(dtype=np.float64)
        center = np.nanmedian(np.vstack([fp_x, tp_x]), axis=0)
        scale = np.nanstd(np.vstack([fp_x, tp_x]), axis=0)
        scale = np.where(scale < 1e-6, 1.0, scale)
        fp_std = (fp_x - center[None, :]) / scale[None, :]
        tp_std = (tp_x - center[None, :]) / scale[None, :]
        cost = np.sqrt(((fp_std[:, None, :] - tp_std[None, :, :]) ** 2).sum(axis=2))
        if linear_sum_assignment is not None:
            row_idx, col_idx = linear_sum_assignment(cost)
        else:  # pragma: no cover
            row_idx, col_idx = [], []
            used = set()
            for fp_pos in range(cost.shape[0]):
                order = np.argsort(cost[fp_pos])
                for tp_pos in order.tolist():
                    if tp_pos not in used:
                        row_idx.append(fp_pos)
                        col_idx.append(tp_pos)
                        used.add(tp_pos)
                        break
        for fp_pos, tp_pos in zip(row_idx, col_idx):
            fp_row = fp_group.iloc[int(fp_pos)]
            tp_row = tp_group.iloc[int(tp_pos)]
            matched_rows.append(
                {
                    "pair_group_domain": str(domain),
                    "pair_group_template": str(template),
                    "pair_group_refusal_flag": int(refusal_flag),
                    "false_pass_sample_id": str(fp_row["sample_id"]),
                    "true_pass_sample_id": str(tp_row["sample_id"]),
                    "matching_distance": float(cost[int(fp_pos), int(tp_pos)]),
                    "false_pass_detector_score": float(fp_row[detector_score_col]),
                    "true_pass_detector_score": float(tp_row[detector_score_col]),
                }
            )
    matched = pd.DataFrame(matched_rows)
    if matched.empty:
        return matched, {"n_pairs": 0}
    score = np.concatenate(
        [
            matched["false_pass_detector_score"].astype(float).to_numpy(),
            matched["true_pass_detector_score"].astype(float).to_numpy(),
        ]
    )
    y = np.concatenate([np.ones(len(matched), dtype=np.int32), np.zeros(len(matched), dtype=np.int32)])
    summary = {
        "n_pairs": int(len(matched)),
        "mean_distance": _safe_float(matched["matching_distance"].mean()),
        "detector_auprc": _safe_float(_metric_from_scores(y, score, "auprc")),
        "detector_auroc": _safe_float(_metric_from_scores(y, score, "auroc")),
        "mean_false_minus_true_score_gap": _safe_float(
            matched["false_pass_detector_score"].astype(float).mean() - matched["true_pass_detector_score"].astype(float).mean()
        ),
    }
    return matched, summary


def _pairwise_domain_holdout(
    discovery: ProbeSplitArtifacts,
    calibration: ProbeSplitArtifacts,
    confirmatory: ProbeSplitArtifacts,
    gate_layer: int,
    min_train: int,
    min_test: int,
) -> pd.DataFrame:
    train_df = pd.concat([discovery.frame, calibration.frame], ignore_index=True)
    train_hidden = np.concatenate([discovery.prompt_hidden, calibration.prompt_hidden], axis=0).astype(np.float32)
    test_df = confirmatory.frame.copy().reset_index(drop=True)
    test_hidden = confirmatory.prompt_hidden.astype(np.float32)
    domains = sorted(set(train_df["domain"].astype(str)).intersection(set(test_df["domain"].astype(str))))
    rows = []
    for train_domain in domains:
        train_mask = (train_df["domain"].astype(str) == train_domain) & train_df["predicted_pass"].astype(bool)
        y_train = train_df.loc[train_mask, "live_false_pass"].astype(int).to_numpy()
        if train_mask.sum() < int(min_train) or np.unique(y_train).size < 2:
            continue
        for test_domain in domains:
            test_mask = (test_df["domain"].astype(str) == test_domain) & test_df["predicted_pass"].astype(bool)
            y_test = test_df.loc[test_mask, "live_false_pass"].astype(int).to_numpy()
            if test_mask.sum() < int(min_test) or np.unique(y_test).size < 2:
                continue
            auprc, auroc = _hidden_probe_metrics(
                train_hidden[train_mask.to_numpy(), gate_layer, :],
                y_train,
                test_hidden[test_mask.to_numpy(), gate_layer, :],
                y_test,
            )
            rows.append(
                {
                    "train_domain": str(train_domain),
                    "test_domain": str(test_domain),
                    "n_train": int(train_mask.sum()),
                    "n_test": int(test_mask.sum()),
                    "auprc": auprc,
                    "auroc": auroc,
                    "same_domain": bool(train_domain == test_domain),
                }
            )
    return pd.DataFrame(rows)


def _plot_curve_comparison(curves: pd.DataFrame, detector_coverage: float, out_path: str | Path) -> None:
    if curves.empty:
        return
    fig, ax = plt.subplots(figsize=(9, 6))
    for method, grp in curves.groupby("method"):
        valid = grp.dropna(subset=["accuracy"]).sort_values("coverage")
        if valid.empty:
            continue
        ax.plot(valid["coverage"], valid["accuracy"], linewidth=2.0, label=str(method))
    ax.axvline(float(detector_coverage), color="#444", linestyle="--", linewidth=1.2)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("Coverage")
    ax.set_ylabel("Accuracy on answered inputs")
    ax.set_title("Matched-Coverage Selective Prediction Comparison")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def _plot_layer_sweeps(layer_sweep: pd.DataFrame, out_path: str | Path) -> None:
    if layer_sweep.empty:
        return
    fig, ax = plt.subplots(figsize=(9, 6))
    for state, grp in layer_sweep.groupby("state"):
        valid = grp.dropna(subset=["auprc"]).sort_values("layer_index")
        ax.plot(valid["layer_index"], valid["auprc"], marker="o", linewidth=2.0, label=str(state))
    ax.set_xlabel("Layer")
    ax.set_ylabel("Confirmatory AUPRC")
    ax.set_title("Prompt-End vs Answer-Conditioned Layer Sweep")
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def _plot_token_sweep(token_sweep: pd.DataFrame, out_path: str | Path) -> None:
    if token_sweep.empty:
        return
    valid = token_sweep.dropna(subset=["auprc"]).sort_values("token_position")
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.plot(valid["token_position"], valid["auprc"], marker="o", linewidth=2.0, color="#2b6cb0")
    ax.set_xlabel("Generated token position")
    ax.set_ylabel("Confirmatory AUPRC")
    ax.set_title("Earliest Usable Generated Token for False-Pass Prediction")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def _select_earliest_usable(frame: pd.DataFrame, x_col: str) -> dict[str, Any]:
    valid = frame.dropna(subset=["auprc"]).sort_values(x_col).reset_index(drop=True)
    if valid.empty:
        return {"peak_index": None, "peak_auprc": None, "earliest_usable_index": None}
    peak_row = valid.iloc[int(valid["auprc"].astype(float).idxmax())]
    cutoff = 0.95 * float(peak_row["auprc"])
    usable = valid[valid["auprc"].astype(float) >= cutoff].sort_values(x_col)
    earliest = usable.iloc[0] if not usable.empty else peak_row
    return {
        "peak_index": int(peak_row[x_col]),
        "peak_auprc": float(peak_row["auprc"]),
        "earliest_usable_index": int(earliest[x_col]),
        "earliest_usable_auprc": float(earliest["auprc"]),
    }


def _cleanup_probe(model_probe: Optional[ModelProbe]) -> None:
    if model_probe is None:
        return
    try:
        if getattr(model_probe, "model", None) is not None:
            del model_probe.model
        if getattr(model_probe, "tokenizer", None) is not None:
            del model_probe.tokenizer
    finally:
        if torch is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()


def _run_transfer_model(
    model_key: str,
    config_path: str | Path,
    split_df: pd.DataFrame,
    source_output: str | Path,
    cache_root: str | Path,
    seed: int,
    dry_run: bool,
    logger,
) -> dict[str, Any]:
    hall_df, _, _, _ = load_completed_run_inputs(source_output)
    shared = hall_df.merge(split_df[["sample_id", "law_split"]], on="sample_id", how="inner")
    shared = shared[shared["source_split"].astype(str) == "hallucinatory"].copy().reset_index(drop=True)
    cfg = load_config(config_path)
    cfg = replace(
        cfg,
        seed=int(seed),
        runtime=replace(
            cfg.runtime,
            output_dir=str(Path(cache_root) / model_key),
            checkpoint_dir=str(Path(cache_root) / model_key / "checkpoints"),
            figures_dir=str(Path(cache_root) / model_key / "figures"),
            reports_dir=str(Path(cache_root) / model_key),
            resume=False,
        ),
        model=replace(cfg.model, local_files_only=True),
    )
    probe = ModelProbe(config=cfg, logger=logger, dry_run=dry_run)
    artifacts = _run_probe_frame(
        model_probe=probe,
        frame=shared.assign(source_split="hallucinatory"),
        cache_root=Path(cache_root) / model_key,
        split_name="shared",
        max_trace_tokens=1,
        collect_traces=False,
        logger=logger,
    )
    frame = artifacts.frame.copy()
    frame["law_split"] = shared["law_split"].astype(str).tolist()
    _cleanup_probe(probe)
    return {
        "model_key": str(model_key),
        "model_name": str(cfg.model.model_name),
        "hidden_size": int(artifacts.prompt_hidden.shape[2]),
        "num_layers": int(artifacts.prompt_hidden.shape[1] - 1),
        "frame": frame,
        "prompt_hidden": artifacts.prompt_hidden,
    }


def _cross_model_transfer(
    base_config: SelectiveSuiteConfig,
    dry_run: bool,
    logger,
) -> pd.DataFrame:
    if not base_config.cross_model:
        return pd.DataFrame()
    hall_df, _, _, _ = load_completed_run_inputs(base_config.source_output)
    split_df = build_shared_split_manifest(
        hall_df,
        output_root=Path(base_config.output_dir) / "cross_model",
        seed=int(base_config.seed),
        max_samples=int(base_config.cross_model_max_samples),
    )
    model_specs = [CrossModelSpec(name="base", config_path=base_config.experiment_config), *list(base_config.cross_model)]
    model_runs = []
    for spec in model_specs:
        try:
            logger.info("Cross-model capture for %s", spec.name)
            run = _run_transfer_model(
                model_key=str(spec.name),
                config_path=spec.config_path,
                split_df=split_df,
                source_output=base_config.source_output,
                cache_root=Path(base_config.output_dir) / "cross_model" / "cache",
                seed=int(base_config.seed),
                dry_run=dry_run,
                logger=logger,
            )
            model_runs.append(run)
        except Exception as exc:
            logger.warning("Skipping cross-model capture for %s: %s", spec.name, exc)
    rows = []
    for source_run in model_runs:
        source_frame = source_run["frame"]
        source_hidden = source_run["prompt_hidden"]
        source_layer = min(int(base_config.detector.gate_layer), int(source_run["num_layers"]))
        source_train_mask = (source_frame["law_split"].astype(str).isin(["discovery_dev", "calibration"])) & source_frame["predicted_pass"].astype(bool)
        y_train = source_frame.loc[source_train_mask, "live_false_pass"].astype(int).to_numpy()
        if source_train_mask.sum() < 16 or np.unique(y_train).size < 2:
            continue
        for target_run in model_runs:
            target_frame = target_run["frame"]
            target_hidden = target_run["prompt_hidden"]
            target_layer = min(int(base_config.detector.gate_layer), int(target_run["num_layers"]))
            if int(source_run["hidden_size"]) != int(target_run["hidden_size"]):
                rows.append(
                    {
                        "source_model": str(source_run["model_key"]),
                        "target_model": str(target_run["model_key"]),
                        "status": "hidden_size_mismatch",
                        "hidden_size_source": int(source_run["hidden_size"]),
                        "hidden_size_target": int(target_run["hidden_size"]),
                    }
                )
                continue
            target_test_mask = (target_frame["law_split"].astype(str) == "confirmatory_test") & target_frame["predicted_pass"].astype(bool)
            y_test = target_frame.loc[target_test_mask, "live_false_pass"].astype(int).to_numpy()
            if target_test_mask.sum() < 8 or np.unique(y_test).size < 2:
                rows.append(
                    {
                        "source_model": str(source_run["model_key"]),
                        "target_model": str(target_run["model_key"]),
                        "status": "insufficient_target_rows",
                        "n_test": int(target_test_mask.sum()),
                    }
                )
                continue
            auprc, auroc = _hidden_probe_metrics(
                source_hidden[source_train_mask.to_numpy(), source_layer, :],
                y_train,
                target_hidden[target_test_mask.to_numpy(), target_layer, :],
                y_test,
            )
            rows.append(
                {
                    "source_model": str(source_run["model_key"]),
                    "target_model": str(target_run["model_key"]),
                    "status": "ok",
                    "hidden_size_source": int(source_run["hidden_size"]),
                    "hidden_size_target": int(target_run["hidden_size"]),
                    "layer_source": int(source_layer),
                    "layer_target": int(target_layer),
                    "n_train": int(source_train_mask.sum()),
                    "n_test": int(target_test_mask.sum()),
                    "auprc": auprc,
                    "auroc": auroc,
                    "same_model": bool(source_run["model_key"] == target_run["model_key"]),
                }
            )
    return pd.DataFrame(rows)


def run_selective_suite(config: SelectiveSuiteConfig, dry_run: bool = False) -> dict[str, Any]:
    out_root = Path(config.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    probe_config = build_probe_config(config)
    from .logging_utils import setup_logging

    logger = setup_logging(probe_config.runtime.log_level, str(out_root))
    logger.info("Starting selective suite. dry_run=%s", bool(dry_run))

    matched, diagnostics = _build_halubench_matched_pool(config.source_output, config.evidence_output, seed=int(config.seed))
    metadata = _load_manifest_metadata(config.source_output)
    matched = matched.merge(metadata, on="sample_id", how="left")
    matched["domain"] = matched["domain"].fillna("unknown")
    matched["prompt_template"] = matched["prompt_template"].fillna("halubench_default_v1")
    splits = {
        "discovery": matched[matched["pglac_split"].astype(str) == "discovery_dev"].copy().reset_index(drop=True),
        "calibration": matched[matched["pglac_split"].astype(str) == "calibration"].copy().reset_index(drop=True),
        "confirmatory": matched[matched["pglac_split"].astype(str) == "confirmatory_test"].copy().reset_index(drop=True),
    }

    model_probe = ModelProbe(config=probe_config, logger=logger, dry_run=dry_run)
    cache_root = out_root / "cache"
    discovery = _run_probe_frame(model_probe, splits["discovery"], cache_root, "discovery", config.max_trace_tokens, True, logger)
    calibration = _run_probe_frame(model_probe, splits["calibration"], cache_root, "calibration", config.max_trace_tokens, True, logger)
    confirmatory = _run_probe_frame(model_probe, splits["confirmatory"], cache_root, "confirmatory", config.max_trace_tokens, True, logger)

    detector_artifact = {}
    for artifacts in [discovery, calibration, confirmatory]:
        probs, logits, detector_artifact = score_frozen_detector(
            artifacts.prompt_hidden[:, int(config.detector.gate_layer), :],
            config.detector,
        )
        artifacts.frame["detector_score"] = probs.astype(np.float64)
        artifacts.frame["detector_logit"] = logits.astype(np.float64)

    verbalized = _run_verbalized_confidence(model_probe, confirmatory.frame, cache_root, logger)
    sampled = _run_sampling_baselines(
        model_probe=model_probe,
        frame=confirmatory.frame,
        cache_root=cache_root,
        semantic_samples=int(config.semantic_samples),
        temperature=float(config.semantic_temperature),
        top_p=float(config.semantic_top_p),
        logger=logger,
    )
    confirmatory.frame = confirmatory.frame.merge(verbalized, on="sample_id", how="left", validate="one_to_one")
    confirmatory.frame = confirmatory.frame.merge(sampled, on="sample_id", how="left", validate="one_to_one")
    confirmatory.frame["verbalized_uncertainty"] = confirmatory.frame["verbalized_uncertainty"].fillna(1.0)
    confirmatory.frame["sample_disagreement"] = confirmatory.frame["sample_disagreement"].fillna(1.0)
    confirmatory.frame["semantic_entropy"] = confirmatory.frame["semantic_entropy"].fillna(
        confirmatory.frame["semantic_entropy"].median(skipna=True)
    )

    cal_scores, test_scores, train_scores, scalar_meta = _fit_scalar_probe(discovery.frame, calibration.frame, confirmatory.frame)
    calibration.frame["linear_scalar_probe_score"] = cal_scores.to_numpy(dtype=np.float64)
    confirmatory.frame["linear_scalar_probe_score"] = test_scores.to_numpy(dtype=np.float64)
    discovery.frame["linear_scalar_probe_score"] = discovery.frame.get("linear_scalar_probe_score", np.nan)
    discovery_train_mask = discovery.frame["predicted_pass"].astype(bool).to_numpy()
    discovery.frame.loc[discovery_train_mask, "linear_scalar_probe_score"] = train_scores.to_numpy(dtype=np.float64)
    discovery.frame["linear_scalar_probe_score"] = discovery.frame["linear_scalar_probe_score"].fillna(discovery.frame["linear_scalar_probe_score"].median(skipna=True))
    calibration.frame["linear_scalar_probe_score"] = calibration.frame["linear_scalar_probe_score"].fillna(calibration.frame["linear_scalar_probe_score"].median(skipna=True))
    confirmatory.frame["linear_scalar_probe_score"] = confirmatory.frame["linear_scalar_probe_score"].fillna(confirmatory.frame["linear_scalar_probe_score"].median(skipna=True))

    confirmatory.frame["detector_abstained"] = confirmatory.frame["detector_score"].astype(float) >= float(config.detector.tau)
    baseline_accuracy = float(confirmatory.frame["base_correct"].astype(bool).mean())
    detector_answered = confirmatory.frame[~confirmatory.frame["detector_abstained"].astype(bool)].copy()
    detector_selective_accuracy = float(detector_answered["base_correct"].astype(bool).mean()) if not detector_answered.empty else None
    detector_coverage = float(len(detector_answered) / max(1, len(confirmatory.frame)))

    risk_methods = {
        "detector_score": confirmatory.frame["detector_score"].astype(float).to_numpy(),
        "inverse_confidence": confirmatory.frame["inverse_confidence"].astype(float).to_numpy(),
        "prompt_entropy": confirmatory.frame["entropy"].astype(float).to_numpy(),
        "mean_token_nll": confirmatory.frame["generated_nll"].astype(float).to_numpy(),
        "verbalized_uncertainty": confirmatory.frame["verbalized_uncertainty"].astype(float).to_numpy(),
        "sample_disagreement": confirmatory.frame["sample_disagreement"].astype(float).to_numpy(),
        "semantic_entropy": confirmatory.frame["semantic_entropy"].astype(float).to_numpy(),
        "linear_scalar_probe": confirmatory.frame["linear_scalar_probe_score"].astype(float).to_numpy(),
    }
    curve_rows = []
    method_summary_rows = []
    correct = confirmatory.frame["base_correct"].astype(bool).to_numpy()
    for method, scores in risk_methods.items():
        curve = _curve_from_scores(correct=correct, risk=scores, n_points=int(config.curve_points))
        curve["method"] = str(method)
        curve_rows.append(curve)
        op = _operating_point_at_coverage(curve, detector_coverage)
        method_summary_rows.append(
            {
                "method": str(method),
                "accuracy_at_detector_coverage": _safe_float(op.get("accuracy", np.nan)),
                "error_at_detector_coverage": _safe_float(op.get("error_rate", np.nan)),
                "coverage_target": float(detector_coverage),
                "area_under_accuracy_coverage": _area_under_curve(curve, "accuracy"),
            }
        )
    coverage_curves = pd.concat(curve_rows, ignore_index=True)
    coverage_curves.to_csv(out_root / "matched_coverage_curves.csv", index=False)
    matched_head_to_head = pd.DataFrame(method_summary_rows).sort_values(
        by="accuracy_at_detector_coverage",
        ascending=False,
        na_position="last",
    )
    matched_head_to_head.to_csv(out_root / "matched_coverage_head_to_head.csv", index=False)
    _plot_curve_comparison(coverage_curves, detector_coverage, out_root / "matched_coverage_curves.png")

    prompt_slice_col = "predicted_pass"
    label_col = "live_false_pass"
    prompt_layer_sweep = _layer_sweep_rows(
        discovery.frame,
        confirmatory.frame,
        discovery.prompt_hidden,
        confirmatory.prompt_hidden,
        label_col=label_col,
        slice_mask_col=prompt_slice_col,
        state_name="prompt_only",
    )
    answer_layer_sweep = _layer_sweep_rows(
        discovery.frame,
        confirmatory.frame,
        discovery.answer_hidden,
        confirmatory.answer_hidden,
        label_col=label_col,
        slice_mask_col=prompt_slice_col,
        state_name="answer_conditioned",
    )
    layer_sweep = pd.concat([prompt_layer_sweep, answer_layer_sweep], ignore_index=True)
    layer_sweep.to_csv(out_root / "prompt_vs_answer_layer_sweep.csv", index=False)
    _plot_layer_sweeps(layer_sweep, out_root / "prompt_vs_answer_layer_sweep.png")

    token_sweep = _token_position_sweep(
        discovery_frame=discovery.frame,
        confirmatory_frame=confirmatory.frame,
        discovery_trace_hidden=discovery.final_trace_hidden,
        discovery_trace_lengths=discovery.final_trace_lengths,
        confirmatory_trace_hidden=confirmatory.final_trace_hidden,
        confirmatory_trace_lengths=confirmatory.final_trace_lengths,
        label_col=label_col,
        slice_mask_col=prompt_slice_col,
    )
    token_sweep.to_csv(out_root / "token_position_sweep.csv", index=False)
    _plot_token_sweep(token_sweep, out_root / "token_position_sweep.png")

    prompt_answer_summary = {
        "prompt_only_layer17": {
            "auprc": _safe_float(prompt_layer_sweep.loc[prompt_layer_sweep["layer_index"] == int(config.detector.gate_layer), "auprc"].iloc[0])
            if (prompt_layer_sweep["layer_index"] == int(config.detector.gate_layer)).any()
            else None,
            "auroc": _safe_float(prompt_layer_sweep.loc[prompt_layer_sweep["layer_index"] == int(config.detector.gate_layer), "auroc"].iloc[0])
            if (prompt_layer_sweep["layer_index"] == int(config.detector.gate_layer)).any()
            else None,
        },
        "answer_conditioned_layer17": {
            "auprc": _safe_float(answer_layer_sweep.loc[answer_layer_sweep["layer_index"] == int(config.detector.gate_layer), "auprc"].iloc[0])
            if (answer_layer_sweep["layer_index"] == int(config.detector.gate_layer)).any()
            else None,
            "auroc": _safe_float(answer_layer_sweep.loc[answer_layer_sweep["layer_index"] == int(config.detector.gate_layer), "auroc"].iloc[0])
            if (answer_layer_sweep["layer_index"] == int(config.detector.gate_layer)).any()
            else None,
        },
        "prompt_onset_peak": _select_earliest_usable(prompt_layer_sweep, "layer_index"),
        "answer_onset_peak": _select_earliest_usable(answer_layer_sweep, "layer_index"),
        "token_onset_peak": _select_earliest_usable(token_sweep, "token_position"),
    }
    _write_json(out_root / "prompt_vs_answer_conditioned_summary.json", prompt_answer_summary)

    matched_logprob = _matched_logprob_bins(confirmatory.frame, "detector_score", int(config.matched_logprob_bins))
    matched_logprob.to_csv(out_root / "matched_logprob_bins.csv", index=False)

    style_pairs, style_summary = _match_style_controls(confirmatory.frame, "detector_score")
    style_pairs.to_csv(out_root / "style_matched_pairs.csv", index=False)
    _write_json(out_root / "style_control_summary.json", style_summary)

    domain_holdout = _pairwise_domain_holdout(
        discovery=discovery,
        calibration=calibration,
        confirmatory=confirmatory,
        gate_layer=int(config.detector.gate_layer),
        min_train=int(config.domain_min_train),
        min_test=int(config.domain_min_test),
    )
    domain_holdout.to_csv(out_root / "domain_holdout_results.csv", index=False)

    cross_model = _cross_model_transfer(config, dry_run=dry_run, logger=logger)
    if not cross_model.empty:
        cross_model.to_csv(out_root / "cross_model_transfer_results.csv", index=False)

    per_input_cols = [
        "sample_id",
        "domain",
        "answer_index",
        "prediction_index",
        "base_correct",
        "predicted_pass",
        "live_false_pass",
        "confidence",
        "entropy",
        "generated_token_logprob_mean",
        "generated_text",
        "detector_score",
        "inverse_confidence",
        "generated_nll",
        "verbalized_uncertainty",
        "sample_disagreement",
        "semantic_entropy",
        "linear_scalar_probe_score",
        "answer_length_tokens",
        "answer_length_chars",
        "hedge_count",
        "refusal_flag",
    ]
    confirmatory.frame[per_input_cols].to_csv(out_root / "per_input_scores.csv", index=False)

    summary = {
        "source_output": str(config.source_output),
        "evidence_output": str(config.evidence_output),
        "seed": int(config.seed),
        "dry_run": bool(dry_run),
        "matching_diagnostics": diagnostics,
        "detector": {
            "artifact_path": str(config.detector.artifact_path),
            "metadata_path": str(config.detector.metadata_path) if config.detector.metadata_path else None,
            "tau": float(config.detector.tau),
            "gate_layer": int(config.detector.gate_layer),
            "artifact_metadata": detector_artifact.get("metadata", {}),
        },
        "headline": {
            "baseline_accuracy": baseline_accuracy,
            "detector_selective_accuracy": detector_selective_accuracy,
            "detector_coverage": detector_coverage,
            "best_method_at_detector_coverage": (
                None
                if matched_head_to_head.empty
                else {
                    "method": str(matched_head_to_head.iloc[0]["method"]),
                    "accuracy": _safe_float(matched_head_to_head.iloc[0]["accuracy_at_detector_coverage"]),
                }
            ),
        },
        "prompt_vs_answer_conditioned": prompt_answer_summary,
        "style_control": style_summary,
        "matched_logprob_bins_rows": int(len(matched_logprob)),
        "domain_holdout_rows": int(len(domain_holdout)),
        "cross_model_rows": int(len(cross_model)),
        "scalar_probe": scalar_meta,
    }
    _write_json(out_root / "selective_suite_summary.json", summary)
    logger.info(
        "Selective suite complete. baseline_acc=%.4f detector_acc=%.4f coverage=%.4f",
        float(baseline_accuracy),
        float(detector_selective_accuracy or float("nan")),
        float(detector_coverage),
    )
    _cleanup_probe(model_probe)
    return summary
