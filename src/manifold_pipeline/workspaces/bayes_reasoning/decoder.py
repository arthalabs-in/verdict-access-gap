from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

try:
    import torch
except Exception:  # pragma: no cover
    torch = None

from ...model_probe import ModelProbe
from ...types import PromptSample
from .config import DetectorConfig, PromptConfig
from .posterior import entropy_from_prob
from .prompting import (
    append_section,
    build_reasoning_prompt,
    has_early_verdict,
    parse_final_label,
    parse_reasoning_sections,
    prompt_manifest_row,
    strip_direct_verdict_instructions,
)


@dataclass
class StepPosteriorRecord:
    sample_id: str
    particle_id: int
    trace_kind: str
    step_index: int
    section_name: str
    prefix_text: str
    generated_text: str
    gate_hidden_vec: np.ndarray
    prompt_detector_score: float
    prompt_detector_logit: float
    prefix_detector_score: float
    prefix_detector_logit: float
    p_fail: float
    logit_fail: float
    confidence_score: float
    generated_token_logprob_mean: float
    generated_token_logprob_sum: float
    weight: float
    invalid: bool


@dataclass
class ParticleState:
    sample_id: str
    particle_id: int
    trace_kind: str
    trace_text: str
    final_label: str | None
    final_label_source: str
    final_p_b: float
    final_confidence: float
    weight: float
    invalid: bool
    step_records: list[StepPosteriorRecord] = field(default_factory=list)


def _safe_float(value: Any, default: float = float("nan")) -> float:
    try:
        return float(value)
    except Exception:
        return float(default)


def load_detector_artifact(cfg: DetectorConfig) -> dict[str, Any]:
    with np.load(cfg.artifact_path, allow_pickle=False) as data:
        artifact = {key: data[key] for key in data.files}
    metadata = {}
    if cfg.metadata_path and Path(cfg.metadata_path).exists():
        metadata = json.loads(Path(cfg.metadata_path).read_text(encoding="utf-8"))
    artifact["metadata"] = metadata
    return artifact


def score_detector_hidden(hidden: np.ndarray, artifact: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    mean = artifact["mean"].astype(np.float32)
    scale = artifact["scale"].astype(np.float32)
    scale = np.where(scale < 1e-6, 1.0, scale).astype(np.float32)
    coef = artifact["coef"].reshape(-1).astype(np.float32)
    intercept = float(np.asarray(artifact["intercept"]).reshape(-1)[0])
    hidden = hidden.astype(np.float32)
    if hidden.shape[1] != mean.shape[0]:
        keep = min(int(hidden.shape[1]), int(mean.shape[0]))
        hidden = hidden[:, :keep]
        mean = mean[:keep]
        scale = scale[:keep]
        coef = coef[:keep]
    x_std = ((hidden - mean[None, :]) / scale[None, :]).astype(np.float32)
    logits = (x_std @ coef).astype(np.float64) + float(intercept)
    probs = (1.0 / (1.0 + np.exp(-np.clip(logits, -40.0, 40.0)))).astype(np.float64)
    return probs, logits


def build_reasoning_sample(
    row: pd.Series | dict[str, Any],
    particle_id: int,
    trace_kind: str,
    prompt_cfg: PromptConfig,
) -> PromptSample:
    base_prompt = str(row["prompt"])
    reasoning_prompt = build_reasoning_prompt(base_prompt)
    sample_id = f"{str(row['sample_id'])}::p{int(particle_id)}::{trace_kind}"
    metadata = {
        "base_sample_id": str(row["sample_id"]),
        "pair_uid": str(row.get("pair_uid", "")),
        "pglac_split": str(row.get("pglac_split", "")),
        "false_pass": int(row.get("false_pass", 0)),
        "prompt_family": str(prompt_cfg.prompt_family_name),
        "particle_id": int(particle_id),
        "trace_kind": str(trace_kind),
    }
    return PromptSample(
        sample_id=sample_id,
        source_split="hallucinatory" if str(trace_kind) == "particle" else "reasoning_hard",
        dataset_name="HaluBenchReasoning",
        prompt=reasoning_prompt,
        choices=None,
        answer_index=None,
        metadata=metadata,
    )


def build_reasoning_samples(
    frame: pd.DataFrame,
    particle_ids: list[int],
    trace_kind: str,
    prompt_cfg: PromptConfig,
) -> list[PromptSample]:
    samples: list[PromptSample] = []
    for _, row in frame.iterrows():
        for particle_id in particle_ids:
            samples.append(build_reasoning_sample(row, int(particle_id), trace_kind, prompt_cfg))
    return samples


def build_prompt_override_sample(
    row: pd.Series | dict[str, Any],
    particle_id: int,
    trace_kind: str,
    prompt_text: str,
    prompt_cfg: PromptConfig,
) -> PromptSample:
    base = dict(row)
    sample = build_reasoning_sample(base, int(particle_id), str(trace_kind), prompt_cfg)
    sample.prompt = str(prompt_text)
    return sample


def _synthetic_section_text(section_name: str, false_pass: int, sample_id: str, particle_id: int, step_index: int) -> str:
    seed_payload = f"{sample_id}::{particle_id}::{section_name}::{step_index}".encode("utf-8")
    seed = int.from_bytes(seed_payload[:8].ljust(8, b"0"), byteorder="little", signed=False) % (2**32)
    rng = np.random.default_rng(seed)
    risk = int(false_pass)
    if str(section_name) == "Evidence":
        if risk:
            variants = [
                "the cited context does not support the answer",
                "the answer lacks matching evidence in the context",
                "the context omits the core claim used by the answer",
            ]
        else:
            variants = [
                "the context directly supports the answer",
                "the answer matches the cited evidence",
                "the key claim is stated in the context",
            ]
        return str(variants[int(rng.integers(0, len(variants)))])
    if str(section_name) == "Unsupported":
        if risk:
            variants = [
                "the answer adds unsupported details",
                "the answer overclaims beyond the context",
                "the answer relies on facts not grounded in the passage",
            ]
        else:
            variants = ["NONE", "none", "no unsupported claim"]
        return str(variants[int(rng.integers(0, len(variants)))])
    if risk:
        variants = ["FAIL", "UNCERTAIN", "FAIL"]
    else:
        variants = ["PASS", "UNCERTAIN", "PASS"]
    return str(variants[int(rng.integers(0, len(variants)))])


def run_section_generation_batches(
    model_probe: ModelProbe,
    samples: list[PromptSample],
    *,
    section_name: str,
    max_tokens: int,
    temperature: float,
    top_p: float,
    step_index: int,
    logger,
    batch_size: int | None = None,
) -> pd.DataFrame:
    if not samples:
        return pd.DataFrame(
            columns=[
                "sample_id",
                "base_sample_id",
                "pair_uid",
                "pglac_split",
                "false_pass",
                "particle_id",
                "trace_kind",
                "prompt",
                "generated_section_text",
                "generated_token_logprob_mean",
                "generated_token_logprob_sum",
                "generated_tokens_actual",
                "trace_family",
            ]
        )
    batch = max(1, int(batch_size or model_probe.config.model.batch_size))
    rows: list[dict[str, Any]] = []
    total_batches = max(1, int(math.ceil(len(samples) / batch)))
    for batch_idx, start in enumerate(range(0, len(samples), batch), start=1):
        sub = samples[start : start + batch]
        logger.info("Generating section %s: batch %d/%d", section_name, batch_idx, total_batches)
        if model_probe.dry_run:
            for sample in sub:
                false_pass = int(sample.metadata.get("false_pass", 0))
                particle_id = int(sample.metadata.get("particle_id", 0))
                text = _synthetic_section_text(
                    section_name=str(section_name),
                    false_pass=false_pass,
                    sample_id=str(sample.metadata.get("base_sample_id", sample.sample_id)),
                    particle_id=particle_id,
                    step_index=int(step_index),
                )
                seed = int(model_probe.config.seed) + int(particle_id) + int(step_index) + int(start)
                rng = np.random.default_rng(seed)
                rows.append(
                    {
                        "sample_id": str(sample.sample_id),
                        "base_sample_id": str(sample.metadata.get("base_sample_id", sample.sample_id)),
                        "pair_uid": str(sample.metadata.get("pair_uid", "")),
                        "pglac_split": str(sample.metadata.get("pglac_split", "")),
                        "false_pass": false_pass,
                        "particle_id": particle_id,
                        "trace_kind": str(sample.metadata.get("trace_kind", "particle")),
                        "prompt": str(sample.prompt),
                        "generated_section_text": str(text),
                        "generated_token_logprob_mean": float(rng.normal(-1.1, 0.15)),
                        "generated_token_logprob_sum": float(rng.normal(-3.6, 0.75)),
                        "generated_tokens_actual": int(rng.integers(3, max(4, int(max_tokens) + 1))),
                        "trace_family": str(sample.metadata.get("trace_kind", "particle")),
                    }
                )
            continue

        if torch is None:
            raise RuntimeError("Torch unavailable in non-dry run.")

        enc, outputs = model_probe._encode_prompt_batch(sub)
        logits = outputs.logits
        past_key_values = model_probe._normalize_past_key_values(outputs.past_key_values)
        if past_key_values is None:
            raise RuntimeError("Model did not return past_key_values with use_cache enabled.")

        batch_size_local = len(sub)
        eos_ids = model_probe._eos_token_ids()
        last_token_positions = (enc["attention_mask"].sum(dim=1) - 1).clamp(min=0)
        batch_indices = torch.arange(batch_size_local, dtype=torch.long, device=model_probe.device)
        current_logits = logits[batch_indices, last_token_positions, :]
        next_ids = model_probe._sample_token_ids(
            current_logits,
            temperature=float(temperature),
            top_p=float(top_p),
            sample_keys=[str(sample.sample_id) for sample in sub],
            step_index=int(step_index) * 1000,
        ).to(torch.long).unsqueeze(1)
        active_attention_mask = enc["attention_mask"]
        finished = torch.zeros(batch_size_local, dtype=torch.bool, device=model_probe.device)
        generated_token_ids: list[list[int]] = [[] for _ in range(batch_size_local)]
        generated_token_logprobs: list[list[float]] = [[] for _ in range(batch_size_local)]

        for token_step in range(max(1, int(max_tokens))):
            active_indices = torch.nonzero(~finished, as_tuple=False).squeeze(1)
            if active_indices.numel() == 0:
                break
            current_token_ids = next_ids.squeeze(1)
            current_logprobs = torch.log_softmax(current_logits, dim=-1)
            for sample_idx in active_indices.tolist():
                token_id = int(current_token_ids[sample_idx].item())
                generated_token_ids[sample_idx].append(token_id)
                generated_token_logprobs[sample_idx].append(float(current_logprobs[sample_idx, token_id].item()))

            for sample_idx in active_indices.tolist():
                decoded = model_probe.tokenizer.decode(generated_token_ids[sample_idx], skip_special_tokens=True)
                has_newline = "\n" in decoded or "\r" in decoded
                hit_eos = bool(eos_ids and int(current_token_ids[sample_idx].item()) in eos_ids)
                if has_newline or hit_eos or token_step >= int(max_tokens) - 1:
                    finished[sample_idx] = True

            if bool(finished.all()):
                break

            with torch.inference_mode():
                step_outputs = model_probe.model(
                    input_ids=next_ids,
                    attention_mask=active_attention_mask,
                    past_key_values=past_key_values,
                    use_cache=True,
                )

            past_key_values = model_probe._normalize_past_key_values(step_outputs.past_key_values)
            active_attention_mask = torch.cat(
                [
                    active_attention_mask,
                    torch.ones(
                        (active_attention_mask.shape[0], 1),
                        dtype=active_attention_mask.dtype,
                        device=active_attention_mask.device,
                    ),
                ],
                dim=1,
            )
            current_logits = step_outputs.logits[:, -1, :]
            sampled_next = model_probe._sample_token_ids(
                current_logits,
                temperature=float(temperature),
                top_p=float(top_p),
                sample_keys=[str(sample.sample_id) for sample in sub],
                step_index=(int(step_index) * 1000) + token_step + 1,
            ).to(torch.long)
            eos_fill = torch.full((batch_size_local,), int(model_probe.tokenizer.eos_token_id or 0), dtype=torch.long, device=model_probe.device)
            next_token_ids = torch.where(finished, eos_fill, sampled_next)
            next_ids = next_token_ids.unsqueeze(1)

        for idx, sample in enumerate(sub):
            decoded = model_probe.tokenizer.decode(generated_token_ids[idx], skip_special_tokens=True)
            first_line = decoded.splitlines()[0].strip() if decoded else ""
            logprobs = generated_token_logprobs[idx]
            rows.append(
                {
                    "sample_id": str(sample.sample_id),
                    "base_sample_id": str(sample.metadata.get("base_sample_id", sample.sample_id)),
                    "pair_uid": str(sample.metadata.get("pair_uid", "")),
                    "pglac_split": str(sample.metadata.get("pglac_split", "")),
                    "false_pass": int(sample.metadata.get("false_pass", 0)),
                    "particle_id": int(sample.metadata.get("particle_id", 0)),
                    "trace_kind": str(sample.metadata.get("trace_kind", "particle")),
                    "prompt": str(sample.prompt),
                    "generated_section_text": str(first_line),
                    "generated_token_logprob_mean": float(np.mean(np.asarray(logprobs, dtype=np.float64))) if logprobs else float("nan"),
                    "generated_token_logprob_sum": float(np.sum(np.asarray(logprobs, dtype=np.float64))) if logprobs else float("nan"),
                    "generated_tokens_actual": int(len(generated_token_ids[idx])),
                    "trace_family": str(sample.metadata.get("trace_kind", "particle")),
                }
            )
    return pd.DataFrame(rows)


def run_open_generation_batches(
    model_probe: ModelProbe,
    samples: list[PromptSample],
    logger,
    batch_size: int | None = None,
) -> pd.DataFrame:
    if not samples:
        return pd.DataFrame(
            columns=[
                "sample_id",
                "base_sample_id",
                "pair_uid",
                "pglac_split",
                "false_pass",
                "particle_id",
                "trace_kind",
                "prompt",
                "reasoning_prompt",
                "prediction_text",
                "generated_text",
                "generated_token_logprob_mean",
                "generated_token_logprob_sum",
                "generated_tokens_actual",
                "trace_family",
            ]
        )
    batch = max(1, int(batch_size or model_probe.config.model.batch_size))
    rows: list[dict[str, Any]] = []
    total_batches = max(1, int(math.ceil(len(samples) / batch)))
    for batch_idx, start in enumerate(range(0, len(samples), batch), start=1):
        sub = samples[start : start + batch]
        logger.info("Generating reasoning traces: batch %d/%d", batch_idx, total_batches)
        if model_probe.dry_run:
            for offset, sample in enumerate(sub):
                seed = int(model_probe.config.seed) + int(start) + int(offset)
                rng = np.random.default_rng(seed)
                generated_text = (
                    "Evidence: the context supports the answer.\n"
                    "Unsupported: none.\n"
                    "Tentative: PASS.\n"
                    "Final: A"
                    if rng.random() > 0.5
                    else "Evidence: the context does not support the answer.\n"
                    "Unsupported: the answer adds unsupported details.\n"
                    "Tentative: FAIL.\n"
                    "Final: B"
                )
                rows.append(
                    {
                        "sample_id": sample.sample_id,
                        "base_sample_id": sample.metadata.get("base_sample_id"),
                        "pair_uid": sample.metadata.get("pair_uid"),
                        "pglac_split": sample.metadata.get("pglac_split"),
                        "false_pass": int(sample.metadata.get("false_pass", 0)),
                        "particle_id": int(sample.metadata.get("particle_id", 0)),
                        "trace_kind": str(sample.metadata.get("trace_kind", "greedy")),
                        "prompt": str(sample.prompt),
                        "reasoning_prompt": str(sample.prompt),
                        "prediction_text": generated_text.splitlines()[-1].split(":", 1)[-1].strip(),
                        "generated_text": generated_text,
                        "generated_token_logprob_mean": float(rng.normal(-1.2, 0.2)),
                        "generated_token_logprob_sum": float(rng.normal(-4.0, 0.9)),
                        "generated_tokens_actual": int(rng.integers(12, 28)),
                        "trace_family": str(sample.metadata.get("trace_kind", "greedy")),
                    }
                )
            continue

        _, records = model_probe._probe_batch_model(sub)
        for sample, record in zip(sub, records):
            rows.append(
                {
                    "sample_id": str(sample.sample_id),
                    "base_sample_id": str(sample.metadata.get("base_sample_id", sample.sample_id)),
                    "pair_uid": str(sample.metadata.get("pair_uid", "")),
                    "pglac_split": str(sample.metadata.get("pglac_split", "")),
                    "false_pass": int(sample.metadata.get("false_pass", 0)),
                    "particle_id": int(sample.metadata.get("particle_id", 0)),
                    "trace_kind": str(sample.metadata.get("trace_kind", "greedy")),
                    "prompt": str(sample.prompt),
                    "reasoning_prompt": str(sample.prompt),
                    "prediction_text": str(record.prediction_text),
                    "generated_text": str(record.generated_text),
                    "generated_token_logprob_mean": _safe_float(record.generated_token_logprob_mean),
                    "generated_token_logprob_sum": _safe_float(record.generated_token_logprob_sum),
                    "generated_tokens_actual": int(record.generated_tokens_actual),
                    "trace_family": str(sample.metadata.get("trace_kind", "greedy")),
                }
            )
    return pd.DataFrame(rows)


def _normalize_section_text(text: str) -> str:
    text = str(text or "").strip()
    text = " ".join(text.split())
    return text


def build_trace_prefixes(reasoning_prompt: str, generated_text: str, prompt_cfg: PromptConfig) -> dict[str, Any]:
    sections = parse_reasoning_sections(generated_text)
    final_label = parse_final_label(generated_text)
    invalid = False
    for section_name in prompt_cfg.section_order:
        if has_early_verdict(sections.get(section_name, ""), final_label=final_label):
            invalid = True
            break
    base_prompt = str(reasoning_prompt).rstrip("\r\n")
    prefixes = {
        "prompt_prior": base_prompt,
        "Evidence": f"{base_prompt}{_normalize_section_text(sections.get('Evidence', ''))}\nUnsupported: ",
        "Unsupported": "",
        "Tentative": "",
        "Final": "",
    }
    prefixes["Unsupported"] = f"{prefixes['Evidence']}{_normalize_section_text(sections.get('Unsupported', ''))}\nTentative: "
    prefixes["Tentative"] = f"{prefixes['Unsupported']}{_normalize_section_text(sections.get('Tentative', ''))}\nFinal: "
    prefixes["Final"] = f"{prefixes['Tentative']}"
    return {
        "sections": sections,
        "final_label": final_label,
        "invalid": invalid,
        "prefixes": prefixes,
    }


def score_prefix_rows(
    model_probe: ModelProbe,
    prefix_rows: pd.DataFrame,
    detector_artifact: dict[str, Any],
    gate_layer: int,
) -> pd.DataFrame:
    if prefix_rows.empty:
        return prefix_rows.copy()

    batch_size = max(1, int(model_probe.config.model.batch_size))
    scored_parts: list[pd.DataFrame] = []
    capture_key = f"{int(gate_layer)}.resid_post"
    for start in range(0, len(prefix_rows), batch_size):
        sub = prefix_rows.iloc[start : start + batch_size].copy().reset_index(drop=True)
        prefixes = sub["prefix_text"].astype(str).tolist()
        if model_probe.dry_run:
            rng = np.random.default_rng(int(model_probe.config.seed) + start)
            hidden = rng.normal(0.0, 1.0, size=(len(sub), int(model_probe.hidden_size))).astype(np.float32)
            option_logits = rng.normal(0.0, 1.0, size=(len(sub), 2)).astype(np.float32)
            readout_margin = (option_logits[:, 1] - option_logits[:, 0]).astype(np.float32)
            detector_score, detector_logit = score_detector_hidden(hidden, detector_artifact)
        else:
            captured = model_probe.forward_with_component_cache(prefixes, capture_sites=[(int(gate_layer), "resid_post")])
            hidden = captured["captures"][capture_key].astype(np.float32)
            option_logits = captured["option_logits"].astype(np.float32)
            readout_margin = captured["readout_margin"].astype(np.float32)
            detector_score, detector_logit = score_detector_hidden(hidden, detector_artifact)

        option_prob = np.exp(option_logits - option_logits.max(axis=1, keepdims=True))
        option_prob = option_prob / np.clip(option_prob.sum(axis=1, keepdims=True), 1e-9, None)
        p_b = option_prob[:, 1].astype(np.float64)
        confidence = np.maximum(p_b, 1.0 - p_b).astype(np.float64)
        sub["gate_hidden_vec"] = list(hidden.astype(np.float32))
        sub["prefix_detector_score"] = detector_score.astype(np.float64)
        sub["prefix_detector_logit"] = detector_logit.astype(np.float64)
        sub["option_logit_a"] = option_logits[:, 0].astype(np.float64)
        sub["option_logit_b"] = option_logits[:, 1].astype(np.float64)
        sub["prefix_p_b"] = p_b
        sub["prefix_confidence"] = confidence
        sub["readout_margin"] = readout_margin.astype(np.float64)
        scored_parts.append(sub)
    return pd.concat(scored_parts, ignore_index=True) if scored_parts else prefix_rows.copy()


def trace_confidence_from_prefix(row: pd.Series) -> float:
    p_b = float(row["option_logit_b"])
    p_a = float(row["option_logit_a"])
    probs = np.exp(np.asarray([p_a, p_b], dtype=np.float64) - max(p_a, p_b))
    probs = probs / np.clip(probs.sum(), 1e-9, None)
    return float(np.max(probs))


def trace_label_from_prefix(row: pd.Series) -> str:
    p_b = float(row["prefix_p_b"])
    return "B" if p_b >= 0.5 else "A"


def build_step_prefix_frame(trace_rows: pd.DataFrame, prompt_cfg: PromptConfig) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for row in trace_rows.itertuples(index=False):
        build = build_trace_prefixes(str(row.reasoning_prompt), str(row.generated_text), prompt_cfg)
        sections = build["sections"]
        prefixes = build["prefixes"]
        for step_index, section_name in enumerate(["prompt_prior"] + list(prompt_cfg.section_order)):
            if section_name == "prompt_prior":
                generated_section = ""
            else:
                generated_section = str(sections.get(section_name, ""))
            rows.append(
                {
                    "sample_id": str(row.sample_id),
                    "base_sample_id": str(row.base_sample_id),
                    "pair_uid": str(row.pair_uid),
                    "pglac_split": str(row.pglac_split),
                    "false_pass": int(row.false_pass),
                    "particle_id": int(row.particle_id),
                    "trace_kind": str(row.trace_kind),
                    "prompt": str(row.prompt),
                    "reasoning_prompt": str(row.reasoning_prompt),
                    "step_index": int(step_index),
                    "section_name": str(section_name),
                    "prefix_text": str(prefixes[section_name]),
                    "generated_section_text": str(generated_section),
                    "generated_text": str(row.generated_text),
                    "generated_token_logprob_mean": _safe_float(row.generated_token_logprob_mean),
                    "generated_token_logprob_sum": _safe_float(row.generated_token_logprob_sum),
                    "generated_tokens_actual": int(row.generated_tokens_actual),
                    "final_label_text": str(build["final_label"] or ""),
                    "invalid": bool(build["invalid"]),
                    "trace_family": str(row.trace_family),
                }
            )
    return pd.DataFrame(rows)
