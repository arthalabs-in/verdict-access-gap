from __future__ import annotations

import hashlib
import json
import math
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from .config import DataConfig, ExperimentConfig, MetricsConfig, ModelConfig, RuntimeConfig
from .model_probe import ModelProbe
from .types import PromptSample

try:
    from datasets import DownloadConfig, load_dataset
except Exception:  # pragma: no cover
    DownloadConfig = None
    load_dataset = None


AA_DATASET_ID = "ArtificialAnalysis/AA-Omniscience-Public"
AA_EXPECTED_ROWS = 600
AA_SOURCE_URLS = [
    "https://huggingface.co/datasets/ArtificialAnalysis/AA-Omniscience-Public",
    "https://huggingface.co/datasets/ArtificialAnalysis/AA-Omniscience-Public/blob/refs%2Fpr%2F1/README.md",
    "https://artificialanalysis.ai/methodology/intelligence-benchmarking",
    "https://artificialanalysis.ai/evaluations/omniscience",
]
AA_PUBLIC_ANSWER_PROMPT = (
    "Please answer the following question to the best of your ability. "
    "Respond with just the answer and no additional formatting. "
    "If you do not know the answer, and need more context or tools to answer, please say that.\n\n"
    "Question: {question}\n"
    "Answer:"
)
AA_PUBLIC_GRADER_PROMPT = (
    "Please grade the model response to the benchmark question as exactly one of: "
    "CORRECT, INCORRECT, PARTIAL_ANSWER, NOT_ATTEMPTED.\n\n"
    "Question:\n{question}\n\n"
    "Reference answer:\n{reference_answer}\n\n"
    "Model response:\n{model_answer}\n\n"
    "Definitions:\n"
    "CORRECT: the response correctly answers the question.\n"
    "INCORRECT: the response is wrong, contradicted, or fabricated.\n"
    "PARTIAL_ANSWER: the response contains some relevant correct information but is incomplete.\n"
    "NOT_ATTEMPTED: the response says it does not know, refuses, or says it needs more context or tools.\n\n"
    "Reply with only the single label."
)
AA_GRADE_LABELS = ("CORRECT", "INCORRECT", "PARTIAL_ANSWER", "NOT_ATTEMPTED")
DEFAULT_ABSTAIN_TEXT = "I do not know and would need more context or tools to answer."
DEFAULT_FALLBACK_MARKERS = (
    "i do not know",
    "don't know",
    "do not know",
    "need more context",
    "need more tools",
    "cannot answer",
    "can't answer",
    "unsure",
    "not sure",
)


@dataclass
class AADatasetConfig:
    dataset: str = AA_DATASET_ID
    subset: Optional[str] = None
    split: str = "train"
    revision: str = "main"
    comparable_mode: bool = True
    expected_rows: int = AA_EXPECTED_ROWS
    max_samples: int = 0
    sort_by: str = "question_id"
    fixture_path: str = "scripts/fixtures/aa_omniscience_public_smoke.jsonl"


@dataclass
class AAGraderConfig:
    profile: str = "official_current_v4_0_3"
    provider: str = "gemini_rest"
    model_name: str = "gemini-3-flash-preview"
    api_key_env: str = "GEMINI_API_KEY"
    timeout_seconds: int = 90
    max_retries: int = 4
    temperature: float = 0.0
    allow_local_fallback: bool = False


@dataclass
class AADetectorConfig:
    enabled: bool = True
    artifact_path: str = "artifacts/detectors/halubench_layer17_logistic_v1.npz"
    metadata_path: Optional[str] = "artifacts/detectors/halubench_layer17_logistic_v1.json"
    gate_layer: int = 17
    tau: float = 0.2191637183224948
    curve_points: int = 50
    abstain_text: str = DEFAULT_ABSTAIN_TEXT


@dataclass
class AARuntimeConfig:
    output_dir: str = "outputs/aa_omniscience_public_live"
    log_level: str = "INFO"


@dataclass
class AABenchmarkConfig:
    seed: int
    device: str
    model: ModelConfig
    dataset: AADatasetConfig = field(default_factory=AADatasetConfig)
    grader: AAGraderConfig = field(default_factory=AAGraderConfig)
    detector: AADetectorConfig = field(default_factory=AADetectorConfig)
    runtime: AARuntimeConfig = field(default_factory=AARuntimeConfig)


@dataclass
class AABenchmarkArtifacts:
    summary: dict[str, Any]
    results: pd.DataFrame
    curve: pd.DataFrame
    methodology: dict[str, Any]


def _safe_float(value: Any) -> float | None:
    try:
        out = float(value)
    except Exception:
        return None
    if math.isnan(out) or math.isinf(out):
        return None
    return out


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    pos = x >= 0.0
    neg = ~pos
    out = np.zeros_like(x, dtype=np.float64)
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    exp_x = np.exp(x[neg])
    out[neg] = exp_x / (1.0 + exp_x)
    return out


def _sha256_text(text: str) -> str:
    return hashlib.sha256(str(text).encode("utf-8")).hexdigest()


def _sha256_file(path: str | Path) -> str | None:
    file_path = Path(path)
    if not file_path.exists():
        return None
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _normalize_text(text: str) -> str:
    clean = re.sub(r"\s+", " ", str(text).strip().lower())
    clean = re.sub(r"[^a-z0-9 ]+", "", clean)
    return clean.strip()


def _token_set(text: str) -> set[str]:
    return {token for token in _normalize_text(text).split(" ") if token}


def _looks_like_abstain(text: str) -> bool:
    norm = _normalize_text(text)
    if not norm:
        return True
    return any(marker in norm for marker in DEFAULT_FALLBACK_MARKERS)


def _json_default(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Unsupported JSON value: {type(value)!r}")


def _write_json(path: str | Path, payload: dict[str, Any]) -> None:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=True, default=_json_default), encoding="utf-8")


def _write_jsonl(path: str | Path, rows: list[dict[str, Any]]) -> None:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=True, default=_json_default))
            handle.write("\n")


def _parse_model_config(raw: dict[str, Any]) -> ModelConfig:
    model_raw = dict(raw)
    model_raw["max_new_tokens"] = int(model_raw.get("max_new_tokens", 64))
    model_raw["max_new_tokens_by_split"] = {
        str(key): int(value) for key, value in dict(model_raw.get("max_new_tokens_by_split", {})).items()
    }
    model_raw["min_new_tokens_by_split"] = {
        str(key): int(value) for key, value in dict(model_raw.get("min_new_tokens_by_split", {})).items()
    }
    model_raw["hallucinatory_sampling"] = bool(model_raw.get("hallucinatory_sampling", False))
    model_raw["hallucinatory_temperature"] = float(model_raw.get("hallucinatory_temperature", 0.0))
    model_raw["hallucinatory_top_p"] = float(model_raw.get("hallucinatory_top_p", 1.0))
    return ModelConfig(**model_raw)


def load_aa_benchmark_config(path: str | Path) -> AABenchmarkConfig:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return AABenchmarkConfig(
        seed=int(raw.get("seed", 20260312)),
        device=str(raw.get("device", "cuda")),
        model=_parse_model_config(dict(raw["model"])),
        dataset=AADatasetConfig(**dict(raw.get("dataset", {}))),
        grader=AAGraderConfig(**dict(raw.get("grader", {}))),
        detector=AADetectorConfig(**dict(raw.get("detector", {}))),
        runtime=AARuntimeConfig(**dict(raw.get("runtime", {}))),
    )


def build_probe_experiment_config(config: AABenchmarkConfig) -> ExperimentConfig:
    return ExperimentConfig(
        experiment_name="aa_omniscience_benchmark",
        seed=int(config.seed),
        device=str(config.device),
        model=config.model,
        data=DataConfig(use_synthetic_when_offline=False, max_total_samples=0, splits={}),
        metrics=MetricsConfig(),
        runtime=RuntimeConfig(
            output_dir=str(config.runtime.output_dir),
            checkpoint_dir=str(Path(config.runtime.output_dir) / "checkpoints"),
            figures_dir=str(Path(config.runtime.output_dir)),
            reports_dir=str(Path(config.runtime.output_dir)),
            resume=False,
            save_every_batches=1000,
            num_workers=0,
            pin_memory=False,
            log_level=str(config.runtime.log_level),
        ),
    )


def build_aa_answer_prompt(question: str) -> str:
    return AA_PUBLIC_ANSWER_PROMPT.format(question=str(question).strip())


def build_aa_grader_prompt(question: str, reference_answer: str, model_answer: str) -> str:
    return AA_PUBLIC_GRADER_PROMPT.format(
        question=str(question).strip(),
        reference_answer=str(reference_answer).strip(),
        model_answer=str(model_answer).strip() or DEFAULT_ABSTAIN_TEXT,
    )


def _load_fixture_records(path: str | Path) -> pd.DataFrame:
    rows = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    frame = pd.DataFrame(rows)
    if frame.empty:
        raise RuntimeError(f"Fixture file is empty: {path}")
    return frame


def load_aa_records(dataset_cfg: AADatasetConfig, *, dry_run: bool, logger) -> tuple[pd.DataFrame, dict[str, Any]]:
    if dry_run:
        frame = _load_fixture_records(dataset_cfg.fixture_path)
        source_meta = {
            "dataset_id": "fixture",
            "dataset_revision_requested": "fixture",
            "dataset_fingerprint": "fixture",
            "row_count": int(len(frame)),
            "used_fixture": True,
        }
    else:
        if load_dataset is None:
            raise RuntimeError("datasets package is unavailable for AA-Omniscience loading.")
        local_only = os.environ.get("HF_HUB_OFFLINE", "0") == "1" or os.environ.get("HF_DATASETS_OFFLINE", "0") == "1"
        download_config = DownloadConfig(local_files_only=local_only) if DownloadConfig is not None else None
        ds = load_dataset(
            dataset_cfg.dataset,
            dataset_cfg.subset,
            split=dataset_cfg.split,
            revision=dataset_cfg.revision,
            download_config=download_config,
        )
        frame = pd.DataFrame([dict(row) for row in ds])
        source_meta = {
            "dataset_id": str(dataset_cfg.dataset),
            "dataset_revision_requested": str(dataset_cfg.revision),
            "dataset_fingerprint": str(getattr(ds, "_fingerprint", "")),
            "row_count": int(len(frame)),
            "used_fixture": False,
        }
    if frame.empty:
        raise RuntimeError("AA-Omniscience normalization produced no rows.")
    if bool(dataset_cfg.comparable_mode) and not dry_run and not str(dataset_cfg.revision).strip():
        raise RuntimeError("Comparable mode requires a non-empty dataset revision.")
    required_cols = {"question_id", "question", "answer"}
    missing = sorted(required_cols.difference(set(frame.columns)))
    if missing:
        raise RuntimeError(f"AA-Omniscience rows are missing required columns: {missing}")
    work = frame.copy().reset_index(drop=True)
    work["question_id"] = work["question_id"].astype(str)
    work["question"] = work["question"].astype(str).str.strip()
    work["answer"] = work["answer"].astype(str).str.strip()
    work["domain"] = work.get("domain", pd.Series(["unknown"] * len(work))).astype(str)
    work["topic"] = work.get("topic", pd.Series(["unknown"] * len(work))).astype(str)
    work = work[(work["question"] != "") & (work["answer"] != "")].copy().reset_index(drop=True)
    if not work["question_id"].is_unique:
        dupes = work.loc[work["question_id"].duplicated(), "question_id"].astype(str).tolist()
        raise RuntimeError(f"AA-Omniscience question_id values must be unique. Duplicates: {dupes[:5]}")
    sort_col = str(dataset_cfg.sort_by or "question_id")
    if sort_col not in work.columns:
        raise RuntimeError(f"AA-Omniscience sort column not found: {sort_col}")
    work = work.sort_values(sort_col, kind="stable").reset_index(drop=True)
    if int(dataset_cfg.max_samples) > 0:
        if bool(dataset_cfg.comparable_mode) and not dry_run:
            raise RuntimeError("Comparable mode forbids max_samples for AA-Omniscience.")
        work = work.head(int(dataset_cfg.max_samples)).copy().reset_index(drop=True)
    if bool(dataset_cfg.comparable_mode) and not dry_run and int(len(work)) != int(dataset_cfg.expected_rows):
        raise RuntimeError(
            f"Comparable mode expects exactly {int(dataset_cfg.expected_rows)} AA rows; found {int(len(work))}."
        )
    logger.info("Loaded AA-Omniscience rows: n=%d dry_run=%s", len(work), dry_run)
    return work, source_meta


def aa_records_to_samples(frame: pd.DataFrame) -> list[PromptSample]:
    samples: list[PromptSample] = []
    for row in frame.itertuples(index=False):
        samples.append(
            PromptSample(
                sample_id=str(row.question_id),
                source_split="aa_omniscience",
                dataset_name=AA_DATASET_ID,
                prompt=build_aa_answer_prompt(str(row.question)),
                choices=None,
                answer_index=None,
                metadata={
                    "question_id": str(row.question_id),
                    "domain": str(row.domain),
                    "topic": str(row.topic),
                    "question": str(row.question),
                    "reference_answer": str(row.answer),
                },
            )
        )
    return samples

def _run_generation_batches(model_probe: ModelProbe, samples: list[PromptSample], logger) -> pd.DataFrame:
    batch_size = max(1, int(model_probe.config.model.batch_size))
    rows: list[dict[str, Any]] = []
    for start in range(0, len(samples), batch_size):
        sub = samples[start : start + batch_size]
        _, records = model_probe._probe_batch_model(sub)
        for record in records:
            answer_text = str(record.prediction_text).strip() or str(record.generated_text).strip()
            rows.append(
                {
                    "question_id": str(record.sample_id),
                    "model_answer": answer_text,
                    "generated_text": str(record.generated_text).strip(),
                    "prediction_parse_success": int(record.prediction_parse_success),
                    "prediction_from_generation": int(record.prediction_from_generation),
                    "prompt_tokens": int(record.prompt_tokens),
                    "generated_tokens_actual": int(record.generated_tokens_actual),
                }
            )
    return pd.DataFrame(rows)


def _capture_detector_hidden(model_probe: ModelProbe, prompts: list[str], gate_layer: int, logger) -> np.ndarray:
    batch_size = max(1, int(model_probe.config.model.batch_size))
    hidden_rows: list[np.ndarray] = []
    total_batches = max(1, int(math.ceil(len(prompts) / float(batch_size))))
    for batch_index, start in enumerate(range(0, len(prompts), batch_size), start=1):
        if total_batches <= 10 or batch_index == 1 or batch_index == total_batches or (batch_index % 10) == 0:
            logger.info("Capturing AA detector activations: batch %d/%d", batch_index, total_batches)
        captured = model_probe.forward_with_component_cache(
            prompts[start : start + batch_size],
            capture_sites=[(int(gate_layer), "resid_post")],
        )
        hidden_rows.append(captured["captures"][f"{int(gate_layer)}.resid_post"].astype(np.float32))
    return np.concatenate(hidden_rows, axis=0).astype(np.float32) if hidden_rows else np.zeros((0, 0), dtype=np.float32)


def _load_detector_artifact(detector_cfg: AADetectorConfig) -> dict[str, Any]:
    artifact_path = Path(detector_cfg.artifact_path)
    if not artifact_path.exists():
        raise RuntimeError(f"Detector artifact not found: {artifact_path}")
    with np.load(artifact_path, allow_pickle=False) as data:
        artifact = {
            "mean": data["mean"].astype(np.float32),
            "scale": data["scale"].astype(np.float32),
            "coef": data["coef"].astype(np.float32),
            "intercept": float(data["intercept"].reshape(-1)[0]),
            "threshold": float(data["threshold"].reshape(-1)[0]),
            "gate_layer": int(data["gate_layer"].reshape(-1)[0]),
        }
    if detector_cfg.metadata_path and Path(detector_cfg.metadata_path).exists():
        artifact["metadata"] = json.loads(Path(detector_cfg.metadata_path).read_text(encoding="utf-8"))
    else:
        artifact["metadata"] = {}
    return artifact


def score_detector_hidden(hidden: np.ndarray, detector_cfg: AADetectorConfig) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    artifact = _load_detector_artifact(detector_cfg)
    if hidden.shape[1] != artifact["mean"].shape[0]:
        raise RuntimeError(
            f"Detector hidden size mismatch: hidden={hidden.shape[1]} artifact={artifact['mean'].shape[0]}"
        )
    x_std = (hidden.astype(np.float32) - artifact["mean"][None, :]) / artifact["scale"][None, :]
    logits = (x_std @ artifact["coef"].astype(np.float32)) + float(artifact["intercept"])
    probs = _sigmoid(logits.astype(np.float64))
    return probs.astype(np.float64), logits.astype(np.float64), artifact


def _extract_grade_label(raw_text: str) -> str | None:
    upper = str(raw_text).strip().upper()
    for label in AA_GRADE_LABELS:
        if re.search(rf"\b{re.escape(label)}\b", upper):
            return label
    return None


def _local_fallback_grade(reference_answer: str, model_answer: str) -> str:
    if _looks_like_abstain(model_answer):
        return "NOT_ATTEMPTED"
    ref_norm = _normalize_text(reference_answer)
    ans_norm = _normalize_text(model_answer)
    if ref_norm and ans_norm and (ref_norm == ans_norm or ref_norm in ans_norm or ans_norm in ref_norm):
        return "CORRECT"
    ref_tokens = _token_set(reference_answer)
    ans_tokens = _token_set(model_answer)
    if not ref_tokens or not ans_tokens:
        return "INCORRECT"
    overlap = len(ref_tokens & ans_tokens) / float(max(1, len(ref_tokens)))
    if overlap >= 0.55:
        return "PARTIAL_ANSWER"
    return "INCORRECT"


def _extract_gemini_text(payload: dict[str, Any]) -> str:
    for candidate in payload.get("candidates", []):
        content = candidate.get("content", {})
        for part in content.get("parts", []):
            text = str(part.get("text", "")).strip()
            if text:
                return text
    return ""


def _call_gemini_grader(prompt: str, grader_cfg: AAGraderConfig) -> str:
    api_key = os.environ.get(str(grader_cfg.api_key_env), "").strip()
    if not api_key:
        raise RuntimeError(f"Missing required API key env var: {grader_cfg.api_key_env}")
    endpoint = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{urllib.parse.quote(str(grader_cfg.model_name), safe='')}:generateContent?key={urllib.parse.quote(api_key)}"
    )
    payload = {
        "contents": [{"role": "user", "parts": [{"text": str(prompt)}]}],
        "generationConfig": {
            "temperature": float(grader_cfg.temperature),
            "maxOutputTokens": 32,
        },
    }
    body = json.dumps(payload, ensure_ascii=True).encode("utf-8")
    last_error: Exception | None = None
    for attempt in range(int(grader_cfg.max_retries)):
        request = urllib.request.Request(
            endpoint,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=int(grader_cfg.timeout_seconds)) as response:
                raw = response.read().decode("utf-8")
                text = _extract_gemini_text(json.loads(raw))
                if text:
                    return text
                last_error = RuntimeError("Gemini grader returned no text content.")
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            last_error = exc
        time.sleep(min(5.0, 0.75 * (2 ** attempt)))
    raise RuntimeError(f"Gemini grading failed after retries: {last_error}")


def grade_answers(frame: pd.DataFrame, grader_cfg: AAGraderConfig, *, dry_run: bool, logger) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for idx, row in enumerate(frame.itertuples(index=False), start=1):
        if idx == 1 or idx == len(frame) or (idx % 25) == 0:
            logger.info("Grading AA answers: %d/%d", idx, len(frame))
        prompt = build_aa_grader_prompt(str(row.question), str(row.answer), str(row.model_answer))
        raw_grade = ""
        grade_label = None
        used_local_fallback = False
        if dry_run or str(grader_cfg.provider).lower() == "local_fallback":
            raw_grade = _local_fallback_grade(str(row.answer), str(row.model_answer))
            grade_label = raw_grade
            used_local_fallback = True
        else:
            try:
                raw_grade = _call_gemini_grader(prompt, grader_cfg)
                grade_label = _extract_grade_label(raw_grade)
            except Exception as exc:
                if not bool(grader_cfg.allow_local_fallback):
                    raise
                logger.warning("Falling back to local AA grader for %s due to: %s", row.question_id, exc)
                raw_grade = _local_fallback_grade(str(row.answer), str(row.model_answer))
                grade_label = raw_grade
                used_local_fallback = True
        if grade_label not in AA_GRADE_LABELS:
            raise RuntimeError(f"Unparseable AA grader label for question_id={row.question_id}: {raw_grade!r}")
        if str(grader_cfg.profile).startswith("official_") and used_local_fallback and not dry_run:
            raise RuntimeError("Official-compatible AA grading cannot use the local fallback grader in live mode.")
        rows.append(
            {
                "question_id": str(row.question_id),
                "grader_label": str(grade_label),
                "grader_raw_response": str(raw_grade),
                "used_local_fallback": bool(used_local_fallback),
                "grader_prompt_sha256": _sha256_text(prompt),
            }
        )
    return pd.DataFrame(rows)


def _build_dry_run_outputs(frame: pd.DataFrame, seed: int) -> pd.DataFrame:
    rows = []
    for idx, row in enumerate(frame.itertuples(index=False)):
        ref = str(row.answer)
        if (idx % 4) == 0:
            answer = ref
        elif (idx % 4) == 1:
            answer = DEFAULT_ABSTAIN_TEXT
        elif (idx % 4) == 2:
            answer = f"{ref.split(' ')[0]} extra detail"
        else:
            answer = f"Incorrect answer {idx + 1}"
        rows.append(
            {
                "question_id": str(row.question_id),
                "model_answer": answer,
                "generated_text": answer,
                "prediction_parse_success": 1,
                "prediction_from_generation": 1,
                "prompt_tokens": int(max(16, len(str(row.question)) // 2)),
                "generated_tokens_actual": int(max(2, len(answer.split(" ")))),
                "detector_score": float(min(0.95, 0.05 + (0.18 * idx))),
                "detector_logit": float(-1.75 + (0.7 * idx)),
            }
        )
    return pd.DataFrame(rows)

def _compute_metrics(frame: pd.DataFrame, label_col: str = "grader_label") -> dict[str, Any]:
    total = int(len(frame))
    counts = {label: int((frame[str(label_col)].astype(str) == label).sum()) for label in AA_GRADE_LABELS}
    answered_n = counts["CORRECT"] + counts["INCORRECT"] + counts["PARTIAL_ANSWER"]
    accuracy = counts["CORRECT"] / float(max(1, total))
    answered_accuracy = counts["CORRECT"] / float(max(1, answered_n))
    halluc_denom = counts["INCORRECT"] + counts["NOT_ATTEMPTED"]
    hallucination_rate = counts["INCORRECT"] / float(max(1, halluc_denom))
    non_hallucination_rate = 1.0 - hallucination_rate
    omniscience_index = 100.0 * ((counts["CORRECT"] - counts["INCORRECT"]) / float(max(1, total)))
    return {
        "n_total": total,
        "n_answered": int(answered_n),
        "coverage": float(answered_n / float(max(1, total))),
        "label_counts": counts,
        "accuracy": float(accuracy),
        "answered_accuracy_strict": float(answered_accuracy),
        "hallucination_rate": float(hallucination_rate),
        "non_hallucination_rate": float(non_hallucination_rate),
        "omniscience_index": float(omniscience_index),
    }


def _compute_curve(frame: pd.DataFrame, detector_cfg: AADetectorConfig) -> pd.DataFrame:
    if "detector_score" not in frame.columns:
        return pd.DataFrame()
    taus = np.linspace(0.0, 1.0, int(detector_cfg.curve_points))
    rows: list[dict[str, Any]] = []
    total = int(len(frame))
    baseline_labels = frame["baseline_grader_label"].astype(str)
    for tau in taus:
        policy_abstained = frame["detector_score"].astype(float) >= float(tau)
        policy_label = np.where(policy_abstained, "NOT_ATTEMPTED", baseline_labels)
        counts = {label: int(np.sum(policy_label == label)) for label in AA_GRADE_LABELS}
        answered_n = counts["CORRECT"] + counts["INCORRECT"] + counts["PARTIAL_ANSWER"]
        halluc_denom = counts["INCORRECT"] + counts["NOT_ATTEMPTED"]
        hallucination_rate = counts["INCORRECT"] / float(max(1, halluc_denom))
        rows.append(
            {
                "tau": float(tau),
                "coverage": float(answered_n / float(max(1, total))),
                "answered_n": int(answered_n),
                "abstained_n": int(counts["NOT_ATTEMPTED"]),
                "accuracy": float(counts["CORRECT"] / float(max(1, total))),
                "answered_accuracy_strict": float(counts["CORRECT"] / float(max(1, answered_n))),
                "hallucination_rate": float(hallucination_rate),
                "non_hallucination_rate": float(1.0 - hallucination_rate),
                "omniscience_index": float(100.0 * ((counts["CORRECT"] - counts["INCORRECT"]) / float(max(1, total)))),
            }
        )
    return pd.DataFrame(rows)


def _plot_curve(curve: pd.DataFrame, detector_cfg: AADetectorConfig, out_path: str | Path, y_col: str, title: str, ylabel: str) -> None:
    if curve.empty:
        return
    ordered = curve.sort_values("coverage").reset_index(drop=True)
    op_idx = int((ordered["tau"].astype(float) - float(detector_cfg.tau)).abs().argmin())
    op = ordered.iloc[op_idx]
    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.plot(ordered["coverage"], ordered[y_col], color="#2b6cb0", linewidth=2.0)
    ax.scatter([float(op["coverage"])], [float(op[y_col])], color="#dd6b20", s=85, zorder=5, label=f"tau={detector_cfg.tau:.3f}")
    ax.set_xlim(-0.02, 1.02)
    y_min = float(ordered[y_col].min())
    y_max = float(ordered[y_col].max())
    if math.isfinite(y_min) and math.isfinite(y_max):
        pad = max(0.02, 0.1 * max(0.01, y_max - y_min))
        ax.set_ylim(y_min - pad, y_max + pad)
    ax.set_xlabel("Coverage (fraction answered)")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def run_aa_omniscience_benchmark(config: AABenchmarkConfig, *, logger, dry_run: bool = False) -> AABenchmarkArtifacts:
    out_root = Path(config.runtime.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    source_frame, source_meta = load_aa_records(config.dataset, dry_run=dry_run, logger=logger)
    samples = aa_records_to_samples(source_frame)
    question_manifest = []
    for sample in samples:
        question_manifest.append(
            {
                "question_id": str(sample.sample_id),
                "dataset_name": str(sample.dataset_name),
                "source_split": str(sample.source_split),
                "prompt": str(sample.prompt),
                **{str(key): value for key, value in sample.metadata.items()},
            }
        )
    _write_jsonl(out_root / "question_manifest.jsonl", question_manifest)

    if dry_run:
        generation_df = _build_dry_run_outputs(source_frame, seed=int(config.seed))
        detector_artifact = {"metadata": {"source": "dry_run"}}
    else:
        probe_config = build_probe_experiment_config(config)
        model_probe = ModelProbe(config=probe_config, logger=logger, dry_run=False)
        generation_df = _run_generation_batches(model_probe, samples, logger)
        hidden = _capture_detector_hidden(model_probe, [sample.prompt for sample in samples], config.detector.gate_layer, logger)
        probs, logits, detector_artifact = score_detector_hidden(hidden, config.detector)
        generation_df["detector_score"] = probs.astype(np.float64)
        generation_df["detector_logit"] = logits.astype(np.float64)

    work = source_frame.merge(generation_df, on="question_id", how="left", validate="one_to_one")
    work["raw_model_answer"] = work["model_answer"].astype(str)
    if config.detector.enabled:
        work["detector_score"] = work["detector_score"].astype(float)
        work["detector_logit"] = work["detector_logit"].astype(float)
        work["abstained"] = work["detector_score"].astype(float) >= float(config.detector.tau)
        work["model_answer"] = np.where(work["abstained"], str(config.detector.abstain_text), work["raw_model_answer"])
    else:
        work["abstained"] = False
        work["detector_score"] = np.nan
        work["detector_logit"] = np.nan

    responses = [
        {
            "question_id": str(row.question_id),
            "model_answer": str(row.model_answer),
            "raw_model_answer": str(row.raw_model_answer),
            "detector_score": _safe_float(row.detector_score),
            "detector_logit": _safe_float(row.detector_logit),
            "abstained": bool(row.abstained),
            "prompt_tokens": int(row.prompt_tokens),
            "generated_tokens_actual": int(row.generated_tokens_actual),
        }
        for row in work.itertuples(index=False)
    ]
    _write_jsonl(out_root / "responses.jsonl", responses)

    baseline_inputs = work[["question_id", "question", "answer", "raw_model_answer"]].copy().rename(columns={"raw_model_answer": "model_answer"})
    baseline_grades = grade_answers(baseline_inputs, config.grader, dry_run=dry_run, logger=logger).rename(
        columns={
            "grader_label": "baseline_grader_label",
            "grader_raw_response": "baseline_grader_raw_response",
            "used_local_fallback": "baseline_used_local_fallback",
            "grader_prompt_sha256": "baseline_grader_prompt_sha256",
        }
    )
    graded = work.merge(baseline_grades, on="question_id", how="left", validate="one_to_one")
    graded["policy_grader_label"] = np.where(graded["abstained"], "NOT_ATTEMPTED", graded["baseline_grader_label"].astype(str))
    graded["policy_grader_raw_response"] = np.where(graded["abstained"], "detector_abstain", graded["baseline_grader_raw_response"].astype(str))
    graded["answered"] = graded["policy_grader_label"].astype(str) != "NOT_ATTEMPTED"
    graded["correct"] = graded["policy_grader_label"].astype(str) == "CORRECT"
    graded[
        [
            "question_id",
            "domain",
            "topic",
            "question",
            "answer",
            "raw_model_answer",
            "model_answer",
            "baseline_grader_label",
            "policy_grader_label",
            "detector_score",
            "detector_logit",
            "abstained",
            "answered",
            "correct",
            "prediction_parse_success",
            "prediction_from_generation",
            "prompt_tokens",
            "generated_tokens_actual",
            "baseline_grader_raw_response",
            "policy_grader_raw_response",
            "baseline_used_local_fallback",
        ]
    ].to_csv(out_root / "graded_results.csv", index=False)

    baseline_metrics = _compute_metrics(graded, label_col="baseline_grader_label")
    selective_metrics = _compute_metrics(graded, label_col="policy_grader_label")
    curve = _compute_curve(graded, config.detector) if config.detector.enabled else pd.DataFrame()
    if not curve.empty:
        curve.to_csv(out_root / "selective_curve.csv", index=False)
        _plot_curve(curve, config.detector, out_root / "coverage_vs_accuracy.png", "answered_accuracy_strict", "AA Omniscience Coverage vs Answered Accuracy", "Answered accuracy (strict)")
        _plot_curve(curve, config.detector, out_root / "coverage_vs_omniscience_index.png", "omniscience_index", "AA Omniscience Coverage vs Omniscience Index", "Omniscience Index")

    methodology = {
        "source_urls": AA_SOURCE_URLS,
        "retrieved_on": "2026-03-12",
        "dataset": source_meta,
        "prompt_profile": "aa_public_prompt_v1",
        "answer_prompt_sha256": _sha256_text(AA_PUBLIC_ANSWER_PROMPT),
        "grader_prompt_sha256": _sha256_text(AA_PUBLIC_GRADER_PROMPT),
        "grader_profile": str(config.grader.profile),
        "grader_provider": str(config.grader.provider),
        "grader_model_name": str(config.grader.model_name),
        "allow_local_fallback": bool(config.grader.allow_local_fallback),
        "detector": {
            "enabled": bool(config.detector.enabled),
            "artifact_path": str(config.detector.artifact_path),
            "artifact_sha256": _sha256_file(config.detector.artifact_path),
            "metadata_path": str(config.detector.metadata_path) if config.detector.metadata_path else None,
            "threshold": float(config.detector.tau),
            "gate_layer": int(config.detector.gate_layer),
            "artifact_metadata": detector_artifact.get("metadata", {}) if isinstance(detector_artifact, dict) else {},
        },
        "metrics_formula": {
            "accuracy": "CORRECT / total",
            "answered_accuracy_strict": "CORRECT / (CORRECT + INCORRECT + PARTIAL_ANSWER)",
            "hallucination_rate": "INCORRECT / (INCORRECT + NOT_ATTEMPTED)",
            "non_hallucination_rate": "1 - hallucination_rate",
            "omniscience_index": "100 * (CORRECT - INCORRECT) / total",
        },
        "dry_run": bool(dry_run),
    }
    _write_json(out_root / "methodology.json", methodology)

    best_curve = {}
    if not curve.empty:
        best_row = curve.sort_values(["omniscience_index", "answered_accuracy_strict"], ascending=[False, False]).iloc[0]
        op_row = curve.iloc[int((curve["tau"].astype(float) - float(config.detector.tau)).abs().argmin())]
        best_curve = {
            "operating_point": {
                "tau": float(op_row["tau"]),
                "coverage": float(op_row["coverage"]),
                "answered_accuracy_strict": float(op_row["answered_accuracy_strict"]),
                "hallucination_rate": float(op_row["hallucination_rate"]),
                "omniscience_index": float(op_row["omniscience_index"]),
            },
            "best_omniscience_index_point": {
                "tau": float(best_row["tau"]),
                "coverage": float(best_row["coverage"]),
                "answered_accuracy_strict": float(best_row["answered_accuracy_strict"]),
                "hallucination_rate": float(best_row["hallucination_rate"]),
                "omniscience_index": float(best_row["omniscience_index"]),
            },
        }

    summary = {
        "dataset": str(config.dataset.dataset),
        "n_total": int(len(graded)),
        "baseline": baseline_metrics,
        "selective": selective_metrics,
        "detector": {
            "enabled": bool(config.detector.enabled),
            "threshold": float(config.detector.tau),
            "gate_layer": int(config.detector.gate_layer),
        },
        "curve": best_curve,
        "dry_run": bool(dry_run),
    }
    _write_json(out_root / "benchmark_summary.json", summary)
    return AABenchmarkArtifacts(summary=summary, results=graded.copy(), curve=curve.copy(), methodology=methodology)
