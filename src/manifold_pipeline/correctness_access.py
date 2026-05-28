from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

from .config import DataSplitConfig, load_config
from .data_sources import _load_hf_split
from .evidence_readout import _standardize_apply, _standardize_fit
from .logging_utils import setup_logging
from .model_probe import ModelProbe


@dataclass
class CorrectnessAccessConfig:
    experiment_name: str
    model_config: str
    output_dir: str
    seed: int = 20260420
    mmlu_dataset: str = "cais/mmlu"
    mmlu_subset: str = "all"
    mmlu_train_split: str = "auxiliary_train"
    mmlu_validation_split: str = "validation"
    mmlu_test_split: str = "test"
    mmlu_pro_dataset: str = "TIGER-Lab/MMLU-Pro"
    mmlu_pro_subset: str = "default"
    mmlu_pro_test_split: str = "test"
    max_mmlu_train: int = 12000
    max_mmlu_validation: int = 1531
    max_mmlu_test: int = 4000
    max_mmlu_pro_test: int = 4000
    layer_stride: int = 4
    log_level: str = "INFO"


def load_correctness_access_config(path: str | Path) -> CorrectnessAccessConfig:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return CorrectnessAccessConfig(
        experiment_name=str(raw["experiment_name"]),
        model_config=str(raw["model_config"]),
        output_dir=str(raw["output_dir"]),
        seed=int(raw.get("seed", 20260420)),
        mmlu_dataset=str(raw.get("mmlu_dataset", "cais/mmlu")),
        mmlu_subset=str(raw.get("mmlu_subset", "all")),
        mmlu_train_split=str(raw.get("mmlu_train_split", "auxiliary_train")),
        mmlu_validation_split=str(raw.get("mmlu_validation_split", "validation")),
        mmlu_test_split=str(raw.get("mmlu_test_split", "test")),
        mmlu_pro_dataset=str(raw.get("mmlu_pro_dataset", "TIGER-Lab/MMLU-Pro")),
        mmlu_pro_subset=str(raw.get("mmlu_pro_subset", "default")),
        mmlu_pro_test_split=str(raw.get("mmlu_pro_test_split", "test")),
        max_mmlu_train=int(raw.get("max_mmlu_train", 12000)),
        max_mmlu_validation=int(raw.get("max_mmlu_validation", 1531)),
        max_mmlu_test=int(raw.get("max_mmlu_test", 4000)),
        max_mmlu_pro_test=int(raw.get("max_mmlu_pro_test", 4000)),
        layer_stride=int(raw.get("layer_stride", 4)),
        log_level=str(raw.get("log_level", "INFO")),
    )


def _write_json(path: str | Path, payload: dict[str, Any]) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=True), encoding="utf-8")


def _score_option_logits(
    logits: np.ndarray,
    answer_index: np.ndarray,
    num_choices: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    scores = np.asarray(logits, dtype=np.float64)
    if scores.ndim != 2:
        raise ValueError("Expected 2D option-logit matrix.")
    n_rows, n_cols = scores.shape
    answers = np.asarray(answer_index, dtype=np.int32).reshape(n_rows)
    if num_choices is None:
        num_choices = np.full(n_rows, n_cols, dtype=np.int32)
    else:
        num_choices = np.asarray(num_choices, dtype=np.int32).reshape(n_rows)

    masked = np.full_like(scores, fill_value=-1e9, dtype=np.float64)
    for row_idx in range(n_rows):
        keep = max(1, min(int(num_choices[row_idx]), n_cols))
        masked[row_idx, :keep] = scores[row_idx, :keep]

    masked = masked - np.max(masked, axis=1, keepdims=True)
    probs = np.exp(masked)
    probs = probs / np.clip(probs.sum(axis=1, keepdims=True), 1e-12, None)
    prediction_index = np.argmax(masked, axis=1).astype(np.int32)
    row_indices = np.arange(n_rows, dtype=np.int32)
    top1_prob = probs[row_indices, prediction_index].astype(np.float32)
    sorted_logits = np.sort(masked, axis=1)[:, ::-1]
    top1_margin = (sorted_logits[:, 0] - sorted_logits[:, 1]).astype(np.float32)
    entropy = -(probs * np.log(np.clip(probs, 1e-12, 1.0))).sum(axis=1).astype(np.float32)
    neg_entropy = (-entropy).astype(np.float32)
    is_correct = (prediction_index == answers).astype(np.int32)
    return {
        "prediction_index": prediction_index,
        "is_correct": is_correct,
        "top1_prob": top1_prob,
        "top1_margin": top1_margin,
        "neg_entropy": neg_entropy,
    }


def _score_metrics(y_true: np.ndarray, score_map: dict[str, np.ndarray]) -> dict[str, dict[str, float]]:
    y = np.asarray(y_true, dtype=np.int32)
    metrics: dict[str, dict[str, float]] = {}
    for name, values in score_map.items():
        scores = np.asarray(values, dtype=np.float64)
        auprc = float(average_precision_score(y, scores))
        auroc = float(roc_auc_score(y, scores)) if np.unique(y).size > 1 else float("nan")
        metrics[str(name)] = {"auprc": auprc, "auroc": auroc}
    return metrics


def _candidate_layers(num_hidden_states: int, layer_stride: int) -> list[int]:
    stride = max(1, int(layer_stride))
    indices = list(range(0, int(num_hidden_states), stride))
    final_idx = int(num_hidden_states) - 1
    if final_idx not in indices:
        indices.append(final_idx)
    return sorted(set(indices))


def _download_config():
    try:
        from datasets import DownloadConfig
    except Exception:
        return None
    local_only = os.environ.get("HF_HUB_OFFLINE", "0") == "1" or os.environ.get("HF_DATASETS_OFFLINE", "0") == "1"
    return DownloadConfig(local_files_only=local_only)


def _load_samples(dataset: str, subset: str, split: str, max_samples: int, seed: int, logger) -> list[Any]:
    requested = int(max_samples)
    split_cfg = DataSplitConfig(
        dataset=str(dataset),
        subset=str(subset),
        split=str(split),
        max_samples=(1_000_000_000 if requested <= 0 else requested),
    )
    samples = _load_hf_split(split_name=str(split), split_cfg=split_cfg, seed=int(seed), logger=logger)
    if requested > 0 and len(samples) > requested:
        samples = samples[:requested]
    return samples


def _extract_subject(sample) -> str:
    meta = getattr(sample, "metadata", {}) or {}
    if meta.get("subject") is not None:
        return str(meta.get("subject"))
    if meta.get("category") is not None:
        return str(meta.get("category"))
    return ""


def _capture_split(
    model_probe: ModelProbe,
    samples: list[Any],
    candidate_layers: list[int],
    split_label: str,
    output_root: str | Path,
    logger,
) -> dict[str, Any]:
    if not samples:
        raise RuntimeError(f"No samples available for split '{split_label}'.")
    out_root = Path(output_root)
    out_root.mkdir(parents=True, exist_ok=True)

    batch_size = int(model_probe.config.model.batch_size)
    max_choices = max(len(sample.choices or []) for sample in samples)
    n_layers = len(candidate_layers)
    hidden_batches: list[np.ndarray] = []
    logit_batches: list[np.ndarray] = []
    answer_batches: list[np.ndarray] = []
    num_choice_batches: list[np.ndarray] = []
    sample_ids: list[str] = []
    subjects: list[str] = []

    for batch_start in range(0, len(samples), batch_size):
        batch_samples = samples[batch_start : batch_start + batch_size]
        prompts = [sample.prompt for sample in batch_samples]
        enc, outputs = model_probe.forward_base_model(prompts, output_hidden_states=True)
        prompt_hidden = model_probe._extract_last_token_hidden(outputs.hidden_states, enc["attention_mask"])
        prompt_hidden_np = prompt_hidden[:, candidate_layers, :].detach().to(torch.float32).cpu().numpy().astype(np.float16)
        hidden_batches.append(prompt_hidden_np)

        last_positions = (enc["attention_mask"].sum(dim=1) - 1).clamp(min=0)
        batch_indices = torch.arange(last_positions.shape[0], dtype=torch.long, device=last_positions.device)
        logits = outputs.logits.detach().to(torch.float32)
        option_logits = np.full((len(batch_samples), max_choices), -1e9, dtype=np.float32)
        answer_idx = np.zeros(len(batch_samples), dtype=np.int32)
        num_choices = np.zeros(len(batch_samples), dtype=np.int32)
        for row_idx, sample in enumerate(batch_samples):
            n_choices = len(sample.choices or [])
            letters = [chr(ord("A") + option_idx) for option_idx in range(n_choices)]
            token_ids = [int(model_probe._option_token_id(letter)) for letter in letters]
            option_logits[row_idx, :n_choices] = (
                logits[batch_indices[row_idx], last_positions[row_idx], token_ids].detach().cpu().numpy().astype(np.float32)
            )
            answer_idx[row_idx] = int(sample.answer_index if sample.answer_index is not None else -1)
            num_choices[row_idx] = int(n_choices)
            sample_ids.append(str(sample.sample_id))
            subjects.append(_extract_subject(sample))

        logit_batches.append(option_logits)
        answer_batches.append(answer_idx)
        num_choice_batches.append(num_choices)

        batch_num = (batch_start // batch_size) + 1
        if batch_num == 1 or batch_num % 25 == 0 or batch_start + batch_size >= len(samples):
            logger.info("Correctness capture %s batch %d/%d", split_label, batch_num, int(np.ceil(len(samples) / batch_size)))

    hidden = np.concatenate(hidden_batches, axis=0).astype(np.float16)
    option_logits = np.concatenate(logit_batches, axis=0).astype(np.float32)
    answer_index = np.concatenate(answer_batches, axis=0).astype(np.int32)
    num_choices = np.concatenate(num_choice_batches, axis=0).astype(np.int32)
    base_scores = _score_option_logits(option_logits, answer_index, num_choices=num_choices)

    df = pd.DataFrame(
        {
            "sample_id": sample_ids,
            "subject": subjects,
            "answer_index": answer_index,
            "num_choices": num_choices,
            "prediction_index": base_scores["prediction_index"].astype(np.int32),
            "is_correct": base_scores["is_correct"].astype(np.int32),
            "top1_prob": base_scores["top1_prob"].astype(np.float32),
            "top1_margin": base_scores["top1_margin"].astype(np.float32),
            "neg_entropy": base_scores["neg_entropy"].astype(np.float32),
        }
    )

    np.savez(
        out_root / f"{split_label}_capture.npz",
        sample_ids=np.asarray(sample_ids),
        subjects=np.asarray(subjects),
        hidden=hidden,
        option_logits=option_logits,
        answer_index=answer_index,
        num_choices=num_choices,
    )
    return {
        "frame": df,
        "hidden": hidden,
        "option_logits": option_logits,
        "answer_index": answer_index,
        "num_choices": num_choices,
    }


def _fit_probe(train_x: np.ndarray, train_y: np.ndarray) -> dict[str, Any]:
    y = np.asarray(train_y, dtype=np.int32)
    if np.unique(y).size < 2:
        return {
            "mean": np.zeros(train_x.shape[1], dtype=np.float32),
            "scale": np.ones(train_x.shape[1], dtype=np.float32),
            "coef": np.zeros(train_x.shape[1], dtype=np.float32),
            "intercept": 0.0,
            "constant_prob": float(np.mean(y)),
        }
    mean, scale = _standardize_fit(train_x)
    x_std = _standardize_apply(train_x, mean, scale)
    clf = LogisticRegression(max_iter=4000, class_weight="balanced", random_state=0)
    clf.fit(x_std, y)
    coef_std = clf.coef_[0].astype(np.float32)
    coef_raw = coef_std / np.maximum(scale.astype(np.float32), 1e-9)
    intercept_raw = float(clf.intercept_[0] - np.dot(mean.astype(np.float32) / np.maximum(scale.astype(np.float32), 1e-9), coef_std))
    return {
        "mean": mean.astype(np.float32),
        "scale": scale.astype(np.float32),
        "coef": coef_raw.astype(np.float32),
        "intercept": intercept_raw,
        "constant_prob": None,
    }


def _apply_probe(probe: dict[str, Any], x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    constant_prob = probe.get("constant_prob", None)
    if constant_prob is not None:
        prob = np.full(x.shape[0], float(constant_prob), dtype=np.float64)
        score = np.full(x.shape[0], float(constant_prob), dtype=np.float64)
        return prob, score
    coef = np.asarray(probe["coef"], dtype=np.float64)
    intercept = float(probe["intercept"])
    score = x.astype(np.float64) @ coef + intercept
    prob = 1.0 / (1.0 + np.exp(-score))
    return prob.astype(np.float64), score.astype(np.float64)


def _select_best_layer(
    train_capture: dict[str, Any],
    validation_capture: dict[str, Any],
    candidate_layers: list[int],
) -> tuple[int, pd.DataFrame]:
    train_y = train_capture["frame"]["is_correct"].astype(np.int32).to_numpy()
    val_y = validation_capture["frame"]["is_correct"].astype(np.int32).to_numpy()
    rows: list[dict[str, Any]] = []
    best_row: dict[str, Any] | None = None

    for pos, layer_idx in enumerate(candidate_layers):
        probe = _fit_probe(train_capture["hidden"][:, pos, :].astype(np.float32), train_y)
        val_prob, val_score = _apply_probe(probe, validation_capture["hidden"][:, pos, :].astype(np.float32))
        metrics = _score_metrics(
            y_true=val_y,
            score_map={
                "probe": val_score,
                "top1_prob": validation_capture["frame"]["top1_prob"].to_numpy(),
                "top1_margin": validation_capture["frame"]["top1_margin"].to_numpy(),
                "neg_entropy": validation_capture["frame"]["neg_entropy"].to_numpy(),
            },
        )
        row = {
            "layer_index": int(layer_idx),
            "probe_auprc": float(metrics["probe"]["auprc"]),
            "probe_auroc": float(metrics["probe"]["auroc"]),
            "top1_prob_auprc": float(metrics["top1_prob"]["auprc"]),
            "top1_margin_auprc": float(metrics["top1_margin"]["auprc"]),
            "neg_entropy_auprc": float(metrics["neg_entropy"]["auprc"]),
            "validation_accuracy": float(validation_capture["frame"]["is_correct"].mean()),
            "probe_mean_prob": float(np.mean(val_prob)),
        }
        rows.append(row)
        if best_row is None or row["probe_auprc"] > best_row["probe_auprc"]:
            best_row = row

    if best_row is None:
        raise RuntimeError("No layer candidates were evaluated.")
    return int(best_row["layer_index"]), pd.DataFrame(rows)


def _evaluate_split(
    split_name: str,
    capture: dict[str, Any],
    probe_score: np.ndarray,
    probe_prob: np.ndarray,
) -> tuple[dict[str, Any], pd.DataFrame]:
    frame = capture["frame"].copy()
    frame["probe_prob"] = probe_prob.astype(np.float64)
    frame["probe_score"] = probe_score.astype(np.float64)
    metrics = _score_metrics(
        y_true=frame["is_correct"].astype(np.int32).to_numpy(),
        score_map={
            "probe": frame["probe_score"].to_numpy(),
            "top1_prob": frame["top1_prob"].to_numpy(),
            "top1_margin": frame["top1_margin"].to_numpy(),
            "neg_entropy": frame["neg_entropy"].to_numpy(),
        },
    )
    summary = {
        "split": str(split_name),
        "n_total": int(len(frame)),
        "base_accuracy": float(frame["is_correct"].mean()),
        "correct_fraction": float(frame["is_correct"].mean()),
        "metrics": metrics,
    }
    return summary, frame


def run_correctness_access_benchmark(config: CorrectnessAccessConfig) -> dict[str, Any]:
    out_root = Path(config.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    logger = setup_logging(config.log_level, str(out_root))
    logger.info("Starting correctness-access benchmark: %s", config.experiment_name)

    model_cfg = load_config(config.model_config)
    model_probe = ModelProbe(config=model_cfg, logger=logger, dry_run=False)
    candidate_layers = _candidate_layers(model_probe.num_layers + 1, config.layer_stride)
    logger.info("Candidate layers: %s", candidate_layers)

    mmlu_train = _load_samples(config.mmlu_dataset, config.mmlu_subset, config.mmlu_train_split, config.max_mmlu_train, config.seed, logger)
    mmlu_validation = _load_samples(config.mmlu_dataset, config.mmlu_subset, config.mmlu_validation_split, config.max_mmlu_validation, config.seed + 1, logger)
    mmlu_test = _load_samples(config.mmlu_dataset, config.mmlu_subset, config.mmlu_test_split, config.max_mmlu_test, config.seed + 2, logger)
    mmlu_pro_test = _load_samples(config.mmlu_pro_dataset, config.mmlu_pro_subset, config.mmlu_pro_test_split, config.max_mmlu_pro_test, config.seed + 3, logger)

    captures_dir = out_root / "captures"
    train_capture = _capture_split(model_probe, mmlu_train, candidate_layers, "mmlu_train", captures_dir, logger)
    validation_capture = _capture_split(model_probe, mmlu_validation, candidate_layers, "mmlu_validation", captures_dir, logger)
    test_capture = _capture_split(model_probe, mmlu_test, candidate_layers, "mmlu_test", captures_dir, logger)
    transfer_capture = _capture_split(model_probe, mmlu_pro_test, candidate_layers, "mmlu_pro_test", captures_dir, logger)

    selected_layer, layer_metrics = _select_best_layer(train_capture, validation_capture, candidate_layers)
    selected_pos = candidate_layers.index(selected_layer)
    logger.info("Selected layer %d from validation AUPRC.", int(selected_layer))

    selection_probe = _fit_probe(
        train_capture["hidden"][:, selected_pos, :].astype(np.float32),
        train_capture["frame"]["is_correct"].astype(np.int32).to_numpy(),
    )
    validation_prob, validation_score = _apply_probe(selection_probe, validation_capture["hidden"][:, selected_pos, :].astype(np.float32))
    validation_summary, validation_frame = _evaluate_split("mmlu_validation", validation_capture, validation_score, validation_prob)

    fit_x = np.concatenate(
        [
            train_capture["hidden"][:, selected_pos, :].astype(np.float32),
            validation_capture["hidden"][:, selected_pos, :].astype(np.float32),
        ],
        axis=0,
    )
    fit_y = np.concatenate(
        [
            train_capture["frame"]["is_correct"].astype(np.int32).to_numpy(),
            validation_capture["frame"]["is_correct"].astype(np.int32).to_numpy(),
        ],
        axis=0,
    )
    probe = _fit_probe(fit_x, fit_y)

    mmlu_test_prob, mmlu_test_score = _apply_probe(probe, test_capture["hidden"][:, selected_pos, :].astype(np.float32))
    mmlu_pro_prob, mmlu_pro_score = _apply_probe(probe, transfer_capture["hidden"][:, selected_pos, :].astype(np.float32))
    mmlu_test_summary, mmlu_test_frame = _evaluate_split("mmlu_test", test_capture, mmlu_test_score, mmlu_test_prob)
    mmlu_pro_summary, mmlu_pro_frame = _evaluate_split("mmlu_pro_test", transfer_capture, mmlu_pro_score, mmlu_pro_prob)

    layer_metrics.to_csv(out_root / "layer_selection_metrics.csv", index=False)
    validation_frame.to_csv(out_root / "mmlu_validation_per_input.csv", index=False)
    mmlu_test_frame.to_csv(out_root / "mmlu_test_per_input.csv", index=False)
    mmlu_pro_frame.to_csv(out_root / "mmlu_pro_test_per_input.csv", index=False)
    np.savez(
        out_root / "probe_state.npz",
        coef=np.asarray(probe["coef"], dtype=np.float32),
        intercept=np.asarray([probe["intercept"]], dtype=np.float32),
        mean=np.asarray(probe["mean"], dtype=np.float32),
        scale=np.asarray(probe["scale"], dtype=np.float32),
        selected_layer=np.asarray([selected_layer], dtype=np.int32),
    )

    summary = {
        "config": asdict(config),
        "selected_layer": int(selected_layer),
        "candidate_layers": [int(x) for x in candidate_layers],
        "dataset_counts": {
            "mmlu_train": int(len(mmlu_train)),
            "mmlu_validation": int(len(mmlu_validation)),
            "mmlu_test": int(len(mmlu_test)),
            "mmlu_pro_test": int(len(mmlu_pro_test)),
        },
        "validation": validation_summary,
        "mmlu_confirmatory": mmlu_test_summary,
        "mmlu_pro_transfer": mmlu_pro_summary,
    }
    _write_json(out_root / "summary.json", summary)
    logger.info(
        "Correctness-access benchmark complete. mmlu_test_probe_auprc=%.4f mmlu_pro_probe_auprc=%.4f",
        float(summary["mmlu_confirmatory"]["metrics"]["probe"]["auprc"]),
        float(summary["mmlu_pro_transfer"]["metrics"]["probe"]["auprc"]),
    )
    return summary
