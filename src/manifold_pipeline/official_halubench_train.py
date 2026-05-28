from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .config import load_config
from .logging_utils import setup_logging
from .model_probe import ModelProbe
from .official_halubench_eval import (
    OfficialHaluBenchEvalConfig,
    _load_rows,
    _metric_from_scores,
    _verdict_token_id,
    build_halubench_prompt,
)
from .readout_lora import VerdictMarginLoRA


@dataclass
class OfficialHaluBenchTrainConfig:
    model_config_path: str
    output_dir: str
    model_name_or_path: str = ""
    dataset_name: str = "PatronusAI/HaluBench"
    dataset_subset: str = "default"
    dataset_split: str = "test"
    max_samples: int = 0
    max_input_tokens: int = 1024
    capture_batch_size: int = 1
    prompt_style: str = "pass_fail"
    verdict_token_style: str = "pass_fail"
    layer_index: int = -1
    seed: int = 20260428
    train_fraction: float = 0.6
    calibration_fraction: float = 0.2
    rank: int = 8
    train_steps: int = 600
    train_batch_size: int = 256
    learning_rate: float = 0.01
    weight_decay: float = 0.0001
    stability_weight: float = 0.001
    hidden_dropout: float = 0.0
    eval_every: int = 25
    local_files_only: bool = True
    log_level: str = "INFO"


def _write_json(path: str | Path, payload: dict[str, Any]) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=True), encoding="utf-8")


def _set_seed(seed: int) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def _split_rows(rows: list[dict[str, Any]], seed: int, train_fraction: float, calibration_fraction: float) -> pd.DataFrame:
    rng = np.random.default_rng(int(seed))
    frame = pd.DataFrame(
        {
            "row_index": np.arange(len(rows), dtype=np.int32),
            "id": [str(row.get("id", idx)) for idx, row in enumerate(rows)],
            "source_ds": [str(row.get("source_ds", "")) for row in rows],
            "label": [str(row.get("label", "")).upper() for row in rows],
        }
    )
    split_values = np.empty(len(frame), dtype=object)
    for _, group in frame.groupby(["source_ds", "label"], sort=True):
        indices = group.index.to_numpy()
        rng.shuffle(indices)
        n_train = int(round(len(indices) * float(train_fraction)))
        n_cal = int(round(len(indices) * float(calibration_fraction)))
        n_train = min(max(n_train, 1), len(indices))
        n_cal = min(max(n_cal, 1), max(len(indices) - n_train, 0))
        split_values[indices[:n_train]] = "train"
        split_values[indices[n_train : n_train + n_cal]] = "calibration"
        split_values[indices[n_train + n_cal :]] = "heldout_test"
    frame["split"] = split_values
    return frame.sort_values("row_index").reset_index(drop=True)


def _softmax_rows(logits: np.ndarray) -> np.ndarray:
    safe = np.asarray(logits, dtype=np.float64)
    safe = safe - np.max(safe, axis=1, keepdims=True)
    exp = np.exp(safe)
    return exp / np.clip(exp.sum(axis=1, keepdims=True), 1e-12, None)


def _summarize_frame(frame: pd.DataFrame) -> dict[str, Any]:
    y = (frame["label"].astype(str).str.upper() == "FAIL").astype(np.int32).to_numpy()
    base_pred = frame["base_prediction_index"].astype(int).to_numpy()
    adapted_pred = frame["adapted_prediction_index"].astype(int).to_numpy()
    base_scores = frame["base_margin_fail_minus_pass"].astype(float).to_numpy()
    adapted_scores = frame["adapted_margin_fail_minus_pass"].astype(float).to_numpy()
    return {
        "n_total": int(len(frame)),
        "base_accuracy": float(np.mean(base_pred == y)),
        "adapted_accuracy": float(np.mean(adapted_pred == y)),
        "accuracy_delta": float(np.mean(adapted_pred == y) - np.mean(base_pred == y)),
        "base_auprc_fail": _metric_from_scores(y, base_scores, "auprc"),
        "adapted_auprc_fail": _metric_from_scores(y, adapted_scores, "auprc"),
        "base_auroc_fail": _metric_from_scores(y, base_scores, "auroc"),
        "adapted_auroc_fail": _metric_from_scores(y, adapted_scores, "auroc"),
        "mean_token_count": float(frame["token_count"].astype(float).mean()),
        "truncation_rate": float(frame["was_truncated"].astype(int).mean()),
    }


def _summarize_splits(frame: pd.DataFrame) -> dict[str, Any]:
    summary: dict[str, Any] = {"overall": _summarize_frame(frame), "by_split": [], "heldout_by_source": []}
    for split_name in ["train", "calibration", "heldout_test"]:
        sub = frame[frame["split"].astype(str) == split_name]
        if not sub.empty:
            summary["by_split"].append({"split": split_name, **_summarize_frame(sub)})
    heldout = frame[frame["split"].astype(str) == "heldout_test"]
    for source in sorted(heldout["source_ds"].astype(str).unique()):
        sub = heldout[heldout["source_ds"].astype(str) == source]
        summary["heldout_by_source"].append({"source_ds": source, **_summarize_frame(sub)})
    return summary


def _capture_official_halubench(cfg: OfficialHaluBenchTrainConfig, rows: list[dict[str, Any]], logger: Any) -> dict[str, np.ndarray]:
    exp_cfg = load_config(cfg.model_config_path)
    if str(cfg.model_name_or_path).strip():
        exp_cfg.model.model_name = str(cfg.model_name_or_path)
        exp_cfg.model.fallback_model_name = None
        if Path(str(cfg.model_name_or_path)).exists():
            exp_cfg.model.local_files_only = False
    exp_cfg.model.batch_size = int(cfg.capture_batch_size)
    exp_cfg.model.max_input_tokens = int(cfg.max_input_tokens)
    if not Path(str(exp_cfg.model.model_name)).exists():
        exp_cfg.model.local_files_only = bool(cfg.local_files_only)

    model_probe = ModelProbe(config=exp_cfg, logger=logger, dry_run=False)
    model_probe.tokenizer.padding_side = "left"
    pass_token_id = _verdict_token_id(model_probe, "PASS", str(cfg.verdict_token_style))
    fail_token_id = _verdict_token_id(model_probe, "FAIL", str(cfg.verdict_token_style))
    prompts = [build_halubench_prompt(row, prompt_style=str(cfg.prompt_style)) for row in rows]

    hidden_parts: list[np.ndarray] = []
    logits_parts: list[np.ndarray] = []
    token_count_parts: list[np.ndarray] = []
    truncated_parts: list[np.ndarray] = []
    batch_size = int(cfg.capture_batch_size)
    for start in range(0, len(prompts), batch_size):
        batch_prompts = prompts[start : start + batch_size]
        enc = model_probe.tokenizer(
            batch_prompts,
            return_tensors="pt",
            padding="longest",
            truncation=True,
            max_length=int(cfg.max_input_tokens),
        )
        enc = {key: value.to(model_probe.device) for key, value in enc.items()}
        with torch.inference_mode():
            try:
                outputs = model_probe.model(
                    **enc,
                    output_hidden_states=True,
                    use_cache=False,
                    logits_to_keep=1,
                )
            except TypeError:
                outputs = model_probe.model(
                    **enc,
                    output_hidden_states=True,
                    use_cache=False,
                )
        logits_row = outputs.logits[:, -1, :].detach().to(torch.float32)
        hidden = outputs.hidden_states[int(cfg.layer_index)][:, -1, :].detach().to(torch.float32)
        pair = torch.stack([logits_row[:, pass_token_id], logits_row[:, fail_token_id]], dim=1)
        token_counts = enc["attention_mask"].sum(dim=1).detach().cpu().numpy().astype(np.int32)
        hidden_parts.append(hidden.detach().cpu().numpy().astype(np.float16))
        logits_parts.append(pair.detach().cpu().numpy().astype(np.float32))
        token_count_parts.append(token_counts)
        truncated_parts.append((token_counts >= int(cfg.max_input_tokens)).astype(np.int32))
        batch_num = (start // batch_size) + 1
        if batch_num == 1 or batch_num % 100 == 0 or start + batch_size >= len(prompts):
            logger.info("Official HaluBench train capture batch %d/%d", batch_num, int(np.ceil(len(prompts) / batch_size)))

    return {
        "hidden": np.concatenate(hidden_parts, axis=0),
        "base_logits": np.concatenate(logits_parts, axis=0),
        "token_count": np.concatenate(token_count_parts, axis=0),
        "was_truncated": np.concatenate(truncated_parts, axis=0),
    }


def run_official_halubench_train(cfg: OfficialHaluBenchTrainConfig) -> dict[str, Any]:
    out_root = Path(cfg.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    logger = setup_logging(cfg.log_level, str(out_root))
    _set_seed(int(cfg.seed))

    rows = _load_rows(
        OfficialHaluBenchEvalConfig(
            model_config_path=cfg.model_config_path,
            adapter_state_path="",
            adapter_summary_path="",
            output_dir=str(out_root),
            model_name_or_path=cfg.model_name_or_path,
            dataset_name=cfg.dataset_name,
            dataset_subset=cfg.dataset_subset,
            dataset_split=cfg.dataset_split,
            max_samples=int(cfg.max_samples),
            max_input_tokens=int(cfg.max_input_tokens),
            prompt_style=str(cfg.prompt_style),
            verdict_token_style=str(cfg.verdict_token_style),
            local_files_only=bool(cfg.local_files_only),
            log_level=str(cfg.log_level),
        )
    )
    split_df = _split_rows(rows, cfg.seed, cfg.train_fraction, cfg.calibration_fraction)
    split_df.to_csv(out_root / "split_manifest.csv", index=False)
    logger.info("Loaded %d actual HaluBench rows for fresh official adapter training.", len(rows))

    cache_path = out_root / "activation_cache.npz"
    if cache_path.exists():
        logger.info("Loading cached official HaluBench activations from %s", cache_path)
        with np.load(cache_path, allow_pickle=False) as data:
            captured = {key: data[key] for key in data.files}
    else:
        captured = _capture_official_halubench(cfg, rows, logger)
        np.savez_compressed(cache_path, **captured)

    hidden = captured["hidden"].astype(np.float32)
    base_logits = captured["base_logits"].astype(np.float32)
    labels = (split_df["label"].astype(str).str.upper() == "FAIL").astype(np.int64).to_numpy()
    base_pred = np.argmax(base_logits, axis=1).astype(np.int32)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = VerdictMarginLoRA(hidden_size=hidden.shape[1], rank=int(cfg.rank), dropout_p=float(cfg.hidden_dropout)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(cfg.learning_rate), weight_decay=float(cfg.weight_decay))

    hidden_tensor = torch.from_numpy(hidden).to(device=device, dtype=torch.float32)
    base_logits_tensor = torch.from_numpy(base_logits).to(device=device, dtype=torch.float32)
    label_tensor = torch.from_numpy(labels).to(device=device, dtype=torch.long)
    train_idx = np.flatnonzero((split_df["split"].astype(str) == "train").to_numpy())
    calibration_idx = np.flatnonzero((split_df["split"].astype(str) == "calibration").to_numpy())
    if train_idx.size == 0 or calibration_idx.size == 0:
        raise RuntimeError("Official HaluBench split produced empty train or calibration subset.")

    class_counts = np.bincount(labels[train_idx], minlength=2).astype(np.float64)
    class_weights = (class_counts.sum() / np.maximum(2.0 * class_counts, 1.0)).astype(np.float32)
    weight_tensor = torch.from_numpy(class_weights).to(device=device, dtype=torch.float32)

    best_score = -float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    best_payload: dict[str, Any] | None = None
    history: list[dict[str, Any]] = []
    replacement = train_idx.size < int(cfg.train_batch_size)
    logger.info("Training fresh official adapter: train=%d calibration=%d rank=%d", train_idx.size, calibration_idx.size, int(cfg.rank))
    for step in range(1, int(cfg.train_steps) + 1):
        batch_idx = np.random.choice(train_idx, size=min(int(cfg.train_batch_size), train_idx.size), replace=replacement)
        optimizer.zero_grad(set_to_none=True)
        adapted_batch, _ = model(hidden_tensor[batch_idx], base_logits_tensor[batch_idx])
        ce_loss = F.cross_entropy(adapted_batch, label_tensor[batch_idx], weight=weight_tensor)
        _, train_delta = model(hidden_tensor[train_idx], base_logits_tensor[train_idx])
        stability_loss = train_delta.pow(2).mean()
        loss = ce_loss + (float(cfg.stability_weight) * stability_loss)
        loss.backward()
        optimizer.step()

        if step == 1 or step % int(cfg.eval_every) == 0 or step == int(cfg.train_steps):
            with torch.no_grad():
                adapted_full, delta_full = model(hidden_tensor, base_logits_tensor)
            adapted_np = adapted_full.detach().cpu().numpy().astype(np.float32)
            adapted_pred = np.argmax(adapted_np, axis=1).astype(np.int32)
            cal_acc = float(np.mean(adapted_pred[calibration_idx] == labels[calibration_idx]))
            cal_margin = adapted_np[calibration_idx, 1] - adapted_np[calibration_idx, 0]
            cal_auroc = _metric_from_scores(labels[calibration_idx], cal_margin, "auroc")
            score = cal_acc + (0.001 * (0.0 if np.isnan(cal_auroc) else float(cal_auroc)))
            row = {
                "step": int(step),
                "loss": float(loss.detach().cpu().item()),
                "ce_loss": float(ce_loss.detach().cpu().item()),
                "stability_loss": float(stability_loss.detach().cpu().item()),
                "calibration_accuracy": cal_acc,
                "calibration_auroc_fail": cal_auroc,
            }
            history.append(row)
            logger.info(
                "Fresh official adapter step %d/%d loss=%.4f cal_acc=%.4f cal_auroc=%.4f",
                step,
                int(cfg.train_steps),
                row["loss"],
                cal_acc,
                cal_auroc,
            )
            if score > best_score:
                best_score = score
                best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
                best_payload = {
                    "step": int(step),
                    "adapted_logits": adapted_np,
                    "delta_margin": delta_full.detach().cpu().numpy().astype(np.float32),
                    "calibration_accuracy": cal_acc,
                    "calibration_auroc_fail": cal_auroc,
                }

    if best_state is None or best_payload is None:
        raise RuntimeError("Fresh official adapter training did not produce a checkpoint.")
    torch.save(best_state, out_root / "adapter_state.pt")
    pd.DataFrame(history).to_csv(out_root / "training_history.csv", index=False)

    adapted_logits = np.asarray(best_payload["adapted_logits"], dtype=np.float32)
    adapted_probs = _softmax_rows(adapted_logits)
    adapted_pred = np.argmax(adapted_logits, axis=1).astype(np.int32)
    base_probs = _softmax_rows(base_logits)
    result = split_df.copy()
    result["base_prediction_index"] = base_pred
    result["adapted_prediction_index"] = adapted_pred
    result["base_prediction"] = np.where(base_pred == 0, "PASS", "FAIL")
    result["adapted_prediction"] = np.where(adapted_pred == 0, "PASS", "FAIL")
    result["base_margin_fail_minus_pass"] = (base_logits[:, 1] - base_logits[:, 0]).astype(np.float64)
    result["adapted_margin_fail_minus_pass"] = (adapted_logits[:, 1] - adapted_logits[:, 0]).astype(np.float64)
    result["base_prob_fail"] = base_probs[:, 1].astype(np.float64)
    result["adapted_prob_fail"] = adapted_probs[:, 1].astype(np.float64)
    result["delta_margin"] = np.asarray(best_payload["delta_margin"], dtype=np.float32).astype(np.float64)
    result["token_count"] = captured["token_count"].astype(np.int32)
    result["was_truncated"] = captured["was_truncated"].astype(np.int32)
    result.to_csv(out_root / "per_input_results.csv", index=False)

    summary = _summarize_splits(result)
    summary["selection"] = {
        "step": int(best_payload["step"]),
        "calibration_accuracy": float(best_payload["calibration_accuracy"]),
        "calibration_auroc_fail": float(best_payload["calibration_auroc_fail"]),
    }
    summary["config"] = asdict(cfg)
    _write_json(out_root / "summary.json", summary)
    heldout = next(row for row in summary["by_split"] if row["split"] == "heldout_test")
    logger.info(
        "Fresh official HaluBench adapter complete. heldout base_acc=%.4f adapted_acc=%.4f",
        heldout["base_accuracy"],
        heldout["adapted_accuracy"],
    )
    return summary
