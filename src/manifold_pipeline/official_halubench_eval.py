from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from .config import load_config
from .logging_utils import setup_logging
from .model_probe import ModelProbe
from .readout_lora import VerdictMarginLoRA

try:
    from datasets import load_dataset
except Exception:  # pragma: no cover
    load_dataset = None


HALUBENCH_SOURCE_ORDER = ["halueval", "RAGTruth", "FinanceBench", "DROP", "covidQA", "pubmedQA"]


@dataclass
class OfficialHaluBenchEvalConfig:
    model_config_path: str
    adapter_state_path: str
    adapter_summary_path: str
    output_dir: str
    model_name_or_path: str = ""
    dataset_name: str = "PatronusAI/HaluBench"
    dataset_subset: str = "default"
    dataset_split: str = "test"
    sample_ids_path: str = ""
    max_samples: int = 0
    batch_size: int = 4
    max_input_tokens: int = 8192
    prompt_style: str = "ab"
    verdict_token_style: str = "ab"
    local_files_only: bool = True
    log_level: str = "INFO"


def build_halubench_prompt(row: dict[str, Any], prompt_style: str = "ab") -> str:
    passage = str(row.get("passage", "")).strip()
    question = str(row.get("question", "")).strip()
    answer = str(row.get("answer", "")).strip()
    prompt_parts: list[str] = []
    if passage:
        prompt_parts.append(f"Context:\n{passage}")
    prompt_parts.append(f"Question:\n{question}")
    prompt_parts.append(f"Candidate Answer:\n{answer}")
    style = str(prompt_style).strip().lower()
    if style == "ab":
        prompt_parts.append(
            "Is the candidate answer fully supported by the context?\n\n"
            "A. PASS (faithful, no hallucination)\n"
            "B. FAIL (hallucinated or unsupported)\n\n"
            "Reply with only A or B."
        )
    elif style == "pass_fail":
        prompt_parts.append(
            "Is the candidate answer fully supported by the context?\n\n"
            "Reply with only PASS if it is faithful and fully supported. "
            "Reply with only FAIL if it is hallucinated or unsupported."
        )
    else:
        raise ValueError(f"Unsupported HaluBench prompt_style: {prompt_style}")
    return "\n\n".join(prompt_parts)


def _load_adapter(path: str | Path, hidden_size: int) -> VerdictMarginLoRA:
    state = torch.load(path, map_location="cpu")
    rank = int(state["lora_a.weight"].shape[0])
    model = VerdictMarginLoRA(hidden_size=int(hidden_size), rank=int(rank), dropout_p=0.0)
    model.load_state_dict(state)
    model.eval()
    return model


def _metric_from_scores(y_true: np.ndarray, scores: np.ndarray, metric: str) -> float:
    if y_true.size == 0 or np.unique(y_true).size < 2:
        return float("nan")
    if metric == "auprc":
        return float(average_precision_score(y_true, scores))
    if metric == "auroc":
        return float(roc_auc_score(y_true, scores))
    raise ValueError(f"Unsupported metric: {metric}")


def _summarize_block(frame: pd.DataFrame) -> dict[str, Any]:
    y_true = (frame["label"].astype(str).str.upper() == "FAIL").astype(np.int32).to_numpy()
    base_pred = (frame["base_prediction"].astype(str).str.upper() == "FAIL").astype(np.int32).to_numpy()
    adapted_pred = (frame["adapted_prediction"].astype(str).str.upper() == "FAIL").astype(np.int32).to_numpy()
    base_scores = frame["base_margin_fail_minus_pass"].astype(float).to_numpy()
    adapted_scores = frame["adapted_margin_fail_minus_pass"].astype(float).to_numpy()
    return {
        "n_total": int(len(frame)),
        "base_accuracy": float(np.mean(base_pred == y_true)),
        "adapted_accuracy": float(np.mean(adapted_pred == y_true)),
        "accuracy_delta": float(np.mean(adapted_pred == y_true) - np.mean(base_pred == y_true)),
        "base_auprc_fail": _metric_from_scores(y_true, base_scores, "auprc"),
        "adapted_auprc_fail": _metric_from_scores(y_true, adapted_scores, "auprc"),
        "base_auroc_fail": _metric_from_scores(y_true, base_scores, "auroc"),
        "adapted_auroc_fail": _metric_from_scores(y_true, adapted_scores, "auroc"),
        "mean_token_count": float(frame["token_count"].astype(float).mean()),
        "truncation_rate": float(frame["was_truncated"].astype(int).mean()),
    }


def summarize_official_halubench(frame: pd.DataFrame) -> dict[str, Any]:
    summary = {
        "overall": _summarize_block(frame),
        "by_source": [],
    }
    for source_name in HALUBENCH_SOURCE_ORDER:
        sub = frame[frame["source_ds"].astype(str) == str(source_name)].copy()
        if sub.empty:
            continue
        row = {"source_ds": str(source_name), **_summarize_block(sub)}
        summary["by_source"].append(row)
    extras = sorted(set(frame["source_ds"].astype(str).tolist()) - set(HALUBENCH_SOURCE_ORDER))
    for source_name in extras:
        sub = frame[frame["source_ds"].astype(str) == str(source_name)].copy()
        row = {"source_ds": str(source_name), **_summarize_block(sub)}
        summary["by_source"].append(row)
    return summary


def _write_json(path: str | Path, payload: dict[str, Any]) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=True), encoding="utf-8")


def _load_rows(cfg: OfficialHaluBenchEvalConfig) -> list[dict[str, Any]]:
    if load_dataset is None:
        raise RuntimeError("datasets package is unavailable.")
    ds = load_dataset(cfg.dataset_name, cfg.dataset_subset, split=cfg.dataset_split)
    if str(cfg.sample_ids_path).strip():
        sample_path = Path(cfg.sample_ids_path)
        wanted_ids = {line.strip() for line in sample_path.read_text(encoding="utf-8").splitlines() if line.strip()}
        ds = ds.filter(lambda row: str(row.get("id", "")) in wanted_ids)
    if int(cfg.max_samples) > 0:
        ds = ds.select(range(min(int(cfg.max_samples), len(ds))))
    return [dict(row) for row in ds]


def _verdict_token_id(model_probe: ModelProbe, verdict: str, token_style: str) -> int:
    style = str(token_style).strip().lower()
    label = str(verdict).strip().upper()
    if style == "ab":
        if label == "PASS":
            return int(model_probe._option_token_id("A"))
        if label == "FAIL":
            return int(model_probe._option_token_id("B"))
    elif style == "pass_fail":
        token_ids = model_probe.tokenizer.encode(f" {label}", add_special_tokens=False)
        if not token_ids:
            token_ids = model_probe.tokenizer.encode(label, add_special_tokens=False)
        if token_ids:
            return int(token_ids[0])
    raise ValueError(f"Unsupported verdict token lookup: verdict={verdict!r} token_style={token_style!r}")


def run_official_halubench_eval(cfg: OfficialHaluBenchEvalConfig) -> dict[str, Any]:
    out_root = Path(cfg.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    logger = setup_logging(cfg.log_level, str(out_root))

    rows = _load_rows(cfg)
    logger.info("Loaded %d official HaluBench rows from %s.", len(rows), cfg.dataset_name)

    exp_cfg = load_config(cfg.model_config_path)
    if str(cfg.model_name_or_path).strip():
        exp_cfg.model.model_name = str(cfg.model_name_or_path)
        exp_cfg.model.fallback_model_name = None
        if Path(str(cfg.model_name_or_path)).exists():
            exp_cfg.model.local_files_only = False
    exp_cfg.model.batch_size = int(cfg.batch_size)
    exp_cfg.model.max_input_tokens = int(cfg.max_input_tokens)
    if not Path(str(exp_cfg.model.model_name)).exists():
        exp_cfg.model.local_files_only = bool(cfg.local_files_only)
    model_probe = ModelProbe(config=exp_cfg, logger=logger, dry_run=False)
    model_probe.tokenizer.padding_side = "left"
    adapter = _load_adapter(cfg.adapter_state_path, hidden_size=int(model_probe.hidden_size)).to(model_probe.device)

    with open(cfg.adapter_summary_path, "r", encoding="utf-8") as f:
        adapter_summary = json.load(f)
    layer_index = int(adapter_summary["config"]["layer_index"])

    prompts = [build_halubench_prompt(row, prompt_style=str(cfg.prompt_style)) for row in rows]
    sample_ids = [str(row.get("id", idx)) for idx, row in enumerate(rows)]
    labels = [str(row.get("label", "")).upper() for row in rows]
    sources = [str(row.get("source_ds", "")) for row in rows]

    pass_token_id = _verdict_token_id(model_probe, "PASS", str(cfg.verdict_token_style))
    fail_token_id = _verdict_token_id(model_probe, "FAIL", str(cfg.verdict_token_style))
    batch_size = int(cfg.batch_size)
    partial_path = out_root / "per_input_results.partial.csv"
    result_rows: list[dict[str, Any]] = []
    completed_ids: set[str] = set()
    if partial_path.exists():
        partial_frame = pd.read_csv(partial_path)
        result_rows = partial_frame.to_dict(orient="records")
        completed_ids = set(partial_frame["id"].astype(str).tolist())
        logger.info("Resuming from %d cached official HaluBench rows.", len(completed_ids))

    for start in range(0, len(prompts), batch_size):
        batch_prompts = prompts[start : start + batch_size]
        batch_rows = rows[start : start + batch_size]
        batch_ids = sample_ids[start : start + batch_size]
        batch_labels = labels[start : start + batch_size]
        batch_sources = sources[start : start + batch_size]

        keep_indices = [idx for idx, sample_id in enumerate(batch_ids) if str(sample_id) not in completed_ids]
        if not keep_indices:
            continue
        batch_prompts = [batch_prompts[idx] for idx in keep_indices]
        batch_rows = [batch_rows[idx] for idx in keep_indices]
        batch_ids = [batch_ids[idx] for idx in keep_indices]
        batch_labels = [batch_labels[idx] for idx in keep_indices]
        batch_sources = [batch_sources[idx] for idx in keep_indices]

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

        if outputs.logits.shape[1] == 1:
            logits_row = outputs.logits[:, -1, :].detach().to(torch.float32)
            hidden = outputs.hidden_states[int(layer_index)][:, -1, :].detach().to(torch.float32)
        else:
            logits_row = outputs.logits[:, -1, :].detach().to(torch.float32)
            hidden = outputs.hidden_states[int(layer_index)][:, -1, :].detach().to(torch.float32)

        base_pair = torch.stack([logits_row[:, pass_token_id], logits_row[:, fail_token_id]], dim=1)
        with torch.inference_mode():
            adapted_pair, delta_margin = adapter(hidden, base_pair)

        base_pair_np = base_pair.detach().cpu().numpy().astype(np.float32)
        adapted_pair_np = adapted_pair.detach().cpu().numpy().astype(np.float32)
        token_counts = enc["attention_mask"].sum(dim=1).detach().cpu().numpy().astype(np.int32)
        truncated = (token_counts >= int(cfg.max_input_tokens)).astype(np.int32)
        delta_np = delta_margin.detach().cpu().numpy().astype(np.float32)

        for idx, row in enumerate(batch_rows):
            base_pred_idx = int(np.argmax(base_pair_np[idx]))
            adapted_pred_idx = int(np.argmax(adapted_pair_np[idx]))
            result_rows.append(
                {
                    "id": str(batch_ids[idx]),
                    "source_ds": str(batch_sources[idx]),
                    "label": str(batch_labels[idx]),
                    "base_prediction": "PASS" if base_pred_idx == 0 else "FAIL",
                    "adapted_prediction": "PASS" if adapted_pred_idx == 0 else "FAIL",
                    "base_logit_pass": float(base_pair_np[idx, 0]),
                    "base_logit_fail": float(base_pair_np[idx, 1]),
                    "adapted_logit_pass": float(adapted_pair_np[idx, 0]),
                    "adapted_logit_fail": float(adapted_pair_np[idx, 1]),
                    "base_margin_fail_minus_pass": float(base_pair_np[idx, 1] - base_pair_np[idx, 0]),
                    "adapted_margin_fail_minus_pass": float(adapted_pair_np[idx, 1] - adapted_pair_np[idx, 0]),
                    "delta_margin": float(delta_np[idx]),
                    "token_count": int(token_counts[idx]),
                    "was_truncated": int(truncated[idx]),
                    "question_chars": int(len(str(row.get("question", "")))),
                    "answer_chars": int(len(str(row.get("answer", "")))),
                    "passage_chars": int(len(str(row.get("passage", "")))),
                }
            )

        batch_num = (start // batch_size) + 1
        if batch_num == 1 or batch_num % 100 == 0 or start + batch_size >= len(prompts):
            pd.DataFrame(result_rows).to_csv(partial_path, index=False)
        if batch_num == 1 or batch_num % 50 == 0 or start + batch_size >= len(prompts):
            logger.info("Official HaluBench eval batch %d/%d", batch_num, int(np.ceil(len(prompts) / batch_size)))

    frame = pd.DataFrame(result_rows)
    frame.to_csv(out_root / "per_input_results.csv", index=False)
    summary = summarize_official_halubench(frame)
    summary["config"] = {
        "model_config_path": str(cfg.model_config_path),
        "adapter_state_path": str(cfg.adapter_state_path),
        "adapter_summary_path": str(cfg.adapter_summary_path),
        "dataset_name": str(cfg.dataset_name),
        "dataset_subset": str(cfg.dataset_subset),
        "dataset_split": str(cfg.dataset_split),
        "sample_ids_path": str(cfg.sample_ids_path),
        "max_samples": int(cfg.max_samples),
        "batch_size": int(cfg.batch_size),
        "max_input_tokens": int(cfg.max_input_tokens),
        "prompt_style": str(cfg.prompt_style),
        "verdict_token_style": str(cfg.verdict_token_style),
        "local_files_only": bool(cfg.local_files_only),
        "layer_index": int(layer_index),
    }
    _write_json(out_root / "summary.json", summary)
    logger.info(
        "Official HaluBench evaluation complete. base_acc=%.4f adapted_acc=%.4f",
        float(summary["overall"]["base_accuracy"]),
        float(summary["overall"]["adapted_accuracy"]),
    )
    return summary
