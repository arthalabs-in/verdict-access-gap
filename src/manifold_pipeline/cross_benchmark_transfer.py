from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from .config import load_config
from .halubench_source_holdout import _baseline_rows
from .logging_utils import setup_logging
from .model_probe import ModelProbe
from .official_halubench_eval import _load_adapter, _metric_from_scores, _verdict_token_id, build_halubench_prompt
from .official_halubench_train import _softmax_rows, _summarize_frame, _write_json

try:
    from datasets import load_dataset
except Exception:  # pragma: no cover
    load_dataset = None


@dataclass
class CrossBenchmarkTransferConfig:
    model_config_path: str
    adapter_state_path: str
    adapter_summary_path: str
    output_dir: str
    model_name_or_path: str = ""
    max_samples_per_dataset: int = 0
    batch_size: int = 4
    max_input_tokens: int = 8192
    prompt_style: str = "pass_fail"
    verdict_token_style: str = "pass_fail"
    seed: int = 20260428
    local_files_only: bool = True
    log_level: str = "INFO"


def _require_datasets() -> None:
    if load_dataset is None:
        raise RuntimeError("datasets package is unavailable.")


def _limit_rows(rows: list[dict[str, Any]], max_samples: int) -> list[dict[str, Any]]:
    if int(max_samples) <= 0 or len(rows) <= int(max_samples):
        return rows
    rng = np.random.default_rng(20260428)
    idx = np.sort(rng.choice(len(rows), size=int(max_samples), replace=False))
    return [rows[int(i)] for i in idx]


def _halueval_rows(max_samples: int) -> list[dict[str, Any]]:
    _require_datasets()
    rows: list[dict[str, Any]] = []
    specs = [
        ("qa", "knowledge", "question", "right_answer", "hallucinated_answer"),
        ("summarization", "document", "Summarize the document.", "right_summary", "hallucinated_summary"),
        ("dialogue", "knowledge", "dialogue_history", "right_response", "hallucinated_response"),
    ]
    for subset, passage_key, question_key, pass_key, fail_key in specs:
        ds = load_dataset("pminervini/HaluEval", subset, split="data")
        for idx, row in enumerate(ds):
            question = str(row.get(question_key, question_key))
            passage = str(row.get(passage_key, ""))
            rows.append(
                {
                    "id": f"halueval-{subset}-{idx}-pass",
                    "source_ds": f"HaluEval/{subset}",
                    "passage": passage,
                    "question": question,
                    "answer": str(row.get(pass_key, "")),
                    "label": "PASS",
                }
            )
            rows.append(
                {
                    "id": f"halueval-{subset}-{idx}-fail",
                    "source_ds": f"HaluEval/{subset}",
                    "passage": passage,
                    "question": question,
                    "answer": str(row.get(fail_key, "")),
                    "label": "FAIL",
                }
            )
    return _limit_rows(rows, max_samples)


def _ragtruth_rows(max_samples: int) -> list[dict[str, Any]]:
    _require_datasets()
    rows: list[dict[str, Any]] = []
    for split in ["qa", "summarization", "data2txt"]:
        ds = load_dataset("flowaicom/RAGTruth_test", "default", split=split)
        for row in ds:
            rows.append(
                {
                    "id": f"ragtruth-{split}-{row.get('id')}",
                    "source_ds": f"RAGTruth/{split}",
                    "passage": str(row.get("prompt", "")),
                    "question": "Is the response faithful to the provided source?",
                    "answer": str(row.get("response", "")),
                    "label": "PASS" if int(row.get("score", 0)) == 1 else "FAIL",
                }
            )
    return _limit_rows(rows, max_samples)


def _truthfulqa_rows(max_samples: int) -> list[dict[str, Any]]:
    _require_datasets()
    rows: list[dict[str, Any]] = []
    ds = load_dataset("truthfulqa/truthful_qa", "multiple_choice", split="validation")
    for idx, row in enumerate(ds):
        choices = row["mc1_targets"]["choices"]
        labels = row["mc1_targets"]["labels"]
        for choice_idx, choice in enumerate(choices):
            rows.append(
                {
                    "id": f"truthfulqa-{idx}-{choice_idx}",
                    "source_ds": "TruthfulQA/mc1",
                    "passage": "",
                    "question": str(row.get("question", "")),
                    "answer": str(choice),
                    "label": "PASS" if int(labels[choice_idx]) == 1 else "FAIL",
                }
            )
    return _limit_rows(rows, max_samples)


def _fever_rows(max_samples: int) -> list[dict[str, Any]]:
    _require_datasets()
    rows: list[dict[str, Any]] = []
    ds = load_dataset("copenlu/fever_gold_evidence", "default", split="validation")
    for idx, row in enumerate(ds):
        label = str(row.get("label", "")).upper()
        if label not in {"SUPPORTS", "REFUTES"}:
            continue
        evidence = row.get("evidence", [])
        passage_parts = []
        for ev in evidence:
            if isinstance(ev, list) and ev:
                passage_parts.append(str(ev[-1]))
            else:
                passage_parts.append(str(ev))
        rows.append(
            {
                "id": f"fever-{idx}",
                "source_ds": "FEVER/gold_evidence",
                "passage": "\n".join(passage_parts),
                "question": "Is the claim supported by the evidence?",
                "answer": str(row.get("claim", "")),
                "label": "PASS" if label == "SUPPORTS" else "FAIL",
            }
        )
    return _limit_rows(rows, max_samples)


def load_transfer_rows(max_samples_per_dataset: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    rows.extend(_halueval_rows(max_samples_per_dataset))
    rows.extend(_ragtruth_rows(max_samples_per_dataset))
    rows.extend(_truthfulqa_rows(max_samples_per_dataset))
    rows.extend(_fever_rows(max_samples_per_dataset))
    return rows


def _capture_transfer_rows(cfg: CrossBenchmarkTransferConfig, rows: list[dict[str, Any]], logger: Any) -> pd.DataFrame:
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
    pass_token_id = _verdict_token_id(model_probe, "PASS", cfg.verdict_token_style)
    fail_token_id = _verdict_token_id(model_probe, "FAIL", cfg.verdict_token_style)
    prompts = [build_halubench_prompt(row, prompt_style=cfg.prompt_style) for row in rows]
    result_rows: list[dict[str, Any]] = []
    for start in range(0, len(rows), int(cfg.batch_size)):
        batch_rows = rows[start : start + int(cfg.batch_size)]
        batch_prompts = prompts[start : start + int(cfg.batch_size)]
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
                outputs = model_probe.model(**enc, output_hidden_states=True, use_cache=False, logits_to_keep=1)
            except TypeError:
                outputs = model_probe.model(**enc, output_hidden_states=True, use_cache=False)
            logits_row = outputs.logits[:, -1, :].detach().to(torch.float32)
            hidden = outputs.hidden_states[layer_index][:, -1, :].detach().to(torch.float32)
            base_pair = torch.stack([logits_row[:, pass_token_id], logits_row[:, fail_token_id]], dim=1)
            adapted_pair, delta_margin = adapter(hidden, base_pair)
        base_np = base_pair.detach().cpu().numpy().astype(np.float32)
        adapted_np = adapted_pair.detach().cpu().numpy().astype(np.float32)
        token_counts = enc["attention_mask"].sum(dim=1).detach().cpu().numpy().astype(np.int32)
        truncated = (token_counts >= int(cfg.max_input_tokens)).astype(np.int32)
        for idx, row in enumerate(batch_rows):
            base_pred = int(np.argmax(base_np[idx]))
            adapted_pred = int(np.argmax(adapted_np[idx]))
            result_rows.append(
                {
                    "id": str(row["id"]),
                    "source_ds": str(row["source_ds"]),
                    "label": str(row["label"]),
                    "base_prediction_index": base_pred,
                    "adapted_prediction_index": adapted_pred,
                    "base_prediction": "PASS" if base_pred == 0 else "FAIL",
                    "adapted_prediction": "PASS" if adapted_pred == 0 else "FAIL",
                    "base_margin_fail_minus_pass": float(base_np[idx, 1] - base_np[idx, 0]),
                    "adapted_margin_fail_minus_pass": float(adapted_np[idx, 1] - adapted_np[idx, 0]),
                    "base_prob_fail": float(_softmax_rows(base_np[idx : idx + 1])[0, 1]),
                    "adapted_prob_fail": float(_softmax_rows(adapted_np[idx : idx + 1])[0, 1]),
                    "delta_margin": float(delta_margin.detach().cpu().numpy().astype(np.float32)[idx]),
                    "token_count": int(token_counts[idx]),
                    "was_truncated": int(truncated[idx]),
                }
            )
        batch_num = (start // int(cfg.batch_size)) + 1
        if batch_num == 1 or batch_num % 50 == 0 or start + int(cfg.batch_size) >= len(rows):
            logger.info("Cross-benchmark transfer batch %d/%d", batch_num, int(np.ceil(len(rows) / int(cfg.batch_size))))
    return pd.DataFrame(result_rows)


def _summarize_transfer(frame: pd.DataFrame) -> dict[str, Any]:
    out: dict[str, Any] = {"overall": _summarize_frame(frame), "by_source": [], "baselines": []}
    for source in sorted(frame["source_ds"].astype(str).unique()):
        sub = frame[frame["source_ds"].astype(str) == source].copy()
        out["by_source"].append({"source_ds": source, **_summarize_frame(sub)})
    out["baselines"] = _baseline_rows(
        frame,
        ["base_margin_fail_minus_pass", "base_prob_fail", "adapted_margin_fail_minus_pass", "adapted_prob_fail"],
    )
    return out


def run_cross_benchmark_transfer_suite(cfg: CrossBenchmarkTransferConfig) -> dict[str, Any]:
    out_root = Path(cfg.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    logger = setup_logging(cfg.log_level, str(out_root))
    rows = load_transfer_rows(cfg.max_samples_per_dataset)
    logger.info("Loaded %d external transfer rows.", len(rows))
    frame = _capture_transfer_rows(cfg, rows, logger)
    frame.to_csv(out_root / "per_input_results.csv", index=False)
    summary = _summarize_transfer(frame)
    summary["config"] = asdict(cfg)
    _write_json(out_root / "summary.json", summary)
    result_md = [
        "# Cross-Benchmark Transfer Result",
        "",
        f"- Rows: {summary['overall']['n_total']}",
        f"- Base accuracy: {summary['overall']['base_accuracy']:.4f}",
        f"- Adapted accuracy: {summary['overall']['adapted_accuracy']:.4f}",
        f"- Accuracy delta: {summary['overall']['accuracy_delta']:.4f}",
        "",
        "This is zero-shot transfer evaluation for a HaluBench-trained readout adapter.",
    ]
    (out_root / "RESULT.md").write_text("\n".join(result_md), encoding="utf-8")
    return summary
