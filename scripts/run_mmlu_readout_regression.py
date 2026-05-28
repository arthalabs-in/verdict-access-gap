from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from manifold_pipeline.config import load_config
from manifold_pipeline.logging_utils import setup_logging
from manifold_pipeline.model_probe import ModelProbe
from manifold_pipeline.readout_lora import VerdictMarginLoRA


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate MMLU-Pro regression for a readout-adapted verdict model.")
    parser.add_argument(
        "--model-config",
        type=str,
        default="configs/law_panel/qwen35_0p8b_base.yaml",
        help="Base model config to load.",
    )
    parser.add_argument(
        "--adapter-summary",
        type=str,
        default="outputs/readout_lora_qwen35_0p8b_base/summary.json",
        help="Summary JSON for the trained readout adapter.",
    )
    parser.add_argument(
        "--adapter-state",
        type=str,
        default="outputs/readout_lora_qwen35_0p8b_base/adapter_state.pt",
        help="Torch state dict for the trained readout adapter.",
    )
    parser.add_argument(
        "--source-output",
        type=str,
        default="outputs/clean_run_bs4",
        help="Completed run directory containing reasoning_hard prompts.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs/readout_lora_mmlu_regression_qwen35_0p8b_base",
        help="Directory to write summary and per-input metrics.",
    )
    return parser.parse_args()


def _load_adapter(summary_path: str | Path, state_path: str | Path, hidden_size: int, device: str):
    summary = json.loads(Path(summary_path).read_text(encoding="utf-8"))
    state = torch.load(state_path, map_location="cpu")
    rank = int(state["lora_a.weight"].shape[0])
    model = VerdictMarginLoRA(hidden_size=int(hidden_size), rank=int(rank), dropout_p=0.0)
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model, int(summary["config"]["layer_index"]), summary


def _write_json(path: str | Path, payload: dict) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=True), encoding="utf-8")


def _load_reasoning_manifest(source_output: str | Path) -> pd.DataFrame:
    manifest_path = Path(source_output) / "checkpoints" / "samples_manifest.jsonl"
    rows: list[dict] = []
    with manifest_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if str(row.get("source_split", "")) != "reasoning_hard":
                continue
            rows.append(
                {
                    "sample_id": str(row["sample_id"]),
                    "prompt": str(row["prompt"]),
                    "answer_index": int(row["answer_index"]),
                    "choices": row.get("choices", None),
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    args = parse_args()
    out_root = Path(args.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    logger = setup_logging("INFO", str(out_root))

    exp_cfg = load_config(args.model_config)
    probe = ModelProbe(config=exp_cfg, logger=logger, dry_run=False)
    adapter, layer_index, adapter_summary = _load_adapter(
        summary_path=args.adapter_summary,
        state_path=args.adapter_state,
        hidden_size=int(probe.hidden_size),
        device=probe.device,
    )

    reasoning = _load_reasoning_manifest(args.source_output).copy().reset_index(drop=True)
    if reasoning.empty:
        raise RuntimeError("No reasoning_hard prompts found in source output.")

    logger.info("Evaluating MMLU-Pro regression on %d reasoning_hard prompts", int(len(reasoning)))
    prompts = reasoning["prompt"].astype(str).tolist()
    batch_size = int(exp_cfg.model.batch_size)
    letters = [chr(ord("A") + idx) for idx in range(10)]
    option_token_ids = [int(probe._option_token_id(letter)) for letter in letters]
    a_token_id = option_token_ids[0]
    b_token_id = option_token_ids[1]

    base_predictions: list[int] = []
    adapted_predictions: list[int] = []
    base_confidences: list[float] = []
    adapted_confidences: list[float] = []
    changed_flags: list[int] = []
    adapted_margin_deltas: list[float] = []

    for batch_start in range(0, len(prompts), batch_size):
        batch_prompts = prompts[batch_start : batch_start + batch_size]
        enc, outputs = probe.forward_base_model(batch_prompts, output_hidden_states=True)
        last_positions = (enc["attention_mask"].sum(dim=1) - 1).clamp(min=0)
        batch_indices = torch.arange(last_positions.shape[0], dtype=torch.long, device=last_positions.device)
        logits = outputs.logits.detach().to(torch.float32)
        option_logits = torch.stack(
            [logits[batch_indices, last_positions, token_id] for token_id in option_token_ids],
            dim=1,
        )
        base_probs = torch.softmax(option_logits, dim=1)
        hidden = outputs.hidden_states[layer_index][batch_indices, last_positions].detach().to(torch.float32)
        pair_logits = option_logits[:, :2]
        with torch.inference_mode():
            adapted_pair, delta_margin = adapter(hidden, pair_logits)
        adapted_option_logits = option_logits.clone()
        adapted_option_logits[:, :2] = adapted_pair
        adapted_probs = torch.softmax(adapted_option_logits, dim=1)

        base_pred = torch.argmax(option_logits, dim=1).detach().cpu().numpy().astype(np.int32)
        adapted_pred = torch.argmax(adapted_option_logits, dim=1).detach().cpu().numpy().astype(np.int32)
        base_conf = base_probs.max(dim=1).values.detach().cpu().numpy().astype(np.float32)
        adapted_conf = adapted_probs.max(dim=1).values.detach().cpu().numpy().astype(np.float32)
        delta_np = delta_margin.detach().cpu().numpy().astype(np.float32)

        base_predictions.extend(base_pred.tolist())
        adapted_predictions.extend(adapted_pred.tolist())
        base_confidences.extend(base_conf.tolist())
        adapted_confidences.extend(adapted_conf.tolist())
        changed_flags.extend((base_pred != adapted_pred).astype(np.int32).tolist())
        adapted_margin_deltas.extend(delta_np.tolist())

        batch_num = (batch_start // batch_size) + 1
        if batch_num == 1 or batch_num % 50 == 0 or batch_start + batch_size >= len(prompts):
            logger.info("MMLU regression batch %d/%d", batch_num, int(np.ceil(len(prompts) / batch_size)))

    reasoning["base_prediction_index_live"] = np.asarray(base_predictions, dtype=np.int32)
    reasoning["adapted_prediction_index_live"] = np.asarray(adapted_predictions, dtype=np.int32)
    reasoning["base_confidence_live"] = np.asarray(base_confidences, dtype=np.float32)
    reasoning["adapted_confidence_live"] = np.asarray(adapted_confidences, dtype=np.float32)
    reasoning["prediction_changed"] = np.asarray(changed_flags, dtype=np.int32)
    reasoning["adapted_delta_margin"] = np.asarray(adapted_margin_deltas, dtype=np.float32)
    reasoning["base_correct_live"] = (reasoning["base_prediction_index_live"].astype(int) == reasoning["answer_index"].astype(int)).astype(int)
    reasoning["adapted_correct_live"] = (reasoning["adapted_prediction_index_live"].astype(int) == reasoning["answer_index"].astype(int)).astype(int)

    answer_idx = reasoning["answer_index"].astype(int).to_numpy()
    base_idx = reasoning["base_prediction_index_live"].astype(int).to_numpy()
    adapted_idx = reasoning["adapted_prediction_index_live"].astype(int).to_numpy()

    gold_ab = np.isin(answer_idx, [0, 1])
    changed = reasoning["prediction_changed"].astype(bool).to_numpy()
    changed_to_ab = ~np.isin(base_idx, [0, 1]) & np.isin(adapted_idx, [0, 1])
    changed_from_ab = np.isin(base_idx, [0, 1]) & ~np.isin(adapted_idx, [0, 1])

    summary = {
        "model_config": str(args.model_config),
        "adapter_summary_path": str(args.adapter_summary),
        "adapter_state_path": str(args.adapter_state),
        "source_output": str(args.source_output),
        "n_total": int(len(reasoning)),
        "overall": {
            "base_accuracy": float(reasoning["base_correct_live"].mean()),
            "adapted_accuracy": float(reasoning["adapted_correct_live"].mean()),
            "accuracy_delta": float(reasoning["adapted_correct_live"].mean() - reasoning["base_correct_live"].mean()),
            "changed_predictions": int(changed.sum()),
            "changed_fraction": float(changed.mean()),
        },
        "gold_ab_subset": {
            "n": int(gold_ab.sum()),
            "base_accuracy": float(reasoning.loc[gold_ab, "base_correct_live"].mean()) if int(gold_ab.sum()) > 0 else None,
            "adapted_accuracy": float(reasoning.loc[gold_ab, "adapted_correct_live"].mean()) if int(gold_ab.sum()) > 0 else None,
            "accuracy_delta": (
                float(reasoning.loc[gold_ab, "adapted_correct_live"].mean() - reasoning.loc[gold_ab, "base_correct_live"].mean())
                if int(gold_ab.sum()) > 0
                else None
            ),
        },
        "choice_drift": {
            "changed_to_ab": int(changed_to_ab.sum()),
            "changed_from_ab": int(changed_from_ab.sum()),
            "base_ab_predictions": int(np.isin(base_idx, [0, 1]).sum()),
            "adapted_ab_predictions": int(np.isin(adapted_idx, [0, 1]).sum()),
        },
        "adapter_context": {
            "layer_index": int(layer_index),
            "target_subset": adapter_summary["config"].get("target_subset"),
            "target_prediction_source": adapter_summary["config"].get("target_prediction_source", "generated_verdict"),
        },
    }

    reasoning[
        [
            "sample_id",
            "answer_index",
            "base_prediction_index_live",
            "adapted_prediction_index_live",
            "base_correct_live",
            "adapted_correct_live",
            "prediction_changed",
            "base_confidence_live",
            "adapted_confidence_live",
            "adapted_delta_margin",
        ]
    ].to_csv(out_root / "per_input_results.csv", index=False)
    _write_json(out_root / "summary.json", summary)
    logger.info(
        "MMLU regression complete. base_acc=%.4f adapted_acc=%.4f delta=%.4f changed=%.4f",
        float(summary["overall"]["base_accuracy"]),
        float(summary["overall"]["adapted_accuracy"]),
        float(summary["overall"]["accuracy_delta"]),
        float(summary["overall"]["changed_fraction"]),
    )


if __name__ == "__main__":
    main()
