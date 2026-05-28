from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from .config import DataSplitConfig, load_config
from .data_sources import _load_hf_split
from .logging_utils import setup_logging
from .model_probe import ModelProbe
from .readout_lora import VerdictMarginLoRA


def _write_json(path: str | Path, payload: dict[str, Any]) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=True), encoding="utf-8")


def _load_adapter(summary_path: str | Path, state_path: str | Path, hidden_size: int, device: str):
    summary = json.loads(Path(summary_path).read_text(encoding="utf-8"))
    state = torch.load(state_path, map_location="cpu")
    rank = int(state["lora_a.weight"].shape[0])
    model = VerdictMarginLoRA(hidden_size=int(hidden_size), rank=int(rank), dropout_p=0.0)
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model, int(summary["config"]["layer_index"]), summary


def _load_samples(dataset: str, subset: str, split: str, max_samples: int, seed: int, logger):
    split_cfg = DataSplitConfig(
        dataset=str(dataset),
        subset=str(subset),
        split=str(split),
        max_samples=(1_000_000_000 if int(max_samples) <= 0 else int(max_samples)),
    )
    samples = _load_hf_split(split_name=str(split), split_cfg=split_cfg, seed=int(seed), logger=logger)
    if int(max_samples) > 0 and len(samples) > int(max_samples):
        samples = samples[: int(max_samples)]
    return samples


def _summarize_predictions(
    answer_index: np.ndarray,
    base_prediction_index: np.ndarray,
    adapted_prediction_index: np.ndarray,
) -> dict[str, Any]:
    answer_idx = np.asarray(answer_index, dtype=np.int32)
    base_idx = np.asarray(base_prediction_index, dtype=np.int32)
    adapted_idx = np.asarray(adapted_prediction_index, dtype=np.int32)
    changed = base_idx != adapted_idx
    gold_ab = np.isin(answer_idx, [0, 1])
    changed_to_ab = ~np.isin(base_idx, [0, 1]) & np.isin(adapted_idx, [0, 1])
    changed_from_ab = np.isin(base_idx, [0, 1]) & ~np.isin(adapted_idx, [0, 1])

    summary = {
        "overall": {
            "base_accuracy": float(np.mean(base_idx == answer_idx)),
            "adapted_accuracy": float(np.mean(adapted_idx == answer_idx)),
            "accuracy_delta": float(np.mean(adapted_idx == answer_idx) - np.mean(base_idx == answer_idx)),
            "changed_predictions": int(changed.sum()),
            "changed_fraction": float(changed.mean()),
        },
        "gold_ab_subset": {
            "n": int(gold_ab.sum()),
            "base_accuracy": float(np.mean(base_idx[gold_ab] == answer_idx[gold_ab])) if int(gold_ab.sum()) > 0 else None,
            "adapted_accuracy": float(np.mean(adapted_idx[gold_ab] == answer_idx[gold_ab])) if int(gold_ab.sum()) > 0 else None,
            "accuracy_delta": (
                float(np.mean(adapted_idx[gold_ab] == answer_idx[gold_ab]) - np.mean(base_idx[gold_ab] == answer_idx[gold_ab]))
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
    }
    return summary


def _evaluate_split(
    split_name: str,
    dataset_name: str,
    subset_name: str,
    samples: list[Any],
    model_probe: ModelProbe,
    adapter,
    layer_index: int,
    output_root: str | Path,
    logger,
) -> dict[str, Any]:
    out_root = Path(output_root)
    out_root.mkdir(parents=True, exist_ok=True)

    prompts = [str(sample.prompt) for sample in samples]
    batch_size = int(model_probe.config.model.batch_size)
    max_choices = max(len(sample.choices or []) for sample in samples)

    base_predictions: list[int] = []
    adapted_predictions: list[int] = []
    answer_index: list[int] = []
    num_choices_all: list[int] = []
    base_confidences: list[float] = []
    adapted_confidences: list[float] = []
    margin_deltas: list[float] = []
    sample_ids: list[str] = []

    letters = [chr(ord("A") + idx) for idx in range(max_choices)]
    option_token_ids = [int(model_probe._option_token_id(letter)) for letter in letters]

    for batch_start in range(0, len(prompts), batch_size):
        batch_prompts = prompts[batch_start : batch_start + batch_size]
        batch_samples = samples[batch_start : batch_start + batch_size]
        enc, outputs = model_probe.forward_base_model(batch_prompts, output_hidden_states=True)
        last_positions = (enc["attention_mask"].sum(dim=1) - 1).clamp(min=0)
        batch_indices = torch.arange(last_positions.shape[0], dtype=torch.long, device=last_positions.device)
        logits = outputs.logits.detach().to(torch.float32)
        hidden = outputs.hidden_states[layer_index][batch_indices, last_positions].detach().to(torch.float32)

        option_logits = torch.full((len(batch_samples), max_choices), -1e9, dtype=torch.float32, device=hidden.device)
        num_choices = []
        answers = []
        for row_idx, sample in enumerate(batch_samples):
            n_choices = len(sample.choices or [])
            ids = option_token_ids[:n_choices]
            option_logits[row_idx, :n_choices] = logits[batch_indices[row_idx], last_positions[row_idx], ids]
            num_choices.append(int(n_choices))
            answers.append(int(sample.answer_index))
            sample_ids.append(str(sample.sample_id))

        with torch.inference_mode():
            adapted_option_logits = option_logits.clone()
            if max_choices >= 2:
                adapted_pair, delta_margin = adapter(hidden, option_logits[:, :2])
                adapted_option_logits[:, :2] = adapted_pair
            else:
                delta_margin = torch.zeros((len(batch_samples),), dtype=torch.float32, device=hidden.device)

        base_probs = torch.softmax(option_logits, dim=1)
        adapted_probs = torch.softmax(adapted_option_logits, dim=1)
        base_pred = torch.argmax(option_logits, dim=1).detach().cpu().numpy().astype(np.int32)
        adapted_pred = torch.argmax(adapted_option_logits, dim=1).detach().cpu().numpy().astype(np.int32)
        base_conf = base_probs.max(dim=1).values.detach().cpu().numpy().astype(np.float32)
        adapted_conf = adapted_probs.max(dim=1).values.detach().cpu().numpy().astype(np.float32)
        delta_np = delta_margin.detach().cpu().numpy().astype(np.float32)

        base_predictions.extend(base_pred.tolist())
        adapted_predictions.extend(adapted_pred.tolist())
        answer_index.extend(answers)
        num_choices_all.extend(num_choices)
        base_confidences.extend(base_conf.tolist())
        adapted_confidences.extend(adapted_conf.tolist())
        margin_deltas.extend(delta_np.tolist())

        batch_num = (batch_start // batch_size) + 1
        if batch_num == 1 or batch_num % 50 == 0 or batch_start + batch_size >= len(prompts):
            logger.info("%s batch %d/%d", split_name, batch_num, int(np.ceil(len(prompts) / batch_size)))

    frame = pd.DataFrame(
        {
            "sample_id": sample_ids,
            "answer_index": np.asarray(answer_index, dtype=np.int32),
            "num_choices": np.asarray(num_choices_all, dtype=np.int32),
            "base_prediction_index_live": np.asarray(base_predictions, dtype=np.int32),
            "adapted_prediction_index_live": np.asarray(adapted_predictions, dtype=np.int32),
            "base_correct_live": (np.asarray(base_predictions, dtype=np.int32) == np.asarray(answer_index, dtype=np.int32)).astype(np.int32),
            "adapted_correct_live": (np.asarray(adapted_predictions, dtype=np.int32) == np.asarray(answer_index, dtype=np.int32)).astype(np.int32),
            "prediction_changed": (np.asarray(base_predictions, dtype=np.int32) != np.asarray(adapted_predictions, dtype=np.int32)).astype(np.int32),
            "base_confidence_live": np.asarray(base_confidences, dtype=np.float32),
            "adapted_confidence_live": np.asarray(adapted_confidences, dtype=np.float32),
            "adapted_delta_margin": np.asarray(margin_deltas, dtype=np.float32),
        }
    )
    frame.to_csv(out_root / f"{split_name}_per_input_results.csv", index=False)

    summary = _summarize_predictions(
        answer_index=frame["answer_index"].to_numpy(),
        base_prediction_index=frame["base_prediction_index_live"].to_numpy(),
        adapted_prediction_index=frame["adapted_prediction_index_live"].to_numpy(),
    )
    summary.update(
        {
            "dataset": str(dataset_name),
            "subset": str(subset_name),
            "split": str(split_name),
            "n_total": int(len(frame)),
            "option_count_stats": {
                "min": int(frame["num_choices"].min()),
                "max": int(frame["num_choices"].max()),
                "mean": float(frame["num_choices"].mean()),
            },
        }
    )
    return summary


def run_readout_lora_mc_evaluation(
    model_config_path: str | Path,
    adapter_summary_path: str | Path,
    adapter_state_path: str | Path,
    output_dir: str | Path,
    max_mmlu_test: int = 0,
    max_mmlu_pro_test: int = 0,
) -> dict[str, Any]:
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    logger = setup_logging("INFO", str(out_root))

    exp_cfg = load_config(model_config_path)
    probe = ModelProbe(config=exp_cfg, logger=logger, dry_run=False)
    adapter, layer_index, adapter_summary = _load_adapter(
        summary_path=adapter_summary_path,
        state_path=adapter_state_path,
        hidden_size=int(probe.hidden_size),
        device=probe.device,
    )

    mmlu_test = _load_samples("cais/mmlu", "all", "test", max_mmlu_test, int(exp_cfg.seed), logger)
    mmlu_pro_test = _load_samples("TIGER-Lab/MMLU-Pro", "default", "test", max_mmlu_pro_test, int(exp_cfg.seed) + 1, logger)

    mmlu_summary = _evaluate_split(
        split_name="mmlu_test",
        dataset_name="cais/mmlu",
        subset_name="all",
        samples=mmlu_test,
        model_probe=probe,
        adapter=adapter,
        layer_index=layer_index,
        output_root=out_root,
        logger=logger,
    )
    mmlu_pro_summary = _evaluate_split(
        split_name="mmlu_pro_test",
        dataset_name="TIGER-Lab/MMLU-Pro",
        subset_name="default",
        samples=mmlu_pro_test,
        model_probe=probe,
        adapter=adapter,
        layer_index=layer_index,
        output_root=out_root,
        logger=logger,
    )

    summary = {
        "model_config": str(model_config_path),
        "adapter_summary_path": str(adapter_summary_path),
        "adapter_state_path": str(adapter_state_path),
        "adapter_context": {
            "layer_index": int(layer_index),
            "target_subset": adapter_summary["config"].get("target_subset"),
            "target_prediction_source": adapter_summary["config"].get("target_prediction_source", "generated_verdict"),
        },
        "mmlu_test": mmlu_summary,
        "mmlu_pro_test": mmlu_pro_summary,
    }
    _write_json(out_root / "summary.json", summary)
    logger.info(
        "Readout-LoRA MC evaluation complete. MMLU base=%.4f adapted=%.4f | MMLU-Pro base=%.4f adapted=%.4f",
        float(mmlu_summary["overall"]["base_accuracy"]),
        float(mmlu_summary["overall"]["adapted_accuracy"]),
        float(mmlu_pro_summary["overall"]["base_accuracy"]),
        float(mmlu_pro_summary["overall"]["adapted_accuracy"]),
    )
    return summary
