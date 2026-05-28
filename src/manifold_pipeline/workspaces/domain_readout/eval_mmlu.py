from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from ...config import load_config
from ...logging_utils import setup_logging
from ...model_probe import ModelProbe
from ...readout_lora_mc_eval import _load_samples, _summarize_predictions
from .config import load_domain_readout_config
from .modeling import FrozenCorrectnessProbe, GatedReadoutLoRA, gate_from_risk


def _write_json(path: str | Path, payload: dict[str, Any]) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=True), encoding="utf-8")


def _adapter_metadata_from_bundle(bundle: dict[str, Any]) -> dict[str, Any]:
    state = bundle["state_dict"]
    return {
        "rank": int(state["lora_a.weight"].shape[0]),
        "selected_layer": int(bundle["selected_layer"]),
        "risk_threshold": float(bundle["risk_threshold"]),
        "gate_scale": float(bundle["gate_scale"]),
    }


def _load_domain_adapter(path: str | Path, hidden_size: int, vocab_size: int, device: str):
    bundle = torch.load(path, map_location="cpu")
    meta = _adapter_metadata_from_bundle(bundle)
    model = GatedReadoutLoRA(
        hidden_size=int(hidden_size),
        vocab_size=int(vocab_size),
        rank=int(meta["rank"]),
        dropout_p=0.0,
    )
    model.load_state_dict(bundle["state_dict"])
    model.to(device)
    model.eval()
    return model, meta


def _evaluate_split(
    split_name: str,
    dataset_name: str,
    subset_name: str,
    samples: list[Any],
    model_probe: ModelProbe,
    adapter: GatedReadoutLoRA,
    probe: FrozenCorrectnessProbe,
    adapter_meta: dict[str, Any],
    output_root: str | Path,
    logger,
) -> dict[str, Any]:
    out_root = Path(output_root)
    out_root.mkdir(parents=True, exist_ok=True)

    prompts = [str(sample.prompt) for sample in samples]
    batch_size = int(model_probe.config.model.batch_size)
    max_choices = max(len(sample.choices or []) for sample in samples)
    letters = [chr(ord("A") + idx) for idx in range(max_choices)]
    option_token_ids = [int(model_probe._option_token_id(letter)) for letter in letters]

    base_predictions: list[int] = []
    adapted_predictions: list[int] = []
    answer_index: list[int] = []
    num_choices_all: list[int] = []
    base_confidences: list[float] = []
    adapted_confidences: list[float] = []
    mean_risk_all: list[float] = []
    gate_all: list[float] = []
    delta_norm_all: list[float] = []
    sample_ids: list[str] = []

    for batch_start in range(0, len(prompts), batch_size):
        batch_prompts = prompts[batch_start : batch_start + batch_size]
        batch_samples = samples[batch_start : batch_start + batch_size]
        enc, outputs = model_probe.forward_base_model(batch_prompts, output_hidden_states=True)
        last_positions = (enc["attention_mask"].sum(dim=1) - 1).clamp(min=0)
        batch_indices = torch.arange(last_positions.shape[0], dtype=torch.long, device=last_positions.device)
        logits_row = outputs.logits[batch_indices, last_positions].detach().to(torch.float32)
        hidden = outputs.hidden_states[int(adapter_meta["selected_layer"])][batch_indices, last_positions].detach().to(torch.float32)

        with torch.inference_mode():
            _, risk_prob = probe.score_torch(hidden)
            gate = gate_from_risk(risk_prob, threshold=float(adapter_meta["risk_threshold"]), scale=float(adapter_meta["gate_scale"]))
            adapted_logits_row, delta = adapter(hidden, logits_row, gate)

        option_logits = torch.full((len(batch_samples), max_choices), -1e9, dtype=torch.float32, device=hidden.device)
        adapted_option_logits = torch.full((len(batch_samples), max_choices), -1e9, dtype=torch.float32, device=hidden.device)
        num_choices = []
        answers = []
        for row_idx, sample in enumerate(batch_samples):
            n_choices = len(sample.choices or [])
            ids = option_token_ids[:n_choices]
            option_logits[row_idx, :n_choices] = logits_row[row_idx, ids]
            adapted_option_logits[row_idx, :n_choices] = adapted_logits_row[row_idx, ids]
            num_choices.append(int(n_choices))
            answers.append(int(sample.answer_index))
            sample_ids.append(str(sample.sample_id))

        base_probs = torch.softmax(option_logits, dim=1)
        adapted_probs = torch.softmax(adapted_option_logits, dim=1)
        base_pred = torch.argmax(option_logits, dim=1).detach().cpu().numpy().astype(np.int32)
        adapted_pred = torch.argmax(adapted_option_logits, dim=1).detach().cpu().numpy().astype(np.int32)
        base_conf = base_probs.max(dim=1).values.detach().cpu().numpy().astype(np.float32)
        adapted_conf = adapted_probs.max(dim=1).values.detach().cpu().numpy().astype(np.float32)
        risk_np = risk_prob.detach().cpu().numpy().astype(np.float32)
        gate_np = gate.detach().cpu().numpy().astype(np.float32)
        delta_norm_np = delta.detach().to(torch.float32).pow(2).mean(dim=1).cpu().numpy().astype(np.float32)

        base_predictions.extend(base_pred.tolist())
        adapted_predictions.extend(adapted_pred.tolist())
        answer_index.extend(answers)
        num_choices_all.extend(num_choices)
        base_confidences.extend(base_conf.tolist())
        adapted_confidences.extend(adapted_conf.tolist())
        mean_risk_all.extend(risk_np.tolist())
        gate_all.extend(gate_np.tolist())
        delta_norm_all.extend(delta_norm_np.tolist())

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
            "risk_prob": np.asarray(mean_risk_all, dtype=np.float32),
            "gate_value": np.asarray(gate_all, dtype=np.float32),
            "delta_norm": np.asarray(delta_norm_all, dtype=np.float32),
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
            "adapter_stats": {
                "mean_risk_prob": float(frame["risk_prob"].mean()),
                "mean_gate_value": float(frame["gate_value"].mean()),
                "mean_delta_norm": float(frame["delta_norm"].mean()),
            },
        }
    )
    return summary


def run_domain_readout_mmlu_eval(
    workspace_config_path: str | Path,
    adapter_name: str,
    output_dir: str | Path,
    max_mmlu_test: int = 0,
    max_mmlu_pro_test: int = -1,
) -> dict[str, Any]:
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    logger = setup_logging("INFO", str(out_root))

    workspace_cfg = load_domain_readout_config(workspace_config_path)
    exp_cfg = load_config(workspace_cfg.model_config)
    model_probe = ModelProbe(config=exp_cfg, logger=logger, dry_run=False)
    probe = FrozenCorrectnessProbe.load(workspace_cfg.probe_state_path)

    adapter_state_path = Path(workspace_cfg.output_dir) / str(adapter_name) / "adapter_state.pt"
    adapter, adapter_meta = _load_domain_adapter(
        path=adapter_state_path,
        hidden_size=int(model_probe.hidden_size),
        vocab_size=int(model_probe.model.config.vocab_size),
        device=model_probe.device,
    )

    mmlu_test = _load_samples("cais/mmlu", "all", "test", max_mmlu_test, int(exp_cfg.seed), logger)
    mmlu_summary = _evaluate_split(
        split_name="mmlu_test",
        dataset_name="cais/mmlu",
        subset_name="all",
        samples=mmlu_test,
        model_probe=model_probe,
        adapter=adapter,
        probe=probe,
        adapter_meta=adapter_meta,
        output_root=out_root,
        logger=logger,
    )

    summary = {
        "workspace_config_path": str(workspace_config_path),
        "adapter_name": str(adapter_name),
        "adapter_state_path": str(adapter_state_path),
        "adapter_context": dict(adapter_meta),
        "mmlu_test": mmlu_summary,
    }
    if int(max_mmlu_pro_test) >= 0:
        mmlu_pro_test = _load_samples("TIGER-Lab/MMLU-Pro", "default", "test", max_mmlu_pro_test, int(exp_cfg.seed) + 1, logger)
        summary["mmlu_pro_test"] = _evaluate_split(
            split_name="mmlu_pro_test",
            dataset_name="TIGER-Lab/MMLU-Pro",
            subset_name="default",
            samples=mmlu_pro_test,
            model_probe=model_probe,
            adapter=adapter,
            probe=probe,
            adapter_meta=adapter_meta,
            output_root=out_root,
            logger=logger,
        )

    _write_json(out_root / "summary.json", summary)
    logger.info(
        "Domain-readout MMLU evaluation complete for %s. MMLU base=%.4f adapted=%.4f",
        adapter_name,
        float(summary["mmlu_test"]["overall"]["base_accuracy"]),
        float(summary["mmlu_test"]["overall"]["adapted_accuracy"]),
    )
    return summary
