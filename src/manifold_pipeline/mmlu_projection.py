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
import yaml

from .config import load_config
from .correctness_access import (
    _capture_split,
    _load_samples,
    load_correctness_access_config,
    run_correctness_access_benchmark,
)
from .logging_utils import setup_logging
from .model_probe import ModelProbe
from .readout_lora_mc_eval import _summarize_predictions


@dataclass
class MMLUProjectionConfig:
    experiment_name: str
    model_config: str
    correctness_config: str
    probe_summary_path: str
    output_dir: str
    seed: int = 20260420
    max_mmlu_train: int = 12000
    max_mmlu_validation: int = 1531
    max_mmlu_test: int = 4000
    max_mmlu_pro_validation: int = 4000
    max_mmlu_pro_test: int = 4000
    mmlu_pro_train_fraction: float = 0.8
    rank: int = 8
    train_steps: int = 1500
    batch_size: int = 128
    learning_rate: float = 0.01
    weight_decay: float = 0.0001
    stability_weight: float = 0.001
    hidden_dropout: float = 0.0
    eval_every: int = 25
    log_level: str = "INFO"


def load_mmlu_projection_config(path: str | Path) -> MMLUProjectionConfig:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return MMLUProjectionConfig(
        experiment_name=str(raw["experiment_name"]),
        model_config=str(raw["model_config"]),
        correctness_config=str(raw["correctness_config"]),
        probe_summary_path=str(raw["probe_summary_path"]),
        output_dir=str(raw["output_dir"]),
        seed=int(raw.get("seed", 20260420)),
        max_mmlu_train=int(raw.get("max_mmlu_train", 12000)),
        max_mmlu_validation=int(raw.get("max_mmlu_validation", 1531)),
        max_mmlu_test=int(raw.get("max_mmlu_test", 4000)),
        max_mmlu_pro_validation=int(raw.get("max_mmlu_pro_validation", 4000)),
        max_mmlu_pro_test=int(raw.get("max_mmlu_pro_test", 4000)),
        mmlu_pro_train_fraction=float(raw.get("mmlu_pro_train_fraction", 0.8)),
        rank=int(raw.get("rank", 8)),
        train_steps=int(raw.get("train_steps", 1500)),
        batch_size=int(raw.get("batch_size", 128)),
        learning_rate=float(raw.get("learning_rate", 0.01)),
        weight_decay=float(raw.get("weight_decay", 0.0001)),
        stability_weight=float(raw.get("stability_weight", 0.001)),
        hidden_dropout=float(raw.get("hidden_dropout", 0.0)),
        eval_every=int(raw.get("eval_every", 25)),
        log_level=str(raw.get("log_level", "INFO")),
    )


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


class MultiChoiceReadoutLoRA(torch.nn.Module):
    def __init__(self, hidden_size: int, rank: int, num_choices: int, dropout_p: float):
        super().__init__()
        self.dropout = torch.nn.Dropout(float(dropout_p))
        self.lora_a = torch.nn.Linear(int(hidden_size), int(rank), bias=False)
        self.lora_b = torch.nn.Linear(int(rank), int(num_choices), bias=False)
        torch.nn.init.normal_(self.lora_a.weight, mean=0.0, std=0.02)
        torch.nn.init.zeros_(self.lora_b.weight)

    def forward(self, hidden: torch.Tensor, base_logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.dropout(hidden)
        delta = self.lora_b(self.lora_a(features))
        adapted = base_logits + delta
        return adapted, delta


def _ensure_probe_summary(config: MMLUProjectionConfig, logger) -> dict[str, Any]:
    summary_path = Path(config.probe_summary_path)
    if summary_path.exists():
        logger.info("Reusing existing probe-only summary at %s", summary_path)
        return json.loads(summary_path.read_text(encoding="utf-8"))

    logger.info("Probe-only summary missing; running correctness-access benchmark first.")
    probe_cfg = load_correctness_access_config(config.correctness_config)
    probe_cfg.max_mmlu_train = int(config.max_mmlu_train)
    probe_cfg.max_mmlu_validation = int(config.max_mmlu_validation)
    probe_cfg.max_mmlu_test = int(config.max_mmlu_test)
    return run_correctness_access_benchmark(probe_cfg)


def _evaluate_predictions(answer_index: np.ndarray, base_prediction_index: np.ndarray, adapted_prediction_index: np.ndarray) -> dict[str, Any]:
    return _summarize_predictions(
        answer_index=np.asarray(answer_index, dtype=np.int32),
        base_prediction_index=np.asarray(base_prediction_index, dtype=np.int32),
        adapted_prediction_index=np.asarray(adapted_prediction_index, dtype=np.int32),
    )


def _split_train_selection_indices(y: np.ndarray, train_fraction: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    labels = np.asarray(y, dtype=np.int32)
    rng = np.random.default_rng(int(seed))
    train_parts: list[np.ndarray] = []
    selection_parts: list[np.ndarray] = []
    frac = float(np.clip(train_fraction, 0.5, 0.95))

    for cls in sorted(np.unique(labels).tolist()):
        cls_idx = np.flatnonzero(labels == int(cls))
        rng.shuffle(cls_idx)
        n_train = int(round(len(cls_idx) * frac))
        n_train = max(1, min(len(cls_idx) - 1, n_train)) if len(cls_idx) > 1 else len(cls_idx)
        train_parts.append(np.sort(cls_idx[:n_train]))
        selection_parts.append(np.sort(cls_idx[n_train:]))

    train_idx = np.sort(np.concatenate(train_parts, axis=0).astype(np.int32))
    selection_idx = np.sort(np.concatenate(selection_parts, axis=0).astype(np.int32))
    return train_idx, selection_idx


def _subset_capture(capture: dict[str, Any], indices: np.ndarray) -> dict[str, Any]:
    idx = np.asarray(indices, dtype=np.int32)
    frame = capture["frame"].iloc[idx].reset_index(drop=True)
    return {
        "frame": frame,
        "hidden": capture["hidden"][idx].copy(),
        "option_logits": capture["option_logits"][idx].copy(),
        "answer_index": capture["answer_index"][idx].copy(),
        "num_choices": capture["num_choices"][idx].copy(),
    }


def _train_multichoice_adapter(
    train_capture: dict[str, Any],
    selection_capture: dict[str, Any],
    test_capture: dict[str, Any],
    model_probe: ModelProbe,
    config: MMLUProjectionConfig,
    selected_layer: int,
    output_root: str | Path,
    dataset_name: str,
    subset_name: str,
    split_name: str,
) -> dict[str, Any]:
    hidden_train = train_capture["hidden"][:, 0, :].astype(np.float32)
    hidden_sel = selection_capture["hidden"][:, 0, :].astype(np.float32)
    hidden_test = test_capture["hidden"][:, 0, :].astype(np.float32)

    logits_train = train_capture["option_logits"].astype(np.float32)
    logits_sel = selection_capture["option_logits"].astype(np.float32)
    logits_test = test_capture["option_logits"].astype(np.float32)

    y_train = train_capture["frame"]["answer_index"].astype(int).to_numpy()
    y_sel = selection_capture["frame"]["answer_index"].astype(int).to_numpy()
    y_test = test_capture["frame"]["answer_index"].astype(int).to_numpy()

    device = model_probe.device
    model = MultiChoiceReadoutLoRA(
        hidden_size=hidden_train.shape[1],
        rank=int(config.rank),
        num_choices=int(logits_train.shape[1]),
        dropout_p=float(config.hidden_dropout),
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config.learning_rate),
        weight_decay=float(config.weight_decay),
    )

    hidden_train_tensor = torch.from_numpy(hidden_train).to(device=device, dtype=torch.float32)
    logits_train_tensor = torch.from_numpy(logits_train).to(device=device, dtype=torch.float32)
    labels_train_tensor = torch.from_numpy(y_train).to(device=device, dtype=torch.long)
    hidden_sel_tensor = torch.from_numpy(hidden_sel).to(device=device, dtype=torch.float32)
    logits_sel_tensor = torch.from_numpy(logits_sel).to(device=device, dtype=torch.float32)
    hidden_test_tensor = torch.from_numpy(hidden_test).to(device=device, dtype=torch.float32)
    logits_test_tensor = torch.from_numpy(logits_test).to(device=device, dtype=torch.float32)

    num_classes = int(logits_train.shape[1])
    class_counts = np.bincount(y_train.astype(np.int32), minlength=num_classes).astype(np.float64)
    class_weights = np.ones(num_classes, dtype=np.float32)
    valid = class_counts > 0
    if np.all(valid):
        class_weights = (class_counts.sum() / np.maximum(len(class_counts) * class_counts, 1.0)).astype(np.float32)
    weight_tensor = torch.from_numpy(class_weights).to(device=device, dtype=torch.float32)

    replacement = hidden_train.shape[0] < int(config.batch_size)
    best_state: dict[str, torch.Tensor] | None = None
    best_payload: dict[str, Any] | None = None
    history: list[dict[str, Any]] = []

    for step in range(1, int(config.train_steps) + 1):
        batch_idx = np.random.choice(hidden_train.shape[0], size=min(int(config.batch_size), hidden_train.shape[0]), replace=replacement)
        batch_hidden = hidden_train_tensor[batch_idx]
        batch_logits = logits_train_tensor[batch_idx]
        batch_labels = labels_train_tensor[batch_idx]

        optimizer.zero_grad(set_to_none=True)
        adapted_logits_batch, _ = model(batch_hidden, batch_logits)
        ce_loss = F.cross_entropy(adapted_logits_batch, batch_labels, weight=weight_tensor)

        _, train_delta = model(hidden_train_tensor, logits_train_tensor)
        stability_loss = train_delta.pow(2).mean()
        loss = ce_loss + (float(config.stability_weight) * stability_loss)
        loss.backward()
        optimizer.step()

        if step == 1 or step % int(config.eval_every) == 0 or step == int(config.train_steps):
            with torch.no_grad():
                adapted_sel_logits, _ = model(hidden_sel_tensor, logits_sel_tensor)
                adapted_sel_np = adapted_sel_logits.detach().cpu().numpy().astype(np.float32)
            base_sel_pred = np.argmax(logits_sel, axis=1).astype(np.int32)
            adapted_sel_pred = np.argmax(adapted_sel_np, axis=1).astype(np.int32)
            base_sel_acc = float(np.mean(base_sel_pred == y_sel))
            adapted_sel_acc = float(np.mean(adapted_sel_pred == y_sel))
            payload = {
                "step": int(step),
                "loss": float(loss.detach().cpu().item()),
                "ce_loss": float(ce_loss.detach().cpu().item()),
                "stability_loss": float(stability_loss.detach().cpu().item()),
                "base_selection_accuracy": base_sel_acc,
                "adapted_selection_accuracy": adapted_sel_acc,
                "selection_accuracy_delta": float(adapted_sel_acc - base_sel_acc),
            }
            history.append(payload)
            if best_payload is None or payload["adapted_selection_accuracy"] > best_payload["adapted_selection_accuracy"]:
                best_payload = payload
                best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}

    if best_state is None or best_payload is None:
        raise RuntimeError("Adapter training did not produce a selectable checkpoint.")

    model.load_state_dict(best_state)
    model.eval()

    with torch.no_grad():
        adapted_test_logits, adapted_test_delta = model(hidden_test_tensor, logits_test_tensor)
        adapted_test_np = adapted_test_logits.detach().cpu().numpy().astype(np.float32)
        adapted_delta_np = adapted_test_delta.detach().cpu().numpy().astype(np.float32)

    base_test_pred = np.argmax(logits_test, axis=1).astype(np.int32)
    adapted_test_pred = np.argmax(adapted_test_np, axis=1).astype(np.int32)

    test_frame = pd.DataFrame(
        {
            "sample_id": test_capture["frame"]["sample_id"].astype(str).to_numpy(),
            "answer_index": y_test.astype(np.int32),
            "base_prediction_index_live": base_test_pred.astype(np.int32),
            "adapted_prediction_index_live": adapted_test_pred.astype(np.int32),
            "base_correct_live": (base_test_pred == y_test).astype(np.int32),
            "adapted_correct_live": (adapted_test_pred == y_test).astype(np.int32),
            "prediction_changed": (base_test_pred != adapted_test_pred).astype(np.int32),
        }
    )
    for option_idx in range(adapted_delta_np.shape[1]):
        test_frame[f"adapted_delta_{chr(ord('a') + option_idx)}"] = adapted_delta_np[:, option_idx].astype(np.float32)

    adapter_root = Path(output_root)
    adapter_root.mkdir(parents=True, exist_ok=True)
    test_frame.to_csv(adapter_root / f"{split_name}_per_input.csv", index=False)
    pd.DataFrame(history).to_csv(adapter_root / "training_history.csv", index=False)
    torch.save(best_state, adapter_root / "adapter_state.pt")

    summary = _evaluate_predictions(y_test, base_test_pred, adapted_test_pred)
    summary.update(
        {
            "selected_layer": int(selected_layer),
            "best_selection": dict(best_payload),
            "dataset": str(dataset_name),
            "subset": str(subset_name),
            "split": str(split_name),
            "n_total": int(len(test_frame)),
        }
    )
    _write_json(adapter_root / "summary.json", summary)
    return summary


def run_mmlu_projection_suite(config: MMLUProjectionConfig) -> dict[str, Any]:
    out_root = Path(config.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    logger = setup_logging(config.log_level, str(out_root))
    _set_seed(int(config.seed))
    logger.info("Starting MMLU projection suite: %s", config.experiment_name)

    probe_summary = _ensure_probe_summary(config, logger)
    selected_layer = int(probe_summary["selected_layer"])
    logger.info("Using probe-selected layer %d for the 4-way readout adapter.", selected_layer)

    exp_cfg = load_config(config.model_config)
    model_probe = ModelProbe(config=exp_cfg, logger=logger, dry_run=False)

    train_samples = _load_samples("cais/mmlu", "all", "auxiliary_train", int(config.max_mmlu_train), int(config.seed), logger)
    val_samples = _load_samples("cais/mmlu", "all", "validation", int(config.max_mmlu_validation), int(config.seed) + 1, logger)
    test_samples = _load_samples("cais/mmlu", "all", "test", int(config.max_mmlu_test), int(config.seed) + 2, logger)
    mmlu_pro_val_samples = _load_samples("TIGER-Lab/MMLU-Pro", "default", "validation", int(config.max_mmlu_pro_validation), int(config.seed) + 3, logger)
    mmlu_pro_test_samples = _load_samples("TIGER-Lab/MMLU-Pro", "default", "test", int(config.max_mmlu_pro_test), int(config.seed) + 4, logger)

    capture_root = out_root / "captures"
    train_capture = _capture_split(model_probe, train_samples, [selected_layer], "mmlu_train", capture_root, logger)
    val_capture = _capture_split(model_probe, val_samples, [selected_layer], "mmlu_validation", capture_root, logger)
    test_capture = _capture_split(model_probe, test_samples, [selected_layer], "mmlu_test", capture_root, logger)
    mmlu_pro_val_capture_full = _capture_split(model_probe, mmlu_pro_val_samples, [selected_layer], "mmlu_pro_validation", capture_root, logger)
    mmlu_pro_test_capture = _capture_split(model_probe, mmlu_pro_test_samples, [selected_layer], "mmlu_pro_test", capture_root, logger)

    adapter_summary = _train_multichoice_adapter(
        train_capture=train_capture,
        selection_capture=val_capture,
        test_capture=test_capture,
        model_probe=model_probe,
        config=config,
        selected_layer=selected_layer,
        output_root=out_root / "readout_adapter",
        dataset_name="cais/mmlu",
        subset_name="all",
        split_name="mmlu_test",
    )

    pro_val_labels = mmlu_pro_val_capture_full["frame"]["answer_index"].astype(int).to_numpy()
    pro_train_idx, pro_selection_idx = _split_train_selection_indices(
        pro_val_labels,
        train_fraction=float(config.mmlu_pro_train_fraction),
        seed=int(config.seed),
    )
    mmlu_pro_train_capture = _subset_capture(mmlu_pro_val_capture_full, pro_train_idx)
    mmlu_pro_selection_capture = _subset_capture(mmlu_pro_val_capture_full, pro_selection_idx)
    mmlu_pro_adapter_summary = _train_multichoice_adapter(
        train_capture=mmlu_pro_train_capture,
        selection_capture=mmlu_pro_selection_capture,
        test_capture=mmlu_pro_test_capture,
        model_probe=model_probe,
        config=config,
        selected_layer=selected_layer,
        output_root=out_root / "readout_adapter_mmlu_pro",
        dataset_name="TIGER-Lab/MMLU-Pro",
        subset_name="default",
        split_name="mmlu_pro_test",
    )

    top_summary = {
        "config": asdict(config),
        "probe_only": {
            "summary_path": str(Path(config.probe_summary_path)),
            "selected_layer": int(probe_summary["selected_layer"]),
            "mmlu_validation": probe_summary.get("validation", {}),
            "mmlu_test": probe_summary.get("mmlu_confirmatory", {}),
            "mmlu_pro_test": probe_summary.get("mmlu_pro_transfer", {}),
        },
        "readout_adapter": adapter_summary,
        "readout_adapter_mmlu_pro": mmlu_pro_adapter_summary,
    }
    _write_json(out_root / "summary.json", top_summary)
    logger.info(
        "MMLU projection suite complete. probe_mmlu=%.4f adapter_mmlu=%.4f->%.4f adapter_mmlu_pro=%.4f->%.4f",
        float(probe_summary["mmlu_confirmatory"]["metrics"]["probe"]["auprc"]),
        float(adapter_summary["overall"]["base_accuracy"]),
        float(adapter_summary["overall"]["adapted_accuracy"]),
        float(mmlu_pro_adapter_summary["overall"]["base_accuracy"]),
        float(mmlu_pro_adapter_summary["overall"]["adapted_accuracy"]),
    )
    return top_summary
