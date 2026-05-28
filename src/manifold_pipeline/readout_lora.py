from __future__ import annotations

import json
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml
from sklearn.metrics import average_precision_score, roc_auc_score

from .evidence_readout import PromptRefForwardCache, load_completed_run_inputs
from .logging_utils import setup_logging
from .verdict_access_law import build_shared_split_manifest


@dataclass
class ReadoutLoraConfig:
    experiment_name: str
    source_output: str
    prompt_cache_path: str
    output_dir: str
    seed: int = 20260419
    layer_index: int = -1
    max_samples: int = 0
    target_subset: str = "predicted_pass_only"
    target_prediction_source: str = "generated_verdict"
    rank: int = 8
    train_steps: int = 1000
    batch_size: int = 128
    learning_rate: float = 0.01
    weight_decay: float = 0.0001
    stability_weight: float = 0.001
    hidden_dropout: float = 0.0
    eval_every: int = 25
    log_level: str = "INFO"


def _write_json(path: str | Path, payload: dict[str, Any]) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=True), encoding="utf-8")


def load_readout_lora_config(path: str | Path) -> ReadoutLoraConfig:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return ReadoutLoraConfig(
        experiment_name=str(raw["experiment_name"]),
        source_output=str(raw["source_output"]),
        prompt_cache_path=str(raw["prompt_cache_path"]),
        output_dir=str(raw["output_dir"]),
        seed=int(raw.get("seed", 20260419)),
        layer_index=int(raw.get("layer_index", -1)),
        max_samples=int(raw.get("max_samples", 0)),
        target_subset=str(raw.get("target_subset", "predicted_pass_only")),
        target_prediction_source=str(raw.get("target_prediction_source", "generated_verdict")),
        rank=int(raw.get("rank", 8)),
        train_steps=int(raw.get("train_steps", 1000)),
        batch_size=int(raw.get("batch_size", 128)),
        learning_rate=float(raw.get("learning_rate", 0.01)),
        weight_decay=float(raw.get("weight_decay", 0.0001)),
        stability_weight=float(raw.get("stability_weight", 0.001)),
        hidden_dropout=float(raw.get("hidden_dropout", 0.0)),
        eval_every=int(raw.get("eval_every", 25)),
        log_level=str(raw.get("log_level", "INFO")),
    )


def _load_prompt_cache(path: str | Path) -> PromptRefForwardCache:
    with np.load(path, allow_pickle=False) as data:
        return PromptRefForwardCache(
            sample_ids=[str(x) for x in data["sample_ids"].tolist()],
            hidden=data["hidden"].astype(np.float16),
            option_logits=data["option_logits"].astype(np.float32),
            readout_margin=data["readout_margin"].astype(np.float32),
        )


def _softmax_rows(logits: np.ndarray) -> np.ndarray:
    safe = np.asarray(logits, dtype=np.float64)
    safe = safe - np.max(safe, axis=1, keepdims=True)
    exp = np.exp(safe)
    return exp / np.clip(exp.sum(axis=1, keepdims=True), 1e-12, None)


def _safe_float(value: Any) -> float:
    try:
        return float(value)
    except Exception:
        return float("nan")


class VerdictMarginLoRA(torch.nn.Module):
    def __init__(self, hidden_size: int, rank: int, dropout_p: float):
        super().__init__()
        self.dropout = torch.nn.Dropout(float(dropout_p))
        self.lora_a = torch.nn.Linear(int(hidden_size), int(rank), bias=False)
        self.lora_b = torch.nn.Linear(int(rank), 1, bias=False)
        torch.nn.init.normal_(self.lora_a.weight, mean=0.0, std=0.02)
        torch.nn.init.zeros_(self.lora_b.weight)

    def forward(self, hidden: torch.Tensor, base_logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.dropout(hidden)
        delta_margin = self.lora_b(self.lora_a(features)).squeeze(-1)
        adapted = base_logits.clone()
        adapted[:, 0] = adapted[:, 0] - (0.5 * delta_margin)
        adapted[:, 1] = adapted[:, 1] + (0.5 * delta_margin)
        return adapted, delta_margin


def _metric_from_scores(y_true: np.ndarray, scores: np.ndarray, metric: str) -> float:
    if y_true.size == 0:
        return float("nan")
    if metric == "auprc":
        return float(average_precision_score(y_true, scores))
    if metric == "auroc":
        if np.unique(y_true).size < 2:
            return float("nan")
        return float(roc_auc_score(y_true, scores))
    raise ValueError(f"Unsupported metric: {metric}")


def _subset_indices(frame: pd.DataFrame, split_name: str, mode: str) -> np.ndarray:
    split_mask = frame["law_split"].astype(str) == str(split_name)
    if mode == "predicted_pass_only":
        split_mask &= frame["target_prediction_index"].astype(int) == 0
    return np.flatnonzero(split_mask.to_numpy())


def _evaluate_split(
    frame: pd.DataFrame,
    split_name: str,
    target_mode: str,
    adapted_logits: np.ndarray,
) -> dict[str, Any]:
    split_idx = np.flatnonzero((frame["law_split"].astype(str) == str(split_name)).to_numpy())
    target_idx = _subset_indices(frame, split_name, target_mode)
    y_all = frame["answer_index"].astype(int).to_numpy()
    base_margin = frame["base_margin"].astype(float).to_numpy()
    adapted_margin = adapted_logits[:, 1] - adapted_logits[:, 0]
    adapted_pred = np.argmax(adapted_logits, axis=1).astype(np.int32)
    base_pred = frame["base_prediction_index"].astype(int).to_numpy()
    base_correct = (base_pred == y_all)
    adapted_correct = (adapted_pred == y_all)

    if split_idx.size == 0:
        return {"split": str(split_name)}

    split_y = y_all[split_idx]
    split_base_pred = base_pred[split_idx]
    split_adapted_pred = adapted_pred[split_idx]
    split_target_y = y_all[target_idx]
    split_target_base_margin = base_margin[target_idx]
    split_target_adapted_margin = adapted_margin[target_idx]

    return {
        "split": str(split_name),
        "n_total": int(split_idx.size),
        "n_target": int(target_idx.size),
        "target_mode": str(target_mode),
        "base_target_auprc": _metric_from_scores(split_target_y, split_target_base_margin, "auprc"),
        "adapted_target_auprc": _metric_from_scores(split_target_y, split_target_adapted_margin, "auprc"),
        "delta_target_auprc": _metric_from_scores(split_target_y, split_target_adapted_margin, "auprc")
        - _metric_from_scores(split_target_y, split_target_base_margin, "auprc"),
        "base_target_auroc": _metric_from_scores(split_target_y, split_target_base_margin, "auroc"),
        "adapted_target_auroc": _metric_from_scores(split_target_y, split_target_adapted_margin, "auroc"),
        "base_accuracy": float(base_correct[split_idx].mean()),
        "adapted_accuracy": float(adapted_correct[split_idx].mean()),
        "accuracy_delta": float(adapted_correct[split_idx].mean() - base_correct[split_idx].mean()),
        "base_false_pass_rate": float(np.mean((split_y == 1) & (split_base_pred == 0))),
        "adapted_false_pass_rate": float(np.mean((split_y == 1) & (split_adapted_pred == 0))),
        "false_pass_rate_delta": float(np.mean((split_y == 1) & (split_adapted_pred == 0)) - np.mean((split_y == 1) & (split_base_pred == 0))),
        "base_false_fail_rate": float(np.mean((split_y == 0) & (split_base_pred == 1))),
        "adapted_false_fail_rate": float(np.mean((split_y == 0) & (split_adapted_pred == 1))),
        "false_fail_rate_delta": float(np.mean((split_y == 0) & (split_adapted_pred == 1)) - np.mean((split_y == 0) & (split_base_pred == 1))),
    }


def _set_seed(seed: int) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def run_readout_lora_experiment(config: ReadoutLoraConfig) -> dict[str, Any]:
    out_root = Path(config.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    logger = setup_logging(config.log_level, str(out_root))
    _set_seed(int(config.seed))
    logger.info("Starting verdict readout LoRA experiment: %s", config.experiment_name)

    hall_df, _, _, _ = load_completed_run_inputs(config.source_output)
    split_df = build_shared_split_manifest(
        hall_df,
        output_root=out_root,
        seed=int(config.seed),
        max_samples=int(config.max_samples),
    )
    work_df = hall_df.merge(split_df[["sample_id", "law_split", "law_order"]], on="sample_id", how="inner")
    work_df = work_df.sort_values("law_order").reset_index(drop=True)

    cache = _load_prompt_cache(config.prompt_cache_path)
    sample_ids = work_df["sample_id"].astype(str).tolist()
    if sample_ids != cache.sample_ids:
        raise RuntimeError("Prompt cache sample order does not match hallucinatory manifest order.")

    layer_index = int(config.layer_index)
    hidden = cache.hidden[:, layer_index, :].astype(np.float32)
    base_logits = cache.option_logits.astype(np.float32)
    base_probs = _softmax_rows(base_logits)
    base_pred = np.argmax(base_logits, axis=1).astype(np.int32)
    base_margin = (base_logits[:, 1] - base_logits[:, 0]).astype(np.float32)

    columns = ["sample_id", "answer_index", "law_split"]
    for optional_col in ("prediction_index", "prompt_prediction_index"):
        if optional_col in work_df.columns:
            columns.append(optional_col)
    frame = work_df[columns].copy()
    frame["base_prediction_index"] = base_pred
    target_source = str(config.target_prediction_source).strip().lower()
    if target_source == "prompt_cache":
        frame["target_prediction_index"] = frame["base_prediction_index"].astype(int)
    else:
        if "prediction_index" in frame.columns:
            generated = frame["prediction_index"]
        else:
            generated = pd.Series(np.nan, index=frame.index)
        if "prompt_prediction_index" in frame.columns:
            prompt_pred = frame["prompt_prediction_index"]
        else:
            prompt_pred = pd.Series(np.nan, index=frame.index)
        frame["target_prediction_index"] = generated.fillna(prompt_pred).fillna(frame["base_prediction_index"]).astype(int)
    frame["base_margin"] = base_margin.astype(np.float64)
    frame["base_prob_b"] = base_probs[:, 1].astype(np.float64)
    frame["base_correct"] = (base_pred == frame["answer_index"].astype(int).to_numpy())
    frame["false_pass"] = ((frame["answer_index"].astype(int) == 1) & (frame["base_prediction_index"].astype(int) == 0)).astype(int)
    frame["false_fail"] = ((frame["answer_index"].astype(int) == 0) & (frame["base_prediction_index"].astype(int) == 1)).astype(int)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = VerdictMarginLoRA(hidden_size=hidden.shape[1], rank=int(config.rank), dropout_p=float(config.hidden_dropout)).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config.learning_rate),
        weight_decay=float(config.weight_decay),
    )

    hidden_tensor = torch.from_numpy(hidden).to(device=device, dtype=torch.float32)
    base_logits_tensor = torch.from_numpy(base_logits).to(device=device, dtype=torch.float32)
    labels_tensor = torch.from_numpy(frame["answer_index"].astype(int).to_numpy()).to(device=device, dtype=torch.long)

    discovery_target_idx = _subset_indices(frame, "discovery_dev", str(config.target_subset))
    discovery_all_idx = np.flatnonzero((frame["law_split"].astype(str) == "discovery_dev").to_numpy())
    calibration_target_idx = _subset_indices(frame, "calibration", str(config.target_subset))
    if discovery_target_idx.size == 0 or calibration_target_idx.size == 0:
        raise RuntimeError("Need non-empty discovery and calibration target subsets.")

    class_counts = np.bincount(labels_tensor[discovery_target_idx].detach().cpu().numpy(), minlength=2).astype(np.float64)
    class_weights = np.ones(2, dtype=np.float32)
    if np.all(class_counts > 0):
        class_weights = (class_counts.sum() / np.maximum(2.0 * class_counts, 1.0)).astype(np.float32)
    weight_tensor = torch.from_numpy(class_weights).to(device=device, dtype=torch.float32)

    train_history: list[dict[str, Any]] = []
    best_payload: dict[str, Any] | None = None
    best_state: dict[str, torch.Tensor] | None = None
    replacement = discovery_target_idx.size < int(config.batch_size)
    logger.info(
        "Training adapter on discovery target subset: n=%d all_discovery=%d calibration_target=%d rank=%d",
        int(discovery_target_idx.size),
        int(discovery_all_idx.size),
        int(calibration_target_idx.size),
        int(config.rank),
    )

    for step in range(1, int(config.train_steps) + 1):
        batch_idx = np.random.choice(discovery_target_idx, size=min(int(config.batch_size), discovery_target_idx.size), replace=replacement)
        batch_hidden = hidden_tensor[batch_idx]
        batch_base_logits = base_logits_tensor[batch_idx]
        batch_labels = labels_tensor[batch_idx]

        optimizer.zero_grad(set_to_none=True)
        adapted_logits_batch, _ = model(batch_hidden, batch_base_logits)
        ce_loss = F.cross_entropy(adapted_logits_batch, batch_labels, weight=weight_tensor)

        _, discovery_delta = model(hidden_tensor[discovery_all_idx], base_logits_tensor[discovery_all_idx])
        stability_loss = discovery_delta.pow(2).mean()
        loss = ce_loss + (float(config.stability_weight) * stability_loss)
        loss.backward()
        optimizer.step()

        if step == 1 or step % int(config.eval_every) == 0 or step == int(config.train_steps):
            with torch.no_grad():
                adapted_logits_full, adapted_delta_full = model(hidden_tensor, base_logits_tensor)
            adapted_logits_np = adapted_logits_full.detach().cpu().numpy().astype(np.float32)
            metrics = {
                row["split"]: row
                for row in (
                    _evaluate_split(frame, "discovery_dev", str(config.target_subset), adapted_logits_np),
                    _evaluate_split(frame, "calibration", str(config.target_subset), adapted_logits_np),
                    _evaluate_split(frame, "confirmatory_test", str(config.target_subset), adapted_logits_np),
                )
            }
            calibration_row = metrics["calibration"]
            score = float(calibration_row.get("adapted_target_auprc", float("nan")))
            history_row = {
                "step": int(step),
                "loss": float(loss.detach().cpu().item()),
                "ce_loss": float(ce_loss.detach().cpu().item()),
                "stability_loss": float(stability_loss.detach().cpu().item()),
                "calibration_score": score,
                "calibration_delta_auprc": _safe_float(calibration_row.get("delta_target_auprc", float("nan"))),
                "confirmatory_delta_auprc": _safe_float(metrics["confirmatory_test"].get("delta_target_auprc", float("nan"))),
            }
            train_history.append(history_row)
            logger.info(
                "Readout LoRA step %d/%d loss=%.4f cal_auprc=%.4f cal_delta=%.4f",
                int(step),
                int(config.train_steps),
                float(history_row["loss"]),
                _safe_float(calibration_row.get("adapted_target_auprc", float("nan"))),
                _safe_float(calibration_row.get("delta_target_auprc", float("nan"))),
            )
            if best_payload is None or score > float(best_payload["selection"]["calibration_target_auprc"]):
                best_payload = {
                    "selection": {
                        "step": int(step),
                        "calibration_target_auprc": score,
                        "calibration_delta_auprc": _safe_float(calibration_row.get("delta_target_auprc", float("nan"))),
                    },
                    "metrics": metrics,
                    "adapted_logits": adapted_logits_np,
                    "adapted_delta_margin": adapted_delta_full.detach().cpu().numpy().astype(np.float32),
                }
                best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}

    if best_payload is None or best_state is None:
        raise RuntimeError("Training finished without a selected checkpoint.")

    model.load_state_dict(best_state)
    torch.save(best_state, out_root / "adapter_state.pt")

    history_df = pd.DataFrame(train_history)
    history_df.to_csv(out_root / "training_history.csv", index=False)
    split_metrics_df = pd.DataFrame(list(best_payload["metrics"].values()))
    split_metrics_df.to_csv(out_root / "split_metrics.csv", index=False)

    adapted_logits_best = np.asarray(best_payload["adapted_logits"], dtype=np.float32)
    adapted_probs_best = _softmax_rows(adapted_logits_best)
    adapted_pred_best = np.argmax(adapted_logits_best, axis=1).astype(np.int32)
    adapted_margin_best = (adapted_logits_best[:, 1] - adapted_logits_best[:, 0]).astype(np.float32)

    confirmatory_mask = frame["law_split"].astype(str) == "confirmatory_test"
    per_input = frame.loc[
        confirmatory_mask,
        [
            "sample_id",
            "answer_index",
            "law_split",
            "target_prediction_index",
            "base_prediction_index",
            "base_margin",
            "base_prob_b",
            "base_correct",
            "false_pass",
            "false_fail",
        ],
    ].copy()
    conf_idx = np.flatnonzero(confirmatory_mask.to_numpy())
    per_input["adapted_prediction_index"] = adapted_pred_best[conf_idx]
    per_input["adapted_margin"] = adapted_margin_best[conf_idx].astype(np.float64)
    per_input["adapted_prob_b"] = adapted_probs_best[conf_idx, 1].astype(np.float64)
    per_input["delta_margin"] = best_payload["adapted_delta_margin"][conf_idx].astype(np.float64)
    per_input["adapted_correct"] = (per_input["adapted_prediction_index"].astype(int) == per_input["answer_index"].astype(int))
    per_input["false_pass_after"] = ((per_input["answer_index"].astype(int) == 1) & (per_input["adapted_prediction_index"].astype(int) == 0)).astype(int)
    per_input["false_fail_after"] = ((per_input["answer_index"].astype(int) == 0) & (per_input["adapted_prediction_index"].astype(int) == 1)).astype(int)
    per_input.to_csv(out_root / "confirmatory_per_input.csv", index=False)

    summary = {
        "config": asdict(config),
        "selection": best_payload["selection"],
        "split_metrics": split_metrics_df.to_dict(orient="records"),
        "headline": {
            "confirmatory_base_target_auprc": _safe_float(split_metrics_df.loc[split_metrics_df["split"] == "confirmatory_test", "base_target_auprc"].iloc[0]),
            "confirmatory_adapted_target_auprc": _safe_float(split_metrics_df.loc[split_metrics_df["split"] == "confirmatory_test", "adapted_target_auprc"].iloc[0]),
            "confirmatory_delta_target_auprc": _safe_float(split_metrics_df.loc[split_metrics_df["split"] == "confirmatory_test", "delta_target_auprc"].iloc[0]),
            "confirmatory_accuracy_delta": _safe_float(split_metrics_df.loc[split_metrics_df["split"] == "confirmatory_test", "accuracy_delta"].iloc[0]),
            "confirmatory_false_pass_rate_delta": _safe_float(split_metrics_df.loc[split_metrics_df["split"] == "confirmatory_test", "false_pass_rate_delta"].iloc[0]),
            "confirmatory_false_fail_rate_delta": _safe_float(split_metrics_df.loc[split_metrics_df["split"] == "confirmatory_test", "false_fail_rate_delta"].iloc[0]),
        },
    }
    _write_json(out_root / "summary.json", summary)
    logger.info(
        "Readout LoRA complete. confirmatory_auprc %.4f -> %.4f (delta %.4f)",
        float(summary["headline"]["confirmatory_base_target_auprc"]),
        float(summary["headline"]["confirmatory_adapted_target_auprc"]),
        float(summary["headline"]["confirmatory_delta_target_auprc"]),
    )
    return summary
