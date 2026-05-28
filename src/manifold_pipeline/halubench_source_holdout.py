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
from sklearn.linear_model import LogisticRegression

from .logging_utils import setup_logging
from .official_halubench_eval import (
    HALUBENCH_SOURCE_ORDER,
    OfficialHaluBenchEvalConfig,
    _load_rows,
    _metric_from_scores,
)
from .official_halubench_train import (
    OfficialHaluBenchTrainConfig,
    _capture_official_halubench,
    _softmax_rows,
    _summarize_frame,
    _write_json,
)
from .readout_lora import VerdictMarginLoRA


@dataclass
class HaluBenchSourceHoldoutConfig:
    model_config_path: str
    output_dir: str
    model_name_or_path: str = ""
    dataset_name: str = "PatronusAI/HaluBench"
    dataset_subset: str = "default"
    dataset_split: str = "test"
    max_samples: int = 0
    max_input_tokens: int = 8192
    capture_batch_size: int = 4
    prompt_style: str = "pass_fail"
    verdict_token_style: str = "pass_fail"
    layer_index: int = -1
    seed: int = 20260428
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


def _set_seed(seed: int) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def build_source_holdout_split(
    rows: list[dict[str, Any]],
    heldout_source: str,
    seed: int,
    calibration_fraction: float,
) -> pd.DataFrame:
    rng = np.random.default_rng(int(seed))
    frame = pd.DataFrame(
        {
            "row_index": np.arange(len(rows), dtype=np.int32),
            "id": [str(row.get("id", idx)) for idx, row in enumerate(rows)],
            "source_ds": [str(row.get("source_ds", "")) for row in rows],
            "label": [str(row.get("label", "")).upper() for row in rows],
        }
    )
    frame["split"] = "train"
    frame.loc[frame["source_ds"].astype(str) == str(heldout_source), "split"] = "heldout_test"
    trainable = frame[frame["split"].astype(str) == "train"]
    for _, group in trainable.groupby(["source_ds", "label"], sort=True):
        indices = group.index.to_numpy()
        rng.shuffle(indices)
        n_cal = int(round(len(indices) * float(calibration_fraction)))
        n_cal = min(max(n_cal, 1), max(len(indices) - 1, 0))
        if n_cal:
            frame.loc[indices[:n_cal], "split"] = "calibration"
    return frame.sort_values("row_index").reset_index(drop=True)


def _stratified_limit_rows(rows: list[dict[str, Any]], max_samples: int, seed: int) -> list[dict[str, Any]]:
    if int(max_samples) <= 0 or len(rows) <= int(max_samples):
        return rows
    frame = pd.DataFrame(
        {
            "row_index": np.arange(len(rows), dtype=np.int32),
            "source_ds": [str(row.get("source_ds", "")) for row in rows],
            "label": [str(row.get("label", "")).upper() for row in rows],
        }
    )
    rng = np.random.default_rng(int(seed))
    selected: list[int] = []
    groups = list(frame.groupby(["source_ds", "label"], sort=True))
    quota = max(1, int(max_samples) // max(1, len(groups)))
    for _, group in groups:
        indices = group["row_index"].to_numpy()
        rng.shuffle(indices)
        selected.extend([int(x) for x in indices[: min(quota, len(indices))]])
    if len(selected) < int(max_samples):
        remaining = np.asarray(sorted(set(frame["row_index"].astype(int).tolist()) - set(selected)), dtype=np.int32)
        rng.shuffle(remaining)
        selected.extend([int(x) for x in remaining[: int(max_samples) - len(selected)]])
    selected = sorted(selected[: int(max_samples)])
    return [rows[idx] for idx in selected]


def _entropy_from_logits(logits: np.ndarray) -> np.ndarray:
    probs = _softmax_rows(logits)
    return -(probs * np.log(np.clip(probs, 1e-12, 1.0))).sum(axis=1)


def _safe_metric(y: np.ndarray, score: np.ndarray, metric: str) -> float:
    try:
        return _metric_from_scores(np.asarray(y, dtype=np.int32), np.asarray(score, dtype=np.float64), metric)
    except Exception:
        return float("nan")


def _fit_linear_probe(hidden: np.ndarray, y: np.ndarray) -> LogisticRegression | None:
    labels = np.asarray(y, dtype=np.int32)
    if np.unique(labels).size < 2:
        return None
    clf = LogisticRegression(max_iter=4000, class_weight="balanced", random_state=0)
    clf.fit(hidden.astype(np.float32), labels)
    return clf


def _linear_probe_score(clf: LogisticRegression | None, hidden: np.ndarray) -> np.ndarray:
    if clf is None:
        return np.zeros(hidden.shape[0], dtype=np.float64)
    if hasattr(clf, "decision_function"):
        return clf.decision_function(hidden.astype(np.float32)).astype(np.float64)
    return clf.predict_proba(hidden.astype(np.float32))[:, 1].astype(np.float64)


def _baseline_rows(frame: pd.DataFrame, score_columns: list[str]) -> list[dict[str, Any]]:
    y = (frame["label"].astype(str).str.upper() == "FAIL").astype(np.int32).to_numpy()
    rows: list[dict[str, Any]] = []
    for col in score_columns:
        rows.append(
            {
                "score": col,
                "auprc_fail": _safe_metric(y, frame[col].astype(float).to_numpy(), "auprc"),
                "auroc_fail": _safe_metric(y, frame[col].astype(float).to_numpy(), "auroc"),
            }
        )
    return rows


def _coverage_rows(frame: pd.DataFrame, score_columns: list[str]) -> list[dict[str, Any]]:
    coverages = [0.2, 0.4, 0.6, 0.8, 1.0]
    rows: list[dict[str, Any]] = []
    y = (frame["label"].astype(str).str.upper() == "FAIL").astype(np.int32).to_numpy()
    for col in score_columns:
        risk = frame[col].astype(float).to_numpy()
        order = np.argsort(risk)
        for coverage in coverages:
            n_keep = max(1, int(round(len(frame) * coverage)))
            keep = order[:n_keep]
            if col == "adapted_uncertainty":
                pred = frame["adapted_prediction_index"].astype(int).to_numpy()[keep]
            else:
                pred = frame["base_prediction_index"].astype(int).to_numpy()[keep]
            rows.append(
                {
                    "score": col,
                    "coverage": float(coverage),
                    "answered": int(n_keep),
                    "accuracy": float(np.mean(pred == y[keep])),
                    "error_rate": float(1.0 - np.mean(pred == y[keep])),
                }
            )
    return rows


def _evaluate_fold_frame(split_df: pd.DataFrame, captured: dict[str, np.ndarray], adapted_logits: np.ndarray, probe_scores: np.ndarray) -> pd.DataFrame:
    base_logits = captured["base_logits"].astype(np.float32)
    base_probs = _softmax_rows(base_logits)
    adapted_probs = _softmax_rows(adapted_logits)
    base_pred = np.argmax(base_logits, axis=1).astype(np.int32)
    adapted_pred = np.argmax(adapted_logits, axis=1).astype(np.int32)
    out = split_df.copy()
    out["base_prediction_index"] = base_pred
    out["adapted_prediction_index"] = adapted_pred
    out["base_prediction"] = np.where(base_pred == 0, "PASS", "FAIL")
    out["adapted_prediction"] = np.where(adapted_pred == 0, "PASS", "FAIL")
    out["base_margin_fail_minus_pass"] = (base_logits[:, 1] - base_logits[:, 0]).astype(np.float64)
    out["adapted_margin_fail_minus_pass"] = (adapted_logits[:, 1] - adapted_logits[:, 0]).astype(np.float64)
    out["base_prob_fail"] = base_probs[:, 1].astype(np.float64)
    out["adapted_prob_fail"] = adapted_probs[:, 1].astype(np.float64)
    out["base_entropy"] = _entropy_from_logits(base_logits).astype(np.float64)
    out["adapted_entropy"] = _entropy_from_logits(adapted_logits).astype(np.float64)
    out["base_uncertainty"] = (-np.abs(out["base_margin_fail_minus_pass"].to_numpy())).astype(np.float64)
    out["adapted_uncertainty"] = (-np.abs(out["adapted_margin_fail_minus_pass"].to_numpy())).astype(np.float64)
    out["linear_probe_score"] = probe_scores.astype(np.float64)
    out["token_count"] = captured["token_count"].astype(np.int32)
    out["was_truncated"] = captured["was_truncated"].astype(np.int32)
    return out


def _train_adapter_for_split(
    split_df: pd.DataFrame,
    captured: dict[str, np.ndarray],
    cfg: HaluBenchSourceHoldoutConfig,
    fold_root: Path,
    logger: Any,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    hidden = captured["hidden"].astype(np.float32)
    base_logits = captured["base_logits"].astype(np.float32)
    labels = (split_df["label"].astype(str).str.upper() == "FAIL").astype(np.int64).to_numpy()
    train_idx = np.flatnonzero((split_df["split"].astype(str) == "train").to_numpy())
    calibration_idx = np.flatnonzero((split_df["split"].astype(str) == "calibration").to_numpy())
    if train_idx.size == 0 or calibration_idx.size == 0:
        raise RuntimeError("Source-holdout fold produced empty train or calibration subset.")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = VerdictMarginLoRA(hidden_size=hidden.shape[1], rank=int(cfg.rank), dropout_p=float(cfg.hidden_dropout)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(cfg.learning_rate), weight_decay=float(cfg.weight_decay))
    hidden_tensor = torch.from_numpy(hidden).to(device=device, dtype=torch.float32)
    logits_tensor = torch.from_numpy(base_logits).to(device=device, dtype=torch.float32)
    label_tensor = torch.from_numpy(labels).to(device=device, dtype=torch.long)
    class_counts = np.bincount(labels[train_idx], minlength=2).astype(np.float64)
    class_weights = (class_counts.sum() / np.maximum(2.0 * class_counts, 1.0)).astype(np.float32)
    weight_tensor = torch.from_numpy(class_weights).to(device=device, dtype=torch.float32)

    history: list[dict[str, Any]] = []
    best_score = -float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    best_logits: np.ndarray | None = None
    best_delta: np.ndarray | None = None
    best_selection: dict[str, Any] | None = None
    replacement = train_idx.size < int(cfg.train_batch_size)
    for step in range(1, int(cfg.train_steps) + 1):
        batch_idx = np.random.choice(train_idx, size=min(int(cfg.train_batch_size), train_idx.size), replace=replacement)
        optimizer.zero_grad(set_to_none=True)
        adapted_batch, _ = model(hidden_tensor[batch_idx], logits_tensor[batch_idx])
        ce_loss = F.cross_entropy(adapted_batch, label_tensor[batch_idx], weight=weight_tensor)
        _, train_delta = model(hidden_tensor[train_idx], logits_tensor[train_idx])
        stability_loss = train_delta.pow(2).mean()
        loss = ce_loss + (float(cfg.stability_weight) * stability_loss)
        loss.backward()
        optimizer.step()
        if step == 1 or step % int(cfg.eval_every) == 0 or step == int(cfg.train_steps):
            with torch.no_grad():
                adapted_full, delta_full = model(hidden_tensor, logits_tensor)
            adapted_np = adapted_full.detach().cpu().numpy().astype(np.float32)
            pred = np.argmax(adapted_np, axis=1).astype(np.int32)
            cal_acc = float(np.mean(pred[calibration_idx] == labels[calibration_idx]))
            cal_margin = adapted_np[calibration_idx, 1] - adapted_np[calibration_idx, 0]
            cal_auroc = _safe_metric(labels[calibration_idx], cal_margin, "auroc")
            score = cal_acc + 0.001 * (0.0 if np.isnan(cal_auroc) else cal_auroc)
            row = {
                "step": int(step),
                "loss": float(loss.detach().cpu().item()),
                "ce_loss": float(ce_loss.detach().cpu().item()),
                "stability_loss": float(stability_loss.detach().cpu().item()),
                "calibration_accuracy": cal_acc,
                "calibration_auroc_fail": cal_auroc,
            }
            history.append(row)
            if score > best_score:
                best_score = score
                best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
                best_logits = adapted_np
                best_delta = delta_full.detach().cpu().numpy().astype(np.float32)
                best_selection = row
    if best_state is None or best_logits is None or best_delta is None or best_selection is None:
        raise RuntimeError("Source-holdout adapter training failed to select a checkpoint.")
    torch.save(best_state, fold_root / "adapter_state.pt")
    pd.DataFrame(history).to_csv(fold_root / "training_history.csv", index=False)
    logger.info("Selected fold checkpoint at step %d", int(best_selection["step"]))
    return best_logits, best_delta, best_selection


def _load_or_capture(cfg: HaluBenchSourceHoldoutConfig, rows: list[dict[str, Any]], out_root: Path, logger: Any) -> dict[str, np.ndarray]:
    cache_path = out_root / "activation_cache.npz"
    if cache_path.exists():
        logger.info("Loading cached HaluBench source-holdout activations from %s", cache_path)
        with np.load(cache_path, allow_pickle=False) as data:
            return {key: data[key] for key in data.files}
    train_cfg = OfficialHaluBenchTrainConfig(
        model_config_path=cfg.model_config_path,
        output_dir=str(out_root),
        model_name_or_path=cfg.model_name_or_path,
        dataset_name=cfg.dataset_name,
        dataset_subset=cfg.dataset_subset,
        dataset_split=cfg.dataset_split,
        max_samples=cfg.max_samples,
        max_input_tokens=cfg.max_input_tokens,
        capture_batch_size=cfg.capture_batch_size,
        prompt_style=cfg.prompt_style,
        verdict_token_style=cfg.verdict_token_style,
        layer_index=cfg.layer_index,
        local_files_only=cfg.local_files_only,
        log_level=cfg.log_level,
    )
    captured = _capture_official_halubench(train_cfg, rows, logger)
    np.savez_compressed(cache_path, **captured)
    return captured


def run_halubench_source_holdout_suite(cfg: HaluBenchSourceHoldoutConfig) -> dict[str, Any]:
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
            max_samples=0,
            max_input_tokens=cfg.max_input_tokens,
            prompt_style=cfg.prompt_style,
            verdict_token_style=cfg.verdict_token_style,
            local_files_only=cfg.local_files_only,
            log_level=cfg.log_level,
        )
    )
    rows = _stratified_limit_rows(rows, cfg.max_samples, cfg.seed)
    captured = _load_or_capture(cfg, rows, out_root, logger)
    sources = [source for source in HALUBENCH_SOURCE_ORDER if source in {str(row.get("source_ds", "")) for row in rows}]
    fold_summaries: list[dict[str, Any]] = []
    baseline_rows: list[dict[str, Any]] = []
    coverage_rows: list[dict[str, Any]] = []
    for fold_idx, heldout_source in enumerate(sources):
        logger.info("Running HaluBench source-holdout fold %s", heldout_source)
        _set_seed(int(cfg.seed) + fold_idx)
        fold_root = out_root / "folds" / heldout_source
        fold_root.mkdir(parents=True, exist_ok=True)
        split_df = build_source_holdout_split(rows, heldout_source, int(cfg.seed) + fold_idx, cfg.calibration_fraction)
        split_df.to_csv(fold_root / "split_manifest.csv", index=False)
        hidden = captured["hidden"].astype(np.float32)
        labels = (split_df["label"].astype(str).str.upper() == "FAIL").astype(np.int32).to_numpy()
        train_idx = np.flatnonzero((split_df["split"].astype(str) == "train").to_numpy())
        probe = _fit_linear_probe(hidden[train_idx], labels[train_idx])
        probe_scores = _linear_probe_score(probe, hidden)
        adapted_logits, delta_margin, selection = _train_adapter_for_split(split_df, captured, cfg, fold_root, logger)
        frame = _evaluate_fold_frame(split_df, captured, adapted_logits, probe_scores)
        frame["delta_margin"] = delta_margin.astype(np.float64)
        frame.to_csv(fold_root / "per_input_results.csv", index=False)
        heldout_frame = frame[frame["split"].astype(str) == "heldout_test"].copy()
        summary = {
            "heldout_source": heldout_source,
            "selection": selection,
            "heldout": _summarize_frame(heldout_frame),
            "train_sources": sorted(frame.loc[frame["split"].astype(str) != "heldout_test", "source_ds"].astype(str).unique().tolist()),
        }
        summary["baselines"] = _baseline_rows(
            heldout_frame,
            [
                "base_margin_fail_minus_pass",
                "base_prob_fail",
                "base_entropy",
                "base_uncertainty",
                "linear_probe_score",
                "adapted_margin_fail_minus_pass",
            ],
        )
        summary["coverage"] = _coverage_rows(
            heldout_frame,
            ["base_uncertainty", "base_entropy", "linear_probe_score", "adapted_uncertainty"],
        )
        _write_json(fold_root / "summary.json", {**summary, "config": asdict(cfg)})
        fold_summaries.append(summary)
        for row in summary["baselines"]:
            baseline_rows.append({"heldout_source": heldout_source, **row})
        for row in summary["coverage"]:
            coverage_rows.append({"heldout_source": heldout_source, **row})

    summary_rows = [{"heldout_source": row["heldout_source"], **row["heldout"]} for row in fold_summaries]
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(out_root / "source_holdout_summary.csv", index=False)
    pd.DataFrame(baseline_rows).to_csv(out_root / "baseline_comparison.csv", index=False)
    pd.DataFrame(coverage_rows).to_csv(out_root / "matched_coverage_curves.csv", index=False)
    aggregate = {
        "config": asdict(cfg),
        "folds": fold_summaries,
        "aggregate": {
            "n_folds": int(len(fold_summaries)),
            "median_accuracy_delta": float(summary_df["accuracy_delta"].median()) if not summary_df.empty else float("nan"),
            "mean_accuracy_delta": float(summary_df["accuracy_delta"].mean()) if not summary_df.empty else float("nan"),
            "n_positive_accuracy_delta": int((summary_df["accuracy_delta"] > 0).sum()) if not summary_df.empty else 0,
        },
    }
    _write_json(out_root / "source_holdout_summary.json", aggregate)
    result_md = [
        "# HaluBench Source-Holdout Result",
        "",
        f"- Folds: {aggregate['aggregate']['n_folds']}",
        f"- Positive accuracy deltas: {aggregate['aggregate']['n_positive_accuracy_delta']}",
        f"- Median accuracy delta: {aggregate['aggregate']['median_accuracy_delta']:.4f}",
        f"- Mean accuracy delta: {aggregate['aggregate']['mean_accuracy_delta']:.4f}",
        "",
        "This is the anti-memorization evaluation: each fold trains on every HaluBench source except the held-out source.",
    ]
    (out_root / "RESULT.md").write_text("\n".join(result_md), encoding="utf-8")
    return aggregate
