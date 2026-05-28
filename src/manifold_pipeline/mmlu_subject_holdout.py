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
from sklearn.metrics import average_precision_score, roc_auc_score

from .config import load_config
from .correctness_access import _capture_split, _load_samples, _score_option_logits
from .logging_utils import setup_logging
from .mmlu_projection import MultiChoiceReadoutLoRA
from .model_probe import ModelProbe


STEM_SUBJECTS = {
    "abstract_algebra",
    "anatomy",
    "astronomy",
    "college_biology",
    "college_chemistry",
    "college_computer_science",
    "college_mathematics",
    "college_physics",
    "computer_security",
    "conceptual_physics",
    "electrical_engineering",
    "elementary_mathematics",
    "high_school_biology",
    "high_school_chemistry",
    "high_school_computer_science",
    "high_school_mathematics",
    "high_school_physics",
    "high_school_statistics",
    "machine_learning",
}

HUMANITIES_SUBJECTS = {
    "formal_logic",
    "high_school_european_history",
    "high_school_us_history",
    "high_school_world_history",
    "logical_fallacies",
    "moral_disputes",
    "moral_scenarios",
    "philosophy",
    "prehistory",
    "world_religions",
}

SOCIAL_SCIENCE_SUBJECTS = {
    "econometrics",
    "high_school_geography",
    "high_school_government_and_politics",
    "high_school_macroeconomics",
    "high_school_microeconomics",
    "high_school_psychology",
    "human_sexuality",
    "professional_psychology",
    "public_relations",
    "security_studies",
    "sociology",
    "us_foreign_policy",
}

LAW_BUSINESS_SUBJECTS = {
    "business_ethics",
    "global_facts",
    "international_law",
    "jurisprudence",
    "management",
    "marketing",
    "miscellaneous",
    "professional_accounting",
    "professional_law",
}

MEDICINE_SUBJECTS = {
    "clinical_knowledge",
    "college_medicine",
    "human_aging",
    "medical_genetics",
    "nutrition",
    "professional_medicine",
    "virology",
}


@dataclass
class SubjectHoldoutSplit:
    train_idx: np.ndarray
    selection_idx: np.ndarray
    heldout_idx: np.ndarray


@dataclass
class MMLUSubjectHoldoutConfig:
    model_config_path: str
    output_dir: str
    model_name_or_path: str = ""
    seed: int = 20260428
    max_mmlu_train: int = 12000
    max_mmlu_validation: int = 1531
    max_mmlu_test: int = 4000
    candidate_layer: int = -1
    rank: int = 8
    train_steps: int = 800
    train_batch_size: int = 128
    learning_rate: float = 0.01
    weight_decay: float = 0.0001
    stability_weight: float = 0.001
    hidden_dropout: float = 0.0
    eval_every: int = 25
    log_level: str = "INFO"


def mmlu_subject_group(subject: str) -> str:
    clean = str(subject).strip()
    if clean in STEM_SUBJECTS:
        return "stem"
    if clean in HUMANITIES_SUBJECTS:
        return "humanities"
    if clean in SOCIAL_SCIENCE_SUBJECTS:
        return "social_science"
    if clean in LAW_BUSINESS_SUBJECTS:
        return "law_business"
    if clean in MEDICINE_SUBJECTS:
        return "medicine"
    return "other"


def build_subject_holdout_indices(frame: pd.DataFrame, heldout_group: str) -> SubjectHoldoutSplit:
    groups = frame["subject"].astype(str).map(mmlu_subject_group)
    heldout_idx = np.flatnonzero((groups == str(heldout_group)).to_numpy()).astype(np.int32)
    not_heldout = np.flatnonzero((groups != str(heldout_group)).to_numpy()).astype(np.int32)
    selection_mask = frame.iloc[not_heldout]["subject"].astype(str).str.startswith("__never__").to_numpy()
    selection_idx = not_heldout[selection_mask].astype(np.int32)
    train_idx = not_heldout[~selection_mask].astype(np.int32)
    return SubjectHoldoutSplit(train_idx=train_idx, selection_idx=selection_idx, heldout_idx=heldout_idx)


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


def _accuracy_summary(y: np.ndarray, base_pred: np.ndarray, adapted_pred: np.ndarray) -> dict[str, Any]:
    labels = np.asarray(y, dtype=np.int32)
    base = np.asarray(base_pred, dtype=np.int32)
    adapted = np.asarray(adapted_pred, dtype=np.int32)
    changed = base != adapted
    return {
        "n_total": int(labels.size),
        "base_accuracy": float(np.mean(base == labels)),
        "adapted_accuracy": float(np.mean(adapted == labels)),
        "accuracy_delta": float(np.mean(adapted == labels) - np.mean(base == labels)),
        "changed_predictions": int(changed.sum()),
        "changed_fraction": float(np.mean(changed)),
    }


def _score_metrics(y_correct: np.ndarray, scores: dict[str, np.ndarray]) -> list[dict[str, Any]]:
    y = np.asarray(y_correct, dtype=np.int32)
    rows: list[dict[str, Any]] = []
    for name, score in scores.items():
        values = np.asarray(score, dtype=np.float64)
        rows.append(
            {
                "score": str(name),
                "auprc_correct": float(average_precision_score(y, values)) if y.size else float("nan"),
                "auroc_correct": float(roc_auc_score(y, values)) if np.unique(y).size > 1 else float("nan"),
            }
        )
    return rows


def _capture_or_load(
    model_probe: ModelProbe,
    samples: list[Any],
    selected_layer: int,
    split_label: str,
    capture_root: Path,
    logger: Any,
) -> dict[str, Any]:
    cache_path = capture_root / f"{split_label}_capture.npz"
    if cache_path.exists():
        logger.info("Loading cached MMLU capture %s", cache_path)
        with np.load(cache_path, allow_pickle=False) as data:
            frame = pd.DataFrame(
                {
                    "sample_id": [str(x) for x in data["sample_ids"].tolist()],
                    "subject": [str(x) for x in data["subjects"].tolist()],
                    "answer_index": data["answer_index"].astype(np.int32),
                    "num_choices": data["num_choices"].astype(np.int32),
                }
            )
            scores = _score_option_logits(data["option_logits"].astype(np.float32), data["answer_index"].astype(np.int32), data["num_choices"].astype(np.int32))
            frame["prediction_index"] = scores["prediction_index"].astype(np.int32)
            frame["is_correct"] = scores["is_correct"].astype(np.int32)
            frame["top1_prob"] = scores["top1_prob"].astype(np.float32)
            frame["top1_margin"] = scores["top1_margin"].astype(np.float32)
            frame["neg_entropy"] = scores["neg_entropy"].astype(np.float32)
            return {
                "frame": frame,
                "hidden": data["hidden"].astype(np.float16),
                "option_logits": data["option_logits"].astype(np.float32),
                "answer_index": data["answer_index"].astype(np.int32),
                "num_choices": data["num_choices"].astype(np.int32),
            }
    return _capture_split(model_probe, samples, [selected_layer], split_label, capture_root, logger)


def _fit_probe(train_x: np.ndarray, train_y: np.ndarray) -> LogisticRegression | None:
    y = np.asarray(train_y, dtype=np.int32)
    if np.unique(y).size < 2:
        return None
    clf = LogisticRegression(max_iter=4000, class_weight="balanced", random_state=0)
    clf.fit(train_x.astype(np.float32), y)
    return clf


def _probe_score(clf: LogisticRegression | None, x: np.ndarray) -> np.ndarray:
    if clf is None:
        return np.zeros(x.shape[0], dtype=np.float64)
    return clf.decision_function(x.astype(np.float32)).astype(np.float64)


def _subset_capture(capture: dict[str, Any], idx: np.ndarray) -> dict[str, Any]:
    indices = np.asarray(idx, dtype=np.int32)
    return {
        "frame": capture["frame"].iloc[indices].reset_index(drop=True),
        "hidden": capture["hidden"][indices].copy(),
        "option_logits": capture["option_logits"][indices].copy(),
        "answer_index": capture["answer_index"][indices].copy(),
        "num_choices": capture["num_choices"][indices].copy(),
    }


def _train_fold_adapter(
    train_capture: dict[str, Any],
    selection_capture: dict[str, Any],
    test_capture: dict[str, Any],
    cfg: MMLUSubjectHoldoutConfig,
    fold_root: Path,
    device: str,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    hidden_train = train_capture["hidden"][:, 0, :].astype(np.float32)
    hidden_sel = selection_capture["hidden"][:, 0, :].astype(np.float32)
    hidden_test = test_capture["hidden"][:, 0, :].astype(np.float32)
    logits_train = train_capture["option_logits"].astype(np.float32)
    logits_sel = selection_capture["option_logits"].astype(np.float32)
    logits_test = test_capture["option_logits"].astype(np.float32)
    y_train = train_capture["answer_index"].astype(np.int64)
    y_sel = selection_capture["answer_index"].astype(np.int64)
    num_choices = int(logits_train.shape[1])

    model = MultiChoiceReadoutLoRA(hidden_size=hidden_train.shape[1], rank=cfg.rank, num_choices=num_choices, dropout_p=cfg.hidden_dropout).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    hidden_train_t = torch.from_numpy(hidden_train).to(device=device, dtype=torch.float32)
    logits_train_t = torch.from_numpy(logits_train).to(device=device, dtype=torch.float32)
    y_train_t = torch.from_numpy(y_train).to(device=device, dtype=torch.long)
    hidden_sel_t = torch.from_numpy(hidden_sel).to(device=device, dtype=torch.float32)
    logits_sel_t = torch.from_numpy(logits_sel).to(device=device, dtype=torch.float32)
    hidden_test_t = torch.from_numpy(hidden_test).to(device=device, dtype=torch.float32)
    logits_test_t = torch.from_numpy(logits_test).to(device=device, dtype=torch.float32)

    class_counts = np.bincount(y_train.astype(np.int32), minlength=num_choices).astype(np.float64)
    class_weights = (class_counts.sum() / np.maximum(num_choices * class_counts, 1.0)).astype(np.float32)
    weight_t = torch.from_numpy(class_weights).to(device=device, dtype=torch.float32)
    history: list[dict[str, Any]] = []
    best_state: dict[str, torch.Tensor] | None = None
    best_payload: dict[str, Any] | None = None
    replacement = hidden_train.shape[0] < cfg.train_batch_size
    for step in range(1, cfg.train_steps + 1):
        batch_idx = np.random.choice(hidden_train.shape[0], size=min(cfg.train_batch_size, hidden_train.shape[0]), replace=replacement)
        optimizer.zero_grad(set_to_none=True)
        adapted_batch, _ = model(hidden_train_t[batch_idx], logits_train_t[batch_idx])
        ce_loss = F.cross_entropy(adapted_batch, y_train_t[batch_idx], weight=weight_t)
        _, train_delta = model(hidden_train_t, logits_train_t)
        stability_loss = train_delta.pow(2).mean()
        loss = ce_loss + cfg.stability_weight * stability_loss
        loss.backward()
        optimizer.step()
        if step == 1 or step % cfg.eval_every == 0 or step == cfg.train_steps:
            with torch.no_grad():
                adapted_sel, _ = model(hidden_sel_t, logits_sel_t)
            sel_pred = torch.argmax(adapted_sel, dim=1).detach().cpu().numpy().astype(np.int32)
            base_sel_pred = np.argmax(logits_sel, axis=1).astype(np.int32)
            row = {
                "step": int(step),
                "loss": float(loss.detach().cpu().item()),
                "ce_loss": float(ce_loss.detach().cpu().item()),
                "stability_loss": float(stability_loss.detach().cpu().item()),
                "base_selection_accuracy": float(np.mean(base_sel_pred == y_sel)),
                "adapted_selection_accuracy": float(np.mean(sel_pred == y_sel)),
            }
            row["selection_accuracy_delta"] = float(row["adapted_selection_accuracy"] - row["base_selection_accuracy"])
            history.append(row)
            if best_payload is None or row["adapted_selection_accuracy"] > best_payload["adapted_selection_accuracy"]:
                best_payload = row
                best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    if best_state is None or best_payload is None:
        raise RuntimeError("MMLU subject-holdout adapter did not select a checkpoint.")
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        adapted_test, delta_test = model(hidden_test_t, logits_test_t)
    torch.save(best_state, fold_root / "adapter_state.pt")
    pd.DataFrame(history).to_csv(fold_root / "training_history.csv", index=False)
    return adapted_test.detach().cpu().numpy().astype(np.float32), delta_test.detach().cpu().numpy().astype(np.float32), best_payload


def _evaluate_fold(test_capture: dict[str, Any], adapted_logits: np.ndarray, probe_scores: np.ndarray) -> tuple[pd.DataFrame, dict[str, Any]]:
    frame = test_capture["frame"].copy()
    y = test_capture["answer_index"].astype(np.int32)
    base_logits = test_capture["option_logits"].astype(np.float32)
    base_scores = _score_option_logits(base_logits, y, test_capture["num_choices"].astype(np.int32))
    adapted_scores = _score_option_logits(adapted_logits, y, test_capture["num_choices"].astype(np.int32))
    frame["base_prediction_index"] = base_scores["prediction_index"].astype(np.int32)
    frame["adapted_prediction_index"] = adapted_scores["prediction_index"].astype(np.int32)
    frame["base_correct"] = base_scores["is_correct"].astype(np.int32)
    frame["adapted_correct"] = adapted_scores["is_correct"].astype(np.int32)
    frame["base_top1_prob"] = base_scores["top1_prob"].astype(np.float32)
    frame["adapted_top1_prob"] = adapted_scores["top1_prob"].astype(np.float32)
    frame["base_top1_margin"] = base_scores["top1_margin"].astype(np.float32)
    frame["adapted_top1_margin"] = adapted_scores["top1_margin"].astype(np.float32)
    frame["base_neg_entropy"] = base_scores["neg_entropy"].astype(np.float32)
    frame["adapted_neg_entropy"] = adapted_scores["neg_entropy"].astype(np.float32)
    frame["probe_correctness_score"] = probe_scores.astype(np.float64)
    summary = _accuracy_summary(y, frame["base_prediction_index"].to_numpy(), frame["adapted_prediction_index"].to_numpy())
    summary["baselines"] = _score_metrics(
        frame["base_correct"].astype(np.int32).to_numpy(),
        {
            "base_top1_prob": frame["base_top1_prob"].to_numpy(),
            "base_top1_margin": frame["base_top1_margin"].to_numpy(),
            "base_neg_entropy": frame["base_neg_entropy"].to_numpy(),
            "probe_correctness_score": frame["probe_correctness_score"].to_numpy(),
            "adapted_top1_prob": frame["adapted_top1_prob"].to_numpy(),
            "adapted_top1_margin": frame["adapted_top1_margin"].to_numpy(),
            "adapted_neg_entropy": frame["adapted_neg_entropy"].to_numpy(),
        },
    )
    return frame, summary


def run_mmlu_subject_holdout_suite(cfg: MMLUSubjectHoldoutConfig) -> dict[str, Any]:
    out_root = Path(cfg.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    logger = setup_logging(cfg.log_level, str(out_root))
    _set_seed(cfg.seed)
    model_cfg = load_config(cfg.model_config_path)
    if str(cfg.model_name_or_path).strip():
        model_cfg.model.model_name = str(cfg.model_name_or_path)
        model_cfg.model.fallback_model_name = None
    model_probe = ModelProbe(config=model_cfg, logger=logger, dry_run=False)
    selected_layer = model_probe.num_layers if int(cfg.candidate_layer) == -1 else int(cfg.candidate_layer)
    train_samples = _load_samples("cais/mmlu", "all", "auxiliary_train", cfg.max_mmlu_train, cfg.seed, logger)
    val_samples = _load_samples("cais/mmlu", "all", "validation", cfg.max_mmlu_validation, cfg.seed + 1, logger)
    test_samples = _load_samples("cais/mmlu", "all", "test", cfg.max_mmlu_test, cfg.seed + 2, logger)
    capture_root = out_root / "captures"
    train_capture = _capture_or_load(model_probe, train_samples, selected_layer, "mmlu_train", capture_root, logger)
    val_capture = _capture_or_load(model_probe, val_samples, selected_layer, "mmlu_validation", capture_root, logger)
    test_capture = _capture_or_load(model_probe, test_samples, selected_layer, "mmlu_test", capture_root, logger)

    fold_rows: list[dict[str, Any]] = []
    baseline_rows: list[dict[str, Any]] = []
    groups = ["stem", "humanities", "social_science", "law_business", "medicine", "other"]
    for fold_idx, group in enumerate(groups):
        _set_seed(cfg.seed + fold_idx)
        fold_root = out_root / "folds" / group
        fold_root.mkdir(parents=True, exist_ok=True)
        train_groups = train_capture["frame"]["subject"].astype(str).map(mmlu_subject_group)
        val_groups = val_capture["frame"]["subject"].astype(str).map(mmlu_subject_group)
        test_groups = test_capture["frame"]["subject"].astype(str).map(mmlu_subject_group)
        train_idx = np.flatnonzero((train_groups != group).to_numpy()).astype(np.int32)
        selection_idx = np.flatnonzero((val_groups != group).to_numpy()).astype(np.int32)
        heldout_idx = np.flatnonzero((test_groups == group).to_numpy()).astype(np.int32)
        if train_idx.size == 0 or selection_idx.size == 0 or heldout_idx.size == 0:
            logger.warning("Skipping MMLU subject holdout group %s due to empty split.", group)
            continue
        train_sub = _subset_capture(train_capture, train_idx)
        selection_sub = _subset_capture(val_capture, selection_idx)
        test_sub = _subset_capture(test_capture, heldout_idx)
        probe = _fit_probe(
            train_sub["hidden"][:, 0, :].astype(np.float32),
            train_sub["frame"]["is_correct"].astype(np.int32).to_numpy(),
        )
        probe_scores = _probe_score(probe, test_sub["hidden"][:, 0, :].astype(np.float32))
        adapted_logits, delta, selection = _train_fold_adapter(train_sub, selection_sub, test_sub, cfg, fold_root, model_probe.device)
        frame, summary = _evaluate_fold(test_sub, adapted_logits, probe_scores)
        frame["adapted_delta_norm"] = np.linalg.norm(delta, axis=1).astype(np.float32)
        frame["subject_group"] = group
        frame.to_csv(fold_root / "per_input_results.csv", index=False)
        fold_summary = {
            "heldout_group": group,
            "selected_layer": int(selected_layer),
            "selection": selection,
            "train_n": int(train_idx.size),
            "selection_n": int(selection_idx.size),
            "heldout": summary,
        }
        _write_json(fold_root / "summary.json", fold_summary)
        fold_rows.append({"heldout_group": group, **summary})
        for row in summary["baselines"]:
            baseline_rows.append({"heldout_group": group, **row})
    fold_df = pd.DataFrame([{k: v for k, v in row.items() if k != "baselines"} for row in fold_rows])
    fold_df.to_csv(out_root / "subject_holdout_summary.csv", index=False)
    pd.DataFrame(baseline_rows).to_csv(out_root / "baseline_comparison.csv", index=False)
    aggregate = {
        "config": asdict(cfg),
        "selected_layer": int(selected_layer),
        "folds": fold_rows,
        "aggregate": {
            "n_folds": int(len(fold_rows)),
            "mean_accuracy_delta": float(fold_df["accuracy_delta"].mean()) if not fold_df.empty else float("nan"),
            "median_accuracy_delta": float(fold_df["accuracy_delta"].median()) if not fold_df.empty else float("nan"),
            "n_positive_accuracy_delta": int((fold_df["accuracy_delta"] > 0).sum()) if not fold_df.empty else 0,
        },
    }
    _write_json(out_root / "subject_holdout_summary.json", aggregate)
    (out_root / "RESULT.md").write_text(
        "\n".join(
            [
                "# MMLU Subject-Holdout Readout Result",
                "",
                f"- Folds: {aggregate['aggregate']['n_folds']}",
                f"- Positive accuracy deltas: {aggregate['aggregate']['n_positive_accuracy_delta']}",
                f"- Mean accuracy delta: {aggregate['aggregate']['mean_accuracy_delta']:.4f}",
                f"- Median accuracy delta: {aggregate['aggregate']['median_accuracy_delta']:.4f}",
            ]
        ),
        encoding="utf-8",
    )
    return aggregate
