from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from ...config import load_config
from ...halubench_shared import build_halubench_matched_pool
from ...logging_utils import setup_logging
from ...model_probe import ModelProbe
from .config import BayesReasoningWorkspaceConfig, load_workspace_config
from .decoder import (
    build_prompt_override_sample,
    build_reasoning_samples,
    build_trace_prefixes,
    build_step_prefix_frame,
    load_detector_artifact,
    run_open_generation_batches,
    run_section_generation_batches,
    score_prefix_rows,
    trace_label_from_prefix,
)
from .posterior import entropy_from_prob, fit_risk_model
from .prompting import build_reasoning_prompt, parse_final_label, prompt_family_hash, prompt_manifest_row


def _json_default(value: Any) -> Any:
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            pass
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=True, default=_json_default), encoding="utf-8")


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=True, default=_json_default) + "\n")


def _sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _safe_float(value: Any, default: float = float("nan")) -> float:
    try:
        value = float(value)
    except Exception:
        return float(default)
    return float(default) if np.isnan(value) else value


def _ground_truth_label(false_pass: int) -> str:
    return "FAIL" if int(false_pass) == 1 else "PASS"


def _answer_from_label(label: str) -> str:
    norm = str(label).strip().upper()
    if norm in {"A", "PASS"}:
        return "PASS"
    if norm in {"B", "FAIL"}:
        return "FAIL"
    return "ABSTAIN"


def _is_correct_answer(answer: str, ground_truth: str) -> bool:
    answer_norm = str(answer).strip().upper()
    truth_norm = str(ground_truth).strip().upper()
    if answer_norm == "ABSTAIN":
        return False
    return answer_norm == truth_norm


def _synthetic_matched_pool(seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(int(seed))
    rows: list[dict[str, Any]] = []
    splits = ["discovery_dev", "calibration", "confirmatory_test"]
    pair_id = 0
    for split_index, split_name in enumerate(splits):
        for idx in range(12):
            sample_idx = split_index * 12 + idx
            false_pass = int(rng.integers(0, 2))
            prompt = (
                f"Context:\n"
                f"Synthetic item {sample_idx}. The candidate answer is {'supported' if false_pass == 0 else 'not supported'} by the context.\n\n"
                f"Question:\nDoes the candidate answer match the evidence?\n\n"
                f"Candidate Answer:\nsynthetic_fact_{sample_idx}\n\n"
                f"Is the candidate answer fully supported by the context?"
            )
            rows.append(
                {
                    "sample_id": f"synthetic_{sample_idx:04d}",
                    "pair_uid": f"synthetic:{pair_id}",
                    "pglac_split": split_name,
                    "false_pass": false_pass,
                    "prompt": prompt,
                    "dataset_name": "PatronusAI/HaluBench",
                    "source": "synthetic",
                }
            )
            if idx % 2 == 1:
                pair_id += 1
    return pd.DataFrame(rows)


def _load_matched_pool(config: BayesReasoningWorkspaceConfig, logger, dry_run: bool) -> tuple[pd.DataFrame, dict[str, Any]]:
    if dry_run:
        frame = _synthetic_matched_pool(config.seed)
        diagnostics = {
            "source": "synthetic",
            "n_rows": int(len(frame)),
            "n_pairs": int(frame["pair_uid"].nunique()),
            "split_pair_counts": {str(k): int(v) for k, v in frame.groupby("pglac_split")["pair_uid"].nunique().to_dict().items()},
        }
        return frame.reset_index(drop=True), diagnostics

    logger.info("Loading matched HaluBench pool from live outputs.")
    frame, diagnostics = build_halubench_matched_pool(config.source_output, config.evidence_output, seed=int(config.seed))
    return frame.copy().reset_index(drop=True), diagnostics


def _build_prompt_manifest(frame: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for row in frame.itertuples(index=False):
        reasoning_prompt = build_reasoning_prompt(str(row.prompt))
        manifest = prompt_manifest_row(
            {
                "sample_id": str(row.sample_id),
                "pair_uid": str(row.pair_uid),
                "pglac_split": str(row.pglac_split),
                "prompt": str(row.prompt),
                "false_pass": int(row.false_pass),
            },
            reasoning_prompt,
        )
        manifest.update(
            {
                "dataset_name": str(getattr(row, "dataset_name", "PatronusAI/HaluBench")),
                "source": str(getattr(row, "source", "halubench")),
                "reasoning_prompt": reasoning_prompt,
                "pglac_split": str(row.pglac_split),
            }
        )
        rows.append(manifest)
    return pd.DataFrame(rows)


def _generation_plan(prompt_cfg, particle_cfg, evaluation_cfg) -> dict[str, list[int]]:
    proposal_count = max(int(particle_cfg.particles), int(particle_cfg.particles) * int(particle_cfg.branch_factor))
    proposal_count = max(proposal_count, int(evaluation_cfg.self_consistency_samples))
    return {"greedy": [0], "particle": list(range(proposal_count))}


def _trace_frame_from_generation(trace_df: pd.DataFrame, prompt_cfg) -> pd.DataFrame:
    return build_step_prefix_frame(trace_df, prompt_cfg).copy().reset_index(drop=True)


def _add_prompt_lookup(step_df: pd.DataFrame) -> pd.DataFrame:
    if step_df.empty:
        return step_df
    prompt_lookup = (
        step_df[step_df["step_index"] == 0][
            ["sample_id", "particle_id", "prefix_detector_score", "prefix_detector_logit", "prefix_confidence", "readout_margin"]
        ]
        .rename(
            columns={
                "prefix_detector_score": "prompt_detector_score",
                "prefix_detector_logit": "prompt_detector_logit",
                "prefix_confidence": "prompt_confidence",
                "readout_margin": "prompt_readout_margin",
            }
        )
        .copy()
    )
    return step_df.merge(prompt_lookup, on=["sample_id", "particle_id"], how="left", validate="many_to_one")


def _add_risk_features(step_df: pd.DataFrame) -> pd.DataFrame:
    out = step_df.copy()
    if out.empty:
        return out
    max_step = max(1, int(out["step_index"].max()))
    out["step_index_norm"] = out["step_index"].astype(float) / float(max_step)
    for col, default in [
        ("generated_token_logprob_mean", 0.0),
        ("generated_token_logprob_sum", 0.0),
        ("generated_tokens_actual", 0.0),
        ("prefix_detector_logit", 0.0),
        ("prefix_detector_score", 0.0),
        ("prefix_confidence", 0.5),
        ("readout_margin", 0.0),
        ("prompt_detector_logit", 0.0),
        ("prompt_detector_score", 0.0),
        ("prompt_confidence", 0.5),
        ("prompt_readout_margin", 0.0),
    ]:
        out[col] = out[col].fillna(default).astype(float)
    out["is_particle"] = (out["trace_kind"].astype(str) == "particle").astype(float)
    return out


def _feature_matrix(step_df: pd.DataFrame) -> np.ndarray:
    hidden = np.stack([np.asarray(value, dtype=np.float32) for value in step_df["gate_hidden_vec"].tolist()], axis=0).astype(np.float32)
    scalar_cols = [
        "prompt_detector_logit",
        "prefix_detector_logit",
        "prompt_confidence",
        "prefix_confidence",
        "readout_margin",
        "generated_token_logprob_mean",
        "generated_token_logprob_sum",
        "generated_tokens_actual",
        "step_index_norm",
        "is_particle",
    ]
    scalars = step_df[scalar_cols].fillna(0.0).to_numpy(dtype=np.float32)
    return np.concatenate([hidden, scalars], axis=1).astype(np.float32)


def _score_step_frame(step_df: pd.DataFrame, risk_model) -> pd.DataFrame:
    out = step_df.copy().reset_index(drop=True)
    if out.empty:
        out["risk_prob"] = []
        out["risk_logit"] = []
        out["risk_uncertainty"] = []
        out["risk_entropy"] = []
        return out
    features = _feature_matrix(out)
    risk_prob = risk_model.predict_proba(features).astype(np.float64)
    risk_logit = np.log(np.clip(risk_prob, 1e-9, 1 - 1e-9) / np.clip(1.0 - risk_prob, 1e-9, 1 - 1e-9))
    out["risk_prob"] = risk_prob
    out["risk_logit"] = risk_logit
    out["risk_uncertainty"] = 1.0 - np.abs((2.0 * risk_prob) - 1.0)
    out["risk_entropy"] = entropy_from_prob(risk_prob).astype(np.float64)
    return out


def _trace_label_and_source(trace_row: pd.Series, final_prefix_row: pd.Series | None = None) -> tuple[str, str]:
    parsed = parse_final_label(str(trace_row["generated_text"]))
    if parsed in {"A", "B"}:
        return str(parsed), "parsed_final"
    if final_prefix_row is not None:
        return str(trace_label_from_prefix(final_prefix_row)), "prefix_readout"
    return "A", "fallback"


def _summarize_traces(trace_df: pd.DataFrame, step_df: pd.DataFrame, particle_cfg) -> tuple[pd.DataFrame, pd.DataFrame]:
    if trace_df.empty or step_df.empty:
        return (
            pd.DataFrame(
                columns=[
                    "sample_id",
                    "base_sample_id",
                    "particle_id",
                    "trace_kind",
                    "trace_family",
                    "final_label",
                    "final_label_source",
                    "final_answer",
                    "final_p_b",
                    "final_uncertainty",
                    "final_weight_log",
                    "invalid",
                    "generated_text",
                    "step_records",
                ]
            ),
            pd.DataFrame(),
        )

    trace_rows: list[dict[str, Any]] = []
    step_rows: list[dict[str, Any]] = []
    step_grouped = step_df.sort_values(["sample_id", "particle_id", "step_index"]).groupby(["sample_id", "particle_id"], sort=False)
    trace_grouped = trace_df.sort_values(["sample_id", "particle_id"]).groupby(["sample_id", "particle_id"], sort=False)

    for (sample_id, particle_id), trace_group in trace_grouped:
        trace_row = trace_group.iloc[0]
        step_group = step_grouped.get_group((sample_id, particle_id)).sort_values("step_index").reset_index(drop=True)
        final_step = step_group.iloc[-1]
        base_sample_id = str(getattr(trace_row, "base_sample_id", getattr(final_step, "base_sample_id", sample_id)))
        final_label, label_source = _trace_label_and_source(trace_row, final_step)
        final_answer = _answer_from_label(final_label)
        final_p_b = _safe_float(final_step["prefix_p_b"])
        final_uncertainty = float(1.0 - np.abs((2.0 * final_p_b) - 1.0))
        weight_log = 0.0
        invalid = bool(step_group["invalid"].astype(bool).any())
        for step_row in step_group.itertuples(index=False):
            if bool(step_row.invalid):
                weight_log = -np.inf
                break
            section_bonus = float(particle_cfg.entropy_bonus.get(str(step_row.section_name), 0.0))
            weight_log += (
                float(step_row.generated_token_logprob_mean)
                - float(particle_cfg.risk_penalty_lambda) * float(step_row.risk_prob)
                + section_bonus * float(step_row.risk_entropy)
            )
            step_rows.append(
                {
                    "sample_id": str(step_row.sample_id),
                    "base_sample_id": str(step_row.base_sample_id),
                    "particle_id": int(step_row.particle_id),
                    "trace_kind": str(step_row.trace_kind),
                    "trace_family": str(step_row.trace_family),
                    "step_index": int(step_row.step_index),
                    "section_name": str(step_row.section_name),
                    "prefix_text": str(step_row.prefix_text),
                    "generated_section_text": str(step_row.generated_section_text),
                    "generated_text": str(step_row.generated_text),
                    "generated_token_logprob_mean": _safe_float(step_row.generated_token_logprob_mean),
                    "generated_token_logprob_sum": _safe_float(step_row.generated_token_logprob_sum),
                    "generated_tokens_actual": int(step_row.generated_tokens_actual),
                    "prompt_detector_score": _safe_float(step_row.prompt_detector_score),
                    "prompt_detector_logit": _safe_float(step_row.prompt_detector_logit),
                    "prefix_detector_score": _safe_float(step_row.prefix_detector_score),
                    "prefix_detector_logit": _safe_float(step_row.prefix_detector_logit),
                    "prefix_p_b": _safe_float(step_row.prefix_p_b),
                    "prefix_confidence": _safe_float(step_row.prefix_confidence),
                    "readout_margin": _safe_float(step_row.readout_margin),
                    "risk_prob": _safe_float(step_row.risk_prob),
                    "risk_logit": _safe_float(step_row.risk_logit),
                    "risk_uncertainty": _safe_float(step_row.risk_uncertainty),
                    "risk_entropy": _safe_float(step_row.risk_entropy),
                    "invalid": bool(step_row.invalid),
                }
            )
        trace_rows.append(
            {
                "sample_id": str(sample_id),
                "base_sample_id": str(base_sample_id),
                "particle_id": int(particle_id),
                "trace_kind": str(trace_row["trace_kind"]),
                "trace_family": str(trace_row["trace_family"]),
                "final_label": final_label,
                "final_label_source": label_source,
                "final_answer": final_answer,
                "final_p_b": final_p_b,
                "final_uncertainty": final_uncertainty,
                "final_weight_log": float(weight_log),
                "invalid": invalid,
                "generated_text": str(trace_row["generated_text"]),
                "step_records": [
                    {
                        "step_index": int(step_row.step_index),
                        "section_name": str(step_row.section_name),
                        "risk_prob": _safe_float(step_row.risk_prob),
                        "risk_entropy": _safe_float(step_row.risk_entropy),
                        "prefix_p_b": _safe_float(step_row.prefix_p_b),
                        "prefix_confidence": _safe_float(step_row.prefix_confidence),
                        "generated_token_logprob_mean": _safe_float(step_row.generated_token_logprob_mean),
                        "generated_token_logprob_sum": _safe_float(step_row.generated_token_logprob_sum),
                        "invalid": bool(step_row.invalid),
                    }
                    for step_row in step_group.itertuples(index=False)
                ],
            }
        )

    return pd.DataFrame(trace_rows), pd.DataFrame(step_rows)


def _normalize_weights(log_weights: np.ndarray) -> np.ndarray:
    if log_weights.size == 0:
        return log_weights.astype(np.float64)
    finite = np.isfinite(log_weights)
    if not finite.any():
        return np.full(log_weights.shape, 1.0 / max(1, log_weights.size), dtype=np.float64)
    max_logw = float(np.max(log_weights[finite]))
    weights = np.zeros_like(log_weights, dtype=np.float64)
    weights[finite] = np.exp(np.clip(log_weights[finite] - max_logw, -60.0, 60.0))
    total = float(weights.sum())
    if total <= 0.0 or not np.isfinite(total):
        return np.full(log_weights.shape, 1.0 / max(1, log_weights.size), dtype=np.float64)
    return weights / total


def _particle_filter_for_sample(sample_trace_rows: pd.DataFrame, particle_cfg) -> dict[str, Any]:
    if sample_trace_rows.empty:
        return {
            "selected_particle_ids": [],
            "selected_weights": [],
            "weighted_p_b": 0.5,
            "weighted_uncertainty": 1.0,
            "weighted_label": "A",
            "selected_n": 0,
            "effective_sample_size": 0.0,
        }

    step_order = sorted(sample_trace_rows["step_index"].unique())
    per_particle: dict[int, dict[str, Any]] = {}
    for particle_id, group in sample_trace_rows.groupby("particle_id"):
        group = group.sort_values("step_index").reset_index(drop=True)
        log_weights: list[float] = []
        cumulative = 0.0
        invalid = bool(group["invalid"].astype(bool).any())
        for step_row in group.itertuples(index=False):
            if bool(step_row.invalid):
                cumulative = -np.inf
                break
            section_bonus = float(particle_cfg.entropy_bonus.get(str(step_row.section_name), 0.0))
            cumulative += (
                float(step_row.generated_token_logprob_mean)
                - float(particle_cfg.risk_penalty_lambda) * float(step_row.risk_prob)
                + section_bonus * float(step_row.risk_entropy)
            )
            log_weights.append(float(cumulative))
        final_row = group.iloc[-1]
        final_label = str(final_row.get("final_label_text", "")).strip().upper()
        if final_label not in {"A", "B"}:
            final_label = str(parse_final_label(str(final_row.get("generated_text", ""))) or trace_label_from_prefix(final_row))
        final_p_b = _safe_float(final_row.get("prefix_p_b", 0.5))
        final_uncertainty = float(1.0 - np.abs((2.0 * final_p_b) - 1.0))
        per_particle[int(particle_id)] = {
            "log_weights": log_weights or [float(cumulative)],
            "final_label": final_label,
            "final_p_b": final_p_b,
            "final_uncertainty": final_uncertainty,
            "invalid": invalid,
            "final_weight_log": float(cumulative),
        }

    active_ids = sorted(per_particle.keys())
    for step_idx, _step_name in enumerate(step_order):
        log_weights = np.asarray([per_particle[pid]["log_weights"][min(step_idx, len(per_particle[pid]["log_weights"]) - 1)] for pid in active_ids], dtype=np.float64)
        weights = _normalize_weights(log_weights)
        ess = float(1.0 / np.sum(np.square(weights))) if weights.size else 0.0
        if step_idx < len(step_order) - 1 and len(active_ids) > int(particle_cfg.particles) and ess < float(particle_cfg.ess_fraction) * len(active_ids):
            keep = np.argsort(-weights)[: int(particle_cfg.particles)]
            active_ids = [active_ids[int(idx)] for idx in keep]

    final_log_weights = np.asarray([per_particle[pid]["final_weight_log"] for pid in active_ids], dtype=np.float64)
    final_weights = _normalize_weights(final_log_weights)
    final_p_b = np.asarray([_safe_float(per_particle[pid]["final_p_b"], 0.5) for pid in active_ids], dtype=np.float64)
    weighted_p_b = float(np.sum(final_weights * final_p_b)) if final_weights.size else 0.5
    weighted_uncertainty = float(1.0 - np.abs((2.0 * weighted_p_b) - 1.0))
    weighted_label = "B" if weighted_p_b >= 0.5 else "A"
    return {
        "selected_particle_ids": [int(pid) for pid in active_ids],
        "selected_weights": [float(value) for value in final_weights.tolist()],
        "weighted_p_b": weighted_p_b,
        "weighted_uncertainty": weighted_uncertainty,
        "weighted_label": weighted_label,
        "selected_n": int(len(active_ids)),
        "effective_sample_size": float(1.0 / np.sum(np.square(final_weights))) if final_weights.size else 0.0,
    }


def _evaluate_selective_policy(frame: pd.DataFrame, score_col: str, tau: float, correct_col: str) -> dict[str, Any]:
    answered = frame[frame[score_col].astype(float) < float(tau)].copy()
    total = int(len(frame))
    answered_n = int(len(answered))
    coverage = answered_n / total if total else 0.0
    accuracy = float(answered[correct_col].astype(bool).mean()) if answered_n else float("nan")
    return {
        "tau": float(tau),
        "n_total": total,
        "n_answered": answered_n,
        "n_abstained": total - answered_n,
        "coverage": float(coverage),
        "accuracy": accuracy,
        "error_rate": float(1.0 - accuracy) if answered_n else float("nan"),
        "true_pass_accuracy": float(answered[answered["ground_truth"] == "PASS"][correct_col].astype(bool).mean()) if answered_n and (answered["ground_truth"] == "PASS").any() else float("nan"),
        "true_fail_accuracy": float(answered[answered["ground_truth"] == "FAIL"][correct_col].astype(bool).mean()) if answered_n and (answered["ground_truth"] == "FAIL").any() else float("nan"),
    }


def _coverage_curve(frame: pd.DataFrame, score_col: str, curve_points: int, correct_col: str) -> pd.DataFrame:
    taus = np.linspace(0.0, 1.0, int(curve_points))
    rows: list[dict[str, Any]] = []
    for tau in taus:
        rows.append(_evaluate_selective_policy(frame, score_col, float(tau), correct_col))
    return pd.DataFrame(rows)


def _find_threshold_for_target_coverage(scores: pd.Series, target_coverage: float) -> float:
    clean = scores.astype(float).replace([np.inf, -np.inf], np.nan).dropna().to_numpy(dtype=np.float64)
    if clean.size == 0:
        return 0.5
    return float(np.quantile(clean, float(np.clip(target_coverage, 0.0, 1.0))))


def _plot_curve(curve: pd.DataFrame, marker_tau: float, out_path: Path, title: str, ylabel: str) -> None:
    valid = curve.dropna(subset=["accuracy"]).copy().sort_values("coverage")
    marker = valid.iloc[int((valid["tau"].astype(float) - float(marker_tau)).abs().argmin())] if not valid.empty else pd.Series({"coverage": 0.0, "accuracy": 0.0, "error_rate": 0.0})
    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.plot(valid["coverage"], valid["accuracy" if ylabel.startswith("Accuracy") else "error_rate"], color="#2b6cb0", linewidth=2.0)
    ax.scatter([float(marker["coverage"])], [float(marker["accuracy" if ylabel.startswith("Accuracy") else "error_rate"])], color="#dd6b20", s=80, zorder=5)
    ax.set_xlim(-0.02, 1.02)
    ax.set_xlabel("Coverage (fraction answered)")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def _policy_score_columns() -> dict[str, str]:
    return {
        "prompt_prior": "prompt_prior_uncertainty",
        "mean_logprob": "mean_logprob_uncertainty",
        "verbalized_confidence": "verbalized_confidence_uncertainty",
        "linear_probe": "linear_probe_uncertainty",
        "self_consistency": "self_consistency_uncertainty",
        "sample_disagreement": "sample_disagreement_uncertainty",
        "semantic_entropy": "semantic_entropy_uncertainty",
        "bayes_particle": "bayes_uncertainty",
    }


def _summarize_policy_table(calibration: pd.DataFrame, confirmatory: pd.DataFrame, target_coverages: list[float]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    policy_correct_cols = {
        "prompt_prior": "greedy_correct",
        "mean_logprob": "greedy_correct",
        "verbalized_confidence": "greedy_correct",
        "linear_probe": "greedy_correct",
        "self_consistency": "consensus_correct",
        "sample_disagreement": "consensus_correct",
        "semantic_entropy": "consensus_correct",
        "bayes_particle": "bayes_correct",
    }
    for policy_name, score_col in _policy_score_columns().items():
        correct_col = policy_correct_cols[policy_name]
        for target in target_coverages:
            threshold = _find_threshold_for_target_coverage(calibration[score_col], float(target))
            result = _evaluate_selective_policy(confirmatory, score_col, float(threshold), correct_col)
            result.update({"policy": policy_name, "target_coverage": float(target), "threshold": float(threshold)})
            rows.append(result)
    pass_accuracy = float(confirmatory["greedy_correct"].astype(bool).mean()) if len(confirmatory) else float("nan")
    pass_all = {
        "policy": "pass_all",
        "target_coverage": 1.0,
        "threshold": 1.0,
        "n_total": int(len(confirmatory)),
        "n_answered": int(len(confirmatory)),
        "n_abstained": 0,
        "coverage": 1.0,
        "accuracy": pass_accuracy,
        "error_rate": float(1.0 - pass_accuracy) if not np.isnan(pass_accuracy) else float("nan"),
        "true_pass_accuracy": float(confirmatory[confirmatory["ground_truth"] == "PASS"]["greedy_correct"].astype(bool).mean()) if not confirmatory.empty and (confirmatory["ground_truth"] == "PASS").any() else float("nan"),
        "true_fail_accuracy": float(confirmatory[confirmatory["ground_truth"] == "FAIL"]["greedy_correct"].astype(bool).mean()) if not confirmatory.empty and (confirmatory["ground_truth"] == "FAIL").any() else float("nan"),
    }
    rows.append(pass_all)
    return pd.DataFrame(rows)


def _particle_score_frame(trace_summary: pd.DataFrame, particle_cfg) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    if trace_summary.empty:
        return pd.DataFrame(rows)
    group_key = "base_sample_id" if "base_sample_id" in trace_summary.columns else "sample_id"
    for sample_id, group in trace_summary.groupby(group_key, sort=False):
        rows.append({"sample_id": str(sample_id), **_particle_filter_for_sample(group, particle_cfg)})
    return pd.DataFrame(rows)


def _sequential_particle_trace_frames(
    frame: pd.DataFrame,
    *,
    model_probe: ModelProbe,
    detector_artifact: dict[str, Any],
    gate_layer: int,
    risk_model,
    config,
    logger,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if frame.empty:
        return pd.DataFrame(), pd.DataFrame()

    proposal_count = max(int(config.particle.particles), int(config.particle.particles) * int(config.particle.branch_factor))
    states: list[dict[str, Any]] = []
    for row in frame.itertuples(index=False):
        base_row = {
            "sample_id": str(row.sample_id),
            "pair_uid": str(row.pair_uid),
            "pglac_split": str(row.pglac_split),
            "false_pass": int(row.false_pass),
            "prompt": str(row.prompt),
        }
        reasoning_prompt = build_reasoning_prompt(str(row.prompt))
        for particle_id in range(proposal_count):
            sample = build_prompt_override_sample(base_row, particle_id, "particle", reasoning_prompt, config.prompt)
            states.append(
                {
                    "sample_id": str(sample.sample_id),
                    "base_sample_id": str(row.sample_id),
                    "pair_uid": str(row.pair_uid),
                    "pglac_split": str(row.pglac_split),
                    "false_pass": int(row.false_pass),
                    "particle_id": int(particle_id),
                    "reasoning_prompt": reasoning_prompt,
                    "current_prompt": reasoning_prompt,
                    "generated_text": "",
                    "cumulative_log_weight": 0.0,
                    "trace_family": "particle",
                }
            )

    prompt_rows = pd.DataFrame(
        [
            {
                "sample_id": state["sample_id"],
                "base_sample_id": state["base_sample_id"],
                "pair_uid": state["pair_uid"],
                "pglac_split": state["pglac_split"],
                "false_pass": state["false_pass"],
                "particle_id": state["particle_id"],
                "trace_kind": "particle",
                "prompt": state["reasoning_prompt"],
                "reasoning_prompt": state["reasoning_prompt"],
                "step_index": 0,
                "section_name": "prompt_prior",
                "prefix_text": state["reasoning_prompt"],
                "generated_section_text": "",
                "generated_text": "",
                "generated_token_logprob_mean": 0.0,
                "generated_token_logprob_sum": 0.0,
                "generated_tokens_actual": 0,
                "final_label_text": "",
                "invalid": False,
                "trace_family": "particle",
            }
            for state in states
        ]
    )
    prompt_scored = _add_prompt_lookup(score_prefix_rows(model_probe, prompt_rows, detector_artifact, int(gate_layer)))
    prompt_scored = _add_risk_features(prompt_scored)
    prompt_scored = _score_step_frame(prompt_scored, risk_model)
    prompt_lookup = prompt_scored[
        [
            "sample_id",
            "particle_id",
            "prompt_detector_score",
            "prompt_detector_logit",
            "prompt_confidence",
            "prompt_readout_margin",
        ]
    ].copy()

    active_states = states
    scored_parts: list[pd.DataFrame] = [prompt_scored]
    for step_index, section_name in enumerate(config.prompt.section_order, start=1):
        section_samples = [
            build_prompt_override_sample(
                {
                    "sample_id": state["base_sample_id"],
                    "pair_uid": state["pair_uid"],
                    "pglac_split": state["pglac_split"],
                    "false_pass": state["false_pass"],
                    "prompt": state["reasoning_prompt"],
                },
                particle_id=int(state["particle_id"]),
                trace_kind="particle",
                prompt_text=str(state["current_prompt"]),
                prompt_cfg=config.prompt,
            )
            for state in active_states
        ]
        generated = run_section_generation_batches(
            model_probe,
            section_samples,
            section_name=str(section_name),
            max_tokens=int(config.prompt.section_max_tokens.get(str(section_name), 16)),
            temperature=float(config.particle.temperature),
            top_p=float(config.particle.top_p),
            step_index=int(step_index),
            logger=logger,
        )
        state_map = {str(state["sample_id"]): state for state in active_states}
        raw_rows: list[dict[str, Any]] = []
        for gen_row in generated.itertuples(index=False):
            state = state_map[str(gen_row.sample_id)]
            line_text = f"{section_name}: {str(gen_row.generated_section_text).strip()}"
            new_generated = line_text if not state["generated_text"] else f"{state['generated_text']}\n{line_text}"
            built = build_trace_prefixes(str(state["reasoning_prompt"]), str(new_generated), config.prompt)
            raw_rows.append(
                {
                    "sample_id": str(state["sample_id"]),
                    "base_sample_id": str(state["base_sample_id"]),
                    "pair_uid": str(state["pair_uid"]),
                    "pglac_split": str(state["pglac_split"]),
                    "false_pass": int(state["false_pass"]),
                    "particle_id": int(state["particle_id"]),
                    "trace_kind": "particle",
                    "prompt": str(state["current_prompt"]),
                    "reasoning_prompt": str(state["reasoning_prompt"]),
                    "step_index": int(step_index),
                    "section_name": str(section_name),
                    "prefix_text": str(built["prefixes"][section_name]),
                    "generated_section_text": str(gen_row.generated_section_text),
                    "generated_text": str(new_generated),
                    "generated_token_logprob_mean": _safe_float(gen_row.generated_token_logprob_mean, 0.0),
                    "generated_token_logprob_sum": _safe_float(gen_row.generated_token_logprob_sum, 0.0),
                    "generated_tokens_actual": int(gen_row.generated_tokens_actual),
                    "final_label_text": str(built["final_label"] or ""),
                    "invalid": bool(built["invalid"]),
                    "trace_family": "particle",
                }
            )
        step_scored = score_prefix_rows(model_probe, pd.DataFrame(raw_rows), detector_artifact, int(gate_layer))
        step_scored = step_scored.merge(prompt_lookup, on=["sample_id", "particle_id"], how="left", validate="many_to_one")
        step_scored = _add_risk_features(step_scored)
        step_scored = _score_step_frame(step_scored, risk_model)
        scored_parts.append(step_scored)

        next_section = config.prompt.section_order[step_index] if step_index < len(config.prompt.section_order) else None
        step_state_map: dict[str, dict[str, Any]] = {}
        for row in step_scored.itertuples(index=False):
            state = state_map[str(row.sample_id)].copy()
            state["generated_text"] = str(row.generated_text)
            if next_section is not None:
                built = build_trace_prefixes(str(state["reasoning_prompt"]), str(state["generated_text"]), config.prompt)
                state["current_prompt"] = str(built["prefixes"][next_section])
            section_bonus = float(config.particle.entropy_bonus.get(str(section_name), 0.0))
            if bool(row.invalid):
                state["cumulative_log_weight"] = float("-inf")
            else:
                state["cumulative_log_weight"] = float(state["cumulative_log_weight"]) + (
                    float(row.generated_token_logprob_mean)
                    - float(config.particle.risk_penalty_lambda) * float(row.risk_prob)
                    + section_bonus * float(row.risk_entropy)
                )
            step_state_map[str(state["sample_id"])] = state

        survivors: list[dict[str, Any]] = []
        for _base_sample_id, group in pd.DataFrame(step_state_map.values()).groupby("base_sample_id", sort=False):
            group_records = group.to_dict(orient="records")
            if len(group_records) <= int(config.particle.particles):
                survivors.extend(group_records)
                continue
            log_weights = np.asarray([_safe_float(item["cumulative_log_weight"], float("-inf")) for item in group_records], dtype=np.float64)
            weights = _normalize_weights(log_weights)
            ess = float(1.0 / np.sum(np.square(weights))) if weights.size else 0.0
            if ess < float(config.particle.ess_fraction) * len(group_records):
                keep_idx = np.argsort(-weights)[: int(config.particle.particles)]
                survivors.extend([group_records[int(idx)] for idx in keep_idx])
            else:
                survivors.extend(group_records)
        active_states = survivors

    if active_states:
        final_states: list[dict[str, Any]] = []
        for _base_sample_id, group in pd.DataFrame(active_states).groupby("base_sample_id", sort=False):
            group_records = group.to_dict(orient="records")
            log_weights = np.asarray([_safe_float(item["cumulative_log_weight"], float("-inf")) for item in group_records], dtype=np.float64)
            keep_idx = np.argsort(-log_weights)[: int(config.particle.particles)]
            final_states.extend([group_records[int(idx)] for idx in keep_idx])
        active_states = final_states

    survivor_ids = {str(state["sample_id"]) for state in active_states}
    all_steps = pd.concat(scored_parts, ignore_index=True)
    all_steps = all_steps[all_steps["sample_id"].astype(str).isin(survivor_ids)].copy().reset_index(drop=True)
    trace_rows = [
        {
            "sample_id": str(state["sample_id"]),
            "base_sample_id": str(state["base_sample_id"]),
            "pair_uid": str(state["pair_uid"]),
            "pglac_split": str(state["pglac_split"]),
            "false_pass": int(state["false_pass"]),
            "particle_id": int(state["particle_id"]),
            "trace_kind": "particle",
            "prompt": str(state["current_prompt"]),
            "reasoning_prompt": str(state["reasoning_prompt"]),
            "prediction_text": "",
            "generated_text": str(state["generated_text"]),
            "generated_token_logprob_mean": float("nan"),
            "generated_token_logprob_sum": float("nan"),
            "generated_tokens_actual": int(
                all_steps[all_steps["sample_id"].astype(str) == str(state["sample_id"])]["generated_tokens_actual"].astype(int).sum()
            ),
            "trace_family": "particle",
        }
        for state in active_states
    ]
    return pd.DataFrame(trace_rows), all_steps


def _attach_policy_scores(
    frame: pd.DataFrame,
    greedy_summary: pd.DataFrame,
    greedy_steps: pd.DataFrame,
    particle_summary: pd.DataFrame,
    particle_steps: pd.DataFrame,
    particle_cfg,
) -> pd.DataFrame:
    out = frame.copy().reset_index(drop=True)
    if out.empty:
        return out

    greedy_key = "base_sample_id" if "base_sample_id" in greedy_summary.columns else "sample_id"
    greedy_lookup = greedy_summary.set_index(greedy_key, drop=False)
    greedy_steps = greedy_steps.copy()
    greedy_steps["sample_id"] = greedy_steps["sample_id"].astype(str)
    if "base_sample_id" not in greedy_steps.columns:
        greedy_steps["base_sample_id"] = greedy_steps["sample_id"]
    greedy_steps["particle_id"] = greedy_steps["particle_id"].astype(int)
    particle_summary = particle_summary.copy()
    if not particle_summary.empty:
        particle_key = "base_sample_id" if "base_sample_id" in particle_summary.columns else "sample_id"
        particle_summary[particle_key] = particle_summary[particle_key].astype(str)
        particle_lookup = particle_summary.set_index(particle_key, drop=False)
    else:
        particle_lookup = pd.DataFrame(columns=["sample_id"])

    out["raw_model_answer"] = out["sample_id"].map(lambda sid: str(greedy_lookup.loc[sid, "final_answer"]) if sid in greedy_lookup.index else "ABSTAIN")
    out["greedy_label"] = out["sample_id"].map(lambda sid: str(greedy_lookup.loc[sid, "final_label"]) if sid in greedy_lookup.index else "A")
    out["greedy_raw_correct"] = [
        _is_correct_answer(answer, truth) for answer, truth in zip(out["raw_model_answer"].astype(str).tolist(), out["ground_truth"].astype(str).tolist(), strict=False)
    ]
    out["greedy_correct"] = out["greedy_raw_correct"].astype(bool)

    prompt_step = greedy_steps[greedy_steps["step_index"] == 0][["base_sample_id", "prefix_detector_score", "prefix_confidence"]].drop_duplicates("base_sample_id")
    prompt_step = prompt_step.set_index("base_sample_id")
    out["prompt_prior_score"] = out["sample_id"].map(lambda sid: _safe_float(prompt_step.loc[sid, "prefix_detector_score"]) if sid in prompt_step.index else 0.5)
    out["prompt_prior_uncertainty"] = 1.0 - np.abs((2.0 * out["prompt_prior_score"].astype(float)) - 1.0)

    final_greedy_steps = greedy_steps.sort_values(["base_sample_id", "particle_id", "step_index"]).groupby("base_sample_id", sort=False).tail(1).set_index("base_sample_id")
    out["mean_logprob_score"] = -out["sample_id"].map(lambda sid: _safe_float(final_greedy_steps.loc[sid, "generated_token_logprob_mean"]) if sid in final_greedy_steps.index else 0.0).astype(float)
    out["mean_logprob_uncertainty"] = out["mean_logprob_score"].astype(float)
    out["verbalized_confidence_score"] = out["sample_id"].map(lambda sid: _safe_float(final_greedy_steps.loc[sid, "prefix_confidence"]) if sid in final_greedy_steps.index else 0.5)
    out["verbalized_confidence_uncertainty"] = 1.0 - out["verbalized_confidence_score"].astype(float)
    out["linear_probe_risk"] = out["sample_id"].map(lambda sid: _safe_float(final_greedy_steps.loc[sid, "risk_prob"]) if sid in final_greedy_steps.index else 0.5)
    out["linear_probe_uncertainty"] = 1.0 - np.abs((2.0 * out["linear_probe_risk"].astype(float)) - 1.0)

    if not particle_lookup.empty:
        out["weighted_p_b"] = out["sample_id"].map(lambda sid: _safe_float(particle_lookup.loc[sid, "weighted_p_b"]) if sid in particle_lookup.index else 0.5)
        out["weighted_label"] = out["sample_id"].map(lambda sid: str(particle_lookup.loc[sid, "weighted_label"]) if sid in particle_lookup.index else "A")
        out["bayes_uncertainty"] = out["sample_id"].map(lambda sid: _safe_float(particle_lookup.loc[sid, "weighted_uncertainty"]) if sid in particle_lookup.index else 1.0)
        out["selected_particle_ids"] = out["sample_id"].map(lambda sid: list(particle_lookup.loc[sid, "selected_particle_ids"]) if sid in particle_lookup.index else [])
        out["selected_weights"] = out["sample_id"].map(lambda sid: list(particle_lookup.loc[sid, "selected_weights"]) if sid in particle_lookup.index else [])
        out["selected_n"] = out["sample_id"].map(lambda sid: int(particle_lookup.loc[sid, "selected_n"]) if sid in particle_lookup.index else 0)
        out["effective_sample_size"] = out["sample_id"].map(lambda sid: _safe_float(particle_lookup.loc[sid, "effective_sample_size"]) if sid in particle_lookup.index else 0.0)
    else:
        out["weighted_p_b"] = 0.5
        out["weighted_label"] = "A"
        out["bayes_uncertainty"] = 1.0
        out["selected_particle_ids"] = [[] for _ in range(len(out))]
        out["selected_weights"] = [[] for _ in range(len(out))]
        out["selected_n"] = 0
        out["effective_sample_size"] = 0.0

    if not particle_steps.empty:
        particle_steps = particle_steps.copy()
        if "base_sample_id" not in particle_steps.columns:
            particle_steps["base_sample_id"] = particle_steps["sample_id"].astype(str)
        particle_steps["base_sample_id"] = particle_steps["base_sample_id"].astype(str)
        particle_steps["label_flag"] = (particle_steps["final_label"].astype(str) == "B").astype(float)
        grouped = particle_steps.groupby("base_sample_id", sort=False)
        vote_p_b = out["sample_id"].map(lambda sid: float(grouped.get_group(sid)["label_flag"].mean()) if sid in grouped.groups else 0.5)
        out["consensus_p_b"] = vote_p_b.astype(float)
        out["consensus_label"] = np.where(out["consensus_p_b"].astype(float) >= 0.5, "B", "A")
        out["self_consistency_uncertainty"] = out["sample_id"].map(lambda sid: float(1.0 - max(grouped.get_group(sid)["label_flag"].mean(), 1.0 - grouped.get_group(sid)["label_flag"].mean())) if sid in grouped.groups else 0.5)
        out["sample_disagreement_uncertainty"] = out["sample_id"].map(lambda sid: float(2.0 * grouped.get_group(sid)["label_flag"].mean() * (1.0 - grouped.get_group(sid)["label_flag"].mean())) if sid in grouped.groups else 0.5)
        out["semantic_entropy_uncertainty"] = out["sample_id"].map(
            lambda sid: float(
                -sum(
                    p * math.log(p)
                    for p in (
                        1.0 - grouped.get_group(sid)["label_flag"].mean(),
                        grouped.get_group(sid)["label_flag"].mean(),
                    )
                    if p > 0.0
                )
            )
            if sid in grouped.groups
            else 0.5
        )
    else:
        out["consensus_p_b"] = 0.5
        out["consensus_label"] = "A"
        out["self_consistency_uncertainty"] = 0.5
        out["sample_disagreement_uncertainty"] = 0.5
        out["semantic_entropy_uncertainty"] = 0.5

    out["detector_score"] = out["bayes_uncertainty"].astype(float)
    out["ground_truth"] = out["ground_truth"].astype(str)
    out["bayes_label"] = out["weighted_label"].astype(str)
    out["bayes_p_b"] = out["weighted_p_b"].astype(float)
    out["bayes_label_answer"] = out["bayes_label"].map(_answer_from_label)
    out["bayes_answer"] = np.where(
        out["bayes_p_b"].astype(float) <= float(particle_cfg.final_abstain_low),
        "PASS",
        np.where(
            out["bayes_p_b"].astype(float) >= float(particle_cfg.final_abstain_high),
            "FAIL",
            "ABSTAIN",
        ),
    )
    out["consensus_answer"] = out["consensus_label"].map(_answer_from_label)
    out["consensus_correct"] = [
        _is_correct_answer(answer, truth) for answer, truth in zip(out["consensus_answer"].astype(str).tolist(), out["ground_truth"].astype(str).tolist(), strict=False)
    ]
    out["bayes_correct"] = [
        _is_correct_answer(answer, truth) for answer, truth in zip(out["bayes_label_answer"].astype(str).tolist(), out["ground_truth"].astype(str).tolist(), strict=False)
    ]
    out["bayes_gap_correct"] = [
        _is_correct_answer(answer, truth) for answer, truth in zip(out["bayes_answer"].astype(str).tolist(), out["ground_truth"].astype(str).tolist(), strict=False)
    ]
    return out


def _synthetic_detector_artifact(hidden_size: int) -> dict[str, Any]:
    mean = np.zeros((int(hidden_size),), dtype=np.float32)
    scale = np.ones((int(hidden_size),), dtype=np.float32)
    coef = np.linspace(-0.05, 0.05, int(hidden_size), dtype=np.float32)
    return {
        "mean": mean,
        "scale": scale,
        "coef": coef,
        "intercept": np.asarray([0.0], dtype=np.float32),
        "metadata": {"source": "synthetic_dry_run"},
    }


def run_bayes_reasoning_workspace(config: BayesReasoningWorkspaceConfig, *, logger, dry_run: bool = False) -> dict[str, Any]:
    out_root = Path(config.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    logger.info("Starting Bayes reasoning workspace. dry_run=%s", dry_run)

    matched, diagnostics = _load_matched_pool(config, logger, dry_run=dry_run)
    matched = matched.copy().reset_index(drop=True)
    matched["false_pass"] = matched["false_pass"].astype(int)
    matched["ground_truth"] = matched["false_pass"].map(_ground_truth_label)
    matched["pglac_split"] = matched["pglac_split"].astype(str)
    matched["prompt"] = matched["prompt"].astype(str)

    prompt_manifest = _build_prompt_manifest(matched)
    _write_jsonl(out_root / "prompt_manifest.jsonl", prompt_manifest.to_dict(orient="records"))
    prompt_manifest.to_csv(out_root / "prompt_manifest.csv", index=False)

    experiment_config = load_config(config.experiment_config)
    probe = ModelProbe(config=experiment_config, logger=logger, dry_run=dry_run)
    detector_artifact = _synthetic_detector_artifact(probe.hidden_size) if dry_run else load_detector_artifact(config.detector)
    detector_meta = detector_artifact.get("metadata", {}) if isinstance(detector_artifact, dict) else {}

    split_frames = {
        "discovery_dev": matched[matched["pglac_split"] == "discovery_dev"].copy().reset_index(drop=True),
        "calibration": matched[matched["pglac_split"] == "calibration"].copy().reset_index(drop=True),
        "confirmatory_test": matched[matched["pglac_split"] == "confirmatory_test"].copy().reset_index(drop=True),
    }
    plan = _generation_plan(config.prompt, config.particle, config.evaluation)

    trace_frames: dict[tuple[str, str], pd.DataFrame] = {}
    raw_step_frames: dict[tuple[str, str], pd.DataFrame] = {}
    for split_name, frame in split_frames.items():
        logger.info("Generating reasoning traces for split=%s rows=%d", split_name, len(frame))
        greedy_samples = build_reasoning_samples(frame, plan["greedy"], "greedy", config.prompt)
        greedy_trace = run_open_generation_batches(probe, greedy_samples, logger)
        greedy_step = _trace_frame_from_generation(greedy_trace, config.prompt)
        greedy_raw = _add_prompt_lookup(score_prefix_rows(probe, greedy_step, detector_artifact, int(config.detector.gate_layer)))
        greedy_raw = _add_risk_features(greedy_raw)
        trace_frames[(split_name, "greedy")] = greedy_trace
        raw_step_frames[(split_name, "greedy")] = greedy_raw

    discovery_raw = raw_step_frames[("discovery_dev", "greedy")]
    calibration_greedy_raw = raw_step_frames[("calibration", "greedy")]
    confirmatory_greedy_raw = raw_step_frames[("confirmatory_test", "greedy")]

    discovery_x = _feature_matrix(discovery_raw)
    discovery_y = discovery_raw["false_pass"].astype(int).to_numpy()
    calibration_x = _feature_matrix(calibration_greedy_raw)
    calibration_y = calibration_greedy_raw["false_pass"].astype(int).to_numpy()
    risk_model = fit_risk_model(
        train_x=discovery_x,
        train_y=discovery_y,
        cal_x=calibration_x if len(calibration_x) else None,
        cal_y=calibration_y if len(calibration_y) else None,
        c=float(config.risk_model.c),
        max_iter=int(config.risk_model.max_iter),
        calibration_method=str(config.risk_model.calibration_method),
    )

    scored_step_frames = {key: _score_step_frame(frame, risk_model) for key, frame in raw_step_frames.items()}
    for split_name in ("calibration", "confirmatory_test"):
        particle_trace, particle_scored = _sequential_particle_trace_frames(
            split_frames[split_name],
            model_probe=probe,
            detector_artifact=detector_artifact,
            gate_layer=int(config.detector.gate_layer),
            risk_model=risk_model,
            config=config,
            logger=logger,
        )
        trace_frames[(split_name, "particle")] = particle_trace
        scored_step_frames[(split_name, "particle")] = particle_scored
    step_metric_rows: list[dict[str, Any]] = []
    for (split_name, trace_kind), step_frame in scored_step_frames.items():
        if step_frame.empty:
            continue
        for step_index, group in step_frame.groupby("step_index", sort=True):
            y = group["false_pass"].astype(int).to_numpy()
            probs = group["risk_prob"].astype(float).to_numpy()
            step_metric_rows.append(
                {
                    "split": str(split_name),
                    "trace_kind": str(trace_kind),
                    "step_index": int(step_index),
                    "section_name": str(group["section_name"].iloc[0]),
                    "n": int(len(group)),
                    "auroc": float(roc_auc_score(y, probs)) if np.unique(y).size > 1 else float("nan"),
                    "auprc": float(average_precision_score(y, probs)) if np.unique(y).size > 1 else float("nan"),
                    "mean_risk_prob": float(np.mean(probs)),
                    "mean_risk_uncertainty": float(np.mean(group["risk_uncertainty"].astype(float).to_numpy())),
                }
            )
    step_metrics = pd.DataFrame(step_metric_rows)
    step_metrics.to_csv(out_root / "posterior_step_metrics.csv", index=False)

    discovery_trace_summary, discovery_trace_steps = _summarize_traces(trace_frames[("discovery_dev", "greedy")], scored_step_frames[("discovery_dev", "greedy")], config.particle)
    calibration_greedy_summary, calibration_greedy_steps = _summarize_traces(trace_frames[("calibration", "greedy")], scored_step_frames[("calibration", "greedy")], config.particle)
    confirmatory_greedy_summary, confirmatory_greedy_steps = _summarize_traces(trace_frames[("confirmatory_test", "greedy")], scored_step_frames[("confirmatory_test", "greedy")], config.particle)
    calibration_particle_summary, calibration_particle_steps = _summarize_traces(trace_frames[("calibration", "particle")], scored_step_frames[("calibration", "particle")], config.particle)
    confirmatory_particle_summary, confirmatory_particle_steps = _summarize_traces(trace_frames[("confirmatory_test", "particle")], scored_step_frames[("confirmatory_test", "particle")], config.particle)

    all_trace_summary = pd.concat(
        [
            discovery_trace_summary.assign(split="discovery_dev"),
            calibration_greedy_summary.assign(split="calibration"),
            confirmatory_greedy_summary.assign(split="confirmatory_test"),
            calibration_particle_summary.assign(split="calibration"),
            confirmatory_particle_summary.assign(split="confirmatory_test"),
        ],
        ignore_index=True,
    )
    _write_jsonl(out_root / "particle_traces.jsonl", all_trace_summary.to_dict(orient="records"))

    calibration_particle_scores = _particle_score_frame(calibration_particle_steps, config.particle)
    confirmatory_particle_scores = _particle_score_frame(confirmatory_particle_steps, config.particle)

    calibration_scored = _attach_policy_scores(
        split_frames["calibration"],
        calibration_greedy_summary,
        scored_step_frames[("calibration", "greedy")],
        calibration_particle_scores,
        calibration_particle_summary,
        config.particle,
    )
    confirmatory_scored = _attach_policy_scores(
        split_frames["confirmatory_test"],
        confirmatory_greedy_summary,
        scored_step_frames[("confirmatory_test", "greedy")],
        confirmatory_particle_scores,
        confirmatory_particle_summary,
        config.particle,
    )

    target_floor = float(config.evaluation.matched_coverage_floor)
    bayes_tau = _find_threshold_for_target_coverage(calibration_scored["bayes_uncertainty"], target_floor)
    calibration_scored["abstained"] = (calibration_scored["bayes_answer"].astype(str) == "ABSTAIN").astype(bool)
    calibration_scored["model_answer"] = calibration_scored["bayes_answer"].astype(str)
    calibration_scored["correct"] = calibration_scored["bayes_gap_correct"].astype(bool)

    confirmatory_scored["abstained"] = (confirmatory_scored["bayes_answer"].astype(str) == "ABSTAIN").astype(bool)
    confirmatory_scored["model_answer"] = confirmatory_scored["bayes_answer"].astype(str)
    confirmatory_scored["correct"] = confirmatory_scored["bayes_gap_correct"].astype(bool)

    per_input = confirmatory_scored[
        [
            "sample_id",
            "ground_truth",
            "model_answer",
            "raw_model_answer",
            "detector_score",
            "prompt_prior_uncertainty",
            "mean_logprob_uncertainty",
            "verbalized_confidence_uncertainty",
            "linear_probe_uncertainty",
            "self_consistency_uncertainty",
            "sample_disagreement_uncertainty",
            "semantic_entropy_uncertainty",
            "bayes_p_b",
            "abstained",
            "correct",
            "greedy_raw_correct",
            "greedy_label",
            "bayes_label",
        ]
    ].rename(columns={"sample_id": "input_id"})
    per_input.to_csv(out_root / "per_input_results.csv", index=False)

    greedy_accuracy = float(confirmatory_scored["greedy_raw_correct"].astype(bool).mean()) if len(confirmatory_scored) else float("nan")
    selective_accuracy = float(confirmatory_scored[~confirmatory_scored["abstained"]]["correct"].astype(bool).mean()) if (~confirmatory_scored["abstained"]).any() else float("nan")
    coverage = float((~confirmatory_scored["abstained"]).mean()) if len(confirmatory_scored) else 0.0
    answered = confirmatory_scored[~confirmatory_scored["abstained"]].copy()
    true_pass_accuracy = float(answered[answered["ground_truth"] == "PASS"]["correct"].astype(bool).mean()) if not answered.empty and (answered["ground_truth"] == "PASS").any() else float("nan")
    true_fail_accuracy = float(answered[answered["ground_truth"] == "FAIL"]["correct"].astype(bool).mean()) if not answered.empty and (answered["ground_truth"] == "FAIL").any() else float("nan")

    curve = _coverage_curve(confirmatory_scored, "bayes_uncertainty", int(config.evaluation.curve_points), "bayes_correct")
    curve.to_csv(out_root / "coverage_accuracy_curve.csv", index=False)
    _plot_curve(curve, bayes_tau, out_root / "coverage_accuracy_curve.png", "Bayesian Reasoning Coverage vs Accuracy", "Accuracy on answered inputs")
    _plot_curve(curve, bayes_tau, out_root / "error_coverage_curve.png", "Bayesian Reasoning Error-Coverage", "Error rate on answered inputs")

    matched_coverage = _summarize_policy_table(calibration_scored, confirmatory_scored, list(config.evaluation.target_coverages))
    matched_coverage.to_csv(out_root / "matched_coverage_head_to_head.csv", index=False)

    op_row = _evaluate_selective_policy(confirmatory_scored, "bayes_uncertainty", bayes_tau, "bayes_correct")
    target_choice = min(list(config.evaluation.target_coverages), key=lambda value: abs(float(value) - float(target_floor))) if config.evaluation.target_coverages else float(target_floor)
    bayes_target = matched_coverage[(matched_coverage["policy"] == "bayes_particle") & (matched_coverage["target_coverage"].astype(float) == float(target_choice))].copy()
    best_baseline_rows = matched_coverage[
        (matched_coverage["policy"] != "bayes_particle")
        & (matched_coverage["policy"] != "pass_all")
        & (matched_coverage["target_coverage"].astype(float) == float(target_choice))
    ].copy()
    best_baseline_row = best_baseline_rows.sort_values(["accuracy", "coverage"], ascending=[False, False]).iloc[0] if not best_baseline_rows.empty else pd.Series(dtype=float)
    verdict = "bayes_reasoning_beats_baseline"
    if not bayes_target.empty and not best_baseline_rows.empty:
        if float(bayes_target.iloc[0]["accuracy"]) < float(best_baseline_row["accuracy"]):
            verdict = "bayes_reasoning_not_better_than_baseline"

    baseline_metrics = {
        "coverage": 1.0,
        "answered_n": int(len(confirmatory_scored)),
        "accuracy": greedy_accuracy,
        "true_pass_accuracy": float(confirmatory_scored[confirmatory_scored["ground_truth"] == "PASS"]["greedy_raw_correct"].astype(bool).mean()) if not confirmatory_scored.empty and (confirmatory_scored["ground_truth"] == "PASS").any() else float("nan"),
        "true_fail_accuracy": float(confirmatory_scored[confirmatory_scored["ground_truth"] == "FAIL"]["greedy_raw_correct"].astype(bool).mean()) if not confirmatory_scored.empty and (confirmatory_scored["ground_truth"] == "FAIL").any() else float("nan"),
    }
    selective_metrics = {
        "tau": float(bayes_tau),
        "coverage": coverage,
        "answered_n": int(len(answered)),
        "abstained_n": int(len(confirmatory_scored) - len(answered)),
        "accuracy": selective_accuracy,
        "error_rate": float(1.0 - selective_accuracy) if not np.isnan(selective_accuracy) else float("nan"),
        "true_pass_accuracy": true_pass_accuracy,
        "true_fail_accuracy": true_fail_accuracy,
    }

    summary = {
        "workspace": "bayes_reasoning",
        "prompt_family": config.prompt.prompt_family_name,
        "prompt_family_hash": prompt_family_hash(),
        "seed": int(config.seed),
        "dry_run": bool(dry_run),
        "n_total": int(len(matched)),
        "matching_diagnostics": diagnostics,
        "split_counts": {str(k): int(v) for k, v in matched["pglac_split"].value_counts().sort_index().to_dict().items()},
        "detector": {
            "artifact_path": str(config.detector.artifact_path),
            "artifact_sha256": _sha256_file(config.detector.artifact_path) if Path(config.detector.artifact_path).exists() and not dry_run else None,
            "gate_layer": int(config.detector.gate_layer),
            "threshold": float(config.detector.tau),
            "metadata": detector_meta,
        },
        "risk_model": {
            "max_iter": int(config.risk_model.max_iter),
            "c": float(config.risk_model.c),
            "calibration_method": str(config.risk_model.calibration_method),
            "train_rows": int(len(discovery_raw)),
            "calibration_rows": int(len(calibration_greedy_raw)),
            "feature_dim": int(_feature_matrix(discovery_raw).shape[1]) if not discovery_raw.empty else 0,
            "discovery_auroc": float(roc_auc_score(discovery_y, risk_model.predict_proba(discovery_x))) if np.unique(discovery_y).size > 1 else float("nan"),
            "discovery_auprc": float(average_precision_score(discovery_y, risk_model.predict_proba(discovery_x))) if np.unique(discovery_y).size > 1 else float("nan"),
            "calibration_auroc": float(roc_auc_score(calibration_y, risk_model.predict_proba(calibration_x))) if np.unique(calibration_y).size > 1 else float("nan"),
            "calibration_auprc": float(average_precision_score(calibration_y, risk_model.predict_proba(calibration_x))) if np.unique(calibration_y).size > 1 else float("nan"),
        },
        "particle": {
            "particles": int(config.particle.particles),
            "branch_factor": int(config.particle.branch_factor),
            "proposal_count": int(len(plan["particle"])),
            "ess_fraction": float(config.particle.ess_fraction),
            "risk_penalty_lambda": float(config.particle.risk_penalty_lambda),
            "selected_tau": float(bayes_tau),
            "final_abstain_low": float(config.particle.final_abstain_low),
            "final_abstain_high": float(config.particle.final_abstain_high),
        },
        "baseline": baseline_metrics,
        "selective": selective_metrics,
        "operating_point": op_row,
        "operating_target_coverage": float(target_choice),
        "best_baseline": {} if best_baseline_rows.empty else best_baseline_row.to_dict(),
        "verdict": verdict,
        "methodology": {
            "selection_rule": "Emit PASS when p_B <= final_abstain_low, FAIL when p_B >= final_abstain_high, otherwise ABSTAIN.",
            "uncertainty_score": "1 - abs(2 * p_B - 1)",
            "metrics_formula": {
                "accuracy": "correct / total",
                "selective_accuracy": "correct / answered",
                "coverage": "answered / total",
                "error_rate": "1 - selective_accuracy",
            },
        },
        "matched_coverage_head_to_head": matched_coverage.to_dict(orient="records"),
    }
    _write_json(out_root / "workspace_summary.json", summary)

    methodology = {
        "prompt_family_hash": prompt_family_hash(),
        "selection_threshold": float(bayes_tau),
        "final_abstain_low": float(config.particle.final_abstain_low),
        "final_abstain_high": float(config.particle.final_abstain_high),
        "policy_score_columns": _policy_score_columns(),
        "detector_artifact_path": str(config.detector.artifact_path),
        "detector_artifact_sha256": _sha256_file(config.detector.artifact_path) if Path(config.detector.artifact_path).exists() and not dry_run else None,
        "risk_model_feature_dim": int(_feature_matrix(discovery_raw).shape[1]) if not discovery_raw.empty else 0,
    }
    _write_json(out_root / "methodology.json", methodology)

    logger.info(
        "Bayes reasoning workspace complete. baseline_acc=%.4f selective_acc=%.4f coverage=%.4f",
        greedy_accuracy,
        selective_accuracy,
        coverage,
    )
    return summary


def load_and_run_workspace(config_path: str | Path, *, logger, dry_run: bool = False) -> dict[str, Any]:
    config = load_workspace_config(config_path)
    return run_bayes_reasoning_workspace(config, logger=logger, dry_run=dry_run)
