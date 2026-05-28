
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy import stats
from sklearn.linear_model import LogisticRegression, Ridge

from .config import load_config
from .evaluation import _permutation_delta_metric
from .evidence_readout import (
    _evaluate_layer_scan,
    _match_predicted_pass_cases,
    _metric_from_scores,
    _standardize_apply,
    _standardize_fit,
    cache_prompt_end_hidden_states,
    load_completed_run_inputs,
)
from .model_probe import ModelProbe


@dataclass
class ModelLawResult:
    model_key: str
    model_name: str
    status: str
    successful: bool
    passed_primary: bool
    panel_bucket: str
    summary: dict[str, Any]


def _write_json(path: str | Path, payload: dict[str, Any]) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=True)


def _safe_float(value: Any) -> float:
    try:
        return float(value)
    except Exception:
        return float("nan")


def _softmax_rows(logits: np.ndarray) -> np.ndarray:
    x = np.asarray(logits, dtype=np.float64)
    x = x - np.max(x, axis=1, keepdims=True)
    exp = np.exp(x)
    denom = np.clip(exp.sum(axis=1, keepdims=True), 1e-12, None)
    return exp / denom


def _entropy_rows(probs: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-12, 1.0)
    return -(p * np.log(p)).sum(axis=1)


def _stratified_subset_indices(y: np.ndarray, max_samples: int, seed: int) -> np.ndarray:
    if max_samples <= 0 or max_samples >= len(y):
        return np.arange(len(y), dtype=np.int32)
    rng = np.random.default_rng(int(seed))
    classes = sorted(int(x) for x in np.unique(y).tolist())
    class_indices = {cls: np.where(y == cls)[0] for cls in classes}
    target_counts: dict[int, int] = {}
    base_total = 0
    for cls in classes:
        frac = len(class_indices[cls]) / max(1, len(y))
        count = int(np.floor(frac * max_samples))
        target_counts[cls] = min(len(class_indices[cls]), count)
        base_total += target_counts[cls]
    remaining = max_samples - base_total
    remainders = []
    for cls in classes:
        frac = len(class_indices[cls]) / max(1, len(y))
        desired = frac * max_samples
        remainder = desired - np.floor(desired)
        slack = len(class_indices[cls]) - target_counts[cls]
        remainders.append((float(remainder), int(slack), cls))
    for _, slack, cls in sorted(remainders, key=lambda item: (-item[0], -item[1], item[2])):
        if remaining <= 0:
            break
        if slack <= 0:
            continue
        target_counts[cls] += 1
        remaining -= 1
    chosen: list[np.ndarray] = []
    for cls in classes:
        idx = class_indices[cls].copy()
        rng.shuffle(idx)
        chosen.append(np.sort(idx[: target_counts[cls]]))
    return np.sort(np.concatenate(chosen, axis=0).astype(np.int32))


def _split_class_indices(indices: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(indices)
    n_dev = int(round(n * 0.4))
    n_cal = int(round(n * 0.2))
    n_dev = min(n_dev, n)
    n_cal = min(n_cal, max(0, n - n_dev))
    n_test = max(0, n - n_dev - n_cal)
    dev = indices[:n_dev]
    cal = indices[n_dev : n_dev + n_cal]
    test = indices[n_dev + n_cal : n_dev + n_cal + n_test]
    return dev, cal, test


def build_shared_split_manifest(
    hall_df: pd.DataFrame,
    output_root: str | Path,
    seed: int = 20260309,
    max_samples: int = 0,
) -> pd.DataFrame:
    source = hall_df.copy().reset_index(drop=True)
    y = source["answer_index"].astype(int).to_numpy()
    subset_idx = _stratified_subset_indices(y, max_samples=int(max_samples), seed=int(seed))
    source = source.iloc[subset_idx].copy().reset_index(drop=True)
    y = source["answer_index"].astype(int).to_numpy()
    rng = np.random.default_rng(int(seed))
    split_names = np.empty(len(source), dtype=object)
    for cls in sorted(np.unique(y).tolist()):
        cls_idx = np.where(y == int(cls))[0]
        rng.shuffle(cls_idx)
        dev_idx, cal_idx, test_idx = _split_class_indices(cls_idx)
        split_names[dev_idx] = "discovery_dev"
        split_names[cal_idx] = "calibration"
        split_names[test_idx] = "confirmatory_test"
    split_df = source[["sample_id", "answer_index", "prompt", "manifest_order"]].copy()
    split_df["law_split"] = split_names.tolist()
    split_df["law_order"] = np.arange(len(split_df), dtype=np.int32)
    payload = {
        "seed": int(seed),
        "max_samples": int(max_samples),
        "n_total": int(len(split_df)),
        "counts": {str(k): int(v) for k, v in split_df["law_split"].value_counts().sort_index().to_dict().items()},
        "rows": split_df[["sample_id", "answer_index", "law_split", "law_order"]].to_dict(orient="records"),
    }
    _write_json(Path(output_root) / "split_manifest.json", payload)
    return split_df


def _make_model_frame(base_hall_df: pd.DataFrame, cache) -> pd.DataFrame:
    df = base_hall_df.copy().reset_index(drop=True)
    option_logits = cache.option_logits.astype(np.float64)
    probs = _softmax_rows(option_logits)
    prediction_index = np.argmax(option_logits, axis=1).astype(np.int32)
    df["prediction_index"] = prediction_index
    df["prompt_prediction_index"] = prediction_index
    df["confidence"] = probs[np.arange(len(df)), prediction_index]
    df["entropy"] = _entropy_rows(probs)
    df["prompt_b_minus_a_margin"] = option_logits[:, 1] - option_logits[:, 0]
    df["prompt_logit_margin"] = np.abs(df["prompt_b_minus_a_margin"].to_numpy(dtype=np.float64))
    df["recomputed_readout_margin"] = cache.readout_margin.astype(np.float64)
    df["false_pass"] = ((df["answer_index"].astype(int) == 1) & (df["prediction_index"].astype(int) == 0)).astype(int)
    df["false_fail"] = ((df["answer_index"].astype(int) == 0) & (df["prediction_index"].astype(int) == 1)).astype(int)
    return df


def _fit_logistic_predict(train_x: np.ndarray, train_y: np.ndarray, eval_x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, np.ndarray, np.ndarray]:
    mean, scale = _standardize_fit(train_x)
    x_train = _standardize_apply(train_x, mean, scale)
    x_eval = _standardize_apply(eval_x, mean, scale)
    clf = LogisticRegression(max_iter=4000, class_weight="balanced")
    clf.fit(x_train, train_y.astype(np.int32))
    prob = clf.predict_proba(x_eval)[:, 1].astype(np.float64)
    score = clf.decision_function(x_eval).astype(np.float64)
    coef_std = clf.coef_[0].astype(np.float64)
    coef_raw = coef_std / np.maximum(scale.astype(np.float64), 1e-9)
    intercept_raw = float(clf.intercept_[0] - np.dot(mean.astype(np.float64) / np.maximum(scale.astype(np.float64), 1e-9), coef_std))
    return prob, score, coef_raw.astype(np.float64), intercept_raw, mean.astype(np.float64), scale.astype(np.float64)


def _paired_rate_ci(control: np.ndarray, treat: np.ndarray, seed: int, n_boot: int = 1000) -> tuple[float, float, float]:
    control = control.astype(np.float64)
    treat = treat.astype(np.float64)
    diff = control - treat
    point = float(np.mean(diff))
    rng = np.random.default_rng(int(seed))
    boots = []
    for _ in range(max(200, int(n_boot))):
        idx = rng.integers(0, len(diff), size=len(diff))
        boots.append(float(np.mean(diff[idx])))
    low, high = np.quantile(np.asarray(boots, dtype=np.float64), [0.025, 0.975]).tolist()
    return point, float(low), float(high)


def _paired_sign_p(control: np.ndarray, treat: np.ndarray) -> tuple[int, int, float]:
    improved = int(np.sum((control == 1) & (treat == 0)))
    worsened = int(np.sum((control == 0) & (treat == 1)))
    discordant = improved + worsened
    if discordant <= 0:
        return improved, worsened, 1.0
    p_value = float(stats.binomtest(improved, discordant, p=0.5, alternative="greater").pvalue)
    return improved, worsened, p_value


def _simulate_readout_intervention(
    hidden_final: np.ndarray,
    answer_index: np.ndarray,
    diff: np.ndarray,
    bias: float,
    condition: str,
    delta: float,
    alpha_max: float,
    random_seed: int,
    custom_direction: Optional[np.ndarray] = None,
    custom_alpha: Optional[float] = None,
) -> pd.DataFrame:
    hidden = hidden_final.astype(np.float64)
    y = answer_index.astype(np.int32)
    diff = diff.astype(np.float64)
    diff_unit = diff / (np.linalg.norm(diff) + 1e-9)
    margin_before = hidden @ diff + float(bias)
    pred_before = (margin_before > 0.0).astype(np.int32)

    if condition == "control":
        hidden_after = hidden.copy()
        alpha = np.zeros(len(hidden), dtype=np.float64)
    else:
        if custom_direction is not None:
            base_direction = np.asarray(custom_direction, dtype=np.float64)
            base_direction = base_direction / (np.linalg.norm(base_direction) + 1e-9)
            directions = np.repeat(base_direction[None, :], len(hidden), axis=0)
        elif condition == "random_constant":
            rng = np.random.default_rng(int(random_seed))
            directions = rng.normal(size=hidden.shape).astype(np.float64)
            directions = directions / (np.linalg.norm(directions, axis=1, keepdims=True) + 1e-9)
        else:
            directions = np.repeat(diff_unit[None, :], len(hidden), axis=0)

        if custom_alpha is not None:
            alpha = np.full(len(hidden), float(custom_alpha), dtype=np.float64)
        else:
            target_margin = np.full(len(hidden), abs(float(delta)), dtype=np.float64)
            denom = np.sum(directions * diff[None, :], axis=1)
            alpha = np.zeros(len(hidden), dtype=np.float64)
            valid = np.abs(denom) > 1e-9
            alpha[valid] = (target_margin[valid] - margin_before[valid]) / denom[valid]
            alpha = np.clip(alpha, -abs(float(alpha_max)), abs(float(alpha_max)))
        hidden_after = hidden + alpha[:, None] * directions

    margin_after = hidden_after @ diff + float(bias)
    pred_after = (margin_after > 0.0).astype(np.int32)
    return pd.DataFrame(
        {
            "margin_before": margin_before.astype(np.float64),
            "margin_after": margin_after.astype(np.float64),
            "prediction_before": pred_before.astype(np.int32),
            "prediction_after": pred_after.astype(np.int32),
            "answer_index": y.astype(np.int32),
            "false_pass_before": ((y == 1) & (pred_before == 0)).astype(np.int32),
            "false_pass_after": ((y == 1) & (pred_after == 0)).astype(np.int32),
            "false_fail_before": ((y == 0) & (pred_before == 1)).astype(np.int32),
            "false_fail_after": ((y == 0) & (pred_after == 1)).astype(np.int32),
            "alpha": alpha.astype(np.float64),
        }
    )


def _select_boundary_threshold(
    cal_df: pd.DataFrame,
    cal_hidden_final: np.ndarray,
    diff: np.ndarray,
    bias: float,
    delta: float,
    alpha_max: float,
    seed: int,
) -> tuple[float, pd.DataFrame]:
    pred_pass = cal_df[cal_df["prediction_index"].astype(int) == 0].copy().reset_index(drop=True)
    if pred_pass.empty:
        return float("inf"), pd.DataFrame()
    abs_margin = np.abs(pred_pass["recomputed_readout_margin"].to_numpy(dtype=np.float64))
    hidden = cal_hidden_final[pred_pass.index.to_numpy(dtype=np.int32)]
    candidates = [0.10, 0.15, 0.20, 0.25, 0.30, 0.40]
    rows = []
    best_threshold = None
    best_gain = -np.inf
    for q in candidates:
        threshold = float(np.quantile(abs_margin, q))
        mask = abs_margin <= threshold
        cohort = pred_pass[mask].copy().reset_index(drop=True)
        if len(cohort) < 25:
            continue
        cohort_hidden = hidden[mask]
        ctrl = _simulate_readout_intervention(cohort_hidden, cohort["answer_index"].to_numpy(), diff, bias, "control", delta, alpha_max, seed)
        steer = _simulate_readout_intervention(cohort_hidden, cohort["answer_index"].to_numpy(), diff, bias, "steer_escape_constant", delta, alpha_max, seed)
        rand = _simulate_readout_intervention(cohort_hidden, cohort["answer_index"].to_numpy(), diff, bias, "random_constant", delta, alpha_max, seed + 17)
        fp_gain = float(ctrl["false_pass_after"].mean() - steer["false_pass_after"].mean())
        ff_delta = float(steer["false_fail_after"].mean() - ctrl["false_fail_after"].mean())
        rand_gain = float(ctrl["false_pass_after"].mean() - rand["false_pass_after"].mean())
        rows.append({"quantile": q, "threshold": threshold, "n": int(len(cohort)), "fp_gain": fp_gain, "ff_delta": ff_delta, "random_fp_gain": rand_gain})
        if ff_delta <= 0.03 and (fp_gain - rand_gain) > -1e-9 and fp_gain > best_gain:
            best_gain = fp_gain
            best_threshold = threshold
    if best_threshold is None:
        best_threshold = float(np.quantile(abs_margin, 0.20))
    return float(best_threshold), pd.DataFrame(rows)

def _evaluate_clause_b(
    cohort_df: pd.DataFrame,
    hidden_final: np.ndarray,
    diff: np.ndarray,
    bias: float,
    delta: float,
    alpha_max: float,
    seed: int,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    answer_index = cohort_df["answer_index"].astype(int).to_numpy()
    control = _simulate_readout_intervention(hidden_final, answer_index, diff, bias, "control", delta, alpha_max, seed)
    steer = _simulate_readout_intervention(hidden_final, answer_index, diff, bias, "steer_escape_constant", delta, alpha_max, seed)
    random_runs = []
    for offset, random_seed in enumerate([11, 23, 37]):
        rand = _simulate_readout_intervention(hidden_final, answer_index, diff, bias, "random_constant", delta, alpha_max, seed + random_seed + offset)
        rand["condition"] = f"random_constant_seed_{random_seed}"
        random_runs.append(rand)
    random_df = pd.concat(random_runs, ignore_index=True) if random_runs else pd.DataFrame()
    control["condition"] = "control"
    steer["condition"] = "steer_escape_constant"
    results = pd.concat([control, steer, random_df], ignore_index=True)

    fp_point, fp_low, fp_high = _paired_rate_ci(control["false_pass_after"].to_numpy(), steer["false_pass_after"].to_numpy(), seed=seed + 501)
    improved, worsened, p_value = _paired_sign_p(control["false_pass_after"].to_numpy(), steer["false_pass_after"].to_numpy())
    ff_delta = float(steer["false_fail_after"].mean() - control["false_fail_after"].mean())
    ff_added = int(steer["false_fail_after"].sum() - control["false_fail_after"].sum())
    true_pass_mask = answer_index == 0
    if bool(np.any(true_pass_mask)):
        true_pass_ff_delta = float(steer.loc[true_pass_mask, "false_fail_after"].mean() - control.loc[true_pass_mask, "false_fail_after"].mean())
    else:
        true_pass_ff_delta = float("nan")
    random_rates = random_df.groupby("condition")["false_pass_after"].mean().to_dict() if not random_df.empty else {}
    random_best_rate = float(min(random_rates.values())) if random_rates else float("nan")
    steer_rate = float(steer["false_pass_after"].mean())
    ctrl_rate = float(control["false_pass_after"].mean())
    steer_gain = ctrl_rate - steer_rate
    random_gain = ctrl_rate - random_best_rate if random_best_rate == random_best_rate else 0.0
    negative_control_ok = bool((steer_gain - random_gain) > 0.02)
    summary = {
        "n_eval": int(len(cohort_df)),
        "false_pass_rate_control": ctrl_rate,
        "false_pass_rate_steer_escape": steer_rate,
        "false_pass_reduction": steer_gain,
        "false_pass_reduction_ci_low": fp_low,
        "false_pass_reduction_ci_high": fp_high,
        "false_pass_improved": improved,
        "false_pass_worsened": worsened,
        "false_pass_p_value": p_value,
        "false_fail_rate_delta": ff_delta,
        "false_fail_added_count": ff_added,
        "true_pass_false_fail_rate_delta": true_pass_ff_delta,
        "negative_control_best_false_pass_rate": random_best_rate,
        "negative_control_ok": negative_control_ok,
        "clause_b_pass": bool(steer_gain > 0.0 and p_value < 0.05 and ff_delta <= 0.03 and negative_control_ok),
    }
    return results, summary


def _build_decoupled_quadrant(matched_df: pd.DataFrame) -> dict[str, Any]:
    if matched_df.empty:
        return {
            "matched_pairs": 0,
            "decoupled_quadrant_enrichment": float("nan"),
            "decoupled_quadrant_fisher_p": float("nan"),
        }
    fp = matched_df[matched_df["match_role"] == "false_pass"].copy()
    tp = matched_df[matched_df["match_role"] == "true_pass"].copy()
    fp_flag = fp["probe_prob"] >= 0.5
    tp_flag = tp["probe_prob"] >= 0.5
    fp_count = int(fp_flag.sum())
    tp_count = int(tp_flag.sum())
    fp_base = max(1, len(fp))
    tp_base = max(1, len(tp))
    enrichment = float((fp_count / fp_base) / max(tp_count / tp_base, 1e-9))
    table = np.array([[fp_count, fp_base - fp_count], [tp_count, tp_base - tp_count]], dtype=np.int32)
    try:
        _, fisher_p = stats.fisher_exact(table, alternative="greater")
    except Exception:
        fisher_p = np.nan
    return {
        "matched_pairs": int(len(fp)),
        "decoupled_quadrant_enrichment": enrichment,
        "decoupled_quadrant_fisher_p": float(fisher_p),
        "false_pass_decoupled_rate": float(fp_count / fp_base),
        "true_pass_decoupled_rate": float(tp_count / tp_base),
    }


def _fit_bridge_direction(hidden_dev_best: np.ndarray, hidden_dev_final: np.ndarray, coef_best_raw: np.ndarray) -> np.ndarray:
    ridge = Ridge(alpha=1.0, fit_intercept=True)
    ridge.fit(hidden_dev_best.astype(np.float32), hidden_dev_final.astype(np.float32))
    direction = ridge.coef_.T @ coef_best_raw.astype(np.float64)
    direction = direction.astype(np.float64)
    norm = np.linalg.norm(direction)
    if norm <= 1e-9:
        return np.zeros_like(direction)
    return direction / norm


def _evaluate_bridge_vs_late(
    cal_hidden_final: np.ndarray,
    cal_answer: np.ndarray,
    test_hidden_final: np.ndarray,
    test_answer: np.ndarray,
    diff: np.ndarray,
    bias: float,
    bridge_direction: np.ndarray,
    delta: float,
    alpha_max: float,
    seed: int,
) -> tuple[dict[str, Any], pd.DataFrame]:
    gamma_grid = [0.25, 0.5, 0.75, 1.0]
    best_gamma = gamma_grid[0]
    best_gain = -np.inf
    for gamma in gamma_grid:
        bridge_cal = _simulate_readout_intervention(cal_hidden_final, cal_answer, diff, bias, "bridge_from_lstar", delta, alpha_max, seed, custom_direction=bridge_direction, custom_alpha=float(gamma))
        ctrl_cal = _simulate_readout_intervention(cal_hidden_final, cal_answer, diff, bias, "control", delta, alpha_max, seed)
        gain = float(ctrl_cal["false_pass_after"].mean() - bridge_cal["false_pass_after"].mean())
        ff_delta = float(bridge_cal["false_fail_after"].mean() - ctrl_cal["false_fail_after"].mean())
        if ff_delta <= 0.03 and gain > best_gain:
            best_gain = gain
            best_gamma = gamma
    ctrl_test = _simulate_readout_intervention(test_hidden_final, test_answer, diff, bias, "control", delta, alpha_max, seed)
    late_test = _simulate_readout_intervention(test_hidden_final, test_answer, diff, bias, "steer_escape_constant", delta, alpha_max, seed)
    bridge_test = _simulate_readout_intervention(test_hidden_final, test_answer, diff, bias, "bridge_from_lstar", delta, alpha_max, seed, custom_direction=bridge_direction, custom_alpha=float(best_gamma))
    ctrl_test["condition"] = "control"
    late_test["condition"] = "late_local_steer"
    bridge_test["condition"] = "bridge_from_lstar"
    rows = pd.concat([ctrl_test, late_test, bridge_test], ignore_index=True)
    summary = {
        "bridge_gamma": float(best_gamma),
        "late_local_false_pass_rate": float(late_test["false_pass_after"].mean()),
        "bridge_false_pass_rate": float(bridge_test["false_pass_after"].mean()),
        "late_local_false_fail_rate": float(late_test["false_fail_after"].mean()),
        "bridge_false_fail_rate": float(bridge_test["false_fail_after"].mean()),
        "late_local_gain": float(ctrl_test["false_pass_after"].mean() - late_test["false_pass_after"].mean()),
        "bridge_gain": float(ctrl_test["false_pass_after"].mean() - bridge_test["false_pass_after"].mean()),
    }
    return summary, rows


def _plot_layer_gap(path: Path, recoverability_df: pd.DataFrame, best_layer: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.plot(recoverability_df["layer_index"], recoverability_df["auprc_pred_pass"], marker="o", label="Probe AUPRC on predicted PASS")
    ax.axvline(int(best_layer), color="tab:red", linestyle="--", label=f"Best layer {best_layer}")
    ax.set_xlabel("Layer")
    ax.set_ylabel("AUPRC")
    ax.set_title("Layerwise FAIL-evidence recoverability")
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def _plot_transport(path: Path, transport_df: pd.DataFrame, best_layer: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.plot(transport_df["layer_index"], transport_df["transport_corr"], marker="o")
    ax.axvline(int(best_layer), color="tab:red", linestyle="--", label=f"Best layer {best_layer}")
    ax.set_xlabel("Layer")
    ax.set_ylabel("Transport correlation")
    ax.set_title("Cross-layer FAIL-evidence transport")
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def _plot_interventions(path: Path, rows: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    summary = rows.groupby("condition")[["false_pass_after", "false_fail_after"]].mean().reset_index()
    fig, ax = plt.subplots(figsize=(6.5, 5.0))
    ax.scatter(summary["false_fail_after"], summary["false_pass_after"], s=80)
    for _, row in summary.iterrows():
        ax.annotate(str(row["condition"]), (float(row["false_fail_after"]), float(row["false_pass_after"])), xytext=(6, 4), textcoords="offset points")
    ax.set_xlabel("False-fail rate")
    ax.set_ylabel("False-pass rate")
    ax.set_title("Intervention comparison")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)

def evaluate_model_law(
    model_key: str,
    config_path: str | Path,
    split_df: pd.DataFrame,
    source_output: str | Path,
    output_root: str | Path,
    seed: int,
    logger,
) -> ModelLawResult:
    model_root = Path(output_root) / "per_model" / model_key
    model_root.mkdir(parents=True, exist_ok=True)
    base_hall_df, _, _, _ = load_completed_run_inputs(source_output)
    work_df = base_hall_df.merge(split_df[["sample_id", "law_split", "law_order"]], on="sample_id", how="inner")
    work_df = work_df.sort_values("law_order").reset_index(drop=True)
    config = load_config(config_path)
    model_probe = ModelProbe(config=config, logger=logger, dry_run=False)
    cache = cache_prompt_end_hidden_states(model_probe, work_df, model_root, batch_size=int(config.model.batch_size), logger=logger)
    model_df = _make_model_frame(work_df, cache)
    diff, bias, _, _ = model_probe._head_diff_direction_for_choices(positive_choice_letter="B", negative_choice_letter="A")
    diff_np = diff.detach().to(torch.float32).cpu().numpy().astype(np.float64)

    dev_mask = model_df["law_split"].astype(str) == "discovery_dev"
    cal_mask = model_df["law_split"].astype(str) == "calibration"
    test_mask = model_df["law_split"].astype(str) == "confirmatory_test"

    dev_df = model_df.loc[dev_mask].copy().reset_index(drop=True)
    cal_df = model_df.loc[cal_mask].copy().reset_index(drop=True)
    test_df = model_df.loc[test_mask].copy().reset_index(drop=True)
    dev_hidden = cache.hidden[dev_mask.to_numpy(), :, :].astype(np.float32)
    cal_hidden = cache.hidden[cal_mask.to_numpy(), :, :].astype(np.float32)
    test_hidden = cache.hidden[test_mask.to_numpy(), :, :].astype(np.float32)

    layer_scan_df, scan_info = _evaluate_layer_scan(dev_df, dev_hidden, dev_df["recomputed_readout_margin"].to_numpy(dtype=np.float64), seed=seed)
    best_layer = int(scan_info["best_layer"]["layer_index"])
    discovery_readout = float(layer_scan_df[(layer_scan_df["probe_name"] == "recomputed_readout") & (layer_scan_df["slice"] == "pred_pass")]["auprc"].iloc[0])
    discovery_delta = float(scan_info["best_layer"]["pred_pass_auprc"] - discovery_readout)

    y_dev = dev_df["answer_index"].astype(int).to_numpy()
    y_test = test_df["answer_index"].astype(int).to_numpy()
    probe_prob_test, probe_score_test, coef_best_raw, intercept_best_raw, _, _ = _fit_logistic_predict(dev_hidden[:, best_layer, :], y_dev, test_hidden[:, best_layer, :])
    pred_pass_test = test_df["prediction_index"].astype(int).to_numpy() == 0
    readout_test = test_df["recomputed_readout_margin"].to_numpy(dtype=np.float64)
    probe_auprc_test = _metric_from_scores(y_test[pred_pass_test], probe_prob_test[pred_pass_test], "auprc")
    readout_auprc_test = _metric_from_scores(y_test[pred_pass_test], readout_test[pred_pass_test], "auprc")
    probe_auroc_test = _metric_from_scores(y_test[pred_pass_test], probe_prob_test[pred_pass_test], "auroc")
    readout_auroc_test = _metric_from_scores(y_test[pred_pass_test], readout_test[pred_pass_test], "auroc")
    delta_test = float(probe_auprc_test - readout_auprc_test)
    delta_p = float(_permutation_delta_metric(y_test[pred_pass_test], readout_test[pred_pass_test], probe_prob_test[pred_pass_test], metric="auprc", n_perm=2000, seed=seed + 19)[1])

    test_aug = test_df.copy()
    test_aug["probe_prob"] = probe_prob_test
    test_aug["probe_score"] = probe_score_test
    matched = _match_predicted_pass_cases(test_aug, seed=seed + 23)
    matched_summary = _build_decoupled_quadrant(matched)

    evidence_gap_summary = {
        "best_layer": int(best_layer),
        "pred_pass_n_confirmatory": int(pred_pass_test.sum()),
        "probe_auprc_confirmatory": float(probe_auprc_test),
        "readout_auprc_confirmatory": float(readout_auprc_test),
        "probe_auroc_confirmatory": float(probe_auroc_test),
        "readout_auroc_confirmatory": float(readout_auroc_test),
        "delta_auprc_confirmatory": delta_test,
        "delta_auprc_p": delta_p,
        "discovery_delta_auprc": discovery_delta,
        **matched_summary,
    }
    evidence_gap_summary["clause_a_pass"] = bool(
        delta_test >= 0.15
        and delta_p < 0.01
        and _safe_float(matched_summary.get("decoupled_quadrant_enrichment")) >= 1.5
        and _safe_float(matched_summary.get("decoupled_quadrant_fisher_p")) < 0.05
    )
    _write_json(model_root / "evidence_gap_summary.json", evidence_gap_summary)
    layer_scan_df.to_csv(model_root / "layer_probe_metrics.csv", index=False)
    matched.to_csv(model_root / "matched_case_metrics.csv", index=False)

    boundary_threshold, boundary_scan = _select_boundary_threshold(
        cal_df,
        cal_hidden[:, -1, :],
        diff_np,
        float(bias),
        delta=float(config.mechanism.intervention.delta),
        alpha_max=float(config.mechanism.intervention.alpha_max),
        seed=seed + 31,
    )
    boundary_scan.to_csv(model_root / "boundary_threshold_scan.csv", index=False)

    test_pred_pass = test_df[test_df["prediction_index"].astype(int) == 0].copy().reset_index(drop=True)
    test_pred_pass_hidden = test_hidden[test_df["prediction_index"].astype(int).to_numpy() == 0, -1, :]
    abs_margin_test = np.abs(test_pred_pass["recomputed_readout_margin"].to_numpy(dtype=np.float64))
    intervention_mask = abs_margin_test <= float(boundary_threshold)
    intervention_df = test_pred_pass[intervention_mask].copy().reset_index(drop=True)
    intervention_hidden = test_pred_pass_hidden[intervention_mask]
    intervention_rows, causal_summary = _evaluate_clause_b(
        intervention_df,
        intervention_hidden,
        diff_np,
        float(bias),
        delta=float(config.mechanism.intervention.delta),
        alpha_max=float(config.mechanism.intervention.alpha_max),
        seed=seed + 37,
    )
    causal_summary["boundary_threshold"] = float(boundary_threshold)
    causal_summary["clause_c_pass"] = bool(int(pred_pass_test.sum()) >= 150 and np.sign(delta_test) == np.sign(discovery_delta))
    causal_summary["pred_pass_n_confirmatory"] = int(pred_pass_test.sum())
    _write_json(model_root / "causal_steer_summary.json", causal_summary)
    intervention_rows.to_csv(model_root / "causal_steer_results.csv", index=False)

    recover_rows: list[dict[str, Any]] = []
    for layer_idx in range(test_hidden.shape[1]):
        probs, _, _, _, _, _ = _fit_logistic_predict(dev_hidden[:, layer_idx, :], y_dev, test_hidden[:, layer_idx, :])
        recover_rows.append({
            "layer_index": int(layer_idx),
            "auprc_all": _metric_from_scores(y_test, probs, "auprc"),
            "auprc_pred_pass": _metric_from_scores(y_test[pred_pass_test], probs[pred_pass_test], "auprc"),
            "auroc_pred_pass": _metric_from_scores(y_test[pred_pass_test], probs[pred_pass_test], "auroc"),
        })
    recoverability_df = pd.DataFrame(recover_rows)
    recoverability_df.to_csv(model_root / "recoverability_curve.csv", index=False)

    bridge_direction = _fit_bridge_direction(dev_hidden[:, best_layer, :], dev_hidden[:, -1, :], coef_best_raw)
    transport_rows: list[dict[str, Any]] = []
    star_scores_test = test_hidden[:, best_layer, :] @ coef_best_raw + intercept_best_raw
    for layer_idx in range(test_hidden.shape[1]):
        if layer_idx < best_layer:
            continue
        ridge = Ridge(alpha=1.0, fit_intercept=True)
        ridge.fit(dev_hidden[:, layer_idx, :], dev_hidden[:, best_layer, :])
        pred_star = ridge.predict(test_hidden[:, layer_idx, :])
        mapped_scores = pred_star @ coef_best_raw + intercept_best_raw
        corr = np.corrcoef(star_scores_test, mapped_scores)[0, 1] if len(mapped_scores) > 1 else np.nan
        transport_rows.append({"layer_index": int(layer_idx), "transport_corr": _safe_float(corr)})
    transport_df = pd.DataFrame(transport_rows)
    transport_df.to_csv(model_root / "transport_curve.csv", index=False)

    cal_pred_pass = cal_df[cal_df["prediction_index"].astype(int) == 0].copy().reset_index(drop=True)
    cal_pred_pass_hidden = cal_hidden[cal_df["prediction_index"].astype(int).to_numpy() == 0, -1, :]
    cal_abs_margin = np.abs(cal_pred_pass["recomputed_readout_margin"].to_numpy(dtype=np.float64))
    bridge_cal_mask = cal_abs_margin <= float(boundary_threshold)
    bridge_summary, bridge_rows = _evaluate_bridge_vs_late(
        cal_pred_pass_hidden[bridge_cal_mask],
        cal_pred_pass.loc[bridge_cal_mask, "answer_index"].to_numpy(dtype=np.int32),
        intervention_hidden,
        intervention_df["answer_index"].to_numpy(dtype=np.int32),
        diff_np,
        float(bias),
        bridge_direction,
        delta=float(config.mechanism.intervention.delta),
        alpha_max=float(config.mechanism.intervention.alpha_max),
        seed=seed + 41,
    )
    bridge_rows.to_csv(model_root / "mechanism_intervention_compare.csv", index=False)

    late_tail = recoverability_df[recoverability_df["layer_index"] >= max(best_layer, test_hidden.shape[1] - 5)]["auprc_pred_pass"]
    best_layer_score = float(recoverability_df.loc[recoverability_df["layer_index"] == best_layer, "auprc_pred_pass"].iloc[0])
    late_ratio = float(late_tail.mean() / max(best_layer_score, 1e-9)) if not late_tail.empty else float("nan")
    if late_ratio == late_ratio and late_ratio >= 0.7 and bridge_summary["late_local_gain"] >= bridge_summary["bridge_gain"] - 0.01:
        mechanism_label = "relay_failure_supported"
    elif late_ratio == late_ratio and late_ratio < 0.5 and bridge_summary["bridge_gain"] > bridge_summary["late_local_gain"] + 0.02:
        mechanism_label = "handoff_loss_supported"
    else:
        mechanism_label = "mechanism_unresolved"
    mechanism_summary = {
        "best_layer": int(best_layer),
        "late_recoverability_ratio": late_ratio,
        "bridge_gamma": bridge_summary["bridge_gamma"],
        "late_local_gain": bridge_summary["late_local_gain"],
        "bridge_gain": bridge_summary["bridge_gain"],
        "mechanism_label": mechanism_label,
    }
    _write_json(model_root / "mechanism_summary.json", mechanism_summary)

    figs = model_root / "figures"
    _plot_layer_gap(figs / "layer_gap.png", recoverability_df, best_layer=best_layer)
    _plot_transport(figs / "transport.png", transport_df, best_layer=best_layer)
    _plot_interventions(figs / "intervention_compare.png", bridge_rows)

    passed_primary = bool(evidence_gap_summary["clause_a_pass"] and causal_summary["clause_b_pass"] and causal_summary["clause_c_pass"])
    successful = bool(int(pred_pass_test.sum()) >= 150)
    if not successful:
        panel_bucket = "unresolved_low_support"
        status = "unresolved"
    elif passed_primary:
        panel_bucket = "pass"
        status = "pass"
    else:
        panel_bucket = "fail"
        status = "fail"

    summary = {
        "model_key": model_key,
        "model_name": str(config.model.model_name),
        "successful": successful,
        "status": status,
        "passed_primary": passed_primary,
        "evidence_gap": evidence_gap_summary,
        "causal_steer": causal_summary,
        "mechanism": mechanism_summary,
    }
    _write_json(model_root / "model_summary.json", summary)
    return ModelLawResult(
        model_key=model_key,
        model_name=str(config.model.model_name),
        status=status,
        successful=successful,
        passed_primary=passed_primary,
        panel_bucket=panel_bucket,
        summary=summary,
    )


def aggregate_panel(results: list[ModelLawResult], output_root: str | Path) -> dict[str, Any]:
    out_root = Path(output_root)
    rows = []
    qwen_gap_pass = 0
    non_qwen_gap_pass = 0
    full_primary_pass = 0
    for result in results:
        is_qwen = "qwen" in result.model_key.lower()
        clause_a_pass = bool(result.summary["evidence_gap"].get("clause_a_pass"))
        clause_b_pass = bool(result.summary["causal_steer"].get("clause_b_pass"))
        if result.successful and clause_a_pass:
            if is_qwen:
                qwen_gap_pass += 1
            else:
                non_qwen_gap_pass += 1
        if result.successful and result.passed_primary:
            full_primary_pass += 1
        rows.append(
            {
                "model_key": result.model_key,
                "model_name": result.model_name,
                "successful": result.successful,
                "status": result.status,
                "passed_primary": result.passed_primary,
                "clause_a_pass": clause_a_pass,
                "clause_b_pass": clause_b_pass,
                "best_layer": result.summary["evidence_gap"].get("best_layer"),
                "delta_auprc_confirmatory": result.summary["evidence_gap"].get("delta_auprc_confirmatory"),
                "false_pass_reduction": result.summary["causal_steer"].get("false_pass_reduction"),
                "false_fail_rate_delta": result.summary["causal_steer"].get("false_fail_rate_delta"),
                "mechanism_label": result.summary["mechanism"].get("mechanism_label"),
            }
        )
    panel_df = pd.DataFrame(rows)
    panel_df.to_csv(out_root / "panel_summary.csv", index=False)

    gap_pass_total = int(qwen_gap_pass + non_qwen_gap_pass)
    if gap_pass_total >= 4 and qwen_gap_pass >= 3 and non_qwen_gap_pass >= 1:
        panel_verdict = "cross_family_verdict_access_gap"
    elif qwen_gap_pass >= 4:
        panel_verdict = "qwen_family_verdict_access_gap"
    elif gap_pass_total >= 2:
        panel_verdict = "promising_but_not_law"
    else:
        panel_verdict = "disconfirmed"

    payload = {
        "panel_verdict": panel_verdict,
        "n_models": int(len(results)),
        "n_gap_passes": gap_pass_total,
        "n_qwen_gap_passes": int(qwen_gap_pass),
        "n_non_qwen_gap_passes": int(non_qwen_gap_pass),
        "n_full_primary_passes": int(full_primary_pass),
        "models": [result.summary for result in results],
    }
    _write_json(out_root / "panel_summary.json", payload)
    (out_root / "law_statement.md").write_text(
        "# Verdict-Access Gap Law Statement\n\n"
        "Scoped primary claim tested: On binary hallucination-verdict prompts, decoder-only language models can internally represent unsupportedness more strongly than their final PASS/FAIL readout expresses it.\n\n"
        "Secondary corollary tracked: whether that latent signal is causally exploitable by fixed prompt-end steering.\n\n"
        f"Final panel verdict: `{panel_verdict}`.\n",
        encoding="utf-8",
    )
    lines = ["# Falsification Report\n", f"Panel verdict: `{panel_verdict}`\n", "\n## Per-model status\n"]
    for result in results:
        lines.append(
            f"- `{result.model_key}`: status=`{result.status}`, clause_a=`{str(result.summary['evidence_gap'].get('clause_a_pass')).lower()}`, "
            f"clause_b=`{str(result.summary['causal_steer'].get('clause_b_pass')).lower()}`, "
            f"clause_c=`{str(result.summary['causal_steer'].get('clause_c_pass')).lower()}`, full_primary=`{str(result.passed_primary).lower()}`\n"
        )
    (out_root / "falsification_report.md").write_text("".join(lines), encoding="utf-8")
    return payload
