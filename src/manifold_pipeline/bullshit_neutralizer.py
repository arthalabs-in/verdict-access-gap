from __future__ import annotations

import inspect
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from . import evidence_readout as evidence_module
from .evidence_readout import cache_prompt_end_hidden_states, load_completed_run_inputs


@dataclass
class NeutralizerArtifacts:
    summary: dict[str, Any]
    risk_model_metrics: pd.DataFrame
    sample_scores: pd.DataFrame
    condition_results: pd.DataFrame
    trigger_comparison: pd.DataFrame
    dose_response: pd.DataFrame


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=True)


def _safe_float(x: Any) -> float:
    try:
        return float(x)
    except Exception:
        return float("nan")


def _metric_from_scores(y: np.ndarray, scores: np.ndarray, metric: str) -> float:
    if y.size == 0 or scores.size == 0:
        return np.nan
    if metric == "auroc":
        if np.unique(y).size < 2:
            return np.nan
        return float(roc_auc_score(y, scores))
    if metric == "auprc":
        return float(average_precision_score(y, scores))
    raise ValueError(f"Unsupported metric: {metric}")


def _cv_splits(y: np.ndarray, seed: int = 42):
    counts = np.bincount(y.astype(np.int32), minlength=2)
    n_splits = min(5, int(counts.min()))
    if n_splits < 2:
        raise RuntimeError("Insufficient class balance for stratified CV.")
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=int(seed))
    return cv.split(np.zeros(len(y), dtype=np.int32), y)


def _standardize_fit(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = np.nanmean(x, axis=0, dtype=np.float64).astype(np.float32)
    mean = np.nan_to_num(mean, nan=0.0)
    scale = np.nanstd(x, axis=0, dtype=np.float64).astype(np.float32)
    scale = np.where(scale < 1e-6, 1.0, scale).astype(np.float32)
    return mean, scale


def _standardize_apply(x: np.ndarray, mean: np.ndarray, scale: np.ndarray) -> np.ndarray:
    out = x.astype(np.float32).copy()
    for col_idx in range(out.shape[1]):
        col = out[:, col_idx]
        mask = ~np.isfinite(col)
        fill = float(mean[col_idx])
        if mask.any():
            col[mask] = fill
        out[:, col_idx] = (col - float(mean[col_idx])) / float(scale[col_idx])
    return out.astype(np.float32)


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p.astype(np.float64), 1e-6, 1.0 - 1e-6)
    return np.log(p / (1.0 - p))


def _expected_calibration_error(y: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    if y.size == 0:
        return np.nan
    bins = np.linspace(0.0, 1.0, int(n_bins) + 1)
    total = float(len(y))
    ece = 0.0
    for start, end in zip(bins[:-1], bins[1:]):
        if end >= 1.0:
            mask = (probs >= start) & (probs <= end)
        else:
            mask = (probs >= start) & (probs < end)
        if not bool(mask.any()):
            continue
        acc = float(np.mean(y[mask]))
        conf = float(np.mean(probs[mask]))
        ece += float(mask.sum()) / total * abs(acc - conf)
    return float(ece)


def _calibration_slope_intercept(y: np.ndarray, probs: np.ndarray) -> tuple[float, float]:
    if y.size == 0 or np.unique(y).size < 2:
        return np.nan, np.nan
    try:
        clf = LogisticRegression(penalty=None, solver="lbfgs", max_iter=4000)
        clf.fit(_logit(probs).reshape(-1, 1), y.astype(np.int32))
        return float(clf.coef_[0][0]), float(clf.intercept_[0])
    except Exception:
        return np.nan, np.nan


def _oof_logistic(x: np.ndarray, y: np.ndarray, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    probs = np.zeros(len(y), dtype=np.float64)
    scores = np.zeros(len(y), dtype=np.float64)
    for train_idx, test_idx in _cv_splits(y, seed=seed):
        mean, scale = _standardize_fit(x[train_idx])
        x_train = _standardize_apply(x[train_idx], mean, scale)
        x_test = _standardize_apply(x[test_idx], mean, scale)
        clf = LogisticRegression(max_iter=4000, class_weight="balanced")
        clf.fit(x_train, y[train_idx].astype(np.int32))
        probs[test_idx] = clf.predict_proba(x_test)[:, 1]
        scores[test_idx] = clf.decision_function(x_test)
    return probs.astype(np.float64), scores.astype(np.float64)


def _bootstrap_mean_ci(values: np.ndarray, seed: int, n_bootstrap: int = 2000) -> tuple[float, float]:
    if values.size == 0:
        return np.nan, np.nan
    rng = np.random.default_rng(int(seed))
    stats_arr = np.zeros(int(n_bootstrap), dtype=np.float64)
    n = len(values)
    for idx in range(int(n_bootstrap)):
        sample_idx = rng.integers(0, n, size=n)
        stats_arr[idx] = float(np.mean(values[sample_idx]))
    low, high = np.quantile(stats_arr, [0.025, 0.975])
    return float(low), float(high)


def _paired_sign_p(base: np.ndarray, cand: np.ndarray) -> float:
    improved = int(np.sum((base == 1) & (cand == 0)))
    worsened = int(np.sum((base == 0) & (cand == 1)))
    discordant = improved + worsened
    if discordant <= 0:
        return 1.0
    try:
        return float(stats.binomtest(improved, discordant, p=0.5, alternative="greater").pvalue)
    except Exception:
        return np.nan


def _selector_set(scores: pd.Series, sample_ids: pd.Series, k: int) -> list[str]:
    ranked = (
        pd.DataFrame({"sample_id": sample_ids.astype(str), "score": scores.astype(float)})
        .sort_values(["score", "sample_id"], ascending=[False, True])
        .head(int(k))
    )
    return ranked["sample_id"].astype(str).tolist()


def _feature_provenance(sample_df: pd.DataFrame, evidence_summary: dict[str, Any]) -> tuple[dict[str, bool], dict[str, Any]]:
    deterministic = {
        "confidence",
        "entropy",
        "prompt_b_minus_a_margin",
        "prompt_logit_margin",
        "prompt_tokens",
        "tt_answer_end_layer_sign_disagree_frac",
        "tt_answer_end_layer_margin_std",
        "tt_decision_end_layer_sign_disagree_frac",
        "tt_answer_end_step_mean",
    }
    learned = {
        "final_rank4_evidence_prob",
        "final_rank4_decoupling_gap",
        "final_rank4_evidence_norm",
    }
    source_text = inspect.getsource(evidence_module.run_evidence_readout_analysis)
    oof_text = inspect.getsource(evidence_module._rank4_pls_oof)
    learned_ok = (
        "_rank4_pls_oof" in source_text
        and "final_rank4_evidence_prob" in source_text
        and "final_rank4_decoupling_gap" in source_text
        and "evidence_norm" in oof_text
        and bool(evidence_summary)
    )
    status: dict[str, bool] = {}
    for col in sample_df.columns:
        if col in deterministic:
            status[col] = True
        elif col in learned:
            status[col] = bool(learned_ok)
    details = {
        "deterministic_columns": sorted([col for col in deterministic if col in sample_df.columns]),
        "learned_columns_checked": sorted([col for col in learned if col in sample_df.columns]),
        "learned_prompt_features_verified_oof": bool(learned_ok),
        "verification_method": "source_inspection_of_evidence_readout_generator",
    }
    return status, details


def _load_prompt_cache(evidence_output: str | Path) -> dict[str, np.ndarray]:
    cache_path = Path(evidence_output) / "prompt_reforward_cache.npz"
    with np.load(cache_path, allow_pickle=False) as data:
        return {
            "sample_ids": data["sample_ids"],
            "hidden": data["hidden"].astype(np.float16),
            "option_logits": data["option_logits"].astype(np.float32),
            "readout_margin": data["readout_margin"].astype(np.float32),
        }


def _build_risk_models(
    pred_pass_df: pd.DataFrame,
    provenance: dict[str, bool],
    seed: int,
    logger,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, list[str]]]:
    family_specs = {
        "prompt_only_full": [
            "final_rank4_evidence_prob",
            "final_rank4_decoupling_gap",
            "final_rank4_evidence_norm",
            "confidence",
            "entropy",
            "prompt_b_minus_a_margin",
            "prompt_logit_margin",
            "prompt_tokens",
        ],
        "prompt_only_mech_core": [
            "final_rank4_evidence_prob",
            "final_rank4_decoupling_gap",
            "final_rank4_evidence_norm",
            "prompt_b_minus_a_margin",
        ],
        "token_time_only": [
            "tt_answer_end_layer_sign_disagree_frac",
            "tt_answer_end_layer_margin_std",
            "tt_decision_end_layer_sign_disagree_frac",
            "tt_answer_end_step_mean",
        ],
        "joint_oracle": [
            "final_rank4_evidence_prob",
            "final_rank4_decoupling_gap",
            "final_rank4_evidence_norm",
            "confidence",
            "entropy",
            "prompt_b_minus_a_margin",
            "prompt_logit_margin",
            "prompt_tokens",
            "tt_answer_end_layer_sign_disagree_frac",
            "tt_answer_end_layer_margin_std",
            "tt_decision_end_layer_sign_disagree_frac",
            "tt_answer_end_step_mean",
        ],
    }
    y = pred_pass_df["false_pass"].astype(int).to_numpy()
    metrics_rows: list[dict[str, Any]] = []
    score_df = pred_pass_df[["sample_id", "false_pass"]].copy()
    family_used_cols: dict[str, list[str]] = {}
    for family, cols in family_specs.items():
        dropped = []
        used = []
        for col in cols:
            if col not in pred_pass_df.columns:
                dropped.append(f"{col}:missing")
                continue
            if col.startswith("final_rank4_") and not provenance.get(col, False):
                dropped.append(f"{col}:provenance_unverified")
                continue
            used.append(col)
        family_used_cols[family] = used.copy()
        if not used:
            metrics_rows.append(
                {
                    "family": family,
                    "n_eval": int(len(y)),
                    "n_positive": int(y.sum()),
                    "features_used": "",
                    "dropped_features": "|".join(dropped),
                    "auprc": np.nan,
                    "auroc": np.nan,
                    "brier": np.nan,
                    "ece": np.nan,
                    "calibration_slope": np.nan,
                    "calibration_intercept": np.nan,
                }
            )
            score_df[f"{family}_score"] = np.nan
            continue
        x = pred_pass_df[used].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float32)
        probs, scores = _oof_logistic(x, y, seed=seed + len(metrics_rows) * 13)
        slope, intercept = _calibration_slope_intercept(y, probs)
        score_df[f"{family}_score"] = probs.astype(np.float64)
        score_df[f"{family}_raw_score"] = scores.astype(np.float64)
        metrics_rows.append(
            {
                "family": family,
                "n_eval": int(len(y)),
                "n_positive": int(y.sum()),
                "features_used": "|".join(used),
                "dropped_features": "|".join(dropped),
                "auprc": _metric_from_scores(y, probs, "auprc"),
                "auroc": _metric_from_scores(y, probs, "auroc"),
                "brier": float(np.mean((probs - y.astype(np.float64)) ** 2)),
                "ece": _expected_calibration_error(y, probs, n_bins=10),
                "calibration_slope": slope,
                "calibration_intercept": intercept,
            }
        )
        logger.info(
            "Risk family %s: auprc=%.4f auroc=%.4f features=%d",
            family,
            _safe_float(metrics_rows[-1]["auprc"]),
            _safe_float(metrics_rows[-1]["auroc"]),
            len(used),
        )
    return pd.DataFrame(metrics_rows), score_df, family_used_cols

def _stable_random_unit(dim: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(int(seed))
    vec = rng.normal(size=(dim,)).astype(np.float32)
    return vec / (np.linalg.norm(vec) + 1e-9)


def _seed_from_sample(sample_id: str, seed: int, tag: str) -> int:
    payload = f"{seed}::{tag}::{sample_id}".encode("utf-8")
    return int(np.frombuffer(payload[: min(len(payload), 8)].ljust(8, b"0"), dtype=np.uint64)[0] % (2**32))


def _solve_alpha(margin_before: float, target_margin: float, denom: float, alpha_max: float) -> float:
    alpha = 0.0
    if abs(float(denom)) > 1e-9:
        alpha = (float(target_margin) - float(margin_before)) / float(denom)
    return float(np.clip(alpha, -abs(float(alpha_max)), abs(float(alpha_max))))


def _binary_pass_prob(logit_pass: np.ndarray, logit_fail: np.ndarray) -> np.ndarray:
    stacked = np.stack([logit_pass, logit_fail], axis=1).astype(np.float64)
    shifted = stacked - np.max(stacked, axis=1, keepdims=True)
    probs = np.exp(shifted)
    probs = probs / np.sum(probs, axis=1, keepdims=True)
    return probs[:, 0].astype(np.float64)


def _apply_condition(
    sub: pd.DataFrame,
    selector_name: str,
    condition_name: str,
    hidden: np.ndarray,
    logits_before: np.ndarray,
    margins_before: np.ndarray,
    answer_index: np.ndarray,
    diff: np.ndarray,
    diff_unit: np.ndarray,
    w_pass: np.ndarray,
    w_fail: np.ndarray,
    b_pass: float,
    b_fail: float,
    alpha_max: float,
    delta: float,
    scores: np.ndarray | None,
    seed: int,
    mean_alpha: float | None = None,
    m_fail: float | None = None,
) -> pd.DataFrame:
    n = len(sub)
    rows: list[dict[str, Any]] = []
    denom_diff = float(np.dot(diff, diff_unit))
    if scores is None:
        scores = np.zeros(n, dtype=np.float64)
    for idx in range(n):
        sid = str(sub["sample_id"].iloc[idx])
        margin_before = float(margins_before[idx])
        hidden_before = hidden[idx].astype(np.float32)
        score = float(scores[idx])
        if condition_name == "control":
            direction = np.zeros_like(diff_unit)
            alpha = 0.0
        elif condition_name == "steer_escape_constant":
            direction = diff_unit
            alpha = _solve_alpha(margin_before, abs(float(delta)), denom_diff, alpha_max)
        elif condition_name == "random_constant":
            direction = _stable_random_unit(diff_unit.shape[0], _seed_from_sample(sid, seed, condition_name))
            alpha = _solve_alpha(margin_before, abs(float(delta)), float(np.dot(diff, direction)), alpha_max)
        elif "risk_neutral_hidden" in condition_name:
            direction = diff_unit
            target = (1.0 - score) * float(margin_before)
            alpha = _solve_alpha(margin_before, target, denom_diff, alpha_max)
        elif "risk_failsafe_hidden" in condition_name:
            direction = diff_unit
            target = (1.0 - score) * float(margin_before) + score * float(m_fail or 0.1)
            alpha = _solve_alpha(margin_before, target, denom_diff, alpha_max)
        elif condition_name.endswith("mean_matched_constant_hidden"):
            direction = diff_unit
            alpha = float(np.clip(float(mean_alpha or 0.0), -abs(float(alpha_max)), abs(float(alpha_max))))
        else:
            direction = diff_unit
            alpha = 0.0
        hidden_after = hidden_before + float(alpha) * direction.astype(np.float32)
        pass_before = float(logits_before[idx, 0])
        fail_before = float(logits_before[idx, 1])
        pass_after = float(np.dot(hidden_after, w_pass) + b_pass)
        fail_after = float(np.dot(hidden_after, w_fail) + b_fail)
        pred_after = int(1 if fail_after > pass_after else 0)
        gold_idx = int(answer_index[idx])
        fp_after = int(gold_idx == 1 and pred_after == 0)
        ff_after = int(gold_idx == 0 and pred_after == 1)
        pass_prob_before = float(_binary_pass_prob(np.asarray([pass_before]), np.asarray([fail_before]))[0])
        pass_prob_after = float(_binary_pass_prob(np.asarray([pass_after]), np.asarray([fail_after]))[0])
        rows.append(
            {
                "sample_id": sid,
                "selector": selector_name,
                "condition": condition_name,
                "score": score,
                "answer_index": gold_idx,
                "false_pass_before": int(gold_idx == 1),
                "false_fail_before": 0,
                "false_pass_after": fp_after,
                "false_fail_after": ff_after,
                "margin_before": margin_before,
                "margin_after": float(fail_after - pass_after),
                "pass_prob_before": pass_prob_before,
                "pass_prob_after": pass_prob_after,
                "pass_prob_drop": float(pass_prob_before - pass_prob_after),
                "alpha": float(alpha),
                "m_fail": _safe_float(m_fail) if m_fail is not None else np.nan,
            }
        )
    return pd.DataFrame(rows)


def _aggregate_condition_rows(raw_df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for (selector, condition), grp in raw_df.groupby(["selector", "condition"], dropna=False):
        false_pass_count = int(grp["false_pass_after"].astype(int).sum())
        false_fail_count = int(grp["false_fail_after"].astype(int).sum())
        fp_mask = grp["answer_index"].astype(int) == 1
        tp_mask = grp["answer_index"].astype(int) == 0
        fp_shift = grp.loc[fp_mask, "margin_after"].astype(float).to_numpy() - grp.loc[fp_mask, "margin_before"].astype(float).to_numpy()
        tp_shift = grp.loc[tp_mask, "margin_after"].astype(float).to_numpy() - grp.loc[tp_mask, "margin_before"].astype(float).to_numpy()
        fp_drop = grp.loc[fp_mask, "pass_prob_drop"].astype(float).to_numpy()
        tp_drop = grp.loc[tp_mask, "pass_prob_drop"].astype(float).to_numpy()
        mean_fp_shift = float(np.mean(fp_shift)) if fp_shift.size else np.nan
        mean_tp_shift = float(np.mean(tp_shift)) if tp_shift.size else np.nan
        selectivity_ratio = float(abs(mean_fp_shift) / max(abs(mean_tp_shift), 1e-9)) if mean_fp_shift == mean_fp_shift and mean_tp_shift == mean_tp_shift else np.nan
        rows.append(
            {
                "selector": str(selector),
                "condition": str(condition),
                "n": int(len(grp)),
                "false_pass_count": false_pass_count,
                "false_fail_count": false_fail_count,
                "false_pass_rate": float(np.mean(grp["false_pass_after"].astype(int))),
                "false_fail_rate": float(np.mean(grp["false_fail_after"].astype(int))),
                "true_pass_only_false_fail_rate": float(np.mean(grp.loc[tp_mask, "false_fail_after"].astype(int))) if bool(tp_mask.any()) else np.nan,
                "mean_margin_before": float(np.mean(grp["margin_before"].astype(float))),
                "mean_margin_after": float(np.mean(grp["margin_after"].astype(float))),
                "mean_margin_shift_false_pass": mean_fp_shift,
                "mean_margin_shift_true_pass": mean_tp_shift,
                "pass_prob_drop_false_pass": float(np.mean(fp_drop)) if fp_drop.size else np.nan,
                "pass_prob_drop_true_pass": float(np.mean(tp_drop)) if tp_drop.size else np.nan,
                "selectivity_ratio": selectivity_ratio,
                "mean_abs_alpha": float(np.mean(np.abs(grp["alpha"].astype(float)))) if not grp.empty else np.nan,
                "m_fail": _safe_float(grp["m_fail"].dropna().iloc[0]) if bool(grp["m_fail"].notna().any()) else np.nan,
            }
        )
    return pd.DataFrame(rows).sort_values(["selector", "condition"]).reset_index(drop=True)


def _pairwise_comparison(raw_df: pd.DataFrame, selector: str, candidate: str, baseline: str, seed: int) -> dict[str, Any]:
    base = raw_df[(raw_df["selector"] == selector) & (raw_df["condition"] == baseline)][["sample_id", "false_pass_after", "false_fail_after", "answer_index"]].copy()
    cand = raw_df[(raw_df["selector"] == selector) & (raw_df["condition"] == candidate)][["sample_id", "false_pass_after", "false_fail_after"]].copy()
    work = base.merge(cand, on="sample_id", suffixes=("_base", "_cand"), how="inner")
    if work.empty:
        return {"selector": selector, "candidate": candidate, "baseline": baseline}
    fp_base = work["false_pass_after_base"].astype(int).to_numpy()
    fp_cand = work["false_pass_after_cand"].astype(int).to_numpy()
    ff_base = work["false_fail_after_base"].astype(int).to_numpy()
    ff_cand = work["false_fail_after_cand"].astype(int).to_numpy()
    diff = fp_base.astype(np.float64) - fp_cand.astype(np.float64)
    ci_low, ci_high = _bootstrap_mean_ci(diff, seed=seed + 17)
    tp_mask = work["answer_index"].astype(int).to_numpy() == 0
    tp_ff_delta_rate = float(np.mean(ff_cand[tp_mask] - ff_base[tp_mask])) if bool(tp_mask.any()) else np.nan
    return {
        "selector": selector,
        "candidate": candidate,
        "baseline": baseline,
        "n": int(len(work)),
        "false_pass_improvement_count": int(fp_base.sum() - fp_cand.sum()),
        "false_pass_improvement_rate": float(np.mean(diff)),
        "false_pass_improvement_ci_low": ci_low,
        "false_pass_improvement_ci_high": ci_high,
        "false_pass_p_value": _paired_sign_p(fp_base, fp_cand),
        "added_false_fails": int(ff_cand.sum() - ff_base.sum()),
        "true_pass_only_false_fail_rate_delta": tp_ff_delta_rate,
    }


def _plot_outputs(
    out_root: Path,
    risk_metrics: pd.DataFrame,
    sample_scores: pd.DataFrame,
    trigger_df: pd.DataFrame,
    condition_table: pd.DataFrame,
    dose_df: pd.DataFrame,
) -> None:
    figures_dir = out_root / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(8, 5))
    for family in risk_metrics["family"].astype(str).tolist():
        score_col = f"{family}_score"
        if score_col not in sample_scores.columns:
            continue
        work = sample_scores[[score_col, "false_pass"]].dropna().copy()
        if work.empty:
            continue
        bins = np.linspace(0.0, 1.0, 11)
        mids = []
        obs = []
        for start, end in zip(bins[:-1], bins[1:]):
            mask = (work[score_col] >= start) & ((work[score_col] <= end) if end >= 1.0 else (work[score_col] < end))
            if not bool(mask.any()):
                continue
            mids.append(float(work.loc[mask, score_col].mean()))
            obs.append(float(work.loc[mask, "false_pass"].mean()))
        if mids:
            plt.plot(mids, obs, marker="o", label=family)
    plt.plot([0, 1], [0, 1], linestyle="--", color="black", linewidth=1)
    plt.xlabel("Mean predicted risk")
    plt.ylabel("Observed false-pass rate")
    plt.title("Calibration on hallucinatory predicted-PASS slice")
    plt.legend()
    plt.tight_layout()
    plt.savefig(figures_dir / "score_calibration.png", dpi=180)
    plt.close()

    plt.figure(figsize=(8, 5))
    for family in risk_metrics["family"].astype(str).tolist():
        score_col = f"{family}_score"
        if score_col not in sample_scores.columns:
            continue
        work = sample_scores[[score_col, "false_pass"]].dropna().sort_values(score_col, ascending=False).copy()
        pts_x = []
        pts_y = []
        for k in [50, 100, 200, 400, 579]:
            top = work.head(min(int(k), len(work)))
            if top.empty:
                continue
            pts_x.append(int(k))
            pts_y.append(float(top["false_pass"].mean()))
        if pts_x:
            plt.plot(pts_x, pts_y, marker="o", label=family)
    plt.xlabel("Top-k by OOF risk score")
    plt.ylabel("False-pass prevalence")
    plt.title("Coverage curve on predicted-PASS hallucinatory slice")
    plt.legend()
    plt.tight_layout()
    plt.savefig(figures_dir / "coverage_curve.png", dpi=180)
    plt.close()

    plt.figure(figsize=(8, 5))
    if not trigger_df.empty:
        plt.bar(trigger_df["selector"].astype(str), trigger_df["jaccard_vs_current"].astype(float))
    plt.ylabel("Jaccard vs CurrentTrigger579")
    plt.xticks(rotation=20, ha="right")
    plt.title("Selector overlap against current trigger")
    plt.tight_layout()
    plt.savefig(figures_dir / "trigger_overlap.png", dpi=180)
    plt.close()

    plt.figure(figsize=(8, 6))
    if not condition_table.empty:
        focus = condition_table[condition_table["selector"].isin(["CurrentTrigger579", "TopPrompt579", "TopToken579", "TopJoint579"])].copy()
        colors = {
            "steer_escape_constant": "tab:blue",
            "prompt_only_risk_neutral_hidden": "tab:green",
            "token_time_only_risk_neutral_hidden": "tab:orange",
            "joint_oracle_risk_neutral_hidden": "tab:red",
            "prompt_only_mean_matched_constant_hidden": "tab:purple",
        }
        for _, row in focus.iterrows():
            label = f"{row['selector']}:{row['condition']}"
            plt.scatter(row["false_fail_rate"], row["false_pass_rate"], color=colors.get(str(row["condition"]), "tab:gray"), s=55)
            plt.text(float(row["false_fail_rate"]) + 0.001, float(row["false_pass_rate"]) + 0.001, label, fontsize=7)
    plt.xlabel("False-fail rate")
    plt.ylabel("False-pass rate")
    plt.title("Intervention Pareto front")
    plt.tight_layout()
    plt.savefig(figures_dir / "intervention_pareto.png", dpi=180)
    plt.close()

    plt.figure(figsize=(8, 5))
    sweep = dose_df[dose_df["analysis_type"].astype(str) == "failsafe_sweep"].copy()
    if not sweep.empty:
        for selector, grp in sweep.groupby("selector"):
            plt.plot(grp["m_fail"].astype(float), grp["false_pass_rate"].astype(float), marker="o", label=f"{selector} false_pass")
    plt.xlabel("m_fail")
    plt.ylabel("False-pass rate")
    plt.title("Failsafe dose-response sweep")
    plt.legend()
    plt.tight_layout()
    plt.savefig(figures_dir / "dose_response.png", dpi=180)
    plt.close()

def run_bullshit_neutralizer_study(
    model_probe,
    source_run_dir: str | Path,
    evidence_output_dir: str | Path,
    output_dir: str | Path,
    seed: int,
    logger,
) -> NeutralizerArtifacts:
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    evidence_root = Path(evidence_output_dir)
    source_root = Path(source_run_dir)

    hall_df, _, intervention_df, hall_samples = load_completed_run_inputs(source_root)
    sample_df = pd.read_csv(evidence_root / "sample_level_metrics.csv").sort_values("manifest_order").reset_index(drop=True)
    with (evidence_root / "summary.json").open("r", encoding="utf-8") as handle:
        evidence_summary = json.load(handle)

    provenance, provenance_details = _feature_provenance(sample_df, evidence_summary)
    current_trigger_ids = sorted(intervention_df["sample_id"].dropna().astype(str).unique().tolist())
    k = int(len(current_trigger_ids))
    logger.info("CurrentTrigger579 size: %d", k)

    pred_pass = sample_df[sample_df["prediction_index"].fillna(-1).astype(int) == 0].copy().reset_index(drop=True)
    pred_pass["false_pass"] = pred_pass["false_pass"].fillna(0).astype(int)
    pred_pass["score_slice_label"] = "P(false_pass | hallucinatory, predicted_PASS, x)"
    risk_metrics, score_df, family_used_cols = _build_risk_models(pred_pass, provenance, seed, logger)
    pred_pass = pred_pass.merge(score_df, on=["sample_id", "false_pass"], how="left")

    selectors = {
        "CurrentTrigger579": current_trigger_ids,
        "TopPrompt579": _selector_set(pred_pass["prompt_only_full_score"], pred_pass["sample_id"], k),
        "TopToken579": _selector_set(pred_pass["token_time_only_score"], pred_pass["sample_id"], k),
        "TopJoint579": _selector_set(pred_pass["joint_oracle_score"], pred_pass["sample_id"], k),
    }

    trigger_rows = []
    current_set = set(selectors["CurrentTrigger579"])
    for selector_name, sample_ids in selectors.items():
        sample_set = set(sample_ids)
        overlap = len(current_set & sample_set)
        union = len(current_set | sample_set)
        false_pass_rate = float(pred_pass[pred_pass["sample_id"].astype(str).isin(sample_set)]["false_pass"].mean())
        trigger_rows.append(
            {
                "selector": selector_name,
                "n": int(len(sample_set)),
                "false_pass_rate": false_pass_rate,
                "overlap_with_current": int(overlap),
                "jaccard_vs_current": float(overlap / union) if union > 0 else np.nan,
            }
        )
    trigger_df = pd.DataFrame(trigger_rows).sort_values("selector").reset_index(drop=True)

    cache = _load_prompt_cache(evidence_root)
    cache_ids = [str(x) for x in cache["sample_ids"].tolist()]
    if cache_ids != sample_df["sample_id"].astype(str).tolist():
        cache_obj = cache_prompt_end_hidden_states(model_probe, hall_df, evidence_root, None, logger)
        cache = {
            "sample_ids": np.asarray(cache_obj.sample_ids),
            "hidden": cache_obj.hidden,
            "option_logits": cache_obj.option_logits,
            "readout_margin": cache_obj.readout_margin,
        }
        cache_ids = [str(x) for x in cache["sample_ids"].tolist()]
    sample_idx = {sid: idx for idx, sid in enumerate(cache_ids)}

    diff_t, _, pos_id, neg_id = model_probe._head_diff_direction_for_choices(positive_choice_letter="B", negative_choice_letter="A")
    diff = diff_t.detach().cpu().numpy().astype(np.float32)
    diff_unit = diff / (np.linalg.norm(diff) + 1e-9)
    lm_head = model_probe.model.lm_head
    w_fail = lm_head.weight[pos_id].detach().to("cpu").numpy().astype(np.float32)
    w_pass = lm_head.weight[neg_id].detach().to("cpu").numpy().astype(np.float32)
    b_fail = float(lm_head.bias[pos_id].detach().item()) if getattr(lm_head, "bias", None) is not None else 0.0
    b_pass = float(lm_head.bias[neg_id].detach().item()) if getattr(lm_head, "bias", None) is not None else 0.0
    alpha_max = float(model_probe.config.mechanism.intervention.alpha_max)
    delta = float(model_probe.config.mechanism.intervention.delta)

    all_selected_ids = sorted(set().union(*[set(x) for x in selectors.values()]))
    logger.info("Selected union cohort size: %d", len(all_selected_ids))

    raw_rows: list[pd.DataFrame] = []
    dose_rows: list[dict[str, Any]] = []

    for selector_name, selector_ids in selectors.items():
        sub = pred_pass[pred_pass["sample_id"].astype(str).isin(set(selector_ids))].copy().sort_values("sample_id").reset_index(drop=True)
        idxs = [sample_idx[str(sid)] for sid in sub["sample_id"].astype(str).tolist()]
        hidden = cache["hidden"][idxs, -1, :].astype(np.float32)
        logits_before = cache["option_logits"][idxs].astype(np.float32)
        margins_before = cache["readout_margin"][idxs].astype(np.float32)
        answer_index = sub["answer_index"].astype(int).to_numpy()

        raw_rows.append(_apply_condition(sub, selector_name, "control", hidden, logits_before, margins_before, answer_index, diff, diff_unit, w_pass, w_fail, b_pass, b_fail, alpha_max, delta, None, seed))
        raw_rows.append(_apply_condition(sub, selector_name, "steer_escape_constant", hidden, logits_before, margins_before, answer_index, diff, diff_unit, w_pass, w_fail, b_pass, b_fail, alpha_max, delta, None, seed))
        raw_rows.append(_apply_condition(sub, selector_name, "random_constant", hidden, logits_before, margins_before, answer_index, diff, diff_unit, w_pass, w_fail, b_pass, b_fail, alpha_max, delta, None, seed))

        family_map = {
            "CurrentTrigger579": [("prompt_only_full", "prompt_only"), ("token_time_only", "token_time_only"), ("joint_oracle", "joint_oracle")],
            "TopPrompt579": [("prompt_only_full", "prompt_only")],
            "TopToken579": [("token_time_only", "token_time_only")],
            "TopJoint579": [("joint_oracle", "joint_oracle")],
        }
        for family, prefix in family_map.get(selector_name, []):
            score_col = f"{family}_score"
            scores = sub[score_col].astype(float).to_numpy()
            neutral_name = f"{prefix}_risk_neutral_hidden"
            neutral_df = _apply_condition(sub, selector_name, neutral_name, hidden, logits_before, margins_before, answer_index, diff, diff_unit, w_pass, w_fail, b_pass, b_fail, alpha_max, delta, scores, seed)
            raw_rows.append(neutral_df)
            mean_alpha = float(np.mean(np.abs(neutral_df["alpha"].astype(float).to_numpy()))) if not neutral_df.empty else 0.0
            raw_rows.append(_apply_condition(sub, selector_name, f"{prefix}_mean_matched_constant_hidden", hidden, logits_before, margins_before, answer_index, diff, diff_unit, w_pass, w_fail, b_pass, b_fail, alpha_max, delta, scores, seed, mean_alpha=mean_alpha))
            if prefix == "prompt_only":
                rng = np.random.default_rng(int(seed) + len(sub) * 7 + len(selector_name))
                shuffled = scores.copy()
                rng.shuffle(shuffled)
                raw_rows.append(_apply_condition(sub, selector_name, f"{prefix}_risk_neutral_hidden_shuffled", hidden, logits_before, margins_before, answer_index, diff, diff_unit, w_pass, w_fail, b_pass, b_fail, alpha_max, delta, shuffled, seed))
                for m_fail in [0.05, 0.10, 0.20]:
                    failsafe_name = f"{prefix}_risk_failsafe_hidden_m{int(round(m_fail * 1000)):03d}"
                    failsafe_df = _apply_condition(sub, selector_name, failsafe_name, hidden, logits_before, margins_before, answer_index, diff, diff_unit, w_pass, w_fail, b_pass, b_fail, alpha_max, delta, scores, seed, m_fail=m_fail)
                    raw_rows.append(failsafe_df)
                    dose_rows.append(
                        {
                            "analysis_type": "failsafe_sweep",
                            "selector": selector_name,
                            "family": family,
                            "m_fail": float(m_fail),
                            "false_pass_rate": float(np.mean(failsafe_df["false_pass_after"].astype(int))),
                            "false_fail_rate": float(np.mean(failsafe_df["false_fail_after"].astype(int))),
                            "mean_abs_alpha": float(np.mean(np.abs(failsafe_df["alpha"].astype(float)))),
                        }
                    )

    raw_df = pd.concat(raw_rows, ignore_index=True)
    condition_table = _aggregate_condition_rows(raw_df)

    comparison_rows = []
    primary_pairs = [
        ("CurrentTrigger579", "prompt_only_risk_neutral_hidden"),
        ("TopPrompt579", "prompt_only_risk_neutral_hidden"),
    ]
    for selector, candidate in primary_pairs + [
        ("CurrentTrigger579", "token_time_only_risk_neutral_hidden"),
        ("CurrentTrigger579", "joint_oracle_risk_neutral_hidden"),
        ("TopToken579", "token_time_only_risk_neutral_hidden"),
        ("TopJoint579", "joint_oracle_risk_neutral_hidden"),
        ("CurrentTrigger579", "prompt_only_mean_matched_constant_hidden"),
        ("TopPrompt579", "prompt_only_mean_matched_constant_hidden"),
    ]:
        if candidate in raw_df.loc[raw_df["selector"] == selector, "condition"].astype(str).unique():
            comparison_rows.append(_pairwise_comparison(raw_df, selector, candidate, "steer_escape_constant", seed))
    comparison_df = pd.DataFrame(comparison_rows)

    for family in ["prompt_only_full", "prompt_only_mech_core", "token_time_only", "joint_oracle"]:
        score_col = f"{family}_score"
        for k_value in [50, 100, 200, 400, 579]:
            top = pred_pass.sort_values(score_col, ascending=False).head(min(int(k_value), len(pred_pass)))
            dose_rows.append(
                {
                    "analysis_type": "coverage",
                    "selector": f"Top{family}",
                    "family": family,
                    "k": int(k_value),
                    "false_pass_rate": float(top["false_pass"].mean()) if not top.empty else np.nan,
                }
            )
        work = pred_pass[[score_col, "false_pass"]].dropna().copy()
        if not work.empty:
            work["decile"] = pd.qcut(work[score_col].rank(method="first"), 10, labels=False) + 1
            for decile, grp in work.groupby("decile"):
                dose_rows.append(
                    {
                        "analysis_type": "risk_decile",
                        "selector": family,
                        "family": family,
                        "decile": int(decile),
                        "n": int(len(grp)),
                        "mean_score": float(np.mean(grp[score_col])),
                        "false_pass_rate": float(np.mean(grp["false_pass"])),
                    }
                )
    dose_df = pd.DataFrame(dose_rows)

    def _row(selector: str, condition: str) -> pd.Series | None:
        sub = condition_table[(condition_table["selector"] == selector) & (condition_table["condition"] == condition)]
        return sub.iloc[0] if not sub.empty else None

    prompt_win = False
    prompt_winner = None
    prompt_details: list[dict[str, Any]] = []
    for selector, candidate in primary_pairs:
        cmp_row = comparison_df[(comparison_df["selector"] == selector) & (comparison_df["candidate"] == candidate)]
        if cmp_row.empty:
            continue
        cmpd = cmp_row.iloc[0].to_dict()
        random_cmp = _pairwise_comparison(raw_df, selector, candidate, "random_constant", seed + 101)
        shuffled_cmp = _pairwise_comparison(raw_df, selector, candidate, "prompt_only_risk_neutral_hidden_shuffled", seed + 211)
        mean_row = _row(selector, "prompt_only_mean_matched_constant_hidden")
        cand_row = _row(selector, candidate)
        outperformed_by_mean = False
        if mean_row is not None and cand_row is not None:
            outperformed_by_mean = int(mean_row["false_pass_count"]) < int(cand_row["false_pass_count"])
        passed = (
            int(cmpd.get("false_pass_improvement_count", 0)) > 0
            and float(cmpd.get("false_pass_improvement_ci_low", np.nan)) > 0.0
            and float(cmpd.get("false_pass_p_value", np.nan)) < 0.05
            and int(cmpd.get("added_false_fails", 99999)) <= 3
            and int(random_cmp.get("false_pass_improvement_count", 0)) > 0
            and float(random_cmp.get("false_pass_p_value", np.nan)) < 0.05
            and int(shuffled_cmp.get("false_pass_improvement_count", 0)) > 0
            and float(shuffled_cmp.get("false_pass_p_value", np.nan)) < 0.05
            and not outperformed_by_mean
        )
        prompt_details.append(
            {
                "selector": selector,
                "candidate": candidate,
                "passed": bool(passed),
                "comparison_vs_steer_escape": cmpd,
                "comparison_vs_random": random_cmp,
                "comparison_vs_shuffled": shuffled_cmp,
                "outperformed_by_mean_matched_constant": bool(outperformed_by_mean),
            }
        )
        if passed:
            prompt_win = True
            prompt_winner = {"selector": selector, "condition": candidate}

    oracle_details: list[dict[str, Any]] = []
    oracle_win = False
    oracle_winner = None
    for selector, candidate in [
        ("CurrentTrigger579", "token_time_only_risk_neutral_hidden"),
        ("CurrentTrigger579", "joint_oracle_risk_neutral_hidden"),
        ("TopToken579", "token_time_only_risk_neutral_hidden"),
        ("TopJoint579", "joint_oracle_risk_neutral_hidden"),
    ]:
        cmp_row = comparison_df[(comparison_df["selector"] == selector) & (comparison_df["candidate"] == candidate)]
        if cmp_row.empty:
            continue
        cmpd = cmp_row.iloc[0].to_dict()
        random_cmp = _pairwise_comparison(raw_df, selector, candidate, "random_constant", seed + 307)
        mean_candidate = candidate.replace("risk_neutral_hidden", "mean_matched_constant_hidden")
        mean_row = _row(selector, mean_candidate)
        cand_row = _row(selector, candidate)
        outperformed_by_mean = False
        if mean_row is not None and cand_row is not None:
            outperformed_by_mean = int(mean_row["false_pass_count"]) < int(cand_row["false_pass_count"])
        passed = (
            int(cmpd.get("false_pass_improvement_count", 0)) > 0
            and float(cmpd.get("false_pass_improvement_ci_low", np.nan)) > 0.0
            and float(cmpd.get("false_pass_p_value", np.nan)) < 0.05
            and int(cmpd.get("added_false_fails", 99999)) <= 3
            and int(random_cmp.get("false_pass_improvement_count", 0)) > 0
            and float(random_cmp.get("false_pass_p_value", np.nan)) < 0.05
            and not outperformed_by_mean
        )
        oracle_details.append(
            {
                "selector": selector,
                "candidate": candidate,
                "passed": bool(passed),
                "comparison_vs_steer_escape": cmpd,
                "comparison_vs_random": random_cmp,
                "outperformed_by_mean_matched_constant": bool(outperformed_by_mean),
            }
        )
        if passed and not oracle_win:
            oracle_win = True
            oracle_winner = {"selector": selector, "condition": candidate}

    current_base = _row("CurrentTrigger579", "steer_escape_constant")
    current_prompt = _row("CurrentTrigger579", "prompt_only_risk_neutral_hidden")
    top_prompt_base = _row("TopPrompt579", "steer_escape_constant")
    top_prompt_risk = _row("TopPrompt579", "prompt_only_risk_neutral_hidden")
    selector_gain = np.nan
    dose_gain = np.nan
    combined_gain = np.nan
    if current_base is not None and top_prompt_base is not None:
        selector_gain = float(current_base["false_pass_rate"] - top_prompt_base["false_pass_rate"])
    if current_base is not None and current_prompt is not None:
        dose_gain = float(current_base["false_pass_rate"] - current_prompt["false_pass_rate"])
    if current_base is not None and top_prompt_risk is not None:
        combined_gain = float(current_base["false_pass_rate"] - top_prompt_risk["false_pass_rate"])
    if selector_gain == selector_gain and dose_gain == dose_gain:
        if selector_gain > 0 and dose_gain > 0:
            gain_driver = "both"
        elif selector_gain > 0:
            gain_driver = "selector"
        elif dose_gain > 0:
            gain_driver = "dose"
        else:
            gain_driver = "none"
    else:
        gain_driver = "unknown"

    safer_but_weaker = False
    for selector in ["CurrentTrigger579", "TopPrompt579"]:
        risk_row = _row(selector, "prompt_only_risk_neutral_hidden")
        base_row = _row(selector, "steer_escape_constant")
        if risk_row is None or base_row is None:
            continue
        if int(risk_row["false_fail_count"]) < int(base_row["false_fail_count"]) and int(risk_row["false_pass_count"]) >= int(base_row["false_pass_count"]):
            safer_but_weaker = True
            break

    if prompt_win:
        verdict = "better_than_steer_escape"
    elif oracle_win:
        verdict = "competitive_but_oracle_only"
    elif safer_but_weaker:
        verdict = "safer_but_weaker"
    else:
        verdict = "not_worth_it"

    summary = {
        "source_run_dir": str(source_root),
        "evidence_output_dir": str(evidence_root),
        "output_dir": str(out_root),
        "study_type": "offline_intervention_study",
        "prompt_only_can_claim_one_pass_control": True,
        "score_label": "P(false_pass | hallucinatory, predicted_PASS, x)",
        "n_hallucinatory": int(len(sample_df)),
        "n_predicted_pass": int(len(pred_pass)),
        "current_trigger_n": int(k),
        "selected_union_n": int(len(all_selected_ids)),
        "prompt_cache_reused": True,
        "intervention_site_semantics": "exact_prompt_end_readout_control_because_intervention_site_matches_readout_site",
        "feature_provenance": provenance_details,
        "risk_model_feature_families": family_used_cols,
        "trigger_sets": trigger_df.to_dict(orient="records"),
        "primary_prompt_only_comparisons": prompt_details,
        "oracle_comparisons": oracle_details,
        "selector_gain_false_pass_rate": selector_gain,
        "dose_gain_false_pass_rate": dose_gain,
        "combined_gain_false_pass_rate": combined_gain,
        "gain_driver": gain_driver,
        "prompt_only_winner": prompt_winner,
        "oracle_winner": oracle_winner,
        "verdict": verdict,
    }

    _plot_outputs(out_root, risk_metrics, pred_pass, trigger_df, condition_table, dose_df)
    _write_json(out_root / "summary.json", summary)
    risk_metrics.to_csv(out_root / "risk_model_metrics.csv", index=False)
    pred_pass.to_csv(out_root / "sample_scores.csv", index=False)
    raw_df.to_csv(out_root / "condition_results.csv", index=False)
    trigger_df.to_csv(out_root / "trigger_comparison.csv", index=False)
    dose_df.to_csv(out_root / "dose_response.csv", index=False)
    logger.info("Bullshit-neutralizer study complete. Verdict: %s", verdict)
    return NeutralizerArtifacts(
        summary=summary,
        risk_model_metrics=risk_metrics,
        sample_scores=pred_pass,
        condition_results=raw_df,
        trigger_comparison=trigger_df,
        dose_response=dose_df,
    )
