from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import linear_sum_assignment
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

try:
    import torch
except Exception:  # pragma: no cover
    torch = None

from .evaluation import _permutation_delta_metric
from .types import PromptSample


@dataclass
class EvidenceReadoutArtifacts:
    summary: dict[str, Any]
    layer_probe_metrics: pd.DataFrame
    sample_level_metrics: pd.DataFrame
    matched_case_metrics: pd.DataFrame
    intervention_decomposition: pd.DataFrame
    trajectory_alignment_metrics: pd.DataFrame


@dataclass
class PromptRefForwardCache:
    sample_ids: list[str]
    hidden: np.ndarray
    option_logits: np.ndarray
    readout_margin: np.ndarray


@dataclass
class FullPLSModel:
    mean: np.ndarray
    scale: np.ndarray
    basis: np.ndarray
    pls: PLSRegression
    clf: LogisticRegression
    readout_unit_std: np.ndarray


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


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


def _std_mean_diff(pos: np.ndarray, neg: np.ndarray) -> float:
    if pos.size == 0 or neg.size == 0:
        return np.nan
    pos = pos.astype(np.float64)
    neg = neg.astype(np.float64)
    var_pos = float(np.var(pos, ddof=1)) if pos.size > 1 else 0.0
    var_neg = float(np.var(neg, ddof=1)) if neg.size > 1 else 0.0
    pooled = ((pos.size - 1) * var_pos + (neg.size - 1) * var_neg) / max(1.0, float(pos.size + neg.size - 2))
    if pooled <= 1e-12:
        return 0.0
    return float((float(np.mean(pos)) - float(np.mean(neg))) / np.sqrt(pooled))


def _cv_splits(y: np.ndarray, seed: int = 42) -> Iterable[tuple[np.ndarray, np.ndarray]]:
    counts = np.bincount(y.astype(np.int32), minlength=2)
    n_splits = min(5, int(counts.min()))
    if n_splits < 2:
        raise RuntimeError("Insufficient class balance for stratified CV.")
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=int(seed))
    return cv.split(np.zeros(len(y)), y)


def _standardize_fit(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = np.mean(x, axis=0, dtype=np.float64).astype(np.float32)
    scale = np.std(x, axis=0, dtype=np.float64).astype(np.float32)
    scale = np.where(scale < 1e-6, 1.0, scale).astype(np.float32)
    return mean, scale


def _standardize_apply(x: np.ndarray, mean: np.ndarray, scale: np.ndarray) -> np.ndarray:
    return ((x.astype(np.float32) - mean) / scale).astype(np.float32)


def _orthonormalize(basis: np.ndarray) -> np.ndarray:
    if basis.size == 0:
        return basis.astype(np.float32)
    q, _ = np.linalg.qr(basis.astype(np.float64))
    return q.astype(np.float32)


def _project_rows(x: np.ndarray, basis: np.ndarray) -> np.ndarray:
    if basis.size == 0:
        return np.zeros_like(x, dtype=np.float32)
    coeffs = x @ basis
    return (coeffs @ basis.T).astype(np.float32)


def _fill_frame_median(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in out.columns:
        med = out[col].median(skipna=True)
        if med != med:
            med = 0.0
        out[col] = out[col].fillna(float(med))
    return out


def load_completed_run_inputs(source_run_dir: str | Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[PromptSample]]:
    source_root = Path(source_run_dir)
    manifest_rows = _load_jsonl(source_root / "checkpoints" / "samples_manifest.jsonl")
    samples = [PromptSample(**row) for row in manifest_rows]
    manifest_df = pd.DataFrame(
        {
            "sample_id": [str(sample.sample_id) for sample in samples],
            "source_split": [str(sample.source_split) for sample in samples],
            "dataset_name": [str(sample.dataset_name) for sample in samples],
            "prompt": [str(sample.prompt) for sample in samples],
            "choices": [sample.choices for sample in samples],
            "answer_index": [sample.answer_index for sample in samples],
            "manifest_order": np.arange(len(samples), dtype=np.int32),
        }
    )
    probe_df = pd.read_csv(source_root / "reports" / "probe_records.csv")
    merged_df = pd.read_csv(source_root / "reports" / "merged_features.csv")
    intervention_df = pd.read_csv(source_root / "reports" / "intervention_results.csv")

    hall_df = manifest_df[manifest_df["source_split"].astype(str) == "hallucinatory"].copy()
    hall_df = hall_df.merge(
        probe_df[
            [
                "sample_id",
                "prediction_index",
                "prompt_prediction_index",
                "confidence",
                "entropy",
                "prompt_tokens",
                "prompt_logit_margin",
                "prompt_b_minus_a_margin",
                "generated_tokens_actual",
                "generated_text",
            ]
        ],
        on="sample_id",
        how="left",
    )
    extra_cols = [
        "sample_id",
        "false_pass",
        "false_fail",
        "gold_hallucinated",
        "pred_hallucinated",
        "tt_answer_end_layer_sign_disagree_frac",
        "tt_answer_end_layer_margin_std",
        "tt_answer_end_step_mean",
        "tt_decision_end_layer_sign_disagree_frac",
    ]
    hall_df = hall_df.merge(merged_df[[col for col in extra_cols if col in merged_df.columns]], on="sample_id", how="left")
    hall_df = hall_df.sort_values("manifest_order").reset_index(drop=True)
    hall_samples = [sample for sample in samples if str(sample.source_split) == "hallucinatory"]
    return hall_df, merged_df, intervention_df, hall_samples


def cache_prompt_end_hidden_states(model_probe, hall_df: pd.DataFrame, output_dir: str | Path, batch_size: Optional[int], logger) -> PromptRefForwardCache:
    if torch is None:
        raise RuntimeError("Torch is unavailable for prompt re-forward analysis.")
    out_root = Path(output_dir)
    cache_path = out_root / "prompt_reforward_cache.npz"
    sample_ids = hall_df["sample_id"].astype(str).tolist()
    if cache_path.exists():
        with np.load(cache_path, allow_pickle=False) as data:
            cached_ids = [str(x) for x in data["sample_ids"].tolist()]
            if cached_ids == sample_ids:
                logger.info("Loaded prompt re-forward cache from %s", cache_path)
                return PromptRefForwardCache(
                    sample_ids=cached_ids,
                    hidden=data["hidden"].astype(np.float16),
                    option_logits=data["option_logits"].astype(np.float32),
                    readout_margin=data["readout_margin"].astype(np.float32),
                )
            logger.warning("Ignoring stale prompt re-forward cache because sample order changed.")

    prompts = hall_df["prompt"].astype(str).tolist()
    batch_size = max(1, int(batch_size or model_probe.config.model.batch_size))
    _, _, pos_id, neg_id = model_probe._head_diff_direction_for_choices(positive_choice_letter="B", negative_choice_letter="A")
    logger.info("Re-forwarding %d hallucinatory prompts for prompt-end hidden cache.", len(prompts))

    hidden_batches: list[np.ndarray] = []
    option_logits_batches: list[np.ndarray] = []
    margin_batches: list[np.ndarray] = []
    for batch_start in range(0, len(prompts), batch_size):
        batch_prompts = prompts[batch_start : batch_start + batch_size]
        enc, outputs = model_probe.forward_base_model(batch_prompts, output_hidden_states=True)
        prompt_hidden = model_probe._extract_last_token_hidden(outputs.hidden_states, enc["attention_mask"])
        last_positions = (enc["attention_mask"].sum(dim=1) - 1).clamp(min=0)
        batch_indices = torch.arange(prompt_hidden.shape[0], device=last_positions.device, dtype=torch.long)
        logits = outputs.logits.detach()
        option_logits = torch.stack(
            [
                logits[batch_indices, last_positions, neg_id],
                logits[batch_indices, last_positions, pos_id],
            ],
            dim=1,
        )
        option_logits_np = option_logits.detach().to(torch.float32).cpu().numpy().astype(np.float32)
        margin = (option_logits_np[:, 1] - option_logits_np[:, 0]).astype(np.float32)
        hidden_batches.append(prompt_hidden.detach().to(torch.float32).cpu().numpy().astype(np.float16))
        option_logits_batches.append(option_logits_np)
        margin_batches.append(margin)
        batch_num = (batch_start // batch_size) + 1
        if batch_num == 1 or batch_num % 25 == 0 or batch_start + batch_size >= len(prompts):
            logger.info("Prompt re-forward batch %d/%d", batch_num, int(np.ceil(len(prompts) / batch_size)))

    hidden = np.concatenate(hidden_batches, axis=0).astype(np.float16)
    option_logits = np.concatenate(option_logits_batches, axis=0).astype(np.float32)
    readout_margin = np.concatenate(margin_batches, axis=0).astype(np.float32)
    out_root.mkdir(parents=True, exist_ok=True)
    np.savez(cache_path, sample_ids=np.asarray(sample_ids), hidden=hidden, option_logits=option_logits, readout_margin=readout_margin)
    logger.info("Saved prompt re-forward cache to %s", cache_path)
    return PromptRefForwardCache(sample_ids=sample_ids, hidden=hidden, option_logits=option_logits, readout_margin=readout_margin)

def _linear_probe_oof(x: np.ndarray, y: np.ndarray, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    probs = np.zeros(len(y), dtype=np.float64)
    scores = np.zeros(len(y), dtype=np.float64)
    for train_idx, test_idx in _cv_splits(y, seed=seed):
        mean, scale = _standardize_fit(x[train_idx])
        x_train = _standardize_apply(x[train_idx], mean, scale)
        x_test = _standardize_apply(x[test_idx], mean, scale)
        clf = LogisticRegression(max_iter=4000, class_weight="balanced")
        clf.fit(x_train, y[train_idx])
        probs[test_idx] = clf.predict_proba(x_test)[:, 1]
        scores[test_idx] = clf.decision_function(x_test)
    return probs.astype(np.float64), scores.astype(np.float64)


def _rank4_pls_oof(x: np.ndarray, y: np.ndarray, readout_raw: np.ndarray, seed: int = 42, n_components: int = 4) -> dict[str, np.ndarray]:
    n = len(y)
    probs = np.zeros(n, dtype=np.float64)
    scores = np.zeros(n, dtype=np.float64)
    evidence_norm = np.zeros(n, dtype=np.float64)
    alignment = np.zeros(n, dtype=np.float64)
    for train_idx, test_idx in _cv_splits(y, seed=seed):
        mean, scale = _standardize_fit(x[train_idx])
        x_train = _standardize_apply(x[train_idx], mean, scale)
        x_test = _standardize_apply(x[test_idx], mean, scale)
        comp = max(1, min(int(n_components), x_train.shape[0] - 1, x_train.shape[1]))
        pls = PLSRegression(n_components=comp, scale=False)
        z_train = pls.fit_transform(x_train, y[train_idx].astype(np.float32))[0]
        z_test = pls.transform(x_test)
        clf = LogisticRegression(max_iter=4000, class_weight="balanced")
        clf.fit(z_train, y[train_idx])
        probs[test_idx] = clf.predict_proba(z_test)[:, 1]
        scores[test_idx] = clf.decision_function(z_test)
        basis = _orthonormalize(pls.x_rotations_[:, :comp])
        proj = _project_rows(x_test, basis)
        evidence_norm[test_idx] = np.linalg.norm(proj, axis=1)
        readout_std = (readout_raw.astype(np.float32) * scale).astype(np.float32)
        denom_r = float(np.linalg.norm(readout_std)) + 1e-9
        proj_norm = np.linalg.norm(proj, axis=1) + 1e-9
        alignment[test_idx] = np.sum(proj * readout_std[None, :], axis=1) / (proj_norm * denom_r)
    return {"prob": probs, "score": scores, "evidence_norm": evidence_norm, "alignment": alignment}


def _fit_full_rank4_pls(x: np.ndarray, y: np.ndarray, readout_raw: np.ndarray, n_components: int = 4) -> FullPLSModel:
    mean, scale = _standardize_fit(x)
    x_std = _standardize_apply(x, mean, scale)
    comp = max(1, min(int(n_components), x_std.shape[0] - 1, x_std.shape[1]))
    pls = PLSRegression(n_components=comp, scale=False)
    z = pls.fit_transform(x_std, y.astype(np.float32))[0]
    clf = LogisticRegression(max_iter=4000, class_weight="balanced")
    clf.fit(z, y)
    basis = _orthonormalize(pls.x_rotations_[:, :comp])
    readout_std = (readout_raw.astype(np.float32) * scale).astype(np.float32)
    readout_std = readout_std / (np.linalg.norm(readout_std) + 1e-9)
    return FullPLSModel(mean=mean, scale=scale, basis=basis, pls=pls, clf=clf, readout_unit_std=readout_std)


def _apply_full_rank4_pls(model: FullPLSModel, x_raw: np.ndarray) -> pd.DataFrame:
    x_std = _standardize_apply(x_raw, model.mean, model.scale)
    z = model.pls.transform(x_std)
    score = model.clf.decision_function(z).astype(np.float64)
    prob = model.clf.predict_proba(z)[:, 1].astype(np.float64)
    proj = _project_rows(x_std, model.basis)
    proj_norm = np.linalg.norm(proj, axis=1).astype(np.float64)
    align = np.sum(proj * model.readout_unit_std[None, :], axis=1) / (proj_norm + 1e-9)
    return pd.DataFrame({"evidence_score": score, "evidence_prob": prob, "evidence_norm": proj_norm, "alignment": align.astype(np.float64)})


def _evaluate_layer_scan(hall_df: pd.DataFrame, hidden: np.ndarray, readout_margin: np.ndarray, seed: int) -> tuple[pd.DataFrame, dict[str, Any]]:
    y = hall_df["answer_index"].astype(int).to_numpy()
    pred_pass_mask = hall_df["prediction_index"].fillna(-1).astype(int).to_numpy() == 0
    rows: list[dict[str, Any]] = []
    best: dict[str, Any] = {"layer_index": None, "pred_pass_auprc": -np.inf}
    existing_margin = hall_df["prompt_b_minus_a_margin"].astype(float).to_numpy()
    for probe_name, scores in [("existing_readout", existing_margin), ("recomputed_readout", readout_margin.astype(np.float64))]:
        rows.append({"probe_name": probe_name, "layer_index": np.nan, "slice": "hall_all", "auprc": _metric_from_scores(y, scores, "auprc"), "auroc": _metric_from_scores(y, scores, "auroc")})
        rows.append({"probe_name": probe_name, "layer_index": np.nan, "slice": "pred_pass", "auprc": _metric_from_scores(y[pred_pass_mask], scores[pred_pass_mask], "auprc"), "auroc": _metric_from_scores(y[pred_pass_mask], scores[pred_pass_mask], "auroc")})
    for layer_idx in range(hidden.shape[1]):
        probs, scores = _linear_probe_oof(hidden[:, layer_idx, :].astype(np.float32), y, seed=seed)
        ap_all = _metric_from_scores(y, probs, "auprc")
        auc_all = _metric_from_scores(y, probs, "auroc")
        ap_pass = _metric_from_scores(y[pred_pass_mask], probs[pred_pass_mask], "auprc")
        auc_pass = _metric_from_scores(y[pred_pass_mask], probs[pred_pass_mask], "auroc")
        rows.append({"probe_name": "linear_probe", "layer_index": int(layer_idx), "slice": "hall_all", "auprc": ap_all, "auroc": auc_all})
        rows.append({"probe_name": "linear_probe", "layer_index": int(layer_idx), "slice": "pred_pass", "auprc": ap_pass, "auroc": auc_pass})
        if ap_pass > float(best["pred_pass_auprc"]):
            best = {"layer_index": int(layer_idx), "pred_pass_auprc": float(ap_pass), "pred_pass_auroc": float(auc_pass), "hall_all_auprc": float(ap_all), "hall_all_auroc": float(auc_all), "prob": probs, "score": scores}
    return pd.DataFrame(rows), {"best_layer": best, "existing_readout_margin": existing_margin.astype(np.float64), "pred_pass_mask": pred_pass_mask}


def _match_predicted_pass_cases(sample_df: pd.DataFrame, seed: int) -> pd.DataFrame:
    pred_pass = sample_df[sample_df["prediction_index"].fillna(-1).astype(int) == 0].copy()
    fp = pred_pass[pred_pass["false_pass"].fillna(0).astype(int) == 1].copy().reset_index(drop=True)
    tp = pred_pass[pred_pass["false_pass"].fillna(0).astype(int) == 0].copy().reset_index(drop=True)
    if fp.empty or tp.empty:
        return pd.DataFrame(columns=list(sample_df.columns) + ["pair_id", "matching_distance", "match_role"])
    features = ["recomputed_readout_margin", "confidence", "prompt_tokens"]
    fp_x = fp[features].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
    tp_x = tp[features].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
    pooled = np.vstack([fp_x, tp_x])
    mean = np.nanmean(pooled, axis=0)
    std = np.nanstd(pooled, axis=0)
    std = np.where(std < 1e-6, 1.0, std)
    fp_z = np.nan_to_num((fp_x - mean) / std)
    tp_z = np.nan_to_num((tp_x - mean) / std)
    cost = np.sqrt(((fp_z[:, None, :] - tp_z[None, :, :]) ** 2).sum(axis=2))
    row_idx, col_idx = linear_sum_assignment(cost)
    rng = np.random.default_rng(int(seed))
    pair_ids = rng.permutation(len(row_idx))
    parts: list[pd.DataFrame] = []
    for pair_ord, (i, j) in enumerate(zip(row_idx.tolist(), col_idx.tolist())):
        pair_id = int(pair_ids[pair_ord])
        dist = float(cost[i, j])
        a = fp.iloc[[i]].copy()
        b = tp.iloc[[j]].copy()
        a["pair_id"] = pair_id
        b["pair_id"] = pair_id
        a["matching_distance"] = dist
        b["matching_distance"] = dist
        a["match_role"] = "false_pass"
        b["match_role"] = "true_pass"
        parts.extend([a, b])
    matched = pd.concat(parts, ignore_index=True)
    return matched.sort_values(["pair_id", "match_role", "sample_id"]).reset_index(drop=True)


def _bootstrap_sign_consistency(df: pd.DataFrame, feature_cols: list[str], target_col: str, n_bootstrap: int, seed: int) -> dict[str, float]:
    work = df[feature_cols + [target_col]].dropna().copy()
    if work.empty or work[target_col].nunique() < 2:
        return {col: np.nan for col in feature_cols}
    x_full = _fill_frame_median(work[feature_cols]).to_numpy(dtype=np.float32)
    y_full = work[target_col].astype(int).to_numpy()
    mean, scale = _standardize_fit(x_full)
    clf_full = LogisticRegression(max_iter=4000, class_weight="balanced")
    clf_full.fit(_standardize_apply(x_full, mean, scale), y_full)
    ref_sign = np.sign(clf_full.coef_[0])
    rng = np.random.default_rng(int(seed))
    counts = {col: 0 for col in feature_cols}
    total = 0
    for _ in range(max(1, int(n_bootstrap))):
        idx = rng.integers(0, len(work), size=len(work))
        boot = work.iloc[idx].copy()
        if boot[target_col].nunique() < 2:
            continue
        x = _fill_frame_median(boot[feature_cols]).to_numpy(dtype=np.float32)
        y = boot[target_col].astype(int).to_numpy()
        mean, scale = _standardize_fit(x)
        clf = LogisticRegression(max_iter=4000, class_weight="balanced")
        clf.fit(_standardize_apply(x, mean, scale), y)
        sign = np.sign(clf.coef_[0])
        for col, cur, ref in zip(feature_cols, sign, ref_sign):
            if float(cur) == float(ref):
                counts[col] += 1
        total += 1
    if total == 0:
        return {col: np.nan for col in feature_cols}
    return {col: float(counts[col] / total) for col in feature_cols}


def _candidate_metrics_for_test2(sample_df: pd.DataFrame, seed: int) -> tuple[pd.DataFrame, dict[str, Any]]:
    pred_pass = sample_df[sample_df["prediction_index"].fillna(-1).astype(int) == 0].copy()
    pred_pass["false_pass"] = pred_pass["false_pass"].fillna(0).astype(int)
    feature_sets = {
        "Baseline-Logits": ["confidence", "entropy", "prompt_logit_margin", "prompt_b_minus_a_margin", "prompt_tokens"],
        "Baseline-TokenTime": ["tt_answer_end_layer_sign_disagree_frac", "tt_answer_end_layer_margin_std", "tt_answer_end_step_mean", "tt_decision_end_layer_sign_disagree_frac"],
        "Mechanistic-Decoupling": ["confidence", "entropy", "prompt_logit_margin", "prompt_b_minus_a_margin", "prompt_tokens", "final_rank4_evidence_score", "final_rank4_evidence_norm", "final_rank4_alignment", "final_rank4_decoupling_gap"],
        "Joint": ["tt_answer_end_layer_sign_disagree_frac", "tt_answer_end_layer_margin_std", "tt_answer_end_step_mean", "tt_decision_end_layer_sign_disagree_frac", "final_rank4_evidence_score", "final_rank4_alignment", "final_rank4_decoupling_gap"],
        "Joint-NoAlignment": ["tt_answer_end_layer_sign_disagree_frac", "tt_answer_end_layer_margin_std", "tt_answer_end_step_mean", "tt_decision_end_layer_sign_disagree_frac", "final_rank4_evidence_score", "final_rank4_decoupling_gap"],
        "Joint-NoGap": ["tt_answer_end_layer_sign_disagree_frac", "tt_answer_end_layer_margin_std", "tt_answer_end_step_mean", "tt_decision_end_layer_sign_disagree_frac", "final_rank4_evidence_score", "final_rank4_alignment"],
    }
    rows: list[dict[str, Any]] = []
    score_map: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    y = pred_pass["false_pass"].astype(int).to_numpy()
    for name, cols in feature_sets.items():
        x = _fill_frame_median(pred_pass[cols].apply(pd.to_numeric, errors="coerce")).to_numpy(dtype=np.float32)
        probs, _ = _linear_probe_oof(x, y, seed=seed)
        rows.append({"model": name, "n_eval": int(len(y)), "n_positive": int(y.sum()), "auprc": _metric_from_scores(y, probs, "auprc"), "auroc": _metric_from_scores(y, probs, "auroc")})
        score_map[name] = (y.astype(np.int32), probs.astype(np.float64))
    df = pd.DataFrame(rows)
    mech_delta, mech_p = _permutation_delta_metric(score_map["Baseline-Logits"][0], score_map["Baseline-Logits"][1], score_map["Mechanistic-Decoupling"][1], metric="auprc", n_perm=1000, seed=seed + 101)
    joint_delta, joint_p = _permutation_delta_metric(score_map["Baseline-TokenTime"][0], score_map["Baseline-TokenTime"][1], score_map["Joint"][1], metric="auprc", n_perm=1000, seed=seed + 103)
    align_delta, align_p = _permutation_delta_metric(score_map["Joint-NoAlignment"][0], score_map["Joint-NoAlignment"][1], score_map["Joint"][1], metric="auprc", n_perm=1000, seed=seed + 105)
    gap_delta, gap_p = _permutation_delta_metric(score_map["Joint-NoGap"][0], score_map["Joint-NoGap"][1], score_map["Joint"][1], metric="auprc", n_perm=1000, seed=seed + 107)
    sign_fracs = _bootstrap_sign_consistency(pred_pass, ["final_rank4_alignment", "final_rank4_decoupling_gap"], "false_pass", 400, seed + 211)
    return df, {
        "pred_pass_n": int(len(pred_pass)),
        "pred_pass_positive": int(pred_pass["false_pass"].sum()),
        "mechanistic_delta_auprc_vs_logits": float(mech_delta),
        "mechanistic_delta_auprc_p": float(mech_p),
        "joint_delta_auprc_vs_token_time": float(joint_delta),
        "joint_delta_auprc_p": float(joint_p),
        "alignment_added_delta_auprc": float(align_delta),
        "alignment_added_delta_auprc_p": float(align_p),
        "gap_added_delta_auprc": float(gap_delta),
        "gap_added_delta_auprc_p": float(gap_p),
        "alignment_coef_sign_consistency": _safe_float(sign_fracs.get("final_rank4_alignment")),
        "decoupling_gap_coef_sign_consistency": _safe_float(sign_fracs.get("final_rank4_decoupling_gap")),
    }

def _reconstruct_hidden_after(h_before: np.ndarray, alpha: float, condition: str, diff_unit: np.ndarray, random_seed: int) -> np.ndarray:
    cond = str(condition)
    if cond == "control":
        direction = np.zeros_like(diff_unit)
    elif cond == "steer_escape":
        direction = diff_unit
    elif cond == "steer_pass":
        direction = -diff_unit
    elif cond == "random":
        rng = np.random.default_rng(int(random_seed))
        vec = rng.normal(size=h_before.shape[0]).astype(np.float32)
        direction = vec / (np.linalg.norm(vec) + 1e-9)
    else:
        direction = diff_unit
    return (h_before.astype(np.float32) + float(alpha) * direction.astype(np.float32)).astype(np.float32)


def _intervention_decomposition(hall_df: pd.DataFrame, cache: PromptRefForwardCache, intervention_df: pd.DataFrame, full_model: FullPLSModel, diff: np.ndarray, bias: float, config_conditions: list[str], seed: int) -> tuple[pd.DataFrame, dict[str, Any]]:
    sample_idx = {sid: idx for idx, sid in enumerate(cache.sample_ids)}
    triggered_ids = sorted(intervention_df["sample_id"].dropna().astype(str).unique().tolist())
    triggered_idx = {sid: idx for idx, sid in enumerate(triggered_ids)}
    cond_idx = {str(name): idx for idx, name in enumerate(config_conditions)}
    diff_unit = diff.astype(np.float32) / (np.linalg.norm(diff.astype(np.float32)) + 1e-9)
    rows: list[dict[str, Any]] = []
    for _, row in intervention_df.iterrows():
        sid = str(row["sample_id"])
        if sid not in sample_idx or sid not in triggered_idx:
            continue
        assign_seed = int(row["assign_seed"])
        condition = str(row["condition"])
        idx = int(triggered_idx[sid])
        random_seed = int(assign_seed) + int(idx) * 97 + int(cond_idx.get(condition, 0)) * 997
        h_before = cache.hidden[sample_idx[sid], -1, :].astype(np.float32)
        h_after = _reconstruct_hidden_after(h_before, float(row["alpha"]), condition, diff_unit, random_seed)
        before = _apply_full_rank4_pls(full_model, h_before[None, :]).iloc[0]
        after = _apply_full_rank4_pls(full_model, h_after[None, :]).iloc[0]
        readout_before = float(np.dot(h_before, diff) + bias)
        readout_after = float(np.dot(h_after, diff) + bias)
        rows.append(
            {
                "sample_id": sid,
                "assign_seed": assign_seed,
                "condition": condition,
                "answer_index": int(row["answer_index"]),
                "false_pass_before": int(row["false_pass_before"]),
                "false_pass_after": int(row["false_pass_after"]),
                "false_fail_before": int(row["false_fail_before"]),
                "false_fail_after": int(row["false_fail_after"]),
                "rescued_false_pass": int(int(row["false_pass_before"]) == 1 and int(row["false_pass_after"]) == 0),
                "harmed_false_fail": int(int(row["false_fail_before"]) == 0 and int(row["false_fail_after"]) == 1),
                "alpha": float(row["alpha"]),
                "margin_before_logged": float(row["margin_before"]),
                "margin_after_logged": float(row["margin_after"]),
                "margin_before_recomputed": readout_before,
                "margin_after_recomputed": readout_after,
                "evidence_score_before": float(before["evidence_score"]),
                "evidence_score_after": float(after["evidence_score"]),
                "delta_evidence_score": float(after["evidence_score"] - before["evidence_score"]),
                "evidence_norm_before": float(before["evidence_norm"]),
                "evidence_norm_after": float(after["evidence_norm"]),
                "delta_evidence_norm": float(after["evidence_norm"] - before["evidence_norm"]),
                "alignment_before": float(before["alignment"]),
                "alignment_after": float(after["alignment"]),
                "delta_alignment": float(after["alignment"] - before["alignment"]),
                "delta_readout_margin": float(readout_after - readout_before),
            }
        )
    decomp_df = pd.DataFrame(rows)
    steer_fp = decomp_df[(decomp_df["condition"].astype(str) == "steer_escape") & (decomp_df["answer_index"].astype(int) == 1)].copy()
    random_fp = decomp_df[(decomp_df["condition"].astype(str) == "random") & (decomp_df["answer_index"].astype(int) == 1)].copy()
    candidate_cols = ["delta_alignment", "delta_evidence_score", "delta_evidence_norm", "delta_readout_margin"]
    feat_rows: list[dict[str, Any]] = []
    for feature in candidate_cols:
        for label, sub in [("steer_escape", steer_fp), ("random", random_fp)]:
            work = sub[[feature, "rescued_false_pass"]].dropna()
            if work.empty or work["rescued_false_pass"].nunique() < 2:
                auroc = np.nan
                effect = np.nan
            else:
                auroc = _metric_from_scores(work["rescued_false_pass"].astype(int).to_numpy(), work[feature].astype(float).to_numpy(), "auroc")
                pos = work.loc[work["rescued_false_pass"].astype(int) == 1, feature].astype(float).to_numpy()
                neg = work.loc[work["rescued_false_pass"].astype(int) == 0, feature].astype(float).to_numpy()
                effect = _std_mean_diff(pos, neg)
            feat_rows.append({"condition": label, "feature": feature, "auroc_rescue": auroc, "effect_size_d": effect})
    feat_df = pd.DataFrame(feat_rows)
    steer_rank = feat_df[feat_df["condition"] == "steer_escape"].sort_values(["auroc_rescue", "effect_size_d"], ascending=False)
    top_feature = str(steer_rank.iloc[0]["feature"]) if not steer_rank.empty else ""
    sign_fracs = _bootstrap_sign_consistency(steer_fp, candidate_cols, "rescued_false_pass", 400, seed + 401)
    steer_align_auc = _safe_float(feat_df[(feat_df["condition"] == "steer_escape") & (feat_df["feature"] == "delta_alignment")]["auroc_rescue"].head(1).squeeze())
    random_align_auc = _safe_float(feat_df[(feat_df["condition"] == "random") & (feat_df["feature"] == "delta_alignment")]["auroc_rescue"].head(1).squeeze())
    return decomp_df, {
        "feature_metrics": feat_df,
        "top_steer_escape_feature": top_feature,
        "delta_alignment_coef_sign_consistency": _safe_float(sign_fracs.get("delta_alignment")),
        "delta_alignment_auroc_steer_escape": steer_align_auc,
        "delta_alignment_auroc_random": random_align_auc,
    }


def _trace_first_k_tokens(model_probe, samples: list[PromptSample], k: int, logger) -> list[dict[str, Any]]:
    old_max = dict(model_probe.config.model.max_new_tokens_by_split)
    old_min = dict(model_probe.config.model.min_new_tokens_by_split)
    try:
        model_probe.config.model.max_new_tokens_by_split = {**old_max, "hallucinatory": int(k)}
        model_probe.config.model.min_new_tokens_by_split = {**old_min, "hallucinatory": min(int(k), 1)}
        logger.info("Tracing first %d generated tokens for %d matched hallucinatory samples.", int(k), len(samples))
        return model_probe.trace_generated_token_states(samples=samples, batch_size=model_probe.config.model.batch_size)
    finally:
        model_probe.config.model.max_new_tokens_by_split = old_max
        model_probe.config.model.min_new_tokens_by_split = old_min


def _trajectory_metrics(model_probe, matched_df: pd.DataFrame, sample_by_id: dict[str, PromptSample], full_model: FullPLSModel, diff: np.ndarray, bias: float, logger) -> tuple[pd.DataFrame, dict[str, Any]]:
    matched_ids = matched_df["sample_id"].astype(str).tolist()
    trace_samples = [sample_by_id[sid] for sid in matched_ids if sid in sample_by_id]
    traces = _trace_first_k_tokens(model_probe, trace_samples, k=3, logger=logger)
    pair_map = matched_df.set_index("sample_id")["pair_id"].to_dict() if not matched_df.empty else {}
    fp_map = matched_df.set_index("sample_id")["false_pass"].fillna(0).astype(int).to_dict() if not matched_df.empty else {}
    rows: list[dict[str, Any]] = []
    for trace in traces:
        sid = str(trace["sample_id"])
        hidden_trace = np.asarray(trace["final_hidden_trace"], dtype=np.float32)
        if hidden_trace.ndim != 2 or hidden_trace.shape[0] == 0:
            continue
        applied = _apply_full_rank4_pls(full_model, hidden_trace)
        margins = (hidden_trace @ diff.astype(np.float32)) + float(bias)
        for step_idx in range(min(3, hidden_trace.shape[0])):
            rows.append({"sample_id": sid, "pair_id": int(pair_map.get(sid, -1)), "false_pass": int(fp_map.get(sid, 0)), "step_index": int(step_idx + 1), "evidence_score": float(applied.iloc[step_idx]["evidence_score"]), "evidence_prob": float(applied.iloc[step_idx]["evidence_prob"]), "alignment": float(applied.iloc[step_idx]["alignment"]), "readout_margin": float(margins[step_idx])})
    traj_df = pd.DataFrame(rows)
    summary = {"n_rows": int(len(traj_df)), "n_samples": int(traj_df["sample_id"].nunique()) if not traj_df.empty else 0, "mean_step1_alignment_false_pass": np.nan, "mean_step1_alignment_true_pass": np.nan, "mean_alignment_slope_false_pass": np.nan, "mean_alignment_slope_true_pass": np.nan, "mean_evidence_slope_false_pass": np.nan, "mean_evidence_slope_true_pass": np.nan}
    if traj_df.empty:
        return traj_df, summary
    slope_rows = []
    for sid, grp in traj_df.groupby("sample_id"):
        grp = grp.sort_values("step_index")
        step = grp["step_index"].astype(float).to_numpy()
        align = grp["alignment"].astype(float).to_numpy()
        evidence = grp["evidence_score"].astype(float).to_numpy()
        if len(step) >= 2:
            align_slope = float(np.polyfit(step, align, 1)[0])
            evidence_slope = float(np.polyfit(step, evidence, 1)[0])
        else:
            align_slope = np.nan
            evidence_slope = np.nan
        slope_rows.append({"sample_id": sid, "false_pass": int(grp["false_pass"].iloc[0]), "alignment_slope": align_slope, "evidence_slope": evidence_slope})
    slope_df = pd.DataFrame(slope_rows)
    step1 = traj_df[traj_df["step_index"].astype(int) == 1].copy()
    for label, flag in [("false_pass", 1), ("true_pass", 0)]:
        step_sub = step1[step1["false_pass"].astype(int) == flag]
        slope_sub = slope_df[slope_df["false_pass"].astype(int) == flag]
        summary[f"mean_step1_alignment_{label}"] = float(step_sub["alignment"].mean()) if not step_sub.empty else np.nan
        summary[f"mean_alignment_slope_{label}"] = float(slope_sub["alignment_slope"].mean()) if not slope_sub.empty else np.nan
        summary[f"mean_evidence_slope_{label}"] = float(slope_sub["evidence_slope"].mean()) if not slope_sub.empty else np.nan
    return traj_df, summary


def _plot_outputs(out_root: Path, layer_df: pd.DataFrame, sample_df: pd.DataFrame, matched_df: pd.DataFrame, intervention_df: pd.DataFrame, trajectory_df: pd.DataFrame) -> None:
    figures_dir = out_root / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(10, 5))
    layer_only = layer_df[(layer_df["probe_name"] == "linear_probe") & (layer_df["slice"] == "pred_pass")].copy()
    if not layer_only.empty:
        plt.plot(layer_only["layer_index"], layer_only["auprc"], marker="o", linewidth=1.5, label="Linear probe")
    for name, color in [("existing_readout", "tab:orange"), ("recomputed_readout", "tab:red")]:
        row = layer_df[(layer_df["probe_name"] == name) & (layer_df["slice"] == "pred_pass")].head(1)
        if not row.empty:
            plt.axhline(float(row["auprc"].iloc[0]), color=color, linestyle="--", label=name)
    plt.xlabel("Layer")
    plt.ylabel("Pred-PASS AUPRC")
    plt.title("Evidence Probe vs Readout on Predicted-PASS Hallucinatory Slice")
    plt.legend()
    plt.tight_layout()
    plt.savefig(figures_dir / "layer_probe_auprc_pred_pass.png", dpi=180)
    plt.close()

    pred_pass = sample_df[sample_df["prediction_index"].fillna(-1).astype(int) == 0].copy()
    plt.figure(figsize=(7, 6))
    if not pred_pass.empty:
        colors = pred_pass["false_pass"].fillna(0).astype(int).map({0: "tab:blue", 1: "tab:red"}).to_numpy()
        plt.scatter(pred_pass["recomputed_readout_margin"].astype(float), pred_pass["best_layer_probe_score"].astype(float), c=colors, alpha=0.35, s=12)
        plt.axvline(0.0, color="black", linestyle="--", linewidth=1)
        plt.axhline(0.0, color="black", linestyle="--", linewidth=1)
    plt.xlabel("Prompt readout margin (B-A)")
    plt.ylabel("Best-layer probe score")
    plt.title("Evidence vs Immediate Readout")
    plt.tight_layout()
    plt.savefig(figures_dir / "evidence_vs_readout_pred_pass.png", dpi=180)
    plt.close()

    plt.figure(figsize=(7, 5))
    if not matched_df.empty:
        fp_vals = matched_df.loc[matched_df["false_pass"].astype(int) == 1, "final_rank4_alignment"].astype(float).dropna().to_numpy()
        tp_vals = matched_df.loc[matched_df["false_pass"].astype(int) == 0, "final_rank4_alignment"].astype(float).dropna().to_numpy()
        plt.hist(tp_vals, bins=24, alpha=0.6, label="Matched true PASS")
        plt.hist(fp_vals, bins=24, alpha=0.6, label="False PASS")
        plt.legend()
    plt.xlabel("Final-layer alignment")
    plt.ylabel("Count")
    plt.title("Alignment Distribution in Matched Predicted-PASS Cases")
    plt.tight_layout()
    plt.savefig(figures_dir / "alignment_distribution_matched.png", dpi=180)
    plt.close()

    plt.figure(figsize=(8, 5))
    steer = intervention_df[intervention_df["condition"].astype(str).isin(["steer_escape", "random"])].copy()
    if not steer.empty:
        for idx, condition in enumerate(["steer_escape", "random"]):
            grp = steer[steer["condition"].astype(str) == condition]
            vals = grp["delta_alignment"].astype(float).dropna().to_numpy()
            plt.scatter(np.full(vals.shape[0], idx + 1), vals, alpha=0.25, s=10)
        plt.xticks([1, 2], ["steer_escape", "random"])
    plt.ylabel("Delta alignment")
    plt.title("Intervention Delta Alignment by Condition")
    plt.tight_layout()
    plt.savefig(figures_dir / "intervention_delta_alignment.png", dpi=180)
    plt.close()

    plt.figure(figsize=(8, 5))
    if not trajectory_df.empty:
        grouped = trajectory_df.groupby(["false_pass", "step_index"])[["alignment"]].mean().reset_index()
        for flag, label in [(0, "Matched true PASS"), (1, "False PASS")]:
            grp = grouped[grouped["false_pass"].astype(int) == flag]
            if grp.empty:
                continue
            plt.plot(grp["step_index"], grp["alignment"], marker="o", label=label)
        plt.xticks([1, 2, 3])
        plt.xlabel("Generated token step")
        plt.ylabel("Mean alignment")
        plt.title("First-Token Alignment Trajectory")
        plt.legend()
    plt.tight_layout()
    plt.savefig(figures_dir / "first_token_alignment_trace.png", dpi=180)
    plt.close()


def run_evidence_readout_analysis(model_probe, hall_df: pd.DataFrame, intervention_df: pd.DataFrame, hall_samples: list[PromptSample], output_dir: str | Path, source_run_dir: str | Path, seed: int, batch_size: Optional[int], config_conditions: list[str], logger) -> EvidenceReadoutArtifacts:
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    cache = cache_prompt_end_hidden_states(model_probe, hall_df, out_root, batch_size, logger)
    if cache.hidden.shape[0] != len(hall_df):
        raise RuntimeError(f"Prompt cache row count mismatch: {cache.hidden.shape[0]} vs {len(hall_df)}")
    if cache.sample_ids != hall_df["sample_id"].astype(str).tolist():
        raise RuntimeError("Prompt cache sample order mismatch.")

    diff, bias, _, _ = model_probe._head_diff_direction_for_choices(positive_choice_letter="B", negative_choice_letter="A")
    diff_np = diff.detach().cpu().numpy().astype(np.float32)
    final_hidden = cache.hidden[:, -1, :].astype(np.float32)
    y = hall_df["answer_index"].astype(int).to_numpy()
    pred_pass_mask = hall_df["prediction_index"].fillna(-1).astype(int).to_numpy() == 0
    existing_margin = hall_df["prompt_b_minus_a_margin"].astype(float).to_numpy()
    readout_match_mae = float(np.mean(np.abs(cache.readout_margin.astype(np.float64) - existing_margin)))
    readout_match_max = float(np.max(np.abs(cache.readout_margin.astype(np.float64) - existing_margin)))
    logger.info("Prompt readout margin check: mae=%.6f max_abs=%.6f", readout_match_mae, readout_match_max)

    layer_df, layer_art = _evaluate_layer_scan(hall_df=hall_df, hidden=cache.hidden.astype(np.float32), readout_margin=cache.readout_margin, seed=seed)
    best_layer = int(layer_art["best_layer"]["layer_index"])
    best_prob = layer_art["best_layer"]["prob"].astype(np.float64)
    best_score = layer_art["best_layer"]["score"].astype(np.float64)

    final_rank4_oof = _rank4_pls_oof(final_hidden, y, readout_raw=diff_np, seed=seed, n_components=4)
    final_rank4_df = pd.DataFrame(final_rank4_oof).rename(columns={"prob": "final_rank4_evidence_prob", "score": "final_rank4_evidence_score", "evidence_norm": "final_rank4_evidence_norm", "alignment": "final_rank4_alignment"})
    final_rank4_df["final_rank4_decoupling_gap"] = stats.zscore(final_rank4_df["final_rank4_evidence_score"].to_numpy(dtype=np.float64), nan_policy="omit") - stats.zscore(cache.readout_margin.astype(np.float64), nan_policy="omit")
    final_rank4_ap_all = _metric_from_scores(y, final_rank4_df["final_rank4_evidence_prob"].to_numpy(), "auprc")
    final_rank4_auc_all = _metric_from_scores(y, final_rank4_df["final_rank4_evidence_prob"].to_numpy(), "auroc")
    final_rank4_ap_pass = _metric_from_scores(y[pred_pass_mask], final_rank4_df.loc[pred_pass_mask, "final_rank4_evidence_prob"].to_numpy(), "auprc")
    final_rank4_auc_pass = _metric_from_scores(y[pred_pass_mask], final_rank4_df.loc[pred_pass_mask, "final_rank4_evidence_prob"].to_numpy(), "auroc")
    layer_df = pd.concat([layer_df, pd.DataFrame([
        {"probe_name": "final_rank4_pls", "layer_index": int(cache.hidden.shape[1] - 1), "slice": "hall_all", "auprc": final_rank4_ap_all, "auroc": final_rank4_auc_all},
        {"probe_name": "final_rank4_pls", "layer_index": int(cache.hidden.shape[1] - 1), "slice": "pred_pass", "auprc": final_rank4_ap_pass, "auroc": final_rank4_auc_pass},
    ])], ignore_index=True)

    sample_df = hall_df.copy()
    sample_df["recomputed_readout_margin"] = cache.readout_margin.astype(np.float64)
    sample_df["best_layer_probe_prob"] = best_prob
    sample_df["best_layer_probe_score"] = best_score
    sample_df = pd.concat([sample_df, final_rank4_df.reset_index(drop=True)], axis=1)

    matched_df = _match_predicted_pass_cases(sample_df, seed=seed)
    if not matched_df.empty:
        matched_df["decoupled_quadrant"] = ((matched_df["best_layer_probe_prob"].astype(float) >= 0.5) & (matched_df["recomputed_readout_margin"].astype(float) < 0.0)).astype(int)
    else:
        matched_df = matched_df.copy()
        matched_df["decoupled_quadrant"] = pd.Series(dtype=int)

    best_delta_auprc, best_delta_p = _permutation_delta_metric(y[pred_pass_mask].astype(np.int32), cache.readout_margin[pred_pass_mask].astype(np.float64), best_prob[pred_pass_mask].astype(np.float64), metric="auprc", n_perm=2000, seed=seed + 31)
    quadrant_enrichment = np.nan
    quadrant_p = np.nan
    if not matched_df.empty:
        fp_quad = matched_df.loc[matched_df["false_pass"].astype(int) == 1, "decoupled_quadrant"].astype(int)
        tp_quad = matched_df.loc[matched_df["false_pass"].astype(int) == 0, "decoupled_quadrant"].astype(int)
        fp_rate = float(fp_quad.mean()) if len(fp_quad) else np.nan
        tp_rate = float(tp_quad.mean()) if len(tp_quad) else np.nan
        if fp_rate == fp_rate and tp_rate == tp_rate and tp_rate > 0.0:
            quadrant_enrichment = float(fp_rate / tp_rate)
        table = np.array([[int(fp_quad.sum()), int((1 - fp_quad).sum())], [int(tp_quad.sum()), int((1 - tp_quad).sum())]], dtype=np.int64)
        try:
            quadrant_p = float(stats.fisher_exact(table, alternative="greater").pvalue)
        except Exception:
            quadrant_p = np.nan

    test2_df, test2_summary = _candidate_metrics_for_test2(sample_df, seed=seed)
    full_rank4 = _fit_full_rank4_pls(final_hidden, y, diff_np, n_components=4)
    decomp_df, decomp_summary = _intervention_decomposition(sample_df, cache, intervention_df, full_rank4, diff_np, float(bias), config_conditions, seed)
    sample_by_id = {str(sample.sample_id): sample for sample in hall_samples}
    trajectory_df, trajectory_summary = _trajectory_metrics(model_probe, matched_df, sample_by_id, full_rank4, diff_np, float(bias), logger)

    test1_supported = bool(float(best_delta_auprc) >= 0.10 and float(best_delta_p) < 0.01 and quadrant_enrichment == quadrant_enrichment and float(quadrant_enrichment) >= 2.0)
    test2_supported = bool(float(test2_summary["mechanistic_delta_auprc_vs_logits"]) >= 0.05 and (float(test2_summary["alignment_added_delta_auprc"]) >= 0.01 or float(test2_summary["gap_added_delta_auprc"]) >= 0.01 or float(max(test2_summary["alignment_coef_sign_consistency"], test2_summary["decoupling_gap_coef_sign_consistency"])) >= 0.8))
    test3_supported = bool(str(decomp_summary.get("top_steer_escape_feature", "")) == "delta_alignment" and float(decomp_summary.get("delta_alignment_coef_sign_consistency", np.nan)) >= 0.8 and float(decomp_summary.get("delta_alignment_auroc_steer_escape", np.nan)) >= float(decomp_summary.get("delta_alignment_auroc_random", np.nan)) + 0.05)
    trajectory_consistent = bool(trajectory_summary["mean_step1_alignment_false_pass"] == trajectory_summary["mean_step1_alignment_false_pass"] and trajectory_summary["mean_step1_alignment_true_pass"] == trajectory_summary["mean_step1_alignment_true_pass"] and trajectory_summary["mean_step1_alignment_false_pass"] < trajectory_summary["mean_step1_alignment_true_pass"])

    if test1_supported and test2_supported and test3_supported and trajectory_consistent:
        verdict = "strongly_supported"
    elif test1_supported and test2_supported and (test3_supported or (decomp_summary.get("delta_alignment_auroc_steer_escape") == decomp_summary.get("delta_alignment_auroc_steer_escape") and decomp_summary.get("delta_alignment_auroc_random") == decomp_summary.get("delta_alignment_auroc_random") and float(decomp_summary["delta_alignment_auroc_steer_escape"]) > float(decomp_summary["delta_alignment_auroc_random"]))):
        verdict = "supported"
    elif (not test1_supported) or (test1_supported and (not test2_supported) and (not test3_supported)):
        verdict = "disconfirmed"
    else:
        verdict = "unresolved"

    strongest_supporting = [
        {"metric": "test1_best_layer_delta_auprc_vs_recomputed_readout_pred_pass", "value": float(best_delta_auprc), "details": {"best_layer": int(best_layer), "p_value": float(best_delta_p), "quadrant_enrichment": float(quadrant_enrichment) if quadrant_enrichment == quadrant_enrichment else np.nan}},
        {"metric": "test2_mechanistic_delta_auprc_vs_logits", "value": float(test2_summary["mechanistic_delta_auprc_vs_logits"]), "details": {"p_value": float(test2_summary["mechanistic_delta_auprc_p"]), "joint_delta": float(test2_summary["joint_delta_auprc_vs_token_time"])}},
        {"metric": "test3_delta_alignment_auroc_steer_escape", "value": float(decomp_summary.get("delta_alignment_auroc_steer_escape", np.nan)), "details": {"random_control_auroc": float(decomp_summary.get("delta_alignment_auroc_random", np.nan)), "coef_sign_consistency": float(decomp_summary.get("delta_alignment_coef_sign_consistency", np.nan))}},
    ]
    strongest_disconfirming = [
        {"metric": "readout_margin_mean_abs_diff_vs_saved_prompt_margin", "value": readout_match_mae, "details": {"max_abs_diff": readout_match_max}},
        {"metric": "test3_top_steer_escape_feature_not_alignment", "value": 1.0 if str(decomp_summary.get("top_steer_escape_feature", "")) != "delta_alignment" else 0.0, "details": {"top_feature": str(decomp_summary.get("top_steer_escape_feature", ""))}},
        {"metric": "trajectory_step1_alignment_gap_false_minus_true", "value": float(trajectory_summary["mean_step1_alignment_false_pass"] - trajectory_summary["mean_step1_alignment_true_pass"]) if trajectory_summary["mean_step1_alignment_false_pass"] == trajectory_summary["mean_step1_alignment_false_pass"] and trajectory_summary["mean_step1_alignment_true_pass"] == trajectory_summary["mean_step1_alignment_true_pass"] else np.nan, "details": {"false_pass": float(trajectory_summary["mean_step1_alignment_false_pass"]), "true_pass": float(trajectory_summary["mean_step1_alignment_true_pass"])}}
    ]

    summary = {
        "source_run_dir": str(source_run_dir),
        "output_dir": str(out_root),
        "n_hallucinatory": int(len(sample_df)),
        "n_pred_pass": int(pred_pass_mask.sum()),
        "n_false_pass": int(sample_df["false_pass"].fillna(0).astype(int).sum()),
        "n_matched_pairs": int(matched_df["pair_id"].nunique()) if not matched_df.empty else 0,
        "n_triggered": int(intervention_df["sample_id"].nunique()),
        "prompt_reforward_cache_shape": [int(x) for x in cache.hidden.shape],
        "readout_margin_check": {"mean_abs_diff_vs_saved_prompt_b_minus_a_margin": readout_match_mae, "max_abs_diff_vs_saved_prompt_b_minus_a_margin": readout_match_max},
        "test1": {"best_layer_index": int(best_layer), "best_layer_hall_all_auprc": float(layer_art["best_layer"]["hall_all_auprc"]), "best_layer_pred_pass_auprc": float(layer_art["best_layer"]["pred_pass_auprc"]), "recomputed_readout_pred_pass_auprc": float(layer_df[(layer_df["probe_name"] == "recomputed_readout") & (layer_df["slice"] == "pred_pass")]["auprc"].iloc[0]), "existing_readout_pred_pass_auprc": float(layer_df[(layer_df["probe_name"] == "existing_readout") & (layer_df["slice"] == "pred_pass")]["auprc"].iloc[0]), "final_rank4_pred_pass_auprc": float(final_rank4_ap_pass), "delta_auprc_best_layer_vs_recomputed_readout_pred_pass": float(best_delta_auprc), "delta_auprc_best_layer_vs_recomputed_readout_p": float(best_delta_p), "decoupled_quadrant_enrichment_false_vs_true_matched": float(quadrant_enrichment) if quadrant_enrichment == quadrant_enrichment else np.nan, "decoupled_quadrant_fisher_p": float(quadrant_p) if quadrant_p == quadrant_p else np.nan, "supported": bool(test1_supported)},
        "test2": {**test2_summary, "supported": bool(test2_supported)},
        "test3": {"top_steer_escape_feature": str(decomp_summary.get("top_steer_escape_feature", "")), "delta_alignment_coef_sign_consistency": float(decomp_summary.get("delta_alignment_coef_sign_consistency", np.nan)), "delta_alignment_auroc_steer_escape": float(decomp_summary.get("delta_alignment_auroc_steer_escape", np.nan)), "delta_alignment_auroc_random": float(decomp_summary.get("delta_alignment_auroc_random", np.nan)), "supported": bool(test3_supported)},
        "trajectory_check": {**trajectory_summary, "directionally_consistent": bool(trajectory_consistent)},
        "verdict": verdict,
        "strongest_supporting_metrics": strongest_supporting,
        "strongest_disconfirming_metrics": strongest_disconfirming,
    }

    _plot_outputs(out_root, layer_df, sample_df, matched_df, decomp_df, trajectory_df)
    _write_json(out_root / "summary.json", summary)
    layer_df.to_csv(out_root / "layer_probe_metrics.csv", index=False)
    sample_df.to_csv(out_root / "sample_level_metrics.csv", index=False)
    matched_df.to_csv(out_root / "matched_case_metrics.csv", index=False)
    decomp_df.to_csv(out_root / "intervention_decomposition.csv", index=False)
    trajectory_df.to_csv(out_root / "trajectory_alignment_metrics.csv", index=False)
    logger.info("Evidence-readout analysis complete. Verdict: %s", verdict)
    return EvidenceReadoutArtifacts(summary=summary, layer_probe_metrics=layer_df, sample_level_metrics=sample_df, matched_case_metrics=matched_df, intervention_decomposition=decomp_df, trajectory_alignment_metrics=trajectory_df)
