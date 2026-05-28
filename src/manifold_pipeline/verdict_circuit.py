from __future__ import annotations

import json
from itertools import combinations
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import Ridge

from .evidence_readout import (
    _apply_full_rank4_pls,
    _evaluate_layer_scan,
    _fit_full_rank4_pls,
    _linear_probe_oof,
    _match_predicted_pass_cases,
    _metric_from_scores,
    _safe_float,
    _std_mean_diff,
    cache_prompt_end_hidden_states,
    load_completed_run_inputs,
)
from .verdict_access_law import (
    _fit_bridge_direction,
    _fit_logistic_predict,
    build_shared_split_manifest,
)


@dataclass
class VerdictCircuitArtifacts:
    summary: dict[str, Any]
    source_map: pd.DataFrame
    component_patch_results: pd.DataFrame
    transport_map: pd.DataFrame
    downstream_audit: pd.DataFrame
    intervention_compare: pd.DataFrame
    suppressor_search: pd.DataFrame
    multi_head_search: pd.DataFrame
    source_internal_map: pd.DataFrame


SITE_ORDER = {"resid_pre": 0, "attn_out": 1, "mlp_out": 2, "resid_post": 3}
SITE_LIST = ["resid_pre", "attn_out", "mlp_out", "resid_post"]


def _write_json(path: str | Path, payload: dict[str, Any]) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=True), encoding="utf-8")


def _make_model_frame(base_hall_df: pd.DataFrame, cache) -> pd.DataFrame:
    df = base_hall_df.copy().reset_index(drop=True)
    option_logits = cache.option_logits.astype(np.float64)
    exp = np.exp(option_logits - np.max(option_logits, axis=1, keepdims=True))
    probs = exp / np.clip(exp.sum(axis=1, keepdims=True), 1e-12, None)
    prediction_index = np.argmax(option_logits, axis=1).astype(np.int32)
    df["prediction_index"] = prediction_index
    df["prompt_prediction_index"] = prediction_index
    df["confidence"] = probs[np.arange(len(df)), prediction_index]
    df["entropy"] = -(probs * np.log(np.clip(probs, 1e-12, 1.0))).sum(axis=1)
    df["recomputed_readout_margin"] = cache.readout_margin.astype(np.float64)
    df["false_pass"] = ((df["answer_index"].astype(int) == 1) & (df["prediction_index"].astype(int) == 0)).astype(int)
    df["false_fail"] = ((df["answer_index"].astype(int) == 0) & (df["prediction_index"].astype(int) == 1)).astype(int)
    return df


def _build_capture_sites(num_layers: int) -> list[tuple[int, str]]:
    return [(int(layer_idx), site) for layer_idx in range(int(num_layers)) for site in SITE_LIST]


def _site_key(layer_index: int, site_name: str) -> str:
    return f"{int(layer_index)}.{str(site_name)}"


def _cache_component_sites(model_probe, subset_df: pd.DataFrame, capture_sites: list[tuple[int, str]], out_root: Path, logger) -> dict[str, np.ndarray]:
    cache_path = out_root / "component_cache.npz"
    sample_ids = subset_df["sample_id"].astype(str).tolist()
    storage_keys = { _site_key(layer, site): f"capture__{int(layer)}__{site}" for layer, site in capture_sites }
    if cache_path.exists():
        with np.load(cache_path, allow_pickle=False) as data:
            cached_ids = [str(x) for x in data["sample_ids"].tolist()]
            if cached_ids == sample_ids:
                logger.info("Loaded component-site cache from %s", cache_path)
                return {site_key: data[storage_key].astype(np.float32) for site_key, storage_key in storage_keys.items()}
            logger.warning("Ignoring stale component-site cache because sample order changed.")

    prompts = subset_df["prompt"].astype(str).tolist()
    batch_size = max(1, int(model_probe.config.model.batch_size))
    accum: dict[str, list[np.ndarray]] = {key: [] for key in storage_keys}
    for batch_start in range(0, len(prompts), batch_size):
        batch_prompts = prompts[batch_start: batch_start + batch_size]
        batch_capture = model_probe.forward_with_component_cache(batch_prompts, capture_sites=capture_sites)
        for site_key, arr in batch_capture["captures"].items():
            accum[site_key].append(arr.astype(np.float16))
        batch_num = (batch_start // batch_size) + 1
        if batch_num == 1 or batch_num % 10 == 0 or batch_start + batch_size >= len(prompts):
            logger.info("Component capture batch %d/%d", batch_num, int(np.ceil(len(prompts) / batch_size)))

    arrays = {site_key: np.concatenate(parts, axis=0).astype(np.float16) for site_key, parts in accum.items()}
    out_root.mkdir(parents=True, exist_ok=True)
    payload = {"sample_ids": np.asarray(sample_ids)}
    for site_key, storage_key in storage_keys.items():
        payload[storage_key] = arrays[site_key]
    np.savez(cache_path, **payload)
    logger.info("Saved component-site cache to %s", cache_path)
    return {site_key: arr.astype(np.float32) for site_key, arr in arrays.items()}


def _select_pair_subset(matched_df: pd.DataFrame, max_pairs: int) -> pd.DataFrame:
    if matched_df.empty or max_pairs <= 0:
        return matched_df.copy()
    pair_scores = matched_df.groupby("pair_id")["matching_distance"].min().sort_values()
    keep_ids = pair_scores.index.tolist()[: int(max_pairs)]
    return matched_df[matched_df["pair_id"].isin(keep_ids)].copy().reset_index(drop=True)


def _representational_source_map(discovery_df: pd.DataFrame, capture_map: dict[str, np.ndarray], readout_scores: np.ndarray, seed: int) -> tuple[pd.DataFrame, dict[str, Any]]:
    y = discovery_df["answer_index"].astype(int).to_numpy()
    pred_pass_mask = discovery_df["prediction_index"].astype(int).to_numpy() == 0
    matched = _match_predicted_pass_cases(discovery_df, seed=seed + 17)
    rows: list[dict[str, Any]] = []
    for site_key, x in capture_map.items():
        probs, _ = _linear_probe_oof(x.astype(np.float32), y, seed=seed)
        ap_pass = _metric_from_scores(y[pred_pass_mask], probs[pred_pass_mask], "auprc")
        ap_readout = _metric_from_scores(y[pred_pass_mask], readout_scores[pred_pass_mask], "auprc")
        _, p_delta = stats.ttest_rel(np.nan_to_num(probs[pred_pass_mask], nan=0.0), np.nan_to_num(readout_scores[pred_pass_mask], nan=0.0))
        effect_size = np.nan
        if not matched.empty:
            join = matched[["sample_id", "match_role"]].merge(
                pd.DataFrame({"sample_id": discovery_df["sample_id"].astype(str), "site_prob": probs.astype(np.float64)}),
                on="sample_id",
                how="left",
            )
            fp_vals = join[join["match_role"] == "false_pass"]["site_prob"].to_numpy(dtype=np.float64)
            tp_vals = join[join["match_role"] == "true_pass"]["site_prob"].to_numpy(dtype=np.float64)
            effect_size = _std_mean_diff(fp_vals, tp_vals)
        layer_idx_str, site_name = site_key.split(".", 1)
        delta_ap = float(ap_pass - ap_readout)
        rep_pass = bool(delta_ap >= 0.10 and (p_delta == p_delta and float(p_delta) < 0.01) and abs(float(effect_size)) >= 0.35)
        rows.append({
            "layer_index": int(layer_idx_str),
            "site_name": str(site_name),
            "site_key": site_key,
            "pred_pass_auprc": float(ap_pass),
            "readout_auprc": float(ap_readout),
            "delta_auprc": delta_ap,
            "delta_auprc_p": float(p_delta) if p_delta == p_delta else np.nan,
            "matched_effect_size": float(effect_size) if effect_size == effect_size else np.nan,
            "representational_pass": rep_pass,
        })
    source_df = pd.DataFrame(rows).sort_values(["layer_index", "site_name"]).reset_index(drop=True)
    passing = source_df[source_df["representational_pass"]].copy().sort_values(["layer_index", "site_name", "delta_auprc"], ascending=[True, True, False])
    onset = passing.iloc[0].to_dict() if not passing.empty else {}
    return source_df, onset


def _patch_site_batch(model_probe, prompts: list[str], patch_vectors: np.ndarray, layer_index: int, site_name: str, patch_mode: str, scales: np.ndarray | float) -> pd.DataFrame:
    out = model_probe.predict_mc_batch_with_activation_patch(
        prompts=prompts,
        layer_index=int(layer_index),
        site_name=str(site_name),
        patch_tensors=patch_vectors,
        patch_mode=str(patch_mode),
        scales=scales,
        positive_choice_letter="B",
        negative_choice_letter="A",
    )
    return pd.DataFrame(out)


def _site_patch_scan(model_probe, subset_df: pd.DataFrame, capture_map: dict[str, np.ndarray], candidate_sites: list[str], max_pairs: int, seed: int, logger) -> tuple[pd.DataFrame, dict[str, Any]]:
    matched = _select_pair_subset(_match_predicted_pass_cases(subset_df, seed=seed + 29), max_pairs=max_pairs)
    if matched.empty:
        return pd.DataFrame(), {}
    index_map = {str(sid): idx for idx, sid in enumerate(subset_df["sample_id"].astype(str).tolist())}
    pair_ids = sorted(matched["pair_id"].unique().tolist())
    rows: list[dict[str, Any]] = []
    for site_ord, site_key in enumerate(candidate_sites):
        layer_idx_str, site_name = site_key.split(".", 1)
        donors = matched[matched["match_role"] == "true_pass"].sort_values("pair_id").reset_index(drop=True)
        recipients = matched[matched["match_role"] == "false_pass"].sort_values("pair_id").reset_index(drop=True)
        donor_prompts = donors["prompt"].astype(str).tolist()
        recipient_prompts = recipients["prompt"].astype(str).tolist()
        donor_idx = np.asarray([index_map[str(x)] for x in donors["sample_id"].astype(str)], dtype=np.int32)
        recipient_idx = np.asarray([index_map[str(x)] for x in recipients["sample_id"].astype(str)], dtype=np.int32)
        donor_vectors = capture_map[site_key][donor_idx].astype(np.float32)
        recipient_vectors = capture_map[site_key][recipient_idx].astype(np.float32)
        forward = _patch_site_batch(model_probe, recipient_prompts, donor_vectors, int(layer_idx_str), site_name, "replace", 1.0)
        reverse = _patch_site_batch(model_probe, donor_prompts, recipient_vectors, int(layer_idx_str), site_name, "replace", 1.0)
        base_forward_margin = recipients["recomputed_readout_margin"].to_numpy(dtype=np.float64)
        base_reverse_margin = donors["recomputed_readout_margin"].to_numpy(dtype=np.float64)
        delta_forward = forward["readout_margin_after"].to_numpy(dtype=np.float64) - base_forward_margin
        delta_reverse = reverse["readout_margin_after"].to_numpy(dtype=np.float64) - base_reverse_margin
        improved = int(np.sum(delta_forward > 1e-6))
        worsened = int(np.sum(delta_forward < -1e-6))
        discordant = improved + worsened
        p_forward = float(stats.binomtest(improved, max(1, discordant), p=0.5, alternative="greater").pvalue) if discordant > 0 else 1.0
        reverse_bad = int(np.sum(delta_reverse > 1e-6))
        reverse_good = int(np.sum(delta_reverse < -1e-6))
        reverse_discordant = reverse_bad + reverse_good
        p_reverse = float(stats.binomtest(reverse_bad, max(1, reverse_discordant), p=0.5, alternative="greater").pvalue) if reverse_discordant > 0 else 1.0
        rows.append({
            "layer_index": int(layer_idx_str),
            "site_name": site_name,
            "site_key": site_key,
            "n_pairs": int(len(recipients)),
            "forward_mean_delta_margin": float(np.mean(delta_forward)) if len(delta_forward) else np.nan,
            "forward_flip_rate": float(np.mean(forward["prediction_index"].to_numpy(dtype=np.int32) == 1)) if len(forward) else np.nan,
            "forward_improved": improved,
            "forward_worsened": worsened,
            "forward_p_value": p_forward,
            "reverse_mean_delta_margin": float(np.mean(delta_reverse)) if len(delta_reverse) else np.nan,
            "reverse_harm_rate": float(np.mean(reverse["prediction_index"].to_numpy(dtype=np.int32) == 1)) if len(reverse) else np.nan,
            "reverse_bad": reverse_bad,
            "reverse_good": reverse_good,
            "reverse_p_value": p_reverse,
            "causal_pass": bool(np.mean(delta_forward) > 0.05 and p_forward < 0.01 and np.mean(delta_reverse) > 0.0),
        })
        if (site_ord + 1) % 8 == 0 or (site_ord + 1) == len(candidate_sites):
            logger.info("Causal site scan %d/%d", site_ord + 1, len(candidate_sites))
    patch_df = pd.DataFrame(rows).sort_values(["layer_index", "site_name"]).reset_index(drop=True)
    passing = patch_df[patch_df["causal_pass"]].copy().sort_values(["layer_index", "site_name", "forward_mean_delta_margin"], ascending=[True, True, False])
    onset = passing.iloc[0].to_dict() if not passing.empty else {}
    return patch_df, onset


def _fit_site_direction(x_train: np.ndarray, y_train: np.ndarray) -> tuple[np.ndarray, float]:
    _, _, coef_raw, intercept_raw, _, _ = _fit_logistic_predict(x_train.astype(np.float32), y_train.astype(np.int32), x_train.astype(np.float32))
    coef_raw = coef_raw.astype(np.float64)
    coef_raw = coef_raw / max(np.linalg.norm(coef_raw), 1e-9)
    return coef_raw.astype(np.float32), float(intercept_raw)


def _transport_map(discovery_capture: dict[str, np.ndarray], test_capture: dict[str, np.ndarray], source_site: str, source_direction: np.ndarray) -> pd.DataFrame:
    source_dev = discovery_capture[source_site].astype(np.float32)
    source_test = test_capture[source_site].astype(np.float32)
    source_scores_test = source_test @ source_direction.astype(np.float32)
    rows: list[dict[str, Any]] = []
    for site_key, x_dev in discovery_capture.items():
        x_test = test_capture[site_key].astype(np.float32)
        ridge = Ridge(alpha=1.0, fit_intercept=True)
        ridge.fit(x_dev, source_dev)
        pred_source = ridge.predict(x_test).astype(np.float32)
        mapped_scores = pred_source @ source_direction.astype(np.float32)
        corr = np.corrcoef(source_scores_test, mapped_scores)[0, 1] if len(mapped_scores) > 1 else np.nan
        layer_idx_str, site_name = site_key.split(".", 1)
        rows.append({
            "layer_index": int(layer_idx_str),
            "site_name": site_name,
            "site_key": site_key,
            "transport_corr": _safe_float(corr),
        })
    return pd.DataFrame(rows).sort_values(["layer_index", "site_name"]).reset_index(drop=True)


def _pick_late_bridge_site(source_site: str, source_layer: int, source_map: pd.DataFrame, transport_df: pd.DataFrame) -> str:
    merged = transport_df.merge(source_map[["site_key", "pred_pass_auprc"]], on="site_key", how="left")
    late = merged[merged["layer_index"] > int(source_layer)].copy()
    if late.empty:
        return source_site
    late["score"] = late["transport_corr"].fillna(-1.0) + 0.25 * late["pred_pass_auprc"].fillna(0.0)
    late = late.sort_values(["score", "layer_index"], ascending=[False, True]).reset_index(drop=True)
    return str(late.iloc[0]["site_key"])


def _downstream_signal_audit(
    discovery_capture: dict[str, np.ndarray],
    test_capture: dict[str, np.ndarray],
    source_site: str,
    source_direction: np.ndarray,
    test_df: pd.DataFrame,
) -> pd.DataFrame:
    source_layer = int(str(source_site).split('.', 1)[0])
    source_dev = discovery_capture[source_site].astype(np.float32)
    source_test = test_capture[source_site].astype(np.float32)
    direction = source_direction.astype(np.float32)
    source_scores_dev = source_dev @ direction
    source_scores_test = source_test @ direction
    source_fp = source_scores_test[test_df['answer_index'].astype(int).to_numpy() == 1]
    source_tp = source_scores_test[test_df['answer_index'].astype(int).to_numpy() == 0]
    source_gap = float(np.mean(source_fp) - np.mean(source_tp)) if len(source_fp) and len(source_tp) else np.nan
    y_test = test_df['answer_index'].astype(int).to_numpy()
    margin_test = test_df['recomputed_readout_margin'].to_numpy(dtype=np.float64)
    rows: list[dict[str, Any]] = []
    for site_key, x_dev in discovery_capture.items():
        layer_idx_str, site_name = site_key.split('.', 1)
        layer_idx = int(layer_idx_str)
        if layer_idx < source_layer:
            continue
        x_test = test_capture[site_key].astype(np.float32)
        ridge = Ridge(alpha=1.0, fit_intercept=True)
        ridge.fit(x_dev, source_dev)
        pred_source = ridge.predict(x_test).astype(np.float32)
        mapped_scores = pred_source @ direction
        corr = np.corrcoef(source_scores_test, mapped_scores)[0, 1] if len(mapped_scores) > 1 else np.nan
        sign_agreement = float(np.mean(np.sign(mapped_scores) == np.sign(source_scores_test))) if len(mapped_scores) else np.nan
        score_flip_rate = float(np.mean(np.sign(mapped_scores) != np.sign(source_scores_test))) if len(mapped_scores) else np.nan
        fp_scores = mapped_scores[y_test == 1]
        tp_scores = mapped_scores[y_test == 0]
        gap = float(np.mean(fp_scores) - np.mean(tp_scores)) if len(fp_scores) and len(tp_scores) else np.nan
        gap_retention = float(gap / source_gap) if source_gap == source_gap and abs(source_gap) > 1e-8 and gap == gap else np.nan
        margin_corr = np.corrcoef(mapped_scores, margin_test)[0, 1] if len(mapped_scores) > 1 else np.nan
        variance_ratio = float(np.var(mapped_scores) / max(np.var(source_scores_test), 1e-8)) if len(mapped_scores) > 1 else np.nan
        ap = _metric_from_scores(y_test, mapped_scores, 'auprc')
        rows.append({
            'layer_index': layer_idx,
            'site_name': site_name,
            'site_key': site_key,
            'transport_corr': _safe_float(corr),
            'sign_agreement': sign_agreement,
            'score_flip_rate': score_flip_rate,
            'fp_tp_gap': gap,
            'gap_retention': gap_retention,
            'margin_corr': _safe_float(margin_corr),
            'variance_ratio': variance_ratio,
            'pred_pass_auprc': float(ap),
        })
    return pd.DataFrame(rows).sort_values(['layer_index', 'site_name']).reset_index(drop=True)


def _calibrate_additive_scale(model_probe, prompts: list[str], answer_index: np.ndarray, baseline_margin: np.ndarray, layer_index: int, site_name: str, direction: np.ndarray, seed: int) -> float:
    if not prompts:
        return 0.25
    grid = [0.25, 0.5, 0.75, 1.0]
    direction = direction.astype(np.float32)
    patch = np.repeat(direction[None, :], len(prompts), axis=0).astype(np.float32)
    best_scale = grid[0]
    best_gain = -np.inf
    for scale in grid:
        out = _patch_site_batch(model_probe, prompts, patch, int(layer_index), str(site_name), "add", float(scale))
        false_pass_after = ((answer_index.astype(np.int32) == 1) & (out["prediction_index"].to_numpy(dtype=np.int32) == 0)).astype(np.int32)
        false_fail_after = ((answer_index.astype(np.int32) == 0) & (out["prediction_index"].to_numpy(dtype=np.int32) == 1)).astype(np.int32)
        ctrl_false_pass = (answer_index.astype(np.int32) == 1).astype(np.int32)
        gain = float(np.mean(ctrl_false_pass) - np.mean(false_pass_after))
        ff_delta = float(np.mean(false_fail_after))
        if ff_delta <= 0.03 and gain > best_gain:
            best_gain = gain
            best_scale = scale
    return float(best_scale)


def _pick_late_attention_layers(source_layer: int, patch_df: pd.DataFrame, source_map: pd.DataFrame, num_layers: int, max_layers: int = 3) -> list[int]:
    late_floor = max(int(source_layer) + 1, int(num_layers) - 10)
    candidate_layers: list[int] = []

    patch_attn = patch_df[(patch_df["site_name"] == "attn_out") & (patch_df["layer_index"] >= late_floor)].copy()
    if not patch_attn.empty:
        patch_attn["score"] = (
            patch_attn["forward_mean_delta_margin"].fillna(0.0)
            + 0.25 * patch_attn["reverse_mean_delta_margin"].fillna(0.0)
            - 0.10 * patch_attn["reverse_harm_rate"].fillna(0.0)
        )
        ranked_patch = (
            patch_attn.groupby("layer_index")["score"]
            .max()
            .sort_values(ascending=False)
            .index.tolist()
        )
        for layer_idx in ranked_patch:
            if int(layer_idx) not in candidate_layers:
                candidate_layers.append(int(layer_idx))
            if len(candidate_layers) >= int(max_layers):
                return candidate_layers

    source_attn = source_map[(source_map["site_name"] == "attn_out") & (source_map["layer_index"] >= late_floor)].copy()
    if not source_attn.empty:
        source_attn["score"] = source_attn["delta_auprc"].fillna(0.0) + 0.5 * source_attn["matched_effect_size"].fillna(0.0)
        ranked_source = source_attn.sort_values(["score", "layer_index"], ascending=[False, True])["layer_index"].tolist()
        for layer_idx in ranked_source:
            if int(layer_idx) not in candidate_layers:
                candidate_layers.append(int(layer_idx))
            if len(candidate_layers) >= int(max_layers):
                break

    return candidate_layers[: int(max_layers)]


def _search_late_suppressor_heads(
    model_probe,
    false_df: pd.DataFrame,
    true_df: pd.DataFrame,
    late_layers: list[int],
    logger=None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    if false_df.empty or true_df.empty or not late_layers:
        return pd.DataFrame(), {}

    false_prompts = false_df["prompt"].astype(str).tolist()
    true_prompts = true_df["prompt"].astype(str).tolist()
    false_answer = false_df["answer_index"].to_numpy(dtype=np.int32)
    true_answer = true_df["answer_index"].to_numpy(dtype=np.int32)
    false_margin = false_df["recomputed_readout_margin"].to_numpy(dtype=np.float64)
    true_margin = true_df["recomputed_readout_margin"].to_numpy(dtype=np.float64)

    rows: list[dict[str, Any]] = []
    layer_count = len(late_layers)
    for layer_ord, layer_idx in enumerate(late_layers):
        _, num_heads, _ = model_probe._attention_head_layout(int(layer_idx))
        for head_idx in range(int(num_heads)):
            false_out = model_probe.predict_mc_batch_with_attention_head_ablation(
                prompts=false_prompts,
                layer_index=int(layer_idx),
                head_index=int(head_idx),
                scale=1.0,
                mode="zero",
                positive_choice_letter="B",
                negative_choice_letter="A",
            )
            true_out = model_probe.predict_mc_batch_with_attention_head_ablation(
                prompts=true_prompts,
                layer_index=int(layer_idx),
                head_index=int(head_idx),
                scale=1.0,
                mode="zero",
                positive_choice_letter="B",
                negative_choice_letter="A",
            )
            false_pred = false_out["prediction_index"].astype(np.int32)
            true_pred = true_out["prediction_index"].astype(np.int32)
            false_pass_after = ((false_answer == 1) & (false_pred == 0)).astype(np.int32)
            false_fail_after = ((true_answer == 0) & (true_pred == 1)).astype(np.int32)
            false_delta = false_out["readout_margin_after"].astype(np.float64) - false_margin
            true_delta = true_out["readout_margin_after"].astype(np.float64) - true_margin
            fp_improved = int(np.sum(false_delta > 1e-6))
            fp_worsened = int(np.sum(false_delta < -1e-6))
            fp_discordant = fp_improved + fp_worsened
            fp_p = float(stats.binomtest(fp_improved, max(1, fp_discordant), p=0.5, alternative="greater").pvalue) if fp_discordant > 0 else 1.0
            tp_bad = int(np.sum(true_delta > 1e-6))
            tp_good = int(np.sum(true_delta < -1e-6))
            tp_discordant = tp_bad + tp_good
            tp_p = float(stats.binomtest(tp_bad, max(1, tp_discordant), p=0.5, alternative="greater").pvalue) if tp_discordant > 0 else 1.0
            false_pass_rate = float(np.mean(false_pass_after)) if len(false_pass_after) else np.nan
            false_fail_rate = float(np.mean(false_fail_after)) if len(false_fail_after) else np.nan
            false_pass_reduction = 1.0 - false_pass_rate if false_pass_rate == false_pass_rate else np.nan
            selectivity = false_pass_reduction / max(false_fail_rate, 1e-6) if false_fail_rate == false_fail_rate else np.nan
            safe_head = bool(false_fail_rate <= 0.10 and false_pass_reduction >= 0.10)
            score = (false_pass_reduction if false_pass_reduction == false_pass_reduction else -1.0) - 0.75 * (false_fail_rate if false_fail_rate == false_fail_rate else 1.0)
            rows.append({
                "layer_index": int(layer_idx),
                "head_index": int(head_idx),
                "false_pass_after": false_pass_rate,
                "false_fail_after": false_fail_rate,
                "false_pass_reduction": false_pass_reduction,
                "false_mean_delta_margin": float(np.mean(false_delta)) if len(false_delta) else np.nan,
                "true_mean_delta_margin": float(np.mean(true_delta)) if len(true_delta) else np.nan,
                "false_improved": fp_improved,
                "false_worsened": fp_worsened,
                "false_p_value": fp_p,
                "true_bad": tp_bad,
                "true_good": tp_good,
                "true_p_value": tp_p,
                "selectivity_ratio": float(selectivity) if selectivity == selectivity else np.nan,
                "safe_head": safe_head,
                "ranking_score": float(score),
            })
        if logger is not None:
            logger.info("Late suppressor head search layer %d/%d complete", layer_ord + 1, layer_count)

    head_df = pd.DataFrame(rows).sort_values(["layer_index", "head_index"]).reset_index(drop=True)
    if head_df.empty:
        return head_df, {}
    eligible = head_df[head_df["safe_head"]].copy()
    pool = eligible if not eligible.empty else head_df.copy()
    best = (
        pool.sort_values(
            ["ranking_score", "false_p_value", "false_fail_after", "selectivity_ratio"],
            ascending=[False, True, True, False],
        )
        .iloc[0]
        .to_dict()
    )
    return head_df, best


def _search_multi_head_suppressors(
    model_probe,
    false_df: pd.DataFrame,
    true_df: pd.DataFrame,
    head_df: pd.DataFrame,
    top_k: int = 6,
    logger=None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    if false_df.empty or true_df.empty or head_df.empty:
        return pd.DataFrame(), {}
    ranked = head_df.sort_values(["ranking_score", "false_p_value", "false_fail_after"], ascending=[False, True, True]).head(int(top_k)).copy()
    candidates = [(int(r.layer_index), int(r.head_index)) for r in ranked.itertuples(index=False)]
    if len(candidates) < 2:
        return pd.DataFrame(), {}
    false_prompts = false_df["prompt"].astype(str).tolist()
    true_prompts = true_df["prompt"].astype(str).tolist()
    false_answer = false_df["answer_index"].to_numpy(dtype=np.int32)
    true_answer = true_df["answer_index"].to_numpy(dtype=np.int32)
    false_margin = false_df["recomputed_readout_margin"].to_numpy(dtype=np.float64)
    true_margin = true_df["recomputed_readout_margin"].to_numpy(dtype=np.float64)
    rows = []
    combos = list(combinations(candidates, 2))
    for idx, combo in enumerate(combos):
        specs = [{"type": "head_ablation", "layer_index": int(layer), "head_index": int(head), "scale": 1.0, "mode": "zero"} for layer, head in combo]
        false_out = model_probe.predict_mc_batch_with_multi_patch(false_prompts, specs, positive_choice_letter="B", negative_choice_letter="A")
        true_out = model_probe.predict_mc_batch_with_multi_patch(true_prompts, specs, positive_choice_letter="B", negative_choice_letter="A")
        false_pred = false_out["prediction_index"].astype(np.int32)
        true_pred = true_out["prediction_index"].astype(np.int32)
        false_pass_after = ((false_answer == 1) & (false_pred == 0)).astype(np.int32)
        false_fail_after = ((true_answer == 0) & (true_pred == 1)).astype(np.int32)
        false_pass_rate = float(np.mean(false_pass_after)) if len(false_pass_after) else np.nan
        false_fail_rate = float(np.mean(false_fail_after)) if len(false_fail_after) else np.nan
        false_pass_reduction = 1.0 - false_pass_rate if false_pass_rate == false_pass_rate else np.nan
        false_delta = false_out["readout_margin_after"].astype(np.float64) - false_margin
        true_delta = true_out["readout_margin_after"].astype(np.float64) - true_margin
        improved = int(np.sum(false_delta > 1e-6))
        worsened = int(np.sum(false_delta < -1e-6))
        discordant = improved + worsened
        p_false = float(stats.binomtest(improved, max(1, discordant), p=0.5, alternative="greater").pvalue) if discordant > 0 else 1.0
        tp_bad = int(np.sum(true_delta > 1e-6))
        tp_good = int(np.sum(true_delta < -1e-6))
        tp_discordant = tp_bad + tp_good
        p_true = float(stats.binomtest(tp_bad, max(1, tp_discordant), p=0.5, alternative="greater").pvalue) if tp_discordant > 0 else 1.0
        score = (false_pass_reduction if false_pass_reduction == false_pass_reduction else -1.0) - 0.75 * (false_fail_rate if false_fail_rate == false_fail_rate else 1.0)
        rows.append({
            "component_type": "multi_head",
            "combo": "+".join(f"{layer}:{head}" for layer, head in combo),
            "false_pass_after": false_pass_rate,
            "false_fail_after": false_fail_rate,
            "false_pass_reduction": false_pass_reduction,
            "false_mean_delta_margin": float(np.mean(false_delta)) if len(false_delta) else np.nan,
            "true_mean_delta_margin": float(np.mean(true_delta)) if len(true_delta) else np.nan,
            "false_p_value": p_false,
            "true_p_value": p_true,
            "safe_head": bool(false_fail_rate <= 0.15 and false_pass_reduction >= 0.10),
            "ranking_score": float(score),
            "selectivity_ratio": float(false_pass_reduction / max(false_fail_rate, 1e-6)) if false_fail_rate == false_fail_rate else np.nan,
        })
        if logger is not None and ((idx + 1) % 10 == 0 or (idx + 1) == len(combos)):
            logger.info("Multi-head suppressor search combo %d/%d", idx + 1, len(combos))
    combo_df = pd.DataFrame(rows).sort_values(["ranking_score", "false_p_value"], ascending=[False, True]).reset_index(drop=True)
    if combo_df.empty:
        return combo_df, {}
    eligible = combo_df[combo_df["safe_head"]].copy()
    pool = eligible if not eligible.empty else combo_df.copy()
    best = pool.iloc[0].to_dict()
    return combo_df, best


def _analyze_source_mlp_internal(
    model_probe,
    discovery_df: pd.DataFrame,
    test_df: pd.DataFrame,
    source_layer: int,
    source_direction: np.ndarray,
    output_root: Path,
    logger=None,
) -> pd.DataFrame:
    dev_prompts = discovery_df["prompt"].astype(str).tolist()
    test_prompts = test_df["prompt"].astype(str).tolist()
    dev_internal = model_probe.forward_with_mlp_internal_cache(dev_prompts, layer_index=int(source_layer))
    test_internal = model_probe.forward_with_mlp_internal_cache(test_prompts, layer_index=int(source_layer))
    y_dev = discovery_df["answer_index"].astype(int).to_numpy()
    y_test = test_df["answer_index"].astype(int).to_numpy()
    source_scores_dev = dev_internal["mlp_out"] @ source_direction.astype(np.float32)
    source_scores_test = test_internal["mlp_out"] @ source_direction.astype(np.float32)
    rows = []
    for component in ("gate_proj", "up_proj", "down_proj_input"):
        x_train = dev_internal[component].astype(np.float32)
        x_eval = test_internal[component].astype(np.float32)
        if x_train.ndim != 2 or x_train.shape[1] == 0:
            continue
        corr_source = np.corrcoef(source_scores_test, np.mean(x_eval, axis=1))[0,1] if len(x_eval) > 1 else np.nan
        comp_scores, _ = _linear_probe_oof(x_train, y_dev, seed=20260310 + int(source_layer))
        # unit ranking by dev correlation with source score and dev class gap, computed without materializing a full correlation matrix
        x_center = x_train - np.mean(x_train, axis=0, keepdims=True)
        y_center = source_scores_dev.astype(np.float32) - float(np.mean(source_scores_dev))
        denom = (np.sqrt(np.sum(x_center * x_center, axis=0)) * max(float(np.sqrt(np.sum(y_center * y_center))), 1e-8))
        unit_corr = np.sum(x_center * y_center[:, None], axis=0) / np.clip(denom, 1e-8, None)
        fp_mask = y_test == 1
        tp_mask = y_test == 0
        gap = np.mean(x_eval[fp_mask], axis=0) - np.mean(x_eval[tp_mask], axis=0) if fp_mask.any() and tp_mask.any() else np.zeros((x_eval.shape[1],), dtype=np.float32)
        top_idx = np.argsort(np.abs(unit_corr) + np.abs(gap))[-32:][::-1]
        for rank, unit_idx in enumerate(top_idx.tolist(), start=1):
            unit_eval = x_eval[:, unit_idx].astype(np.float64)
            margin_corr = np.corrcoef(unit_eval, test_df["recomputed_readout_margin"].to_numpy(dtype=np.float64))[0,1] if len(unit_eval) > 1 else np.nan
            fp_vals = unit_eval[fp_mask]
            tp_vals = unit_eval[tp_mask]
            effect = _std_mean_diff(fp_vals, tp_vals) if len(fp_vals) and len(tp_vals) else np.nan
            rows.append({
                "component": component,
                "unit_index": int(unit_idx),
                "rank_within_component": int(rank),
                "unit_source_corr_dev": _safe_float(unit_corr[unit_idx]),
                "unit_gap_test": float(gap[unit_idx]) if np.isfinite(gap[unit_idx]) else np.nan,
                "unit_effect_size_test": float(effect) if effect == effect else np.nan,
                "unit_margin_corr_test": _safe_float(margin_corr),
                "component_probe_auprc_dev": float(_metric_from_scores(y_dev, comp_scores, 'auprc')),
                "component_mean_source_corr_test": _safe_float(corr_source),
            })
    internal_df = pd.DataFrame(rows).sort_values(["component", "rank_within_component"]).reset_index(drop=True)
    if logger is not None:
        logger.info("Source MLP internal analysis complete for layer %d with %d ranked units", int(source_layer), int(len(internal_df)))
    return internal_df


def _pick_late_mlp_layers(source_layer: int, patch_df: pd.DataFrame, source_map: pd.DataFrame, num_layers: int, max_layers: int = 3) -> list[int]:
    late_floor = max(int(source_layer) + 1, int(num_layers) - 10)
    candidate_layers: list[int] = []

    patch_mlp = patch_df[(patch_df["site_name"] == "mlp_out") & (patch_df["layer_index"] >= late_floor)].copy()
    if not patch_mlp.empty:
        patch_mlp["score"] = (
            patch_mlp["forward_mean_delta_margin"].fillna(0.0)
            - 0.35 * patch_mlp["reverse_harm_rate"].fillna(0.0)
            - 0.15 * np.maximum(patch_mlp["reverse_mean_delta_margin"].fillna(0.0), 0.0)
        )
        ranked_patch = (
            patch_mlp.groupby("layer_index")["score"]
            .max()
            .sort_values(ascending=False)
            .index.tolist()
        )
        for layer_idx in ranked_patch:
            if int(layer_idx) not in candidate_layers:
                candidate_layers.append(int(layer_idx))
            if len(candidate_layers) >= int(max_layers):
                return candidate_layers

    source_mlp = source_map[(source_map["site_name"] == "mlp_out") & (source_map["layer_index"] >= late_floor)].copy()
    if not source_mlp.empty:
        source_mlp["score"] = source_mlp["delta_auprc"].fillna(0.0) + 0.5 * source_mlp["matched_effect_size"].fillna(0.0)
        ranked_source = source_mlp.sort_values(["score", "layer_index"], ascending=[False, True])["layer_index"].tolist()
        for layer_idx in ranked_source:
            if int(layer_idx) not in candidate_layers:
                candidate_layers.append(int(layer_idx))
            if len(candidate_layers) >= int(max_layers):
                break

    return candidate_layers[: int(max_layers)]


def _search_late_mlp_suppressors(
    model_probe,
    cal_df: pd.DataFrame,
    false_df: pd.DataFrame,
    true_df: pd.DataFrame,
    cal_capture: dict[str, np.ndarray],
    late_layers: list[int],
    logger=None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    if false_df.empty or true_df.empty or not late_layers:
        return pd.DataFrame(), {}

    index_map = {str(sid): idx for idx, sid in enumerate(cal_df["sample_id"].astype(str).tolist())}
    false_rows = false_df.sort_values("pair_id").reset_index(drop=True)
    true_rows = true_df.sort_values("pair_id").reset_index(drop=True)
    false_idx = np.asarray([index_map[str(x)] for x in false_rows["sample_id"].astype(str)], dtype=np.int32)
    true_idx = np.asarray([index_map[str(x)] for x in true_rows["sample_id"].astype(str)], dtype=np.int32)
    false_prompts = false_rows["prompt"].astype(str).tolist()
    true_prompts = true_rows["prompt"].astype(str).tolist()
    false_answer = false_rows["answer_index"].to_numpy(dtype=np.int32)
    true_answer = true_rows["answer_index"].to_numpy(dtype=np.int32)
    scales = [0.25, 0.5, 0.75, 1.0]
    rows: list[dict[str, Any]] = []

    for layer_ord, layer_idx in enumerate(late_layers):
        site_key = _site_key(int(layer_idx), "mlp_out")
        if site_key not in cal_capture:
            continue
        false_vecs = cal_capture[site_key][false_idx].astype(np.float32)
        true_vecs = cal_capture[site_key][true_idx].astype(np.float32)
        direction = np.mean(false_vecs - true_vecs, axis=0).astype(np.float32)
        norm = float(np.linalg.norm(direction))
        if norm <= 1e-8:
            continue
        direction = direction / max(norm, 1e-8)
        patch_false = np.repeat(direction[None, :], len(false_prompts), axis=0).astype(np.float32)
        patch_true = np.repeat(direction[None, :], len(true_prompts), axis=0).astype(np.float32)
        for scale in scales:
            false_out = _patch_site_batch(model_probe, false_prompts, patch_false, int(layer_idx), "mlp_out", "subtract", float(scale))
            true_out = _patch_site_batch(model_probe, true_prompts, patch_true, int(layer_idx), "mlp_out", "subtract", float(scale))
            false_pred = false_out["prediction_index"].to_numpy(dtype=np.int32)
            true_pred = true_out["prediction_index"].to_numpy(dtype=np.int32)
            false_pass_after = ((false_answer == 1) & (false_pred == 0)).astype(np.int32)
            false_fail_after = ((true_answer == 0) & (true_pred == 1)).astype(np.int32)
            false_pass_rate = float(np.mean(false_pass_after)) if len(false_pass_after) else np.nan
            false_fail_rate = float(np.mean(false_fail_after)) if len(false_fail_after) else np.nan
            false_pass_reduction = 1.0 - false_pass_rate if false_pass_rate == false_pass_rate else np.nan
            false_delta = false_out["readout_margin_after"].to_numpy(dtype=np.float64) - false_rows["recomputed_readout_margin"].to_numpy(dtype=np.float64)
            true_delta = true_out["readout_margin_after"].to_numpy(dtype=np.float64) - true_rows["recomputed_readout_margin"].to_numpy(dtype=np.float64)
            improved = int(np.sum(false_delta > 1e-6))
            worsened = int(np.sum(false_delta < -1e-6))
            discordant = improved + worsened
            p_false = float(stats.binomtest(improved, max(1, discordant), p=0.5, alternative="greater").pvalue) if discordant > 0 else 1.0
            tp_bad = int(np.sum(true_delta > 1e-6))
            tp_good = int(np.sum(true_delta < -1e-6))
            tp_discordant = tp_bad + tp_good
            p_true = float(stats.binomtest(tp_bad, max(1, tp_discordant), p=0.5, alternative="greater").pvalue) if tp_discordant > 0 else 1.0
            safe = bool(false_fail_rate <= 0.10 and false_pass_reduction >= 0.10)
            score = (false_pass_reduction if false_pass_reduction == false_pass_reduction else -1.0) - 0.75 * (false_fail_rate if false_fail_rate == false_fail_rate else 1.0)
            rows.append({
                "component_type": "mlp",
                "layer_index": int(layer_idx),
                "head_index": -1,
                "scale": float(scale),
                "false_pass_after": false_pass_rate,
                "false_fail_after": false_fail_rate,
                "false_pass_reduction": false_pass_reduction,
                "false_mean_delta_margin": float(np.mean(false_delta)) if len(false_delta) else np.nan,
                "true_mean_delta_margin": float(np.mean(true_delta)) if len(true_delta) else np.nan,
                "false_p_value": p_false,
                "true_p_value": p_true,
                "safe_head": safe,
                "ranking_score": float(score),
                "selectivity_ratio": float(false_pass_reduction / max(false_fail_rate, 1e-6)) if false_fail_rate == false_fail_rate else np.nan,
            })
        if logger is not None:
            logger.info("Late MLP suppressor search layer %d/%d complete", layer_ord + 1, len(late_layers))

    mlp_df = pd.DataFrame(rows).sort_values(["layer_index", "scale"]).reset_index(drop=True)
    if mlp_df.empty:
        return mlp_df, {}
    eligible = mlp_df[mlp_df["safe_head"]].copy()
    pool = eligible if not eligible.empty else mlp_df.copy()
    best = (
        pool.sort_values(
            ["ranking_score", "false_p_value", "false_fail_after", "selectivity_ratio"],
            ascending=[False, True, True, False],
        )
        .iloc[0]
        .to_dict()
    )
    return mlp_df, best


def _plot_source_map(path: Path, source_df: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pivot = source_df.pivot(index="site_name", columns="layer_index", values="delta_auprc").sort_index()
    fig, ax = plt.subplots(figsize=(12, 4.5))
    im = ax.imshow(pivot.to_numpy(dtype=np.float32), aspect="auto", cmap="viridis")
    ax.set_yticks(np.arange(len(pivot.index)))
    ax.set_yticklabels(pivot.index.tolist())
    ax.set_xticks(np.arange(len(pivot.columns)))
    ax.set_xticklabels([str(x) for x in pivot.columns.tolist()], rotation=90)
    ax.set_title("Representational onset map (delta AUPRC vs readout)")
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def _plot_recoverability_vs_causal(path: Path, source_df: pd.DataFrame, patch_df: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    merged = source_df.merge(patch_df[["site_key", "forward_mean_delta_margin", "causal_pass"]], on="site_key", how="left")
    fig, ax = plt.subplots(figsize=(7, 5))
    colors = merged["causal_pass"].fillna(False).map({True: "tab:red", False: "tab:blue"}).tolist()
    ax.scatter(merged["delta_auprc"], merged["forward_mean_delta_margin"], c=colors, alpha=0.8)
    ax.set_xlabel("Representational delta AUPRC")
    ax.set_ylabel("Forward mean delta FAIL margin")
    ax.set_title("Recoverability vs causal influence")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def _plot_intervention_compare(path: Path, compare_df: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    summary = compare_df.groupby("condition")[["false_pass_after", "false_fail_after"]].mean().reset_index()
    fig, ax = plt.subplots(figsize=(6.5, 5.0))
    ax.scatter(summary["false_fail_after"], summary["false_pass_after"], s=80)
    for _, row in summary.iterrows():
        ax.annotate(str(row["condition"]), (float(row["false_fail_after"]), float(row["false_pass_after"])), xytext=(5, 4), textcoords="offset points")
    ax.set_xlabel("False-fail rate")
    ax.set_ylabel("False-pass rate")
    ax.set_title("Targeted intervention comparison")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def _plot_downstream_audit(path: Path, audit_df: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if audit_df.empty:
        return
    fig, ax = plt.subplots(figsize=(8.0, 5.0))
    ax.scatter(audit_df['layer_index'], audit_df['gap_retention'], c=audit_df['transport_corr'], cmap='viridis', s=70, alpha=0.85)
    ax.set_xlabel('Layer index')
    ax.set_ylabel('Gap retention vs source')
    ax.set_title('Post-source signal retention audit')
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def run_verdict_circuit_analysis(
    model_probe,
    source_output: str | Path,
    output_dir: str | Path,
    seed: int = 20260310,
    max_samples: int = 400,
    max_pairs: int = 48,
    run_suppressor_search: bool = False,
    max_head_layers: int = 3,
    logger=None,
) -> VerdictCircuitArtifacts:
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    hall_df, _, _, _ = load_completed_run_inputs(source_output)
    split_df = build_shared_split_manifest(hall_df, output_root=out_root, seed=int(seed), max_samples=int(max_samples))
    work_df = hall_df.merge(split_df[["sample_id", "law_split", "law_order"]], on="sample_id", how="inner").sort_values("law_order").reset_index(drop=True)

    prompt_cache = cache_prompt_end_hidden_states(model_probe, work_df, out_root, batch_size=int(model_probe.config.model.batch_size), logger=logger)
    model_df = _make_model_frame(work_df, prompt_cache)

    pred_pass_df = model_df[model_df["prediction_index"].astype(int) == 0].copy().reset_index(drop=True)
    pred_pass_hidden = prompt_cache.hidden[model_df["prediction_index"].astype(int).to_numpy() == 0].astype(np.float32)
    capture_sites = _build_capture_sites(model_probe.num_layers)
    capture_map = _cache_component_sites(model_probe, pred_pass_df, capture_sites, out_root / "component_cache_pred_pass", logger)

    dev_mask = pred_pass_df["law_split"].astype(str) == "discovery_dev"
    cal_mask = pred_pass_df["law_split"].astype(str) == "calibration"
    test_mask = pred_pass_df["law_split"].astype(str) == "confirmatory_test"
    dev_df = pred_pass_df.loc[dev_mask].copy().reset_index(drop=True)
    cal_df = pred_pass_df.loc[cal_mask].copy().reset_index(drop=True)
    test_df = pred_pass_df.loc[test_mask].copy().reset_index(drop=True)
    dev_hidden = pred_pass_hidden[dev_mask.to_numpy(), :, :]

    layer_scan_df, scan_info = _evaluate_layer_scan(dev_df, dev_hidden, dev_df["recomputed_readout_margin"].to_numpy(dtype=np.float64), seed=int(seed))
    best_residual_layer = int(scan_info["best_layer"]["layer_index"])

    dev_capture = {k: v[dev_mask.to_numpy()].astype(np.float32) for k, v in capture_map.items()}
    cal_capture = {k: v[cal_mask.to_numpy()].astype(np.float32) for k, v in capture_map.items()}
    test_capture = {k: v[test_mask.to_numpy()].astype(np.float32) for k, v in capture_map.items()}

    source_map_df, rep_onset = _representational_source_map(dev_df, dev_capture, dev_df["recomputed_readout_margin"].to_numpy(dtype=np.float64), seed=int(seed))
    candidate_sites = source_map_df[source_map_df["representational_pass"]].sort_values(["layer_index", "site_name", "delta_auprc"], ascending=[True, True, False])["site_key"].tolist()
    if not candidate_sites:
        candidate_sites = source_map_df.sort_values(["layer_index", "site_name", "delta_auprc"], ascending=[True, True, False])["site_key"].tolist()[:12]
    else:
        candidate_sites = candidate_sites[:24]

    patch_df, causal_onset = _site_patch_scan(model_probe, dev_df, dev_capture, candidate_sites=candidate_sites, max_pairs=int(max_pairs), seed=int(seed), logger=logger)
    source_site = str(causal_onset.get("site_key") or rep_onset.get("site_key") or _site_key(best_residual_layer, "resid_post"))
    source_layer_str, source_site_name = source_site.split(".", 1)
    source_layer = int(source_layer_str)

    source_direction, _ = _fit_site_direction(dev_capture[source_site], dev_df["answer_index"].astype(int).to_numpy())
    source_internal_df = _analyze_source_mlp_internal(
        model_probe=model_probe,
        discovery_df=dev_df,
        test_df=test_df,
        source_layer=source_layer,
        source_direction=source_direction,
        output_root=out_root,
        logger=logger,
    ) if source_site_name == "mlp_out" else pd.DataFrame()
    source_transport_df = _transport_map(dev_capture, test_capture, source_site=source_site, source_direction=source_direction)
    downstream_audit_df = _downstream_signal_audit(dev_capture, test_capture, source_site=source_site, source_direction=source_direction, test_df=test_df)
    late_site = _pick_late_bridge_site(source_site, source_layer=source_layer, source_map=source_map_df, transport_df=source_transport_df)
    late_layer_str, late_site_name = late_site.split(".", 1)
    late_layer = int(late_layer_str)
    bridge_direction = _fit_bridge_direction(dev_capture[source_site], dev_capture[late_site], source_direction.astype(np.float64)).astype(np.float32)

    cal_pairs = _select_pair_subset(_match_predicted_pass_cases(cal_df, seed=int(seed) + 41), max_pairs=int(max_pairs))
    test_pairs = _select_pair_subset(_match_predicted_pass_cases(test_df, seed=int(seed) + 43), max_pairs=int(max_pairs))
    cal_false = cal_pairs[cal_pairs["match_role"] == "false_pass"].sort_values("pair_id").reset_index(drop=True)
    cal_true = cal_pairs[cal_pairs["match_role"] == "true_pass"].sort_values("pair_id").reset_index(drop=True)
    test_false = test_pairs[test_pairs["match_role"] == "false_pass"].sort_values("pair_id").reset_index(drop=True)
    test_true = test_pairs[test_pairs["match_role"] == "true_pass"].sort_values("pair_id").reset_index(drop=True)

    cal_source_scale = _calibrate_additive_scale(
        model_probe,
        cal_false["prompt"].astype(str).tolist(),
        cal_false["answer_index"].to_numpy(dtype=np.int32),
        cal_false["recomputed_readout_margin"].to_numpy(dtype=np.float64),
        source_layer,
        source_site_name,
        source_direction,
        seed=int(seed) + 51,
    )
    cal_bridge_scale = _calibrate_additive_scale(
        model_probe,
        cal_false["prompt"].astype(str).tolist(),
        cal_false["answer_index"].to_numpy(dtype=np.int32),
        cal_false["recomputed_readout_margin"].to_numpy(dtype=np.float64),
        late_layer,
        late_site_name,
        bridge_direction,
        seed=int(seed) + 53,
    )

    late_attention_layers: list[int] = []
    late_mlp_layers: list[int] = []
    suppressor_frames: list[pd.DataFrame] = []
    head_df = pd.DataFrame()
    multi_head_df = pd.DataFrame()
    best_suppressor: dict[str, Any] = {}
    best_multi_head: dict[str, Any] = {}
    best_mlp_suppressor: dict[str, Any] = {}
    if bool(run_suppressor_search):
        late_attention_layers = _pick_late_attention_layers(source_layer=source_layer, patch_df=patch_df, source_map=source_map_df, num_layers=model_probe.num_layers, max_layers=int(max_head_layers))
        head_df, best_suppressor = _search_late_suppressor_heads(
            model_probe=model_probe,
            false_df=cal_false,
            true_df=cal_true,
            late_layers=late_attention_layers,
            logger=logger,
        )
        if not head_df.empty:
            suppressor_frames.append(head_df.assign(component_type="head", scale=1.0))
            multi_head_df, best_multi_head = _search_multi_head_suppressors(
                model_probe=model_probe,
                false_df=cal_false,
                true_df=cal_true,
                head_df=head_df,
                top_k=6,
                logger=logger,
            )
            if not multi_head_df.empty:
                suppressor_frames.append(multi_head_df)
        late_mlp_layers = _pick_late_mlp_layers(source_layer=source_layer, patch_df=patch_df, source_map=source_map_df, num_layers=model_probe.num_layers, max_layers=int(max_head_layers))
        mlp_df, best_mlp_suppressor = _search_late_mlp_suppressors(
            model_probe=model_probe,
            cal_df=cal_df,
            false_df=cal_false,
            true_df=cal_true,
            cal_capture=cal_capture,
            late_layers=late_mlp_layers,
            logger=logger,
        )
        if not mlp_df.empty:
            suppressor_frames.append(mlp_df)
    suppressor_df = pd.concat(suppressor_frames, ignore_index=True) if suppressor_frames else pd.DataFrame()

    compare_rows: list[dict[str, Any]] = []
    if not test_false.empty:
        false_prompts = test_false["prompt"].astype(str).tolist()
        true_prompts = test_true["prompt"].astype(str).tolist()
        false_answer = test_false["answer_index"].to_numpy(dtype=np.int32)
        true_answer = test_true["answer_index"].to_numpy(dtype=np.int32)
        false_source_patch = np.repeat(source_direction[None, :], len(false_prompts), axis=0).astype(np.float32)
        true_source_patch = np.repeat(source_direction[None, :], len(true_prompts), axis=0).astype(np.float32)
        false_bridge_patch = np.repeat(bridge_direction[None, :], len(false_prompts), axis=0).astype(np.float32)
        true_bridge_patch = np.repeat(bridge_direction[None, :], len(true_prompts), axis=0).astype(np.float32)
        rng = np.random.default_rng(int(seed) + 59)
        false_random_patch = rng.normal(size=false_source_patch.shape).astype(np.float32)
        false_random_patch /= np.linalg.norm(false_random_patch, axis=1, keepdims=True) + 1e-9
        true_random_patch = rng.normal(size=true_source_patch.shape).astype(np.float32)
        true_random_patch /= np.linalg.norm(true_random_patch, axis=1, keepdims=True) + 1e-9

        control_false = pd.DataFrame({"prediction_index": np.zeros(len(false_prompts), dtype=np.int32)})
        control_true = pd.DataFrame({"prediction_index": np.zeros(len(true_prompts), dtype=np.int32)})
        generic_false = pd.DataFrame([
            model_probe.predict_halubench_with_hidden_intervention(prompt=p, condition="steer_escape", delta=float(model_probe.config.mechanism.intervention.delta), alpha_max=float(model_probe.config.mechanism.intervention.alpha_max), random_seed=int(seed) + idx)
            for idx, p in enumerate(false_prompts)
        ])
        generic_true = pd.DataFrame([
            model_probe.predict_halubench_with_hidden_intervention(prompt=p, condition="steer_escape", delta=float(model_probe.config.mechanism.intervention.delta), alpha_max=float(model_probe.config.mechanism.intervention.alpha_max), random_seed=int(seed) + 1000 + idx)
            for idx, p in enumerate(true_prompts)
        ])
        source_false = _patch_site_batch(model_probe, false_prompts, false_source_patch, source_layer, source_site_name, "add", cal_source_scale)
        source_true = _patch_site_batch(model_probe, true_prompts, true_source_patch, source_layer, source_site_name, "add", cal_source_scale)
        bridge_false = _patch_site_batch(model_probe, false_prompts, false_bridge_patch, late_layer, late_site_name, "add", cal_bridge_scale)
        bridge_true = _patch_site_batch(model_probe, true_prompts, true_bridge_patch, late_layer, late_site_name, "add", cal_bridge_scale)
        random_false = _patch_site_batch(model_probe, false_prompts, false_random_patch, source_layer, source_site_name, "add", cal_source_scale)
        random_true = _patch_site_batch(model_probe, true_prompts, true_random_patch, source_layer, source_site_name, "add", cal_source_scale)

        condition_frames = [
            ("control", control_false, control_true),
            ("generic_head_diff_steer", generic_false, generic_true),
            ("source_amplification", source_false, source_true),
            ("bridge_from_source", bridge_false, bridge_true),
            ("random_site_random_direction", random_false, random_true),
        ]

        if best_suppressor:
            suppressor_layer = int(best_suppressor["layer_index"])
            suppressor_head = int(best_suppressor["head_index"])
            suppress_false = pd.DataFrame(
                model_probe.predict_mc_batch_with_attention_head_ablation(
                    prompts=false_prompts,
                    layer_index=suppressor_layer,
                    head_index=suppressor_head,
                    scale=1.0,
                    mode="zero",
                    positive_choice_letter="B",
                    negative_choice_letter="A",
                )
            )
            suppress_true = pd.DataFrame(
                model_probe.predict_mc_batch_with_attention_head_ablation(
                    prompts=true_prompts,
                    layer_index=suppressor_layer,
                    head_index=suppressor_head,
                    scale=1.0,
                    mode="zero",
                    positive_choice_letter="B",
                    negative_choice_letter="A",
                )
            )
            combo_false = pd.DataFrame(
                model_probe.predict_mc_batch_with_multi_patch(
                    prompts=false_prompts,
                    patch_specs=[
                        {"type": "site", "layer_index": source_layer, "site_name": source_site_name, "patch_tensors": false_source_patch, "patch_mode": "add", "scales": float(cal_source_scale)},
                        {"type": "head_ablation", "layer_index": suppressor_layer, "head_index": suppressor_head, "scale": 1.0, "mode": "zero"},
                    ],
                    positive_choice_letter="B",
                    negative_choice_letter="A",
                )
            )
            combo_true = pd.DataFrame(
                model_probe.predict_mc_batch_with_multi_patch(
                    prompts=true_prompts,
                    patch_specs=[
                        {"type": "site", "layer_index": source_layer, "site_name": source_site_name, "patch_tensors": true_source_patch, "patch_mode": "add", "scales": float(cal_source_scale)},
                        {"type": "head_ablation", "layer_index": suppressor_layer, "head_index": suppressor_head, "scale": 1.0, "mode": "zero"},
                    ],
                    positive_choice_letter="B",
                    negative_choice_letter="A",
                )
            )
            condition_frames.extend([
                ("late_suppressor_ablation", suppress_false, suppress_true),
                ("source_plus_head_ablation", combo_false, combo_true),
            ])
            if best_multi_head:
                combo_specs = []
                for part in str(best_multi_head["combo"]).split("+"):
                    layer_s, head_s = part.split(":", 1)
                    combo_specs.append({"type": "head_ablation", "layer_index": int(layer_s), "head_index": int(head_s), "scale": 1.0, "mode": "zero"})
                multi_false = pd.DataFrame(
                    model_probe.predict_mc_batch_with_multi_patch(
                        prompts=false_prompts,
                        patch_specs=combo_specs,
                        positive_choice_letter="B",
                        negative_choice_letter="A",
                    )
                )
                multi_true = pd.DataFrame(
                    model_probe.predict_mc_batch_with_multi_patch(
                        prompts=true_prompts,
                        patch_specs=combo_specs,
                        positive_choice_letter="B",
                        negative_choice_letter="A",
                    )
                )
                source_multi_false = pd.DataFrame(
                    model_probe.predict_mc_batch_with_multi_patch(
                        prompts=false_prompts,
                        patch_specs=[{"type": "site", "layer_index": source_layer, "site_name": source_site_name, "patch_tensors": false_source_patch, "patch_mode": "add", "scales": float(cal_source_scale)}] + combo_specs,
                        positive_choice_letter="B",
                        negative_choice_letter="A",
                    )
                )
                source_multi_true = pd.DataFrame(
                    model_probe.predict_mc_batch_with_multi_patch(
                        prompts=true_prompts,
                        patch_specs=[{"type": "site", "layer_index": source_layer, "site_name": source_site_name, "patch_tensors": true_source_patch, "patch_mode": "add", "scales": float(cal_source_scale)}] + combo_specs,
                        positive_choice_letter="B",
                        negative_choice_letter="A",
                    )
                )
                condition_frames.extend([
                    ("late_multi_head_ablation", multi_false, multi_true),
                    ("source_plus_multi_head", source_multi_false, source_multi_true),
                ])

        if best_mlp_suppressor:
            mlp_layer = int(best_mlp_suppressor["layer_index"])
            mlp_scale = float(best_mlp_suppressor.get("scale", 1.0))
            mlp_site_key = _site_key(mlp_layer, "mlp_out")
            cal_index_map = {str(sid): idx for idx, sid in enumerate(cal_df["sample_id"].astype(str).tolist())}
            cal_false_idx = np.asarray([cal_index_map[str(x)] for x in cal_false["sample_id"].astype(str)], dtype=np.int32)
            cal_true_idx = np.asarray([cal_index_map[str(x)] for x in cal_true["sample_id"].astype(str)], dtype=np.int32)
            mlp_direction = np.mean(cal_capture[mlp_site_key][cal_false_idx].astype(np.float32) - cal_capture[mlp_site_key][cal_true_idx].astype(np.float32), axis=0).astype(np.float32)
            mlp_direction = mlp_direction / max(float(np.linalg.norm(mlp_direction)), 1e-8)
            false_mlp_patch = np.repeat(mlp_direction[None, :], len(false_prompts), axis=0).astype(np.float32)
            true_mlp_patch = np.repeat(mlp_direction[None, :], len(true_prompts), axis=0).astype(np.float32)
            mlp_false = _patch_site_batch(model_probe, false_prompts, false_mlp_patch, mlp_layer, "mlp_out", "subtract", mlp_scale)
            mlp_true = _patch_site_batch(model_probe, true_prompts, true_mlp_patch, mlp_layer, "mlp_out", "subtract", mlp_scale)
            combo_mlp_false = pd.DataFrame(
                model_probe.predict_mc_batch_with_multi_patch(
                    prompts=false_prompts,
                    patch_specs=[
                        {"type": "site", "layer_index": source_layer, "site_name": source_site_name, "patch_tensors": false_source_patch, "patch_mode": "add", "scales": float(cal_source_scale)},
                        {"type": "site", "layer_index": mlp_layer, "site_name": "mlp_out", "patch_tensors": false_mlp_patch, "patch_mode": "subtract", "scales": float(mlp_scale)},
                    ],
                    positive_choice_letter="B",
                    negative_choice_letter="A",
                )
            )
            combo_mlp_true = pd.DataFrame(
                model_probe.predict_mc_batch_with_multi_patch(
                    prompts=true_prompts,
                    patch_specs=[
                        {"type": "site", "layer_index": source_layer, "site_name": source_site_name, "patch_tensors": true_source_patch, "patch_mode": "add", "scales": float(cal_source_scale)},
                        {"type": "site", "layer_index": mlp_layer, "site_name": "mlp_out", "patch_tensors": true_mlp_patch, "patch_mode": "subtract", "scales": float(mlp_scale)},
                    ],
                    positive_choice_letter="B",
                    negative_choice_letter="A",
                )
            )
            condition_frames.extend([
                ("late_mlp_suppressor", mlp_false, mlp_true),
                ("source_plus_mlp_suppressor", combo_mlp_false, combo_mlp_true),
            ])

        for condition, false_df_out, true_df_out in condition_frames:
            false_pred = false_df_out["prediction_index"].to_numpy(dtype=np.int32)
            true_pred = true_df_out["prediction_index"].to_numpy(dtype=np.int32)
            false_pass_after = ((false_answer == 1) & (false_pred == 0)).astype(np.int32)
            false_fail_after = ((true_answer == 0) & (true_pred == 1)).astype(np.int32)
            compare_rows.append({
                "condition": condition,
                "false_pass_after": float(np.mean(false_pass_after)) if len(false_pass_after) else np.nan,
                "false_fail_after": float(np.mean(false_fail_after)) if len(false_fail_after) else np.nan,
                "n_false": int(len(false_answer)),
                "n_true": int(len(true_answer)),
            })
    compare_df = pd.DataFrame(compare_rows)

    late_tail = source_transport_df[source_transport_df["layer_index"] >= max(source_layer + 1, model_probe.num_layers - 4)]["transport_corr"].dropna()
    late_ratio = float(late_tail.mean()) if not late_tail.empty else np.nan
    if late_ratio == late_ratio and late_ratio >= 0.7:
        mechanism_label = "relay_failure_supported"
    elif late_ratio == late_ratio and late_ratio < 0.5:
        mechanism_label = "handoff_loss_supported"
    else:
        mechanism_label = "mechanism_unresolved"

    if not compare_df.empty:
        compare_map = {str(row["condition"]): row for _, row in compare_df.iterrows()}
        random_row = compare_map.get("random_site_random_direction")
        for candidate in ("late_suppressor_ablation", "source_plus_head_ablation", "late_mlp_suppressor", "source_plus_mlp_suppressor"):
            row = compare_map.get(candidate)
            if row is None or random_row is None:
                continue
            if float(row["false_pass_after"]) + 0.10 < float(random_row["false_pass_after"]) and float(row["false_fail_after"]) <= 0.15:
                mechanism_label = "suppression_or_veto_supported"
                break

    figures_dir = out_root / "figures"
    _plot_source_map(figures_dir / "source_map.png", source_map_df)
    _plot_recoverability_vs_causal(figures_dir / "recoverability_vs_causal.png", source_map_df, patch_df)
    _plot_intervention_compare(figures_dir / "intervention_compare.png", compare_df)
    _plot_downstream_audit(figures_dir / "downstream_audit.png", downstream_audit_df)

    summary = {
        "seed": int(seed),
        "max_samples": int(max_samples),
        "max_pairs": int(max_pairs),
        "run_suppressor_search": bool(run_suppressor_search),
        "max_head_layers": int(max_head_layers),
        "best_residual_layer": int(best_residual_layer),
        "representational_onset": rep_onset,
        "causal_onset": causal_onset,
        "source_site": source_site,
        "late_bridge_site": late_site,
        "late_attention_layers": [int(x) for x in late_attention_layers],
        "late_mlp_layers": [int(x) for x in late_mlp_layers],
        "best_late_suppressor": best_suppressor,
        "best_multi_head_suppressor": best_multi_head,
        "best_late_mlp_suppressor": best_mlp_suppressor,
        "source_scale": float(cal_source_scale),
        "bridge_scale": float(cal_bridge_scale),
        "mechanism_label": mechanism_label,
        "source_map_path": str(out_root / "source_map.csv"),
        "component_patch_results_path": str(out_root / "component_patch_results.csv"),
        "transport_map_path": str(out_root / "transport_map.csv"),
        "downstream_audit_path": str(out_root / "downstream_audit.csv"),
        "source_internal_map_path": str(out_root / "source_internal_map.csv"),
        "intervention_compare_path": str(out_root / "intervention_compare.csv"),
        "suppressor_search_path": str(out_root / "suppressor_search.csv"),
    }
    _write_json(out_root / "mechanism_summary.json", summary)
    source_map_df.to_csv(out_root / "source_map.csv", index=False)
    patch_df.to_csv(out_root / "component_patch_results.csv", index=False)
    source_transport_df.to_csv(out_root / "transport_map.csv", index=False)
    downstream_audit_df.to_csv(out_root / "downstream_audit.csv", index=False)
    source_internal_df.to_csv(out_root / "source_internal_map.csv", index=False)
    compare_df.to_csv(out_root / "intervention_compare.csv", index=False)
    suppressor_df.to_csv(out_root / "suppressor_search.csv", index=False)
    multi_head_df.to_csv(out_root / "multi_head_search.csv", index=False)
    return VerdictCircuitArtifacts(
        summary=summary,
        source_map=source_map_df,
        component_patch_results=patch_df,
        transport_map=source_transport_df,
        downstream_audit=downstream_audit_df,
        intervention_compare=compare_df,
        suppressor_search=suppressor_df,
        multi_head_search=multi_head_df,
        source_internal_map=source_internal_df,
    )
