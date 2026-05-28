from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from .evidence_readout import load_completed_run_inputs


@dataclass
class HeadAuditArtifacts:
    summary: dict[str, Any]
    head_contributions: pd.DataFrame
    layer_summary: pd.DataFrame


def _write_json(path: str | Path, payload: dict[str, Any]) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=True), encoding="utf-8")


def _safe_float(value: Any) -> float:
    try:
        return float(value)
    except Exception:
        return float("nan")


def _metric_safe(y: np.ndarray, scores: np.ndarray, metric: str) -> float:
    if y.size == 0 or scores.size == 0 or np.unique(y).size < 2:
        return float("nan")
    if metric == "auroc":
        return float(roc_auc_score(y, scores))
    if metric == "auprc":
        return float(average_precision_score(y, scores))
    raise ValueError(metric)


def _std_mean_diff(pos: np.ndarray, neg: np.ndarray) -> float:
    if pos.size == 0 or neg.size == 0:
        return float("nan")
    pos = pos.astype(np.float64)
    neg = neg.astype(np.float64)
    var_pos = float(np.var(pos, ddof=1)) if pos.size > 1 else 0.0
    var_neg = float(np.var(neg, ddof=1)) if neg.size > 1 else 0.0
    pooled = ((pos.size - 1) * var_pos + (neg.size - 1) * var_neg) / max(1.0, float(pos.size + neg.size - 2))
    if pooled <= 1e-12:
        return 0.0
    return float((float(np.mean(pos)) - float(np.mean(neg))) / np.sqrt(pooled))


def _stratified_cap(df: pd.DataFrame, max_samples: int, seed: int) -> pd.DataFrame:
    if max_samples <= 0 or len(df) <= max_samples:
        return df.copy().reset_index(drop=True)
    rng = np.random.default_rng(int(seed))
    groups = []
    for label, grp in df.groupby(df["false_pass"].fillna(0).astype(int), sort=False):
        groups.append((int(label), grp.copy()))
    total = sum(len(grp) for _, grp in groups)
    kept = []
    remaining = int(max_samples)
    for idx, (label, grp) in enumerate(groups):
        if idx == len(groups) - 1:
            take = min(len(grp), remaining)
        else:
            frac = len(grp) / max(1, total)
            take = min(len(grp), max(1, int(round(max_samples * frac))))
            remaining -= take
        if take < len(grp):
            picks = rng.choice(len(grp), size=take, replace=False)
            kept.append(grp.iloc[np.sort(picks)].copy())
        else:
            kept.append(grp)
    out = pd.concat(kept, axis=0).sort_values("manifest_order").reset_index(drop=True)
    if len(out) > max_samples:
        picks = rng.choice(len(out), size=max_samples, replace=False)
        out = out.iloc[np.sort(picks)].copy().reset_index(drop=True)
    return out


def _cache_head_outputs(model_probe, work_df: pd.DataFrame, layer_indices: list[int], out_root: Path, logger) -> dict[int, np.ndarray]:
    cache_path = out_root / "head_output_cache.npz"
    sample_ids = work_df["sample_id"].astype(str).tolist()
    if cache_path.exists():
        with np.load(cache_path, allow_pickle=False) as data:
            cached_ids = [str(x) for x in data["sample_ids"].tolist()]
            if cached_ids == sample_ids:
                logger.info("Loaded head-output cache from %s", cache_path)
                return {int(layer_idx): data[f"layer_{int(layer_idx)}"].astype(np.float32) for layer_idx in layer_indices}
            logger.warning("Ignoring stale head-output cache because sample order changed.")

    prompts = work_df["prompt"].astype(str).tolist()
    batch_size = max(1, int(model_probe.config.model.batch_size))
    accum: dict[int, list[np.ndarray]] = {int(layer_idx): [] for layer_idx in layer_indices}
    total_batches = int(np.ceil(len(prompts) / batch_size))
    for batch_start in range(0, len(prompts), batch_size):
        batch_prompts = prompts[batch_start: batch_start + batch_size]
        batch = model_probe.forward_with_attention_head_cache(batch_prompts, layer_indices=layer_indices)
        for layer_idx in layer_indices:
            accum[int(layer_idx)].append(batch["head_outputs"][int(layer_idx)].astype(np.float16))
        batch_num = (batch_start // batch_size) + 1
        if batch_num == 1 or batch_num % 10 == 0 or batch_num == total_batches:
            logger.info("Capturing head outputs: batch %d/%d", batch_num, total_batches)

    arrays = {int(layer_idx): np.concatenate(parts, axis=0).astype(np.float16) for layer_idx, parts in accum.items()}
    out_root.mkdir(parents=True, exist_ok=True)
    payload = {"sample_ids": np.asarray(sample_ids)}
    for layer_idx, arr in arrays.items():
        payload[f"layer_{int(layer_idx)}"] = arr
    np.savez(cache_path, **payload)
    logger.info("Saved head-output cache to %s", cache_path)
    return {int(layer_idx): arr.astype(np.float32) for layer_idx, arr in arrays.items()}


def _plot_heatmap(path: Path, df: pd.DataFrame, value_col: str, title: str) -> None:
    if df.empty:
        return
    pivot = df.pivot(index="layer_index", columns="head_index", values=value_col).sort_index()
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(pivot.to_numpy(dtype=float), aspect="auto", interpolation="nearest", cmap="viridis")
    ax.set_title(title)
    ax.set_xlabel("Head")
    ax.set_ylabel("Layer")
    ax.set_xticks(range(pivot.shape[1]))
    ax.set_yticks(range(pivot.shape[0]))
    ax.set_yticklabels([str(x) for x in pivot.index.tolist()])
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def run_head_audit(
    model_probe,
    source_output: str | Path,
    output_dir: str | Path,
    seed: int,
    max_samples: int,
    logger,
) -> HeadAuditArtifacts:
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    hall_df, _, _, _ = load_completed_run_inputs(source_output)
    work_df = hall_df[hall_df["prediction_index"].fillna(-1).astype(int) == 0].copy()
    work_df["false_pass"] = work_df["false_pass"].fillna(0).astype(int)
    work_df = work_df.sort_values("manifest_order").reset_index(drop=True)
    work_df = _stratified_cap(work_df, max_samples=int(max_samples), seed=int(seed))
    false_df = work_df[work_df["false_pass"].astype(int) == 1].copy().reset_index(drop=True)
    true_df = work_df[work_df["false_pass"].astype(int) == 0].copy().reset_index(drop=True)
    if false_df.empty or true_df.empty:
        raise RuntimeError("Head audit requires both false-pass and true-pass predicted-PASS samples.")

    layer_indices = list(range(int(model_probe.num_layers)))
    head_cache = _cache_head_outputs(model_probe, work_df, layer_indices, out_root / "cache", logger)
    index_map = {str(sid): idx for idx, sid in enumerate(work_df["sample_id"].astype(str).tolist())}
    false_idx = np.asarray([index_map[str(x)] for x in false_df["sample_id"].astype(str)], dtype=np.int32)
    true_idx = np.asarray([index_map[str(x)] for x in true_df["sample_id"].astype(str)], dtype=np.int32)
    margin_col = "prompt_b_minus_a_margin" if "prompt_b_minus_a_margin" in work_df.columns else "recomputed_readout_margin"
    baseline_margin = work_df[margin_col].astype(float).to_numpy(dtype=np.float64)
    false_prompts = false_df["prompt"].astype(str).tolist()
    true_prompts = true_df["prompt"].astype(str).tolist()
    false_answer = false_df["answer_index"].astype(int).to_numpy(dtype=np.int32)
    true_answer = true_df["answer_index"].astype(int).to_numpy(dtype=np.int32)
    false_margin = false_df[margin_col].astype(float).to_numpy(dtype=np.float64)
    true_margin = true_df[margin_col].astype(float).to_numpy(dtype=np.float64)

    rows: list[dict[str, Any]] = []
    total_layers = len(layer_indices)
    for layer_ord, layer_idx in enumerate(layer_indices):
        head_tensor = head_cache[int(layer_idx)]
        _, num_heads, _ = model_probe._attention_head_layout(int(layer_idx))
        for head_idx in range(int(num_heads)):
            head_vec = head_tensor[:, int(head_idx), :].astype(np.float32)
            false_vec = head_vec[false_idx]
            true_vec = head_vec[true_idx]
            mean_diff = false_vec.mean(axis=0) - true_vec.mean(axis=0)
            diff_norm = float(np.linalg.norm(mean_diff))
            if diff_norm > 1e-8:
                unit = (mean_diff / diff_norm).astype(np.float32)
                signed_scores = head_vec @ unit
            else:
                unit = np.zeros((head_vec.shape[1],), dtype=np.float32)
                signed_scores = np.zeros((head_vec.shape[0],), dtype=np.float32)
            signed_false = signed_scores[false_idx]
            signed_true = signed_scores[true_idx]
            label_all = work_df["false_pass"].astype(int).to_numpy(dtype=np.int32)
            score_auroc = _metric_safe(label_all, signed_scores.astype(np.float64), "auroc")
            score_auprc = _metric_safe(label_all, signed_scores.astype(np.float64), "auprc")
            norm_false = np.linalg.norm(false_vec.astype(np.float64), axis=1)
            norm_true = np.linalg.norm(true_vec.astype(np.float64), axis=1)
            norm_all = np.linalg.norm(head_vec.astype(np.float64), axis=1)
            norm_effect = _std_mean_diff(norm_false, norm_true)
            signed_effect = _std_mean_diff(signed_false.astype(np.float64), signed_true.astype(np.float64))
            corr_margin = np.corrcoef(signed_scores.astype(np.float64), baseline_margin.astype(np.float64))[0, 1] if len(work_df) > 1 else np.nan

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
            false_pass_rate = float(np.mean(false_pass_after)) if len(false_pass_after) else np.nan
            false_fail_rate = float(np.mean(false_fail_after)) if len(false_fail_after) else np.nan
            false_pass_reduction = 1.0 - false_pass_rate if false_pass_rate == false_pass_rate else np.nan
            selectivity = false_pass_reduction / max(false_fail_rate, 1e-6) if false_fail_rate == false_fail_rate else np.nan
            ranking_score = (false_pass_reduction if false_pass_reduction == false_pass_reduction else -1.0) - 0.75 * (false_fail_rate if false_fail_rate == false_fail_rate else 1.0)
            rows.append({
                "layer_index": int(layer_idx),
                "head_index": int(head_idx),
                "mean_false_norm": float(np.mean(norm_false)) if len(norm_false) else np.nan,
                "mean_true_norm": float(np.mean(norm_true)) if len(norm_true) else np.nan,
                "mean_all_norm": float(np.mean(norm_all)) if len(norm_all) else np.nan,
                "signed_score_auroc": _safe_float(score_auroc),
                "signed_score_auprc": _safe_float(score_auprc),
                "signed_effect_size": _safe_float(signed_effect),
                "norm_effect_size": _safe_float(norm_effect),
                "direction_norm": diff_norm,
                "corr_with_baseline_margin": _safe_float(corr_margin),
                "false_pass_after": false_pass_rate,
                "false_fail_after": false_fail_rate,
                "false_pass_reduction": false_pass_reduction,
                "false_mean_delta_margin": float(np.mean(false_delta)) if len(false_delta) else np.nan,
                "true_mean_delta_margin": float(np.mean(true_delta)) if len(true_delta) else np.nan,
                "selectivity_ratio": _safe_float(selectivity),
                "ranking_score": _safe_float(ranking_score),
                "safe_head": bool(false_fail_rate <= 0.10 and false_pass_reduction >= 0.10),
            })
        logger.info("Whole-model head audit layer %d/%d complete", layer_ord + 1, total_layers)

    head_df = pd.DataFrame(rows).sort_values(["ranking_score", "false_pass_reduction", "signed_score_auroc"], ascending=[False, False, False]).reset_index(drop=True)
    layer_summary = (
        head_df.groupby("layer_index", as_index=False)
        .agg(
            best_head=("head_index", lambda x: int(head_df.loc[x.index, "ranking_score"].idxmax()) if len(x) else -1),
            max_ranking_score=("ranking_score", "max"),
            mean_ranking_score=("ranking_score", "mean"),
            max_false_pass_reduction=("false_pass_reduction", "max"),
            min_false_fail_after=("false_fail_after", "min"),
            max_signed_auroc=("signed_score_auroc", "max"),
        )
        .sort_values("max_ranking_score", ascending=False)
        .reset_index(drop=True)
    )
    if not head_df.empty:
        layer_summary["best_head"] = layer_summary["layer_index"].map(
            head_df.sort_values(["ranking_score", "false_pass_reduction"], ascending=[False, False]).groupby("layer_index")["head_index"].first().to_dict()
        )

    top_safe = head_df[head_df["safe_head"]].copy()
    best_safe = top_safe.iloc[0].to_dict() if not top_safe.empty else {}
    best_overall = head_df.iloc[0].to_dict() if not head_df.empty else {}
    late_df = head_df[head_df["layer_index"] >= max(0, int(model_probe.num_layers) - 9)].copy()
    summary = {
        "status": "ok",
        "n_pred_pass": int(len(work_df)),
        "n_false_pass": int(false_df["false_pass"].sum()),
        "n_true_pass": int(len(true_df)),
        "num_layers": int(model_probe.num_layers),
        "heads_per_layer": int(model_probe._attention_head_layout(0)[1]) if int(model_probe.num_layers) > 0 else 0,
        "best_overall_head": best_overall,
        "best_safe_head": best_safe,
        "top_late_heads": late_df.head(10).to_dict(orient="records"),
        "top_layers": layer_summary.head(10).to_dict(orient="records"),
    }

    out_root.mkdir(parents=True, exist_ok=True)
    figures_dir = out_root / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    head_df.to_csv(out_root / "all_head_contributions.csv", index=False)
    head_df.head(50).to_csv(out_root / "top_naughty_heads.csv", index=False)
    layer_summary.to_csv(out_root / "layer_summary.csv", index=False)
    _plot_heatmap(figures_dir / "false_pass_reduction_heatmap.png", head_df, "false_pass_reduction", "False-pass reduction by head")
    _plot_heatmap(figures_dir / "false_fail_after_heatmap.png", head_df, "false_fail_after", "False-fail rate by head")
    _plot_heatmap(figures_dir / "signed_auroc_heatmap.png", head_df, "signed_score_auroc", "Head signed-score AUROC")
    _write_json(out_root / "summary.json", summary)
    return HeadAuditArtifacts(summary=summary, head_contributions=head_df, layer_summary=layer_summary)
