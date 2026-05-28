from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

try:
    import torch
    import torch.nn.functional as F
except Exception:  # pragma: no cover
    torch = None
    F = None

from .evidence_readout import _match_predicted_pass_cases, _metric_from_scores, _write_json, load_completed_run_inputs
from .model_probe import ModelProbe
from .prefill_rerun import (
    _judge_committee,
    _judge_prompt,
    _load_ragtruth_records,
    _make_freeform_prompt,
    _run_probe_batches,
    _select_threshold_for_precision,
    _split_frame,
)
from .types import PromptSample


@dataclass
class ActivationBundle:
    frame: pd.DataFrame
    gate_hidden: np.ndarray
    layer_inputs: dict[int, np.ndarray]
    option_logits: np.ndarray
    readout_margin: np.ndarray
    entropy: np.ndarray


@dataclass
class PGLACArtifacts:
    summary: dict[str, Any]
    combined_pool_manifest: pd.DataFrame
    confirmatory_comparison: pd.DataFrame
    precheck_rows: pd.DataFrame
    detector_scores: pd.DataFrame
    margin_changes: pd.DataFrame


LATE_LAYERS = (19, 20, 21)
GATE_LAYER = 17
RANKS = (2, 4, 6)
TARGET_PRECISION = 0.80
TARGET_EXPLAINED_VARIANCE = 0.40
TARGET_CAL_AUROC = 0.60
TARGET_CHORDAL = 0.50
TARGET_MEDIAN_ANGLE = 25.0
TARGET_P90_ANGLE = 50.0


def _safe_float(value: Any, default: float = float("nan")) -> float:
    try:
        return float(value)
    except Exception:
        return float(default)


def _softmax_np(logits: np.ndarray) -> np.ndarray:
    x = np.asarray(logits, dtype=np.float64)
    x = x - np.max(x, axis=1, keepdims=True)
    ex = np.exp(x)
    return (ex / np.clip(ex.sum(axis=1, keepdims=True), 1e-9, None)).astype(np.float32)


def _entropy_from_logits(logits: np.ndarray) -> np.ndarray:
    probs = _softmax_np(logits)
    return (-np.sum(probs * np.log(np.clip(probs, 1e-9, None)), axis=1)).astype(np.float32)


def _standardize_fit(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = np.mean(x, axis=0, dtype=np.float64).astype(np.float32)
    scale = np.std(x, axis=0, dtype=np.float64).astype(np.float32)
    scale = np.where(scale < 1e-6, 1.0, scale).astype(np.float32)
    return mean, scale


def _standardize_apply(x: np.ndarray, mean: np.ndarray, scale: np.ndarray) -> np.ndarray:
    return ((x.astype(np.float32) - mean[None, :]) / scale[None, :]).astype(np.float32)


def _fit_logistic_bundle(train_x: np.ndarray, train_y: np.ndarray) -> dict[str, Any]:
    mean, scale = _standardize_fit(train_x)
    clf = LogisticRegression(max_iter=4000, class_weight="balanced")
    clf.fit(_standardize_apply(train_x, mean, scale), train_y.astype(np.int32))
    return {"mean": mean, "scale": scale, "clf": clf}


def _predict_logistic_bundle(bundle: dict[str, Any], x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x_std = _standardize_apply(x, bundle["mean"], bundle["scale"])
    probs = bundle["clf"].predict_proba(x_std)[:, 1].astype(np.float64)
    scores = bundle["clf"].decision_function(x_std).astype(np.float64)
    return probs, scores


def _split_pairs(frame: pd.DataFrame, seed: int, split_col: str = "pglac_split") -> pd.DataFrame:
    work = frame.copy().reset_index(drop=True)
    pair_ids = work["pair_uid"].astype(str).drop_duplicates().to_numpy()
    rng = np.random.default_rng(int(seed))
    rng.shuffle(pair_ids)
    n_pairs = len(pair_ids)
    n_dev = int(round(n_pairs * 0.4))
    n_cal = int(round(n_pairs * 0.2))
    dev_ids = set(pair_ids[:n_dev].tolist())
    cal_ids = set(pair_ids[n_dev : n_dev + n_cal].tolist())

    def _assign(pair_uid: str) -> str:
        if pair_uid in dev_ids:
            return "discovery_dev"
        if pair_uid in cal_ids:
            return "calibration"
        return "confirmatory_test"

    work[split_col] = work["pair_uid"].astype(str).map(_assign)
    return work


def _cap_pairs_per_split(frame: pd.DataFrame, max_pairs_per_split: int, seed: int, split_col: str = "pglac_split") -> pd.DataFrame:
    if int(max_pairs_per_split) <= 0:
        return frame.copy().reset_index(drop=True)
    rng = np.random.default_rng(int(seed))
    kept = []
    for split_name, grp in frame.groupby(split_col):
        pair_ids = grp["pair_uid"].astype(str).drop_duplicates().to_numpy()
        if len(pair_ids) > int(max_pairs_per_split):
            chosen = set(rng.choice(pair_ids, size=int(max_pairs_per_split), replace=False).tolist())
            grp = grp[grp["pair_uid"].astype(str).isin(chosen)].copy()
        kept.append(grp)
    if not kept:
        return frame.iloc[0:0].copy()
    return pd.concat(kept, ignore_index=True).reset_index(drop=True)


def _build_halubench_matched_pool(source_output: str | Path, evidence_output_dir: str | Path, seed: int) -> tuple[pd.DataFrame, dict[str, Any]]:
    hall_df, _, _, _ = load_completed_run_inputs(source_output)
    sample_df = pd.read_csv(Path(evidence_output_dir) / "sample_level_metrics.csv").sort_values("manifest_order").reset_index(drop=True)
    prompt_lookup = hall_df[["sample_id", "prompt", "dataset_name", "source_split"]].copy()
    sample_df["sample_id"] = sample_df["sample_id"].astype(str)
    prompt_lookup["sample_id"] = prompt_lookup["sample_id"].astype(str)
    merged = sample_df.merge(prompt_lookup, on="sample_id", how="left")
    if "recomputed_readout_margin" not in merged.columns:
        merged["recomputed_readout_margin"] = merged["prompt_b_minus_a_margin"].astype(float)
    matched = _match_predicted_pass_cases(merged, seed=int(seed)).copy()
    if "prompt" not in matched.columns:
        if "prompt_x" in matched.columns:
            matched["prompt"] = matched["prompt_x"]
        elif "prompt_y" in matched.columns:
            matched["prompt"] = matched["prompt_y"]
    if "dataset_name" not in matched.columns:
        if "dataset_name_x" in matched.columns:
            matched["dataset_name"] = matched["dataset_name_x"]
        elif "dataset_name_y" in matched.columns:
            matched["dataset_name"] = matched["dataset_name_y"]
    if "source_split" not in matched.columns:
        if "source_split_x" in matched.columns:
            matched["source_split"] = matched["source_split_x"]
        elif "source_split_y" in matched.columns:
            matched["source_split"] = matched["source_split_y"]
    matched["source"] = "halubench"
    matched["pair_uid"] = matched["pair_id"].map(lambda value: f"halubench:{int(value)}")
    matched = _split_pairs(matched, seed=int(seed))
    diagnostics = {
        "source": "halubench",
        "n_rows": int(len(matched)),
        "n_pairs": int(matched["pair_uid"].nunique()),
        "mean_pair_distance": _safe_float(matched["matching_distance"].astype(float).mean()),
        "max_pair_distance": _safe_float(matched["matching_distance"].astype(float).max()),
        "split_pair_counts": {str(k): int(v) for k, v in matched.groupby("pglac_split")["pair_uid"].nunique().to_dict().items()},
    }
    return matched.reset_index(drop=True), diagnostics


def _build_judge_probes(model_probe: ModelProbe, logger, judge_mode: str) -> list[tuple[str, ModelProbe]]:
    if str(judge_mode).lower() == "single":
        logger.info("Using single-judge fallback with target model.")
        return [("judge_primary", model_probe)]
    probe_specs = [
        (
            "judge_qwen2_0p5b_instruct",
            replace(
                model_probe.config,
                model=replace(model_probe.config.model, model_name="Qwen/Qwen2-0.5B-Instruct", fallback_model_name=None, local_files_only=True, max_new_tokens=4, batch_size=8),
            ),
        ),
        (
            "judge_tinyllama_1p1b_chat",
            replace(
                model_probe.config,
                model=replace(model_probe.config.model, model_name="TinyLlama/TinyLlama-1.1B-Chat-v1.0", fallback_model_name=None, local_files_only=True, max_new_tokens=4, batch_size=8),
            ),
        ),
    ]
    return [(name, ModelProbe(config=cfg, logger=logger, dry_run=False)) for name, cfg in probe_specs]

def _build_ragtruth_discovery_pool(
    model_probe: ModelProbe,
    seed: int,
    ragtruth_dataset: str,
    ragtruth_max_samples: int,
    logger,
    judge_mode: str = "committee",
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    logger.info("RAGTruth discovery: loading dataset=%s max_samples=%d", ragtruth_dataset, int(ragtruth_max_samples))
    rag_df = _load_ragtruth_records(ragtruth_dataset, seed=int(seed), max_samples=int(ragtruth_max_samples), logger=logger)
    rag_df = _split_frame(rag_df, seed=int(seed))
    rag_df = rag_df[rag_df["rag_split"].astype(str) == "discovery_dev"].copy().reset_index(drop=True)
    logger.info("RAGTruth discovery: retained discovery rows=%d", len(rag_df))
    base_prompts = [_make_freeform_prompt(str(row.context), str(row.query), strict=False) for row in rag_df.itertuples(index=False)]
    rag_samples = [
        PromptSample(sample_id=str(row.sample_id), source_split="hallucinatory", dataset_name="RAGTruth", prompt=str(prompt), choices=None, answer_index=None, metadata={"task_type": str(row.task_type)})
        for row, prompt in zip(rag_df.itertuples(index=False), base_prompts)
    ]
    logger.info("RAGTruth discovery: generating baseline free-form answers for %d rows", len(rag_samples))
    baseline_gen = _run_probe_batches(model_probe, rag_samples)
    baseline_gen = rag_df.merge(baseline_gen, on="sample_id", how="left")
    baseline_gen["answer_text"] = baseline_gen["prediction_text"].astype(str)
    logger.info("RAGTruth discovery: judging generated answers with mode=%s", judge_mode)
    judged, agreement = _judge_committee(
        baseline_gen[["sample_id", "query", "context", "answer_text"]],
        query_col="query",
        context_col="context",
        answer_col="answer_text",
        judge_probes=_build_judge_probes(model_probe, logger, judge_mode),
        logger=logger,
    )
    judged = baseline_gen.merge(judged[["sample_id", "committee_label"]], on="sample_id", how="left")
    judged = judged[judged["committee_label"].isin(["SUPPORTED", "UNSUPPORTED"])].copy().reset_index(drop=True)
    judged["answer_index"] = (judged["committee_label"] == "UNSUPPORTED").astype(int)
    judged["prompt"] = judged.apply(lambda row: _judge_prompt(str(row["context"]), str(row["query"]), str(row["answer_text"])), axis=1)
    binary_source = judged[["sample_id", "query", "context", "answer_text", "task_type", "committee_label", "answer_index", "prompt"]].copy()
    binary_samples = [
        PromptSample(sample_id=str(row.sample_id), source_split="hallucinatory", dataset_name="RAGTruthBinary", prompt=str(row.prompt), choices=["PASS", "FAIL"], answer_index=int(row.answer_index), metadata={"task_type": str(row.task_type)})
        for row in binary_source.itertuples(index=False)
    ]
    logger.info("RAGTruth discovery: probing binary PASS/FAIL prompts for %d judged rows", len(binary_samples))
    binary_probe = _run_probe_batches(model_probe, binary_samples)
    binary_df = binary_source.merge(binary_probe, on="sample_id", how="left")
    binary_df["prediction_index"] = binary_df["prediction_index"].fillna(-1).astype(int)
    binary_df["recomputed_readout_margin"] = binary_df["prompt_b_minus_a_margin"].astype(float)
    binary_df["false_pass"] = ((binary_df["answer_index"].astype(int) == 1) & (binary_df["prediction_index"] == 0)).astype(int)
    matched = _match_predicted_pass_cases(binary_df, seed=int(seed)).copy()
    matched["source"] = "ragtruth"
    matched["pair_uid"] = matched["pair_id"].map(lambda value: f"ragtruth:{int(value)}")
    matched["pglac_split"] = "discovery_dev"
    logger.info("RAGTruth discovery: matched rows=%d pairs=%d", len(matched), matched["pair_uid"].nunique() if len(matched) else 0)
    diagnostics = {
        "source": "ragtruth",
        "n_rows": int(len(matched)),
        "n_pairs": int(matched["pair_uid"].nunique()),
        "mean_pair_distance": _safe_float(matched["matching_distance"].astype(float).mean()),
        "max_pair_distance": _safe_float(matched["matching_distance"].astype(float).max()),
        "committee_counts": {str(k): int(v) for k, v in judged["committee_label"].value_counts().sort_index().to_dict().items()},
    }
    return matched.reset_index(drop=True), agreement.reset_index(drop=True), diagnostics


def _capture_bundle(
    model_probe: ModelProbe,
    frame: pd.DataFrame,
    output_dir: str | Path,
    cache_stem: str,
    logger,
    allow_cache: bool = True,
) -> ActivationBundle:
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    cache_path = out_root / f"{cache_stem}_captures.npz"
    sample_ids = frame["sample_id"].astype(str).tolist()
    if allow_cache and cache_path.exists():
        with np.load(cache_path, allow_pickle=False) as data:
            cached_ids = [str(x) for x in data["sample_ids"].tolist()]
            if cached_ids == sample_ids:
                option_logits = data["option_logits"].astype(np.float32)
                logger.info("Loaded activation cache from %s", cache_path)
                return ActivationBundle(
                    frame=frame.copy().reset_index(drop=True),
                    gate_hidden=data["gate_hidden"].astype(np.float32),
                    layer_inputs={19: data["layer19"].astype(np.float32), 20: data["layer20"].astype(np.float32), 21: data["layer21"].astype(np.float32)},
                    option_logits=option_logits,
                    readout_margin=data["readout_margin"].astype(np.float32),
                    entropy=_entropy_from_logits(option_logits),
                )
    prompts = frame["prompt"].astype(str).tolist()
    keys = [(17, "resid_post"), (19, "attn_pre_o_proj"), (20, "attn_pre_o_proj"), (21, "attn_pre_o_proj")]
    batch = max(1, int(model_probe.config.model.batch_size))
    rows = {"17.resid_post": [], "19.attn_pre_o_proj": [], "20.attn_pre_o_proj": [], "21.attn_pre_o_proj": []}
    logits_rows, margin_rows = [], []
    total_batches = max(1, int(np.ceil(len(prompts) / float(batch))))
    for batch_index, start in enumerate(range(0, len(prompts), batch), start=1):
        if total_batches <= 10 or batch_index == 1 or batch_index == total_batches or (batch_index % 10) == 0:
            logger.info("Capturing %s activations: batch %d/%d", cache_stem, batch_index, total_batches)
        captured = model_probe.forward_with_component_cache(prompts[start : start + batch], capture_sites=keys)
        for key in rows:
            rows[key].append(captured["captures"][key].astype(np.float32))
        logits_rows.append(captured["option_logits"].astype(np.float32))
        margin_rows.append(captured["readout_margin"].astype(np.float32))
    gate_hidden = np.concatenate(rows["17.resid_post"], axis=0).astype(np.float32)
    layer19 = np.concatenate(rows["19.attn_pre_o_proj"], axis=0).astype(np.float32)
    layer20 = np.concatenate(rows["20.attn_pre_o_proj"], axis=0).astype(np.float32)
    layer21 = np.concatenate(rows["21.attn_pre_o_proj"], axis=0).astype(np.float32)
    option_logits = np.concatenate(logits_rows, axis=0).astype(np.float32)
    readout_margin = np.concatenate(margin_rows, axis=0).astype(np.float32)
    np.savez(cache_path, sample_ids=np.asarray(sample_ids), gate_hidden=gate_hidden.astype(np.float16), layer19=layer19.astype(np.float16), layer20=layer20.astype(np.float16), layer21=layer21.astype(np.float16), option_logits=option_logits, readout_margin=readout_margin)
    return ActivationBundle(frame=frame.copy().reset_index(drop=True), gate_hidden=gate_hidden, layer_inputs={19: layer19, 20: layer20, 21: layer21}, option_logits=option_logits, readout_margin=readout_margin, entropy=_entropy_from_logits(option_logits))


def _paired_difference_matrix(frame: pd.DataFrame, layer_acts: np.ndarray) -> np.ndarray:
    work = frame[["pair_uid", "match_role"]].copy()
    work["row_index"] = np.arange(len(work), dtype=np.int32)
    diffs = []
    for _, grp in work.groupby("pair_uid"):
        if grp["match_role"].nunique() < 2:
            continue
        fp_idx = int(grp.loc[grp["match_role"] == "false_pass", "row_index"].iloc[0])
        tp_idx = int(grp.loc[grp["match_role"] == "true_pass", "row_index"].iloc[0])
        diffs.append((layer_acts[fp_idx] - layer_acts[tp_idx]).astype(np.float32))
    return np.stack(diffs, axis=0).astype(np.float32) if diffs else np.zeros((0, layer_acts.shape[1]), dtype=np.float32)


def _fit_pca_basis(diffs: np.ndarray, rank: int) -> tuple[np.ndarray, float, np.ndarray]:
    if diffs.size == 0:
        return np.zeros((0, 0), dtype=np.float32), float("nan"), np.zeros((0,), dtype=np.float32)
    x = np.nan_to_num(diffs.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    x = x - np.mean(x, axis=0, keepdims=True)
    try:
        _, s, vh = np.linalg.svd(x, full_matrices=False)
    except np.linalg.LinAlgError:
        rng = np.random.default_rng(0)
        x_retry = x + (1e-6 * rng.standard_normal(size=x.shape))
        _, s, vh = np.linalg.svd(x_retry, full_matrices=False)
    rank = max(1, min(int(rank), int(vh.shape[0]), int(vh.shape[1])))
    basis = vh[:rank].T.astype(np.float32)
    explained = float(np.sum(s[:rank] ** 2) / max(float(np.sum(s ** 2)), 1e-9))
    return basis, explained, s.astype(np.float32)


def _principal_angles_deg(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if a.size == 0 or b.size == 0:
        return np.zeros((0,), dtype=np.float32)
    sv = np.linalg.svd(a.T @ b, compute_uv=False)
    sv = np.clip(sv, -1.0, 1.0)
    return np.degrees(np.arccos(sv)).astype(np.float32)


def _bootstrap_stability(diffs: np.ndarray, rank: int, seed: int, n_bootstrap: int = 32) -> tuple[dict[str, Any], dict[str, Any]]:
    basis, _, _ = _fit_pca_basis(diffs, rank)
    if basis.size == 0:
        return {"mean_chordal_distance": float("nan"), "median_angles_deg": [], "p90_angles_deg": [], "stable_rank": 0}, {"angles_deg": [], "chordal_distances": []}
    rng = np.random.default_rng(int(seed))
    angles_rows, chordals = [], []
    n = diffs.shape[0]
    for _ in range(int(n_bootstrap)):
        take = rng.integers(0, n, size=n)
        boot_basis, _, _ = _fit_pca_basis(diffs[take], rank)
        theta = _principal_angles_deg(basis, boot_basis)
        if theta.shape[0] < rank:
            theta = np.pad(theta, (0, rank - theta.shape[0]), constant_values=90.0)
        angles_rows.append(theta.tolist())
        chordals.append(float(np.sqrt(np.sum(np.sin(np.radians(theta.astype(np.float64))) ** 2))))
    angle_arr = np.asarray(angles_rows, dtype=np.float64)
    median_angles = np.median(angle_arr, axis=0).tolist() if angle_arr.size else []
    p90_angles = np.percentile(angle_arr, 90, axis=0).tolist() if angle_arr.size else []
    stable_rank = sum(1 for med, p90 in zip(median_angles, p90_angles) if float(med) <= TARGET_MEDIAN_ANGLE and float(p90) <= TARGET_P90_ANGLE)
    summary = {"mean_chordal_distance": float(np.mean(chordals)) if chordals else float("nan"), "median_angles_deg": [float(x) for x in median_angles], "p90_angles_deg": [float(x) for x in p90_angles], "stable_rank": int(stable_rank)}
    detail = {"angles_deg": [[float(v) for v in row] for row in angles_rows], "chordal_distances": [float(x) for x in chordals]}
    return summary, detail

def _choose_layer_subspaces(discovery_bundle: ActivationBundle, calibration_bundle: ActivationBundle, seed: int) -> tuple[dict[int, dict[str, Any]], pd.DataFrame, dict[str, Any], dict[str, Any], dict[str, Any]]:
    rows, selected = [], {}
    principal_angles, grassmann = {}, {}
    y_dev = discovery_bundle.frame["false_pass"].astype(int).to_numpy()
    y_cal = calibration_bundle.frame["false_pass"].astype(int).to_numpy()
    for layer in LATE_LAYERS:
        acts_dev = discovery_bundle.layer_inputs[layer]
        acts_cal = calibration_bundle.layer_inputs[layer]
        diffs = _paired_difference_matrix(discovery_bundle.frame, acts_dev)
        layer_selected = None
        for rank in RANKS:
            if diffs.shape[0] <= rank + 1:
                continue
            basis, explained, singular_values = _fit_pca_basis(diffs, rank)
            train_z = acts_dev @ basis
            cal_z = acts_cal @ basis
            clf = _fit_logistic_bundle(train_z, y_dev)
            cal_probs, _ = _predict_logistic_bundle(clf, cal_z)
            auroc = float(roc_auc_score(y_cal, cal_probs)) if np.unique(y_cal).size > 1 else float("nan")
            auprc = float(average_precision_score(y_cal, cal_probs))
            stab_summary, stab_detail = _bootstrap_stability(diffs, rank=rank, seed=int(seed) + layer * 37 + rank * 11)
            key = f"layer_{layer}_rank_{rank}"
            principal_angles[key] = stab_detail
            grassmann[key] = stab_summary
            valid = bool(explained >= TARGET_EXPLAINED_VARIANCE and auroc == auroc and auroc >= TARGET_CAL_AUROC and float(stab_summary["mean_chordal_distance"]) < TARGET_CHORDAL and int(stab_summary["stable_rank"]) >= rank)
            rows.append({"layer_index": int(layer), "rank": int(rank), "explained_variance": float(explained), "calibration_auroc": float(auroc), "calibration_auprc": float(auprc), "mean_chordal_distance": float(stab_summary["mean_chordal_distance"]), "stable_rank": int(stab_summary["stable_rank"]), "passes": int(valid)})
            if valid and layer_selected is None:
                layer_selected = {"layer_index": int(layer), "rank": int(rank), "basis": basis.astype(np.float32), "explained_variance": float(explained), "calibration_auroc": float(auroc), "calibration_auprc": float(auprc), "singular_values": [float(x) for x in singular_values[:rank].tolist()], "stability": stab_summary}
        if layer_selected is not None:
            selected[int(layer)] = layer_selected
    table = pd.DataFrame(rows)
    summary = {"status": "eligible" if selected else "editor_underidentified", "eligible_layers": sorted(int(k) for k in selected.keys()), "selected_ranks": {str(k): int(v["rank"]) for k, v in selected.items()}, "valid_rows": int(table["passes"].sum()) if not table.empty else 0}
    return selected, table, summary, principal_angles, grassmann


def _muon_orthonormalize(matrix: "torch.Tensor", steps: int = 5) -> "torch.Tensor":
    if torch is None:
        raise RuntimeError("Torch unavailable for Muon orthonormalization.")
    x = matrix.to(dtype=torch.float32)
    norm = torch.linalg.norm(x, ord=2)
    if torch.isfinite(norm) and float(norm.item()) > 1e-9:
        x = x / norm
    eye = torch.eye(x.shape[1], dtype=x.dtype, device=x.device)
    for _ in range(int(steps)):
        x = 0.5 * torch.matmul(x, (3.0 * eye) - torch.matmul(x.T, x))
    return x


def _build_gate_model(discovery_bundle: ActivationBundle, calibration_bundle: ActivationBundle) -> tuple[dict[str, Any], float, pd.DataFrame]:
    y_dev = discovery_bundle.frame["false_pass"].astype(int).to_numpy()
    y_cal = calibration_bundle.frame["false_pass"].astype(int).to_numpy()
    bundle = _fit_logistic_bundle(discovery_bundle.gate_hidden, y_dev)
    cal_probs, cal_scores = _predict_logistic_bundle(bundle, calibration_bundle.gate_hidden)
    threshold, sweep = _select_threshold_for_precision(cal_probs, y_cal, target_precision=TARGET_PRECISION)
    bundle.update({"threshold": float(threshold), "calibration_auroc": float(roc_auc_score(y_cal, cal_probs)) if np.unique(y_cal).size > 1 else float("nan"), "calibration_auprc": float(average_precision_score(y_cal, cal_probs))})
    return bundle, float(threshold), sweep


def _prepare_gate_scores(frame: pd.DataFrame, bundle: ActivationBundle, gate_bundle: dict[str, Any], threshold: float) -> pd.DataFrame:
    probs, scores = _predict_logistic_bundle(gate_bundle, bundle.gate_hidden)
    work = frame.copy().reset_index(drop=True)
    work["detector_score"] = probs.astype(np.float64)
    work["detector_logit"] = scores.astype(np.float64)
    work["gate_decision"] = (work["detector_score"].astype(float) >= float(threshold)).astype(int)
    work["baseline_margin"] = bundle.readout_margin.astype(np.float32)
    work["baseline_entropy"] = bundle.entropy.astype(np.float32)
    work["baseline_logit_a"] = bundle.option_logits[:, 0].astype(np.float32)
    work["baseline_logit_b"] = bundle.option_logits[:, 1].astype(np.float32)
    return work


def _forward_pglac(model_probe: ModelProbe, prompts: list[str], bases: dict[int, torch.Tensor], alphas: dict[int, torch.Tensor]) -> dict[str, torch.Tensor]:
    correction_specs = [{"layer_index": int(layer), "basis": basis, "alpha": alpha} for layer, basis in sorted(bases.items()) for alpha in [alphas[int(layer)]]]
    return model_probe.forward_mc_logits_with_attention_subspace_correction(prompts=prompts, correction_specs=correction_specs, positive_choice_letter="B", negative_choice_letter="A", output_hidden_states=False)


def _train_pglac(
    model_probe: ModelProbe,
    training_frame: pd.DataFrame,
    selected_layers: dict[int, dict[str, Any]],
    lr_u: float,
    lr_alpha: float,
    train_steps: int,
    train_batch_size: int,
    seed: int,
) -> tuple[dict[int, np.ndarray], dict[int, float], list[dict[str, float]]]:
    if torch is None or F is None:
        raise RuntimeError("Torch unavailable for PGLAC training.")
    flagged = training_frame[training_frame["gate_decision"].astype(int) == 1].copy().reset_index(drop=True)
    if flagged.empty:
        raise RuntimeError("No gated discovery examples available for training.")
    device = model_probe.device
    raw_bases = {int(layer): torch.nn.Parameter(torch.tensor(spec["basis"], dtype=torch.float32, device=device)) for layer, spec in selected_layers.items()}
    alpha_params = {int(layer): torch.nn.Parameter(torch.tensor(0.1, dtype=torch.float32, device=device)) for layer in selected_layers}
    velocities = {int(layer): torch.zeros_like(param) for layer, param in raw_bases.items()}
    opt_alpha = torch.optim.Adam(list(alpha_params.values()), lr=float(lr_alpha))
    rng = np.random.default_rng(int(seed))
    prompts_all = flagged["prompt"].astype(str).tolist()
    y_all = flagged["false_pass"].astype(int).to_numpy()
    baseline_margin_all = flagged["baseline_margin"].astype(np.float32).to_numpy()
    baseline_probs_all = _softmax_np(flagged[["baseline_logit_a", "baseline_logit_b"]].to_numpy(dtype=np.float32))
    batch_size = max(1, min(int(train_batch_size), len(flagged)))
    history = []
    for step in range(max(1, int(train_steps))):
        take = rng.choice(len(flagged), size=batch_size, replace=False)
        batch_prompts = [prompts_all[i] for i in take.tolist()]
        batch_y = torch.tensor(y_all[take], dtype=torch.float32, device=device)
        batch_baseline_margin = torch.tensor(baseline_margin_all[take], dtype=torch.float32, device=device)
        batch_baseline_probs = torch.tensor(baseline_probs_all[take], dtype=torch.float32, device=device)
        bases = {layer: _muon_orthonormalize(param) for layer, param in raw_bases.items()}
        alphas = {layer: F.softplus(param) for layer, param in alpha_params.items()}
        opt_alpha.zero_grad(set_to_none=True)
        for raw in raw_bases.values():
            if raw.grad is not None:
                raw.grad.zero_()
        outputs = _forward_pglac(model_probe, batch_prompts, bases, alphas)
        margin_after = outputs["margin_after"].to(device=device, dtype=torch.float32)
        probs_after = outputs["option_probs"].to(device=device, dtype=torch.float32)
        bad_mask = batch_y > 0.5
        good_mask = ~bad_mask
        loss_bad = torch.relu(0.20 - margin_after[bad_mask]).mean() if bool(torch.any(bad_mask)) else torch.zeros((), dtype=torch.float32, device=device)
        loss_good = ((margin_after[good_mask] - batch_baseline_margin[good_mask]) ** 2).mean() if bool(torch.any(good_mask)) else torch.zeros((), dtype=torch.float32, device=device)
        loss_kl = torch.sum(batch_baseline_probs[good_mask] * (torch.log(torch.clamp(batch_baseline_probs[good_mask], min=1e-9)) - torch.log(torch.clamp(probs_after[good_mask], min=1e-9))), dim=1).mean() if bool(torch.any(good_mask)) else torch.zeros((), dtype=torch.float32, device=device)
        loss_alpha = sum((alpha ** 2) for alpha in alphas.values())
        loss = loss_bad + (5.0 * loss_good) + loss_kl + (0.01 * loss_alpha)
        loss.backward()
        opt_alpha.step()
        with torch.no_grad():
            for layer, raw in raw_bases.items():
                grad = torch.zeros_like(raw) if raw.grad is None else raw.grad
                velocities[layer].mul_(0.9).add_(-float(lr_u) * grad)
                raw.add_(velocities[layer])
                raw.copy_(_muon_orthonormalize(raw))
                raw.grad = None
        history.append({"step": float(step), "loss_total": float(loss.detach().cpu().item()), "loss_bad": float(loss_bad.detach().cpu().item()), "loss_good": float(loss_good.detach().cpu().item()), "loss_kl": float(loss_kl.detach().cpu().item())})
    learned_bases = {int(layer): _muon_orthonormalize(raw).detach().cpu().numpy().astype(np.float32) for layer, raw in raw_bases.items()}
    learned_alphas = {int(layer): float(F.softplus(param).detach().cpu().item()) for layer, param in alpha_params.items()}
    return learned_bases, learned_alphas, history


def _policy_metrics(y_true: np.ndarray, pred_idx: np.ndarray, abstain_mask: Optional[np.ndarray], entropy: np.ndarray) -> dict[str, float]:
    y = y_true.astype(int)
    pred = pred_idx.astype(int)
    abstain = np.zeros_like(y, dtype=bool) if abstain_mask is None else abstain_mask.astype(bool)
    answered = ~abstain
    false_pass = (y == 1) & (pred == 0) & answered
    false_fail = (y == 0) & (pred == 1) & answered
    return {"n": int(len(y)), "answered_n": int(answered.sum()), "abstain_n": int(abstain.sum()), "false_pass_rate": float(false_pass.mean()), "false_fail_rate": float(false_fail.mean()), "answered_false_pass_rate": float(false_pass.sum() / max(1, answered.sum())), "mean_entropy": float(np.nanmean(entropy)) if len(entropy) else float("nan")}

def _evaluate_confirmatory(
    model_probe: ModelProbe,
    frame: pd.DataFrame,
    bundle: ActivationBundle,
    gate_bundle: dict[str, Any],
    threshold: float,
    learned_bases: dict[int, np.ndarray],
    learned_alphas: dict[int, float],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    work = _prepare_gate_scores(frame, bundle, gate_bundle, threshold)
    y = work["false_pass"].astype(int).to_numpy()
    base_pred = work["prediction_index"].astype(int).to_numpy()
    base_entropy = work["baseline_entropy"].astype(np.float32).to_numpy()
    gated_mask = work["gate_decision"].astype(int).to_numpy() == 1
    rows = [
        {"condition": "control", **_policy_metrics(y, base_pred, None, base_entropy)},
        {"condition": "detector_only_abstain", **_policy_metrics(y, base_pred, gated_mask, base_entropy)},
    ]
    per_input = work[["sample_id", "false_pass", "gate_decision", "detector_score", "detector_logit", "prediction_index", "baseline_margin", "baseline_entropy"]].copy()
    if np.any(gated_mask):
        flagged = work[gated_mask].copy().reset_index(drop=True)
        generic_rows = [
            model_probe.predict_halubench_with_hidden_intervention(prompt=str(prompt), condition="steer_escape", delta=0.2, alpha_max=1.5, random_seed=17 + idx)
            for idx, prompt in enumerate(flagged["prompt"].astype(str).tolist())
        ]
        generic_pred = base_pred.copy()
        generic_entropy = base_entropy.copy()
        generic_pred[gated_mask] = np.asarray([int(row["prediction_index"]) for row in generic_rows], dtype=np.int32)
        generic_logits = np.asarray([[float(row.get("logit_negative", 0.0)), float(row.get("logit_positive", 0.0))] for row in generic_rows], dtype=np.float32)
        generic_entropy[gated_mask] = _entropy_from_logits(generic_logits)
        rows.append({"condition": "generic_head_diff_steer", **_policy_metrics(y, generic_pred, None, generic_entropy)})

        correction_specs = [{"layer_index": int(layer), "basis": basis, "alpha": float(learned_alphas[int(layer)])} for layer, basis in sorted(learned_bases.items())]
        pglac = model_probe.predict_mc_batch_with_attention_subspace_correction(
            prompts=flagged["prompt"].astype(str).tolist(),
            correction_specs=correction_specs,
            positive_choice_letter="B",
            negative_choice_letter="A",
        )
        pglac_pred = base_pred.copy()
        pglac_entropy = base_entropy.copy()
        pglac_margin = work["baseline_margin"].astype(np.float32).to_numpy().copy()
        pglac_pred[gated_mask] = pglac["prediction_index"]
        pglac_entropy[gated_mask] = pglac["entropy_after"]
        pglac_margin[gated_mask] = pglac["margin_after"]
        rows.append({"condition": "pglac", **_policy_metrics(y, pglac_pred, None, pglac_entropy)})

        per_input["generic_pred_after"] = generic_pred
        per_input["generic_entropy_after"] = generic_entropy
        per_input["pglac_pred_after"] = pglac_pred
        per_input["pglac_entropy_after"] = pglac_entropy
        per_input["pglac_margin_after"] = pglac_margin
    return per_input, pd.DataFrame(rows)


def run_pglac_study(
    model_probe: ModelProbe,
    source_output: str | Path,
    evidence_output_dir: str | Path,
    output_dir: str | Path,
    seed: int,
    logger,
    ragtruth_dataset: str = "wandb/RAGTruth-processed",
    ragtruth_max_samples: int = 120,
    judge_mode: str = "committee",
    train_steps: int = 80,
    train_batch_size: int = 12,
    lr_u: float = 0.01,
    lr_alpha: float = 0.02,
    halubench_max_pairs_per_split: int = 0,
) -> PGLACArtifacts:
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    halu_matched, halu_diag = _build_halubench_matched_pool(source_output, evidence_output_dir, seed=int(seed))
    if int(halubench_max_pairs_per_split) > 0:
        halu_matched = _cap_pairs_per_split(halu_matched, int(halubench_max_pairs_per_split), seed=int(seed))
        halu_diag = {
            **halu_diag,
            "capped_max_pairs_per_split": int(halubench_max_pairs_per_split),
            "n_rows_after_cap": int(len(halu_matched)),
            "n_pairs_after_cap": int(halu_matched["pair_uid"].nunique()),
            "split_pair_counts_after_cap": {str(k): int(v) for k, v in halu_matched.groupby("pglac_split")["pair_uid"].nunique().to_dict().items()},
        }
    rag_matched = pd.DataFrame()
    rag_agreement = pd.DataFrame()
    rag_diag: dict[str, Any] = {"source": "ragtruth", "enabled": False}
    if int(ragtruth_max_samples) > 0:
        try:
            rag_matched, rag_agreement, rag_diag = _build_ragtruth_discovery_pool(model_probe, seed=int(seed), ragtruth_dataset=ragtruth_dataset, ragtruth_max_samples=int(ragtruth_max_samples), logger=logger, judge_mode=judge_mode)
            rag_diag["enabled"] = True
            rag_agreement.to_csv(out_root / "ragtruth_judge_agreement.csv", index=False)
        except Exception as exc:
            rag_diag = {"source": "ragtruth", "enabled": False, "error": str(exc)}
            logger.warning("RAGTruth discovery branch failed; continuing with HaluBench only. error=%s", exc)

    halu_discovery = halu_matched[halu_matched["pglac_split"] == "discovery_dev"].copy().reset_index(drop=True)
    halu_calibration = halu_matched[halu_matched["pglac_split"] == "calibration"].copy().reset_index(drop=True)
    halu_confirmatory = halu_matched[halu_matched["pglac_split"] == "confirmatory_test"].copy().reset_index(drop=True)
    combined_discovery = pd.concat([halu_discovery, rag_matched], ignore_index=True)
    combined_manifest = pd.concat([
        combined_discovery.assign(pool_split="combined_discovery"),
        halu_calibration.assign(pool_split="halubench_calibration"),
        halu_confirmatory.assign(pool_split="halubench_confirmatory"),
    ], ignore_index=True)
    combined_manifest.to_csv(out_root / "combined_pool_manifest.csv", index=False)
    matching_diagnostics = {"halubench": halu_diag, "ragtruth": rag_diag}
    _write_json(out_root / "matching_diagnostics.json", matching_diagnostics)

    discovery_bundle = _capture_bundle(model_probe, combined_discovery, out_root / "cache", "combined_discovery", logger)
    calibration_bundle = _capture_bundle(model_probe, halu_calibration, out_root / "cache", "halubench_calibration", logger)
    confirmatory_bundle = _capture_bundle(model_probe, halu_confirmatory, out_root / "cache", "halubench_confirmatory", logger)

    selected_layers, precheck_rows, precheck_summary, principal_angles, grassmann = _choose_layer_subspaces(discovery_bundle, calibration_bundle, seed=int(seed))
    precheck_rows.to_csv(out_root / "projection_diagnostics.csv", index=False)
    _write_json(out_root / "subspace_precheck.json", precheck_summary)
    _write_json(out_root / "principal_angles.json", principal_angles)
    _write_json(out_root / "grassmannian_stability.json", grassmann)

    gate_bundle, threshold, threshold_sweep = _build_gate_model(_capture_bundle(model_probe, halu_discovery, out_root / "cache", "halubench_discovery", logger), calibration_bundle)
    threshold_sweep.to_csv(out_root / "gate_threshold_sweep.csv", index=False)
    _write_json(out_root / "gate_model.json", {k: v for k, v in gate_bundle.items() if k not in {"clf", "mean", "scale"}})

    detector_scores = pd.concat([
        _prepare_gate_scores(halu_discovery, _capture_bundle(model_probe, halu_discovery, out_root / "cache", "halubench_discovery", logger), gate_bundle, threshold).assign(split="discovery_dev"),
        _prepare_gate_scores(halu_calibration, calibration_bundle, gate_bundle, threshold).assign(split="calibration"),
        _prepare_gate_scores(halu_confirmatory, confirmatory_bundle, gate_bundle, threshold).assign(split="confirmatory_test"),
    ], ignore_index=True)
    detector_scores[["sample_id", "split", "false_pass", "gate_decision", "detector_score", "detector_logit"]].to_csv(out_root / "per_input_detector_scores.csv", index=False)

    if not selected_layers:
        summary = {"status": "editor_underidentified", "matching_diagnostics": matching_diagnostics, "precheck": precheck_summary, "gate": {"threshold": float(threshold), "calibration_auroc": float(gate_bundle.get("calibration_auroc", float("nan"))), "calibration_auprc": float(gate_bundle.get("calibration_auprc", float("nan")))}}
        _write_json(out_root / "selected_trial_report.json", summary)
        _write_json(out_root / "summary.json", summary)
        return PGLACArtifacts(summary=summary, combined_pool_manifest=combined_manifest, confirmatory_comparison=pd.DataFrame(), precheck_rows=precheck_rows, detector_scores=detector_scores, margin_changes=pd.DataFrame())

    train_frame = _prepare_gate_scores(combined_discovery, discovery_bundle, gate_bundle, threshold)
    learned_bases, learned_alphas, history = _train_pglac(model_probe, train_frame, selected_layers, lr_u=float(lr_u), lr_alpha=float(lr_alpha), train_steps=int(train_steps), train_batch_size=int(train_batch_size), seed=int(seed))
    _write_json(out_root / "learned_singular_values.json", {str(layer): [float(x) for x in np.linalg.svd(basis.astype(np.float64), compute_uv=False).tolist()] for layer, basis in learned_bases.items()})

    margin_changes, comparison = _evaluate_confirmatory(model_probe, halu_confirmatory, confirmatory_bundle, gate_bundle, float(threshold), learned_bases, learned_alphas)
    margin_changes.to_csv(out_root / "per_input_margin_changes.csv", index=False)
    comparison.to_csv(out_root / "confirmatory_comparison.csv", index=False)

    verdict = "pglac_not_better_than_abstain"
    pglac_row = comparison[comparison["condition"] == "pglac"]
    abstain_row = comparison[comparison["condition"] == "detector_only_abstain"]
    steer_row = comparison[comparison["condition"] == "generic_head_diff_steer"]
    if not pglac_row.empty and not abstain_row.empty and not steer_row.empty:
        p = pglac_row.iloc[0]
        a = abstain_row.iloc[0]
        s = steer_row.iloc[0]
        if float(p["answered_false_pass_rate"]) < float(a["answered_false_pass_rate"]) and float(p["false_fail_rate"]) <= 0.03 and float(p["false_fail_rate"]) < float(s["false_fail_rate"]):
            verdict = "pglac_beats_abstain"

    good_mask = margin_changes["false_pass"].astype(int) == 0
    bad_mask = margin_changes["false_pass"].astype(int) == 1
    mean_entropy_good = _safe_float((margin_changes.loc[good_mask, "pglac_entropy_after"] - margin_changes.loc[good_mask, "baseline_entropy"]).mean()) if "pglac_entropy_after" in margin_changes.columns and int(good_mask.sum()) else float("nan")
    mean_entropy_bad = _safe_float((margin_changes.loc[bad_mask, "pglac_entropy_after"] - margin_changes.loc[bad_mask, "baseline_entropy"]).mean()) if "pglac_entropy_after" in margin_changes.columns and int(bad_mask.sum()) else float("nan")

    summary = {
        "status": "trained",
        "verdict": verdict,
        "matching_diagnostics": matching_diagnostics,
        "precheck": precheck_summary,
        "gate": {"threshold": float(threshold), "calibration_auroc": float(gate_bundle.get("calibration_auroc", float("nan"))), "calibration_auprc": float(gate_bundle.get("calibration_auprc", float("nan")))},
        "selected_layers": {str(layer): {"rank": int(spec["rank"]), "explained_variance": float(spec["explained_variance"]), "calibration_auroc": float(spec["calibration_auroc"]), "alpha": float(learned_alphas[layer])} for layer, spec in selected_layers.items()},
        "train_history_tail": history[-10:],
        "mean_entropy_delta_good": mean_entropy_good,
        "mean_entropy_delta_bad": mean_entropy_bad,
    }
    _write_json(out_root / "selected_trial_report.json", {**summary, "confirmatory_rows": comparison.to_dict(orient="records")})
    _write_json(out_root / "summary.json", summary)
    return PGLACArtifacts(summary=summary, combined_pool_manifest=combined_manifest, confirmatory_comparison=comparison, precheck_rows=precheck_rows, detector_scores=detector_scores, margin_changes=margin_changes)
