from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

try:
    import torch
except Exception:  # pragma: no cover
    torch = None


@dataclass
class TokenTimeArtifacts:
    sample_features: pd.DataFrame
    timeseries_payload: dict[str, np.ndarray]
    metadata: dict


def _safe_slope(arr: np.ndarray) -> float:
    if arr.size < 2:
        return 0.0
    x = np.arange(arr.size, dtype=np.float32)
    try:
        return float(np.polyfit(x, arr.astype(np.float32), deg=1)[0])
    except Exception:
        return 0.0


def _sign_changes(arr: np.ndarray) -> int:
    if arr.size < 2:
        return 0
    s = np.sign(arr)
    return int(np.sum((s[1:] * s[:-1]) < 0))


def _path_metrics(hidden_window: np.ndarray) -> tuple[float, float, float, float]:
    if hidden_window.shape[0] <= 1:
        return 0.0, 0.0, 0.0, 0.0
    steps = hidden_window[1:] - hidden_window[:-1]
    step_norms = np.linalg.norm(steps, axis=1)
    total = float(step_norms.sum())
    mean = float(step_norms.mean())
    mx = float(step_norms.max())
    turning = 0.0
    if steps.shape[0] > 1:
        s1 = steps[:-1]
        s2 = steps[1:]
        denom = (np.linalg.norm(s1, axis=1) * np.linalg.norm(s2, axis=1)) + 1e-9
        cos = np.sum(s1 * s2, axis=1) / denom
        turning = float((1.0 - np.clip(cos, -1.0, 1.0)).mean())
    return total, mean, mx, turning


def _window_slice(anchor_idx: int, seq_len: int, window_tokens: int, strict_exclude_last: bool) -> tuple[int, int]:
    end = int(anchor_idx) if strict_exclude_last else int(anchor_idx) + 1
    end = max(1, min(seq_len, end))
    start = max(0, end - int(window_tokens))
    if start >= end:
        start = max(0, end - 1)
    return int(start), int(end)


def _select_rows(probe_df: pd.DataFrame, token_cfg, seed: int, logger) -> pd.DataFrame:
    rows = probe_df[
        (probe_df["source_split"].astype(str) == "hallucinatory")
        & probe_df["answer_index"].isin([0, 1])
        & probe_df["prediction_index"].isin([0, 1])
    ].copy()
    if token_cfg.only_predicted_pass:
        rows = rows[rows["prediction_index"].astype(int) == 0].copy()
    if token_cfg.max_samples and int(token_cfg.max_samples) > 0 and len(rows) > int(token_cfg.max_samples):
        rows = rows.sample(n=int(token_cfg.max_samples), random_state=int(seed))
    rows = rows.sort_values("sample_id").reset_index(drop=True)
    logger.info("Token-time selected %d hallucinatory samples.", len(rows))
    return rows


def compute_token_time_artifacts(
    model_probe,
    samples,
    probe_df: pd.DataFrame,
    token_cfg,
    seed: int,
    logger,
) -> TokenTimeArtifacts:
    if torch is None and not model_probe.dry_run:
        raise RuntimeError("Torch is required for token-time artifacts in non-dry runs.")
    if probe_df.empty:
        return TokenTimeArtifacts(sample_features=pd.DataFrame(), timeseries_payload={}, metadata={"n_selected": 0})

    selected = _select_rows(probe_df, token_cfg=token_cfg, seed=seed, logger=logger)
    if selected.empty:
        return TokenTimeArtifacts(sample_features=pd.DataFrame(), timeseries_payload={}, metadata={"n_selected": 0})

    if model_probe.dry_run:
        logger.info("Dry-run mode: skipping token-time model pass and returning empty token-time artifacts.")
        return TokenTimeArtifacts(
            sample_features=pd.DataFrame(columns=["sample_id"]),
            timeseries_payload={},
            metadata={
                "n_selected": 0,
                "anchors": list(token_cfg.anchors) if token_cfg.anchors else ["decision_end"],
                "window_tokens": int(token_cfg.window_tokens),
                "only_predicted_pass": bool(token_cfg.only_predicted_pass),
                "dry_run_skipped": True,
            },
        )

    sample_by_id = {sample.sample_id: sample for sample in samples}
    rows = []
    for _, row in selected.iterrows():
        sample = sample_by_id.get(str(row["sample_id"]))
        if sample is not None:
            rows.append((str(row["sample_id"]), sample.prompt))

    if not rows:
        return TokenTimeArtifacts(sample_features=pd.DataFrame(), timeseries_payload={}, metadata={"n_selected": 0})

    sample_ids = [sid for sid, _ in rows]
    prompts = [prompt for _, prompt in rows]
    anchors = list(token_cfg.anchors) if token_cfg.anchors else ["decision_end"]
    if "decision_end" not in anchors:
        anchors.append("decision_end")

    head_diff, head_bias, _, _ = model_probe._head_diff_direction_for_choices(
        positive_choice_letter="B",
        negative_choice_letter="A",
    )
    head_diff_np = head_diff.detach().cpu().numpy().astype(np.float32)
    head_bias = float(head_bias)

    batch_size = max(1, int(token_cfg.batch_size))
    feature_rows: list[dict] = []

    series_offsets = np.arange(-int(token_cfg.window_tokens), 0, dtype=np.int32)
    series_payload: dict[str, list[np.ndarray]] = {"sample_ids": []}
    for anchor in anchors:
        series_payload[f"{anchor}_margins"] = []

    for start_idx in range(0, len(prompts), batch_size):
        end_idx = min(len(prompts), start_idx + batch_size)
        if (start_idx // batch_size) % 10 == 0:
            logger.info("Token-time progress: %d/%d", end_idx, len(prompts))
        batch_prompts = prompts[start_idx:end_idx]
        batch_ids = sample_ids[start_idx:end_idx]
        anchor_maps = model_probe._prompt_anchor_positions(batch_prompts, anchors=anchors)
        enc, outputs = model_probe.forward_base_model(batch_prompts, output_hidden_states=True)

        final_hidden = outputs.hidden_states[-1].detach().to(torch.float32).cpu().numpy().astype(np.float32)
        attn = enc["attention_mask"].detach().cpu().numpy().astype(np.int32)

        for bi, sid in enumerate(batch_ids):
            seq_len = int(attn[bi].sum())
            if seq_len <= 0:
                continue
            row = {"sample_id": sid}
            for anchor in anchors:
                anchor_idx = int(anchor_maps[bi].get(anchor, seq_len - 1))
                anchor_idx = max(0, min(seq_len - 1, anchor_idx))
                w_start, w_end = _window_slice(
                    anchor_idx=anchor_idx,
                    seq_len=seq_len,
                    window_tokens=int(token_cfg.window_tokens),
                    strict_exclude_last=bool(token_cfg.strict_exclude_last_token),
                )
                hidden_window = final_hidden[bi, w_start:w_end, :]
                if hidden_window.shape[0] == 0:
                    hidden_window = final_hidden[bi, max(0, anchor_idx - 1) : anchor_idx + 1, :]
                margins = (hidden_window @ head_diff_np) + head_bias
                abs_margins = np.abs(margins)

                tau = 0.0
                if abs_margins.size:
                    tau = float(np.quantile(abs_margins, float(token_cfg.near_boundary_tau_quantile)))
                near_boundary = abs_margins <= tau if abs_margins.size else np.array([], dtype=bool)
                first_near = np.nan
                if near_boundary.size and bool(near_boundary.any()):
                    first_near = float(np.where(near_boundary)[0][0] - len(margins))

                instability_peak = np.nan
                if margins.size > 1:
                    diff_mag = np.abs(np.diff(margins))
                    instability_peak = float(np.argmax(diff_mag) + 1 - len(margins))

                path_total, path_mean, path_max, turning = _path_metrics(hidden_window)

                layer_margins = []
                for layer_hidden in outputs.hidden_states:
                    vec = layer_hidden[bi, anchor_idx].detach().to(torch.float32).cpu().numpy().astype(np.float32)
                    layer_margins.append(float(np.dot(vec, head_diff_np) + head_bias))
                layer_margins_arr = np.asarray(layer_margins, dtype=np.float32)
                layer_sign = np.sign(layer_margins_arr)
                majority = np.sign(layer_sign.sum()) if layer_sign.size else 0.0
                disagree = float(np.mean(layer_sign != majority)) if layer_sign.size else 0.0
                zero_cross = int(np.sum((layer_sign[1:] * layer_sign[:-1]) < 0)) if layer_sign.size > 1 else 0

                prefix = f"tt_{anchor}_"
                row[prefix + "head_margin_min_abs"] = float(abs_margins.min()) if abs_margins.size else np.nan
                row[prefix + "head_margin_mean"] = float(margins.mean()) if margins.size else np.nan
                row[prefix + "head_margin_slope"] = _safe_slope(margins)
                row[prefix + "head_margin_volatility"] = float(np.std(np.diff(margins))) if margins.size > 1 else 0.0
                row[prefix + "head_margin_sign_changes"] = int(_sign_changes(margins))
                row[prefix + "first_near_boundary_offset"] = first_near
                row[prefix + "instability_peak_offset"] = instability_peak
                row[prefix + "path_total"] = path_total
                row[prefix + "step_mean"] = path_mean
                row[prefix + "step_max"] = path_max
                row[prefix + "turning"] = turning
                row[prefix + "layer_margin_std"] = float(layer_margins_arr.std()) if layer_margins_arr.size else np.nan
                row[prefix + "layer_sign_disagree_frac"] = disagree
                row[prefix + "layer_zero_cross_count"] = int(zero_cross)

                aligned = np.full(int(token_cfg.window_tokens), np.nan, dtype=np.float32)
                mm = margins[-int(token_cfg.window_tokens) :].astype(np.float32)
                aligned[-len(mm) :] = mm
                series_payload[f"{anchor}_margins"].append(aligned)

            feature_rows.append(row)
            series_payload["sample_ids"].append(sid)

    features_df = pd.DataFrame(feature_rows).drop_duplicates(subset=["sample_id"], keep="last").reset_index(drop=True)

    packed: dict[str, np.ndarray] = {}
    if bool(token_cfg.save_timeseries):
        packed["sample_ids"] = np.asarray(series_payload["sample_ids"], dtype=object)
        packed["offsets"] = series_offsets
        for anchor in anchors:
            key = f"{anchor}_margins"
            arr_list = series_payload.get(key, [])
            if arr_list:
                packed[key] = np.stack(arr_list, axis=0).astype(np.float32)

        max_ts = int(token_cfg.max_timeseries_samples)
        if max_ts > 0 and packed.get("sample_ids") is not None and len(packed["sample_ids"]) > max_ts:
            rng = np.random.default_rng(int(seed))
            keep = np.sort(rng.choice(len(packed["sample_ids"]), size=max_ts, replace=False))
            packed["sample_ids"] = packed["sample_ids"][keep]
            for key in list(packed.keys()):
                if key in {"sample_ids", "offsets"}:
                    continue
                packed[key] = packed[key][keep]

    return TokenTimeArtifacts(
        sample_features=features_df,
        timeseries_payload=packed,
        metadata={
            "n_selected": int(len(features_df)),
            "anchors": anchors,
            "window_tokens": int(token_cfg.window_tokens),
            "only_predicted_pass": bool(token_cfg.only_predicted_pass),
        },
    )
