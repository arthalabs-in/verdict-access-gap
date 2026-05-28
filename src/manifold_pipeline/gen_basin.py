from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import pairwise_distances
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC


@dataclass
class GenerationBasinArtifacts:
    sample_features: pd.DataFrame
    split_metrics: pd.DataFrame
    timeseries_payload: dict[str, np.ndarray]
    metadata: dict


def _empty_artifacts(**metadata) -> GenerationBasinArtifacts:
    return GenerationBasinArtifacts(
        sample_features=pd.DataFrame(columns=["sample_id", "source_split"]),
        split_metrics=pd.DataFrame(),
        timeseries_payload={},
        metadata=metadata,
    )


def _select_rows(probe_df: pd.DataFrame, cfg, seed: int, logger) -> pd.DataFrame:
    selected_frames: list[pd.DataFrame] = []
    splits = [str(split) for split in (cfg.splits or ["hallucinatory", "reasoning_hard"])]
    min_generated_tokens = max(1, int(cfg.min_generated_tokens))
    max_per_split = int(cfg.max_samples_per_split)

    for split in splits:
        split_df = probe_df[probe_df["source_split"].astype(str) == split].copy()
        if split_df.empty:
            continue
        if "generated_tokens_actual" in split_df.columns:
            split_df = split_df[split_df["generated_tokens_actual"].fillna(0).astype(int) >= min_generated_tokens].copy()
        split_df = split_df.sort_values("sample_id").reset_index(drop=True)
        if max_per_split > 0 and len(split_df) > max_per_split:
            split_df = split_df.sample(n=max_per_split, random_state=int(seed)).sort_values("sample_id").reset_index(drop=True)
        selected_frames.append(split_df)
        logger.info("Generation-basin selected %d %s samples.", len(split_df), split)

    if not selected_frames:
        return pd.DataFrame(columns=probe_df.columns)
    return pd.concat(selected_frames, ignore_index=True)


def _cluster_terminal_vectors(vectors: np.ndarray, basin_clusters: int, seed: int) -> np.ndarray:
    if vectors.shape[0] <= 1:
        return np.zeros(vectors.shape[0], dtype=np.int32)
    k = max(2, min(int(basin_clusters), vectors.shape[0]))
    clusterer = KMeans(n_clusters=k, random_state=int(seed), n_init="auto")
    return clusterer.fit_predict(vectors).astype(np.int32)


def _centroids_from_labels(vectors: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    unique = np.array(sorted(np.unique(labels)), dtype=np.int32)
    centroids = []
    for label in unique:
        centroids.append(vectors[labels == label].mean(axis=0))
    return unique, np.vstack(centroids).astype(np.float32)


def _boundary_margin(final_vectors: np.ndarray, labels: np.ndarray) -> np.ndarray:
    margins = np.full(labels.shape[0], np.nan, dtype=np.float32)
    unique = np.unique(labels)
    if unique.size < 2:
        return margins
    try:
        clf = LinearSVC(C=0.5, max_iter=5000)
        clf.fit(final_vectors, labels)
        decision = clf.decision_function(final_vectors)
        if decision.ndim == 1:
            margins[:] = np.abs(decision).astype(np.float32)
            return margins
        sorted_decision = np.sort(decision, axis=1)
        margins[:] = (sorted_decision[:, -1] - sorted_decision[:, -2]).astype(np.float32)
        return margins
    except Exception:
        return margins


def _distance_gap(vectors: np.ndarray, centroids: np.ndarray) -> np.ndarray:
    if vectors.shape[0] == 0:
        return np.zeros((0,), dtype=np.float32)
    if centroids.shape[0] <= 1:
        return np.full(vectors.shape[0], np.nan, dtype=np.float32)
    dists = pairwise_distances(vectors, centroids, metric="euclidean")
    sorted_dists = np.sort(dists, axis=1)
    return (sorted_dists[:, 1] - sorted_dists[:, 0]).astype(np.float32)


def _first_commit_step(labels: np.ndarray) -> int:
    if labels.size == 0:
        return 0
    final_label = int(labels[-1])
    for idx in range(labels.size):
        suffix = labels[idx:]
        if bool(np.all(suffix == final_label)):
            return int(idx + 1)
    return int(labels.size)


def _normalized_entropy(labels: np.ndarray) -> float:
    if labels.size <= 1:
        return 0.0
    _, counts = np.unique(labels, return_counts=True)
    probs = counts.astype(np.float32) / max(1, int(counts.sum()))
    if probs.size <= 1:
        return 0.0
    ent = float(-(probs * np.log2(probs + 1e-12)).sum())
    return float(ent / np.log2(float(probs.size) + 1e-12))


def compute_generation_basin_artifacts(
    model_probe,
    samples,
    probe_df: pd.DataFrame,
    token_basin_cfg,
    default_basin_clusters: int,
    seed: int,
    logger,
) -> GenerationBasinArtifacts:
    if probe_df.empty:
        return _empty_artifacts(n_selected=0)
    if model_probe.dry_run:
        logger.info("Dry-run mode: skipping generation-time basin tracing and returning empty artifacts.")
        return _empty_artifacts(
            n_selected=0,
            splits=[str(split) for split in (token_basin_cfg.splits or ["hallucinatory", "reasoning_hard"])],
            min_generated_tokens=max(1, int(token_basin_cfg.min_generated_tokens)),
            basin_clusters=int(token_basin_cfg.basin_clusters or default_basin_clusters),
            dry_run_skipped=True,
        )

    selected = _select_rows(probe_df=probe_df, cfg=token_basin_cfg, seed=seed, logger=logger)
    if selected.empty:
        return _empty_artifacts(n_selected=0)

    sample_by_id = {str(sample.sample_id): sample for sample in samples}
    selected_samples = [sample_by_id[str(sample_id)] for sample_id in selected["sample_id"].astype(str).tolist() if str(sample_id) in sample_by_id]
    if not selected_samples:
        return _empty_artifacts(n_selected=0)

    trace_rows = model_probe.trace_generated_token_states(selected_samples)
    if not trace_rows:
        return _empty_artifacts(n_selected=0)

    trace_by_id = {str(row["sample_id"]): row for row in trace_rows}
    min_generated_tokens = max(1, int(token_basin_cfg.min_generated_tokens))
    split_order = [str(split) for split in (token_basin_cfg.splits or ["hallucinatory", "reasoning_hard"])]
    basin_clusters = int(token_basin_cfg.basin_clusters or default_basin_clusters)

    feature_rows: list[dict] = []
    split_metric_rows: list[dict] = []
    timeseries_records: list[dict] = []
    n_trace_length_mismatch = 0

    for split_idx, split in enumerate(split_order):
        split_probe = selected[selected["source_split"].astype(str) == split].copy()
        if split_probe.empty:
            continue

        split_entries = []
        for _, probe_row in split_probe.iterrows():
            sid = str(probe_row["sample_id"])
            trace_row = trace_by_id.get(sid)
            if trace_row is None:
                continue
            trace = np.asarray(trace_row.get("final_hidden_trace", np.zeros((0, 0), dtype=np.float32)), dtype=np.float32)
            if trace.ndim != 2 or trace.shape[0] < min_generated_tokens:
                continue
            traced_len = int(trace.shape[0])
            probe_len = int(probe_row.get("generated_tokens_actual", traced_len))
            if traced_len != probe_len:
                n_trace_length_mismatch += 1
            split_entries.append(
                {
                    "sample_id": sid,
                    "source_split": split,
                    "trace": trace,
                    "trace_length": traced_len,
                    "generated_text": str(trace_row.get("generated_text", "")),
                    "generated_token_ids": trace_row.get("generated_token_ids", []),
                    "probe_generated_tokens_actual": probe_len,
                }
            )

        if not split_entries:
            continue

        terminal_vectors = np.stack([entry["trace"][-1] for entry in split_entries], axis=0).astype(np.float32)
        scaler = StandardScaler()
        terminal_scaled = scaler.fit_transform(terminal_vectors).astype(np.float32)
        labels = _cluster_terminal_vectors(terminal_scaled, basin_clusters=basin_clusters, seed=seed + split_idx * 97)
        unique_labels, centroids = _centroids_from_labels(terminal_scaled, labels)
        label_to_pos = {int(label): pos for pos, label in enumerate(unique_labels.tolist())}
        terminal_margins = _boundary_margin(terminal_scaled, labels)
        if np.isnan(terminal_margins).all():
            terminal_margins = _distance_gap(terminal_scaled, centroids)

        cluster_sizes = {int(label): int(np.sum(labels == label)) for label in unique_labels.tolist()}

        split_feature_rows = []
        for entry_idx, entry in enumerate(split_entries):
            trace_scaled = scaler.transform(entry["trace"]).astype(np.float32)
            dists = pairwise_distances(trace_scaled, centroids, metric="euclidean")
            nearest_pos = np.argmin(dists, axis=1)
            assigned_labels = unique_labels[nearest_pos].astype(np.int32)
            n_steps = int(assigned_labels.size)
            terminal_label = int(labels[entry_idx])
            dwell_fraction = float(np.mean(assigned_labels == terminal_label))
            transition_count = int(np.sum(assigned_labels[1:] != assigned_labels[:-1])) if n_steps > 1 else 0
            transition_rate = float(transition_count / max(1, n_steps - 1))
            if n_steps > 1:
                prev = assigned_labels[:-1]
                curr = assigned_labels[1:]
                return_count = int(np.sum((prev != terminal_label) & (curr == terminal_label)))
                escape_count = int(np.sum((prev == terminal_label) & (curr != terminal_label)))
            else:
                return_count = 0
                escape_count = 0
            in_terminal = (assigned_labels == terminal_label).astype(np.int32)
            recurrence_count = int(np.sum((in_terminal == 1) & (np.concatenate(([0], in_terminal[:-1])) == 0)))
            _, counts = np.unique(assigned_labels, return_counts=True)
            peak_label_share = float((counts.max() / max(1, counts.sum()))) if counts.size else np.nan
            step_entropy = _normalized_entropy(assigned_labels)
            final_run_length = 0
            for value in assigned_labels[::-1]:
                if int(value) == terminal_label:
                    final_run_length += 1
                else:
                    break
            first_entry_step = int(np.where(assigned_labels == terminal_label)[0][0] + 1)
            first_commit_step = _first_commit_step(assigned_labels)
            commit_lag_frac = float((first_commit_step - 1) / max(1, n_steps - 1)) if n_steps > 1 else 0.0
            return_rate = float(return_count / max(1, n_steps - 1))
            stability_score = float(dwell_fraction - transition_rate + 0.5 * return_rate - 0.5 * step_entropy)

            step_margin = _distance_gap(trace_scaled, centroids)
            feature_row = {
                "sample_id": entry["sample_id"],
                "source_split": split,
                "gen_basin_terminal_label": terminal_label,
                "gen_basin_boundary_margin": float(terminal_margins[entry_idx]),
                "gen_basin_dwell_fraction": dwell_fraction,
                "gen_basin_transition_count": transition_count,
                "gen_basin_transition_rate": transition_rate,
                "gen_basin_return_count": return_count,
                "gen_basin_escape_count": escape_count,
                "gen_basin_recurrence_count": recurrence_count,
                "gen_basin_peak_label_share": peak_label_share,
                "gen_basin_step_entropy": step_entropy,
                "gen_basin_final_run_length": final_run_length,
                "gen_basin_first_entry_step": first_entry_step,
                "gen_basin_first_commit_step": first_commit_step,
                "gen_basin_commit_lag_frac": commit_lag_frac,
                "gen_basin_stability_score": stability_score,
            }
            split_feature_rows.append(feature_row)
            feature_rows.append(feature_row)
            timeseries_records.append(
                {
                    "sample_id": entry["sample_id"],
                    "source_split": split,
                    "length": n_steps,
                    "terminal_label": terminal_label,
                    "assigned_labels": assigned_labels.astype(np.int32),
                    "step_margin": step_margin.astype(np.float32),
                }
            )

        split_feature_df = pd.DataFrame(split_feature_rows)
        split_metric_rows.append(
            {
                "source_split": split,
                "n_selected": int(len(split_probe)),
                "n_traced": int(len(split_entries)),
                "n_clusters": int(len(unique_labels)),
                "cluster_size_min": int(min(cluster_sizes.values())) if cluster_sizes else 0,
                "cluster_size_max": int(max(cluster_sizes.values())) if cluster_sizes else 0,
                "mean_generated_tokens": float(np.mean([entry["trace_length"] for entry in split_entries])),
                "mean_boundary_margin": float(split_feature_df["gen_basin_boundary_margin"].mean()) if not split_feature_df.empty else np.nan,
                "mean_dwell_fraction": float(split_feature_df["gen_basin_dwell_fraction"].mean()) if not split_feature_df.empty else np.nan,
                "mean_transition_rate": float(split_feature_df["gen_basin_transition_rate"].mean()) if not split_feature_df.empty else np.nan,
                "mean_commit_lag_frac": float(split_feature_df["gen_basin_commit_lag_frac"].mean()) if not split_feature_df.empty else np.nan,
                "mean_stability_score": float(split_feature_df["gen_basin_stability_score"].mean()) if not split_feature_df.empty else np.nan,
            }
        )

    features_df = pd.DataFrame(feature_rows)
    split_metrics_df = pd.DataFrame(split_metric_rows)

    payload: dict[str, np.ndarray] = {}
    if bool(token_basin_cfg.save_timeseries) and timeseries_records:
        max_keep = int(token_basin_cfg.max_timeseries_samples)
        if max_keep > 0 and len(timeseries_records) > max_keep:
            rng = np.random.default_rng(int(seed))
            keep = np.sort(rng.choice(len(timeseries_records), size=max_keep, replace=False))
            kept_records = [timeseries_records[int(idx)] for idx in keep]
        else:
            kept_records = list(timeseries_records)
        max_len = max(int(record["length"]) for record in kept_records)
        labels_arr = np.full((len(kept_records), max_len), -1, dtype=np.int32)
        margin_arr = np.full((len(kept_records), max_len), np.nan, dtype=np.float32)
        lengths = np.zeros(len(kept_records), dtype=np.int32)
        terminal_labels = np.full(len(kept_records), -1, dtype=np.int32)
        for idx, record in enumerate(kept_records):
            length = int(record["length"])
            lengths[idx] = length
            terminal_labels[idx] = int(record["terminal_label"])
            labels_arr[idx, :length] = record["assigned_labels"]
            margin_arr[idx, :length] = record["step_margin"]
        payload = {
            "sample_ids": np.asarray([record["sample_id"] for record in kept_records], dtype=object),
            "source_splits": np.asarray([record["source_split"] for record in kept_records], dtype=object),
            "lengths": lengths,
            "terminal_labels": terminal_labels,
            "assigned_labels": labels_arr,
            "step_margin": margin_arr,
        }

    metadata = {
        "n_selected": int(len(selected)),
        "n_traced": int(len(trace_rows)),
        "n_feature_rows": int(len(features_df)),
        "splits": split_order,
        "min_generated_tokens": min_generated_tokens,
        "basin_clusters": basin_clusters,
        "max_samples_per_split": int(token_basin_cfg.max_samples_per_split),
        "save_timeseries": bool(token_basin_cfg.save_timeseries),
        "trace_length_mismatch_n": int(n_trace_length_mismatch),
    }
    return GenerationBasinArtifacts(
        sample_features=features_df,
        split_metrics=split_metrics_df,
        timeseries_payload=payload,
        metadata=metadata,
    )
