from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.linear_model import Ridge
from sklearn.metrics import pairwise_distances
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

try:
    import hdbscan
except Exception:  # pragma: no cover
    hdbscan = None


@dataclass
class BasinArtifacts:
    sample_features: pd.DataFrame
    layer_metrics: pd.DataFrame
    final_labels: np.ndarray
    layer_assignments: np.ndarray


def _cluster_final_layer(final_vectors: np.ndarray, basin_clusters: int, seed: int, logger) -> np.ndarray:
    if hdbscan is not None:
        min_cluster = max(20, int(0.01 * final_vectors.shape[0]))
        try:
            clusterer = hdbscan.HDBSCAN(min_cluster_size=min_cluster, prediction_data=False)
            labels = clusterer.fit_predict(final_vectors)
            if np.unique(labels[labels >= 0]).size >= 2:
                logger.info("Using HDBSCAN basins with %d clusters.", np.unique(labels[labels >= 0]).size)
                return labels
        except Exception as exc:
            logger.warning("HDBSCAN failed, falling back to KMeans: %s", exc)

    k = max(2, min(basin_clusters, final_vectors.shape[0] // 50 if final_vectors.shape[0] >= 100 else 2))
    clusterer = KMeans(n_clusters=k, random_state=seed, n_init="auto")
    labels = clusterer.fit_predict(final_vectors)
    logger.info("Using KMeans basins with k=%d.", k)
    return labels


def _centroids_from_labels(vectors: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    unique = np.array(sorted([label for label in np.unique(labels) if label >= 0]))
    centroids = []
    for label in unique:
        centroids.append(vectors[labels == label].mean(axis=0))
    return unique, np.vstack(centroids)


def _boundary_margin(final_vectors: np.ndarray, labels: np.ndarray) -> np.ndarray:
    valid = labels >= 0
    margins = np.full(labels.shape[0], np.nan, dtype=np.float32)
    unique = np.unique(labels[valid])
    if unique.size < 2:
        return margins
    clf = LinearSVC(C=0.5, max_iter=5000)
    clf.fit(final_vectors[valid], labels[valid])
    decision = clf.decision_function(final_vectors[valid])
    if decision.ndim == 1:
        margins[valid] = np.abs(decision)
        return margins
    sorted_decision = np.sort(decision, axis=1)
    margins[valid] = sorted_decision[:, -1] - sorted_decision[:, -2]
    return margins


def compute_basin_artifacts(
    hidden: np.ndarray,
    basin_clusters: int,
    seed: int,
    logger,
) -> BasinArtifacts:
    hidden = hidden.astype(np.float32)
    n_samples, n_layers, _ = hidden.shape
    scaler = StandardScaler()
    final_vectors = scaler.fit_transform(hidden[:, -1, :])

    final_labels = _cluster_final_layer(final_vectors, basin_clusters=basin_clusters, seed=seed, logger=logger)
    unique_labels, centroids = _centroids_from_labels(final_vectors, final_labels)
    label_to_pos = {label: pos for pos, label in enumerate(unique_labels)}

    layer_assignments = np.full((n_samples, n_layers), -1, dtype=np.int32)
    layer_assignments[:, -1] = final_labels

    for layer_idx in range(n_layers - 1):
        layer_vectors = StandardScaler().fit_transform(hidden[:, layer_idx, :])
        reg = Ridge(alpha=1.0)
        reg.fit(layer_vectors, final_vectors)
        mapped = reg.predict(layer_vectors)
        dists = pairwise_distances(mapped, centroids, metric="euclidean")
        nearest_pos = np.argmin(dists, axis=1)
        mapped_labels = unique_labels[nearest_pos]
        layer_assignments[:, layer_idx] = mapped_labels

    valid = final_labels >= 0
    slips = (layer_assignments != final_labels[:, None]) & valid[:, None]
    slips[:, -1] = False
    slip_count = slips.sum(axis=1).astype(np.int32)

    first_slip = np.full(n_samples, -1, dtype=np.int32)
    for sample_idx in range(n_samples):
        slip_layers = np.where(slips[sample_idx])[0]
        if slip_layers.size:
            first_slip[sample_idx] = int(slip_layers[0])

    boundary_margin = _boundary_margin(final_vectors, final_labels)

    # Distance from each final point to its own centroid as basin confidence proxy.
    centroid_distance = np.full(n_samples, np.nan, dtype=np.float32)
    dwell_fraction = np.full(n_samples, np.nan, dtype=np.float32)
    transition_count = np.full(n_samples, np.nan, dtype=np.float32)
    return_count = np.full(n_samples, np.nan, dtype=np.float32)
    escape_count = np.full(n_samples, np.nan, dtype=np.float32)
    recurrence_count = np.full(n_samples, np.nan, dtype=np.float32)
    peak_label_share = np.full(n_samples, np.nan, dtype=np.float32)
    layer_entropy = np.full(n_samples, np.nan, dtype=np.float32)
    final_run_length = np.full(n_samples, np.nan, dtype=np.float32)
    stability_score = np.full(n_samples, np.nan, dtype=np.float32)
    for sample_idx in range(n_samples):
        label = final_labels[sample_idx]
        if label < 0:
            continue
        centroid = centroids[label_to_pos[int(label)]]
        centroid_distance[sample_idx] = float(np.linalg.norm(final_vectors[sample_idx] - centroid))

        seq = layer_assignments[sample_idx]
        seq = seq[seq >= 0]
        if seq.size == 0:
            continue
        n = int(seq.size)
        dwell = float(np.mean(seq == label))
        dwell_fraction[sample_idx] = dwell
        transitions = int(np.sum(seq[1:] != seq[:-1])) if n > 1 else 0
        transition_count[sample_idx] = float(transitions)

        if n > 1:
            prev = seq[:-1]
            curr = seq[1:]
            returns = int(np.sum((prev != label) & (curr == label)))
            escapes = int(np.sum((prev == label) & (curr != label)))
        else:
            returns = 0
            escapes = 0
        return_count[sample_idx] = float(returns)
        escape_count[sample_idx] = float(escapes)

        in_label = (seq == label).astype(np.int32)
        starts = int(np.sum((in_label == 1) & (np.concatenate(([0], in_label[:-1])) == 0)))
        recurrence_count[sample_idx] = float(starts)

        vals, counts = np.unique(seq, return_counts=True)
        probs = counts.astype(np.float32) / max(1, int(counts.sum()))
        peak_label_share[sample_idx] = float(probs.max()) if probs.size else np.nan
        if probs.size > 1:
            ent = float(-(probs * np.log2(probs + 1e-12)).sum())
            ent /= float(np.log2(float(probs.size) + 1e-12))
        else:
            ent = 0.0
        layer_entropy[sample_idx] = ent

        run = 0
        for value in seq[::-1]:
            if value == label:
                run += 1
            else:
                break
        final_run_length[sample_idx] = float(run)

        denom_trans = max(1.0, float(n - 1))
        stability_score[sample_idx] = float(
            dwell
            - (transitions / denom_trans)
            + 0.5 * (returns / denom_trans)
            - 0.5 * (ent)
        )

    sample_features = pd.DataFrame(
        {
            "basin_label": final_labels,
            "basin_boundary_margin": boundary_margin,
            "basin_centroid_distance": centroid_distance,
            "basin_slip_count": slip_count,
            "basin_first_slip_layer": first_slip,
            "basin_dwell_fraction": dwell_fraction,
            "basin_transition_count": transition_count,
            "basin_return_count": return_count,
            "basin_escape_count": escape_count,
            "basin_recurrence_count": recurrence_count,
            "basin_peak_label_share": peak_label_share,
            "basin_layer_entropy": layer_entropy,
            "basin_final_run_length": final_run_length,
            "basin_stability_score": stability_score,
        }
    )

    layer_metrics = []
    for layer_idx in range(n_layers):
        if layer_idx == n_layers - 1:
            slip_rate = 0.0
        else:
            denom = max(1, int(valid.sum()))
            slip_rate = float(slips[:, layer_idx].sum() / denom)
        layer_metrics.append({"layer_index": layer_idx, "slip_rate": slip_rate})

    layer_metrics_df = pd.DataFrame(layer_metrics)
    return BasinArtifacts(
        sample_features=sample_features,
        layer_metrics=layer_metrics_df,
        final_labels=final_labels,
        layer_assignments=layer_assignments,
    )
