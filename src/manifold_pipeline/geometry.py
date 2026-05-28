from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors

try:
    import networkx as nx
except Exception:  # pragma: no cover
    nx = None

try:
    from GraphRicciCurvature.OllivierRicci import OllivierRicci
except Exception:  # pragma: no cover
    OllivierRicci = None


@dataclass
class GeometryArtifacts:
    sample_features: pd.DataFrame
    layer_metrics: pd.DataFrame
    layer_embeddings: dict[int, np.ndarray]


def _to_float32(hidden: np.ndarray) -> np.ndarray:
    if hidden.dtype != np.float32:
        return hidden.astype(np.float32)
    return hidden


def _trajectory_features(hidden: np.ndarray) -> pd.DataFrame:
    hidden = _to_float32(hidden)
    steps = hidden[:, 1:, :] - hidden[:, :-1, :]
    step_norms = np.linalg.norm(steps, axis=2)
    total_path = step_norms.sum(axis=1)
    mean_step = step_norms.mean(axis=1)
    max_step = step_norms.max(axis=1)
    final_norm = np.linalg.norm(hidden[:, -1, :], axis=1)

    turning = np.zeros(hidden.shape[0], dtype=np.float32)
    if steps.shape[1] > 1:
        s1 = steps[:, :-1, :]
        s2 = steps[:, 1:, :]
        denom = (np.linalg.norm(s1, axis=2) * np.linalg.norm(s2, axis=2)) + 1e-9
        cos = np.sum(s1 * s2, axis=2) / denom
        turning = (1.0 - np.clip(cos, -1.0, 1.0)).mean(axis=1)

    return pd.DataFrame(
        {
            "traj_total_path": total_path,
            "traj_mean_step": mean_step,
            "traj_max_step": max_step,
            "traj_turning": turning,
            "final_layer_norm": final_norm,
        }
    )


def _local_geometry_features(layer_vectors: np.ndarray, knn_k: int) -> pd.DataFrame:
    layer_vectors = _to_float32(layer_vectors)
    n_samples = layer_vectors.shape[0]
    k = max(2, min(knn_k + 1, n_samples))

    nbrs = NearestNeighbors(n_neighbors=k, metric="euclidean")
    nbrs.fit(layer_vectors)
    distances, _ = nbrs.kneighbors(layer_vectors)

    local_mean_distance = distances[:, 1:].mean(axis=1)
    local_distance_std = distances[:, 1:].std(axis=1)
    density = 1.0 / (local_mean_distance + 1e-9)

    return pd.DataFrame(
        {
            "final_local_mean_distance": local_mean_distance,
            "final_local_distance_std": local_distance_std,
            "final_local_density": density,
        }
    )


def _build_knn_graph(layer_vectors: np.ndarray, knn_k: int):
    if nx is None:
        return None
    n_samples = layer_vectors.shape[0]
    k = max(2, min(knn_k + 1, n_samples))
    nbrs = NearestNeighbors(n_neighbors=k, metric="euclidean")
    nbrs.fit(layer_vectors)
    distances, indices = nbrs.kneighbors(layer_vectors)
    graph = nx.Graph()
    for node_idx in range(n_samples):
        graph.add_node(int(node_idx))
        for neighbor_pos in range(1, k):
            nbr_idx = int(indices[node_idx, neighbor_pos])
            weight = float(distances[node_idx, neighbor_pos])
            graph.add_edge(int(node_idx), nbr_idx, weight=weight)
    return graph


def _estimate_ricci_mean(layer_vectors: np.ndarray, knn_k: int, logger) -> Optional[float]:
    if nx is None or OllivierRicci is None:
        return None
    try:
        graph = _build_knn_graph(layer_vectors, knn_k=knn_k)
        if graph is None or graph.number_of_edges() == 0:
            return None
        ricci = OllivierRicci(graph, alpha=0.5, verbose="ERROR")
        ricci.compute_ricci_curvature()
        edge_vals = []
        for _, _, attrs in ricci.G.edges(data=True):
            if "ricciCurvature" in attrs:
                edge_vals.append(float(attrs["ricciCurvature"]))
        if not edge_vals:
            return None
        return float(np.mean(edge_vals))
    except Exception as exc:
        logger.warning("Ricci curvature estimation failed: %s", exc)
        return None


def _subsample_indices(n: int, cap: int, rng: np.random.Generator) -> np.ndarray:
    if n <= cap:
        return np.arange(n)
    return rng.choice(n, size=cap, replace=False)


def _layer_embedding(layer_vectors: np.ndarray, random_state: int) -> np.ndarray:
    # PCA fallback for speed and stability. If UMAP is installed, it can be swapped later.
    reducer = PCA(n_components=2, random_state=random_state)
    return reducer.fit_transform(layer_vectors)


def compute_geometry_artifacts(
    hidden: np.ndarray,
    probe_df: pd.DataFrame,
    knn_k: int,
    layer_stride: int,
    max_points_for_geometry: int,
    seed: int,
    logger,
) -> GeometryArtifacts:
    hidden = _to_float32(hidden)
    n_samples, n_layers, _ = hidden.shape
    layer_indices = list(range(0, n_layers, max(1, layer_stride)))
    if (n_layers - 1) not in layer_indices:
        layer_indices.append(n_layers - 1)

    rng = np.random.default_rng(seed)
    sample_features = _trajectory_features(hidden)
    sample_features = pd.concat(
        [
            sample_features,
            _local_geometry_features(hidden[:, -1, :], knn_k=knn_k),
        ],
        axis=1,
    )

    split_labels = probe_df["source_split"].astype(str).to_numpy()
    correct_labels = probe_df["is_correct"].fillna(-1).astype(int).to_numpy()

    layer_metrics_rows: list[dict] = []
    layer_embeddings: dict[int, np.ndarray] = {}
    for layer_idx in layer_indices:
        layer_vectors = hidden[:, layer_idx, :]
        idx = _subsample_indices(n_samples, max_points_for_geometry, rng)
        layer_sub = layer_vectors[idx]
        split_sub = split_labels[idx]
        corr_sub = correct_labels[idx]

        mean_norm = float(np.linalg.norm(layer_sub, axis=1).mean())
        pca = PCA(n_components=min(16, layer_sub.shape[1]), random_state=seed)
        pca.fit(layer_sub)
        explained = float(np.sum(pca.explained_variance_ratio_))

        split_sil = np.nan
        if len(np.unique(split_sub)) > 1 and len(layer_sub) > 20:
            try:
                split_sil = float(silhouette_score(layer_sub, split_sub, metric="euclidean"))
            except Exception:
                split_sil = np.nan

        corr_sil = np.nan
        valid_corr = corr_sub >= 0
        if valid_corr.sum() > 20 and len(np.unique(corr_sub[valid_corr])) > 1:
            try:
                corr_sil = float(
                    silhouette_score(layer_sub[valid_corr], corr_sub[valid_corr], metric="euclidean")
                )
            except Exception:
                corr_sil = np.nan

        ricci_mean = None
        if layer_idx in {0, n_layers // 2, n_layers - 1}:
            ricci_cap = min(600, len(layer_sub))
            ricci_idx = _subsample_indices(len(layer_sub), ricci_cap, rng)
            ricci_mean = _estimate_ricci_mean(layer_sub[ricci_idx], knn_k=knn_k, logger=logger)

        layer_metrics_rows.append(
            {
                "layer_index": layer_idx,
                "samples_used": int(len(layer_sub)),
                "mean_norm": mean_norm,
                "pca16_explained": explained,
                "split_silhouette": split_sil,
                "correctness_silhouette": corr_sil,
                "ricci_mean": ricci_mean,
            }
        )

        if layer_idx in {0, n_layers // 2, n_layers - 1}:
            layer_embeddings[layer_idx] = _layer_embedding(layer_sub, random_state=seed)

    layer_metrics = pd.DataFrame(layer_metrics_rows).sort_values("layer_index").reset_index(drop=True)
    return GeometryArtifacts(
        sample_features=sample_features,
        layer_metrics=layer_metrics,
        layer_embeddings=layer_embeddings,
    )
