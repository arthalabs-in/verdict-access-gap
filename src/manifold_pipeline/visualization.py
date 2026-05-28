from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

try:
    import seaborn as sns
except Exception:  # pragma: no cover
    sns = None


def _safe_save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_manifold_projection(hidden: np.ndarray, probe_df: pd.DataFrame, figures_dir: str) -> None:
    layer_vectors = hidden[:, -1, :].astype(np.float32)
    cap = min(len(layer_vectors), 5000)
    idx = np.random.default_rng(42).choice(len(layer_vectors), size=cap, replace=False) if len(layer_vectors) > cap else np.arange(len(layer_vectors))
    vectors = layer_vectors[idx]
    labels = probe_df.iloc[idx]["source_split"].astype(str).to_numpy()

    embed = PCA(n_components=2, random_state=42).fit_transform(vectors)
    fig, ax = plt.subplots(figsize=(8, 6))
    if sns is not None:
        sns.scatterplot(
            x=embed[:, 0],
            y=embed[:, 1],
            hue=labels,
            s=18,
            alpha=0.75,
            linewidth=0.0,
            ax=ax,
        )
    else:
        unique_labels = sorted(set(labels.tolist()))
        for label in unique_labels:
            mask = labels == label
            ax.scatter(embed[mask, 0], embed[mask, 1], s=12, alpha=0.7, label=label)
    ax.set_title("Final Layer Projection (PCA)")
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.legend(loc="best", frameon=False)
    _safe_save(fig, Path(figures_dir) / "final_layer_projection.png")


def plot_curvature_proxy_distributions(merged: pd.DataFrame, figures_dir: str) -> None:
    if "final_local_distance_std" not in merged.columns:
        return
    fig, ax = plt.subplots(figsize=(8, 5))
    if sns is not None:
        sns.violinplot(
            data=merged,
            x="source_split",
            y="final_local_distance_std",
            inner="quartile",
            cut=0,
            ax=ax,
        )
    else:
        split_order = sorted(merged["source_split"].dropna().astype(str).unique())
        box_data = [
            merged.loc[merged["source_split"] == split, "final_local_distance_std"].dropna().to_numpy()
            for split in split_order
        ]
        ax.boxplot(box_data, labels=split_order)
    ax.set_title("Curvature Proxy by Query Type")
    ax.set_xlabel("Split")
    ax.set_ylabel("Local Distance Std (proxy)")
    _safe_save(fig, Path(figures_dir) / "curvature_proxy_by_split.png")


def plot_basin_slip_by_split(merged: pd.DataFrame, figures_dir: str) -> None:
    if "basin_slip_count" not in merged.columns:
        return
    fig, ax = plt.subplots(figsize=(8, 5))
    if sns is not None:
        sns.boxplot(data=merged, x="source_split", y="basin_slip_count", ax=ax)
    else:
        split_order = sorted(merged["source_split"].dropna().astype(str).unique())
        box_data = [
            merged.loc[merged["source_split"] == split, "basin_slip_count"].dropna().to_numpy()
            for split in split_order
        ]
        ax.boxplot(box_data, labels=split_order)
    ax.set_title("Basin Slip Count by Split")
    ax.set_xlabel("Split")
    ax.set_ylabel("Slip Count")
    _safe_save(fig, Path(figures_dir) / "basin_slip_by_split.png")


def plot_consensus_heatmap(consensus_layer_metrics: pd.DataFrame, basin_layer_metrics: pd.DataFrame, figures_dir: str) -> None:
    merged = consensus_layer_metrics.merge(basin_layer_metrics, on="layer_index", how="left")
    if merged.empty:
        return
    values = merged[["consensus_cos_mean", "consensus_cos_std", "slip_rate"]].T.to_numpy()
    fig, ax = plt.subplots(figsize=(10, 3))
    if sns is not None:
        sns.heatmap(values, cmap="magma", cbar=True, ax=ax)
        ax.set_yticklabels(["consensus_cos_mean", "consensus_cos_std", "slip_rate"], rotation=0)
    else:
        im = ax.imshow(values, aspect="auto", cmap="magma")
        fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
        ax.set_yticks(np.arange(3))
        ax.set_yticklabels(["consensus_cos_mean", "consensus_cos_std", "slip_rate"])
    ax.set_xlabel("Layer")
    ax.set_title("Layer Consensus and Slip Dynamics")
    _safe_save(fig, Path(figures_dir) / "consensus_slip_heatmap.png")


def plot_consensus_vs_error(merged: pd.DataFrame, figures_dir: str) -> None:
    if "is_correct" not in merged.columns or "consensus_step_drift_max" not in merged.columns:
        return
    work = merged[merged["is_correct"].notna()].copy()
    if work.empty:
        return
    work["correctness"] = work["is_correct"].astype(int).map({1: "Correct", 0: "Incorrect"})
    fig, ax = plt.subplots(figsize=(7, 5))
    if sns is not None:
        sns.kdeplot(
            data=work,
            x="consensus_step_drift_max",
            hue="correctness",
            fill=True,
            common_norm=False,
            alpha=0.35,
            ax=ax,
        )
    else:
        for label, grp in work.groupby("correctness"):
            ax.hist(
                grp["consensus_step_drift_max"].to_numpy(),
                bins=35,
                alpha=0.45,
                density=True,
                label=label,
            )
        ax.legend(frameon=False)
    ax.set_title("Consensus Drift vs Correctness")
    ax.set_xlabel("Max Layer-to-Layer Drift")
    _safe_save(fig, Path(figures_dir) / "consensus_drift_vs_correctness.png")


def plot_pre_error_dynamics_false_pass(
    merged: pd.DataFrame,
    timeseries_npz_path: str | Path,
    figures_dir: str,
) -> None:
    npz_path = Path(timeseries_npz_path)
    if not npz_path.exists() or merged.empty or "sample_id" not in merged.columns:
        return
    try:
        data = np.load(npz_path, allow_pickle=True)
    except Exception:
        return
    if "sample_ids" not in data or "offsets" not in data:
        return
    if "decision_end_margins" not in data:
        return

    sample_ids = data["sample_ids"]
    offsets = data["offsets"].astype(np.float32)
    margins = data["decision_end_margins"].astype(np.float32)
    if margins.ndim != 2 or len(sample_ids) != margins.shape[0]:
        return

    idx = pd.Index(merged["sample_id"].astype(str))
    fp_mask = []
    for sid in sample_ids:
        sid_str = str(sid)
        if sid_str not in idx:
            fp_mask.append(False)
            continue
        row = merged.loc[idx == sid_str].iloc[0]
        ans = row.get("answer_index", np.nan)
        pred = row.get("prediction_index", np.nan)
        fp_mask.append(bool(ans == 1 and pred == 0))
    fp_mask = np.array(fp_mask, dtype=bool)
    no_mask = ~fp_mask
    if int(fp_mask.sum()) < 2 or int(no_mask.sum()) < 2:
        return

    def _mean_and_ci(arr2d: np.ndarray):
        mu = np.nanmean(arr2d, axis=0)
        sd = np.nanstd(arr2d, axis=0)
        n = np.maximum(1, np.sum(~np.isnan(arr2d), axis=0))
        se = sd / np.sqrt(n)
        lo = mu - 1.96 * se
        hi = mu + 1.96 * se
        return mu, lo, hi

    fp_abs = np.abs(margins[fp_mask])
    no_abs = np.abs(margins[no_mask])
    fp_mu, fp_lo, fp_hi = _mean_and_ci(fp_abs)
    no_mu, no_lo, no_hi = _mean_and_ci(no_abs)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(offsets, no_mu, label="No False-Pass", color="#4c78a8")
    ax.fill_between(offsets, no_lo, no_hi, color="#4c78a8", alpha=0.2)
    ax.plot(offsets, fp_mu, label="False-Pass", color="#e15759")
    ax.fill_between(offsets, fp_lo, fp_hi, color="#e15759", alpha=0.2)
    ax.set_title("Pre-Error Dynamics (|Head Margin|) on Hallucinatory Samples")
    ax.set_xlabel("Token Offset to Decision Anchor")
    ax.set_ylabel("|PASS vs FAIL Margin|")
    ax.legend(frameon=False)
    _safe_save(fig, Path(figures_dir) / "pre_error_dynamics_false_pass.png")


def plot_intervention_effect(intervention_results: pd.DataFrame, figures_dir: str) -> None:
    if intervention_results is None or intervention_results.empty:
        return
    if "condition" not in intervention_results.columns or "false_pass_after" not in intervention_results.columns:
        return

    rows = []
    for condition, grp in intervention_results.groupby("condition"):
        arr = grp["false_pass_after"].astype(float).to_numpy()
        n = max(1, len(arr))
        p = float(np.mean(arr))
        se = float(np.sqrt(max(1e-12, p * (1.0 - p) / n)))
        rows.append(
            {
                "condition": str(condition),
                "rate": p,
                "ci_low": max(0.0, p - 1.96 * se),
                "ci_high": min(1.0, p + 1.96 * se),
                "n": int(len(arr)),
            }
        )
    plot_df = pd.DataFrame(rows)
    if plot_df.empty:
        return
    plot_df = plot_df.sort_values("condition").reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(plot_df), dtype=np.float32)
    y = plot_df["rate"].to_numpy(dtype=np.float32)
    yerr = np.vstack([y - plot_df["ci_low"].to_numpy(dtype=np.float32), plot_df["ci_high"].to_numpy(dtype=np.float32) - y])
    ax.bar(x, y, color=["#4c78a8", "#59a14f", "#f28e2b", "#e15759"][: len(plot_df)])
    ax.errorbar(x, y, yerr=yerr, fmt="none", ecolor="black", capsize=4, linewidth=1)
    for i, row in plot_df.iterrows():
        ax.text(i, float(row["rate"]) + 0.01, f"n={int(row['n'])}", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(plot_df["condition"].tolist())
    ax.set_ylim(0.0, min(1.0, max(0.1, float(plot_df["ci_high"].max()) + 0.08)))
    ax.set_ylabel("False-Pass Rate After Intervention")
    ax.set_title("Intervention Effect on Hallucinatory False-Pass")
    _safe_save(fig, Path(figures_dir) / "intervention_effect_false_pass.png")


def render_all_figures(
    hidden: np.ndarray,
    merged: pd.DataFrame,
    consensus_layer_metrics: pd.DataFrame,
    basin_layer_metrics: pd.DataFrame,
    figures_dir: str,
    logger,
) -> None:
    Path(figures_dir).mkdir(parents=True, exist_ok=True)
    if sns is not None:
        sns.set_theme(style="whitegrid", context="notebook")
    else:
        plt.style.use("ggplot")
    plot_manifold_projection(hidden, merged, figures_dir)
    plot_curvature_proxy_distributions(merged, figures_dir)
    plot_basin_slip_by_split(merged, figures_dir)
    plot_consensus_heatmap(consensus_layer_metrics, basin_layer_metrics, figures_dir)
    plot_consensus_vs_error(merged, figures_dir)
    logger.info("Saved figures to %s", figures_dir)
