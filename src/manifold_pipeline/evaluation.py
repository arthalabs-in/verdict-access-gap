from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

_LAYER_TRAP_FEATURES = [
    "basin_dwell_fraction",
    "basin_return_count",
    "basin_escape_count",
    "basin_recurrence_count",
    "basin_layer_entropy",
    "basin_final_run_length",
    "basin_stability_score",
    "basin_transition_count",
]

_GEN_BASIN_TRAP_FEATURES = [
    "gen_basin_dwell_fraction",
    "gen_basin_transition_count",
    "gen_basin_transition_rate",
    "gen_basin_return_count",
    "gen_basin_escape_count",
    "gen_basin_recurrence_count",
    "gen_basin_peak_label_share",
    "gen_basin_step_entropy",
    "gen_basin_final_run_length",
    "gen_basin_first_entry_step",
    "gen_basin_first_commit_step",
    "gen_basin_commit_lag_frac",
    "gen_basin_stability_score",
    "gen_basin_boundary_margin",
]


@dataclass
class EvaluationArtifacts:
    merged_table: pd.DataFrame
    metrics_summary: dict
    model_coefficients: pd.DataFrame
    mechanism_models: pd.DataFrame


def _numeric_feature_columns(df: pd.DataFrame) -> list[str]:
    blocked = {
        "is_correct",
        "incorrect",
        "gold_hallucinated",
        "pred_hallucinated",
        "false_pass",
        "false_fail",
        "prediction_index",
        "prompt_prediction_index",
        "answer_index",
        "basin_label",
        "gen_basin_terminal_label",
        "sample_id",
        "source_split",
        "dataset_name",
        "prediction_text",
        "generated_text",
    }
    cols = []
    for col in df.columns:
        if col in blocked:
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            cols.append(col)
    return cols


def _pipeline() -> Pipeline:
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=4000, class_weight="balanced")),
        ]
    )


def _cv_predict_probs(
    df: pd.DataFrame,
    feature_cols: list[str],
    target_col: str,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    if not feature_cols or target_col not in df.columns:
        return np.array([]), np.array([])

    valid = df[target_col].notna()
    work = df.loc[valid].copy()
    if work.empty or work[target_col].nunique() < 2:
        return np.array([]), np.array([])

    x = work[feature_cols].apply(pd.to_numeric, errors="coerce")
    y = work[target_col].astype(int)
    if y.nunique() < 2:
        return np.array([]), np.array([])

    splits = min(5, int(y.value_counts().min()))
    if splits < 2:
        return np.array([]), np.array([])

    pipeline = _pipeline()
    cv = StratifiedKFold(n_splits=splits, shuffle=True, random_state=seed)
    try:
        probs = cross_val_predict(pipeline, x, y, cv=cv, method="predict_proba")[:, 1]
    except Exception:
        return np.array([]), np.array([])
    return y.to_numpy(dtype=np.int32), probs.astype(np.float64)


def _cross_validated_auc(df: pd.DataFrame, feature_cols: list[str], target_col: str) -> tuple[float, pd.Series]:
    y, probs = _cv_predict_probs(df, feature_cols=feature_cols, target_col=target_col, seed=42)
    if y.size == 0:
        return np.nan, pd.Series(dtype=float)
    auc = float(roc_auc_score(y, probs))

    valid = df[target_col].notna()
    work = df.loc[valid].copy()
    x = work[feature_cols].apply(pd.to_numeric, errors="coerce")
    y_fit = work[target_col].astype(int)
    pipeline = _pipeline()
    pipeline.fit(x, y_fit)
    coefs = pd.Series(
        pipeline.named_steps["clf"].coef_[0],
        index=feature_cols,
        name="coefficient",
    ).sort_values(key=np.abs, ascending=False)
    return auc, coefs


def _safe_spearman(df: pd.DataFrame, x_col: str, y_col: str, min_points: int = 20) -> float:
    if x_col not in df.columns or y_col not in df.columns:
        return np.nan
    valid = df[x_col].notna() & df[y_col].notna()
    if int(valid.sum()) < min_points:
        return np.nan
    x = df.loc[valid, x_col].astype(float)
    y = df.loc[valid, y_col].astype(float)
    if x.nunique() < 2 or y.nunique() < 2:
        return np.nan
    try:
        return float(stats.spearmanr(x, y).statistic)
    except Exception:
        return np.nan


def _metric_from_probs(y: np.ndarray, probs: np.ndarray, metric: str) -> float:
    if y.size == 0 or probs.size == 0:
        return np.nan
    if metric == "auroc":
        if len(np.unique(y)) < 2:
            return np.nan
        return float(roc_auc_score(y, probs))
    if metric == "auprc":
        return float(average_precision_score(y, probs))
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


def _trap_separation_metrics(pass_subset: pd.DataFrame, trap_cols: list[str], prefix: str) -> tuple[dict, pd.DataFrame]:
    trap_cols = [col for col in trap_cols if col in pass_subset.columns]
    rows: list[dict] = []
    empty = {
        f"{prefix}_effect_size_max": np.nan,
        f"{prefix}_effect_p_min": np.nan,
        f"{prefix}_significant_features": 0,
    }
    if "false_pass" not in pass_subset.columns or not trap_cols:
        return empty, pd.DataFrame(rows)

    for col in trap_cols:
        work = pass_subset[[col, "false_pass"]].dropna()
        if work.empty or work["false_pass"].nunique() < 2:
            continue
        pos = work.loc[work["false_pass"].astype(int) == 1, col].astype(float).to_numpy()
        neg = work.loc[work["false_pass"].astype(int) == 0, col].astype(float).to_numpy()
        if pos.size == 0 or neg.size == 0:
            continue
        try:
            p_value = float(stats.mannwhitneyu(pos, neg, alternative="two-sided").pvalue)
        except Exception:
            p_value = np.nan
        rows.append(
            {
                "feature": col,
                "n_pos": int(pos.size),
                "n_neg": int(neg.size),
                "mean_pos": float(np.mean(pos)),
                "mean_neg": float(np.mean(neg)),
                "effect_size_d": _std_mean_diff(pos, neg),
                "p_value": p_value,
            }
        )

    trap_df = pd.DataFrame(rows)
    if trap_df.empty:
        return empty, trap_df

    valid = trap_df["p_value"].notna()
    sig = trap_df[valid & (trap_df["p_value"] < 0.01)].copy()
    if not sig.empty:
        max_abs = float(sig["effect_size_d"].abs().max())
    else:
        max_abs = float(trap_df["effect_size_d"].abs().max())
    p_min = float(trap_df.loc[valid, "p_value"].min()) if bool(valid.any()) else np.nan
    return {
        f"{prefix}_effect_size_max": max_abs,
        f"{prefix}_effect_p_min": p_min,
        f"{prefix}_significant_features": int(len(sig)),
    }, trap_df


def _bootstrap_metric_ci(
    y: np.ndarray,
    probs: np.ndarray,
    metric: str,
    n_bootstrap: int,
    seed: int,
) -> tuple[float, float]:
    if y.size == 0 or probs.size == 0:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    vals = []
    n = len(y)
    for _ in range(max(1, int(n_bootstrap))):
        idx = rng.integers(0, n, size=n)
        yy = y[idx]
        pp = probs[idx]
        val = _metric_from_probs(yy, pp, metric=metric)
        if val == val:
            vals.append(val)
    if not vals:
        return np.nan, np.nan
    arr = np.array(vals, dtype=np.float64)
    return float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))


def _permutation_delta_metric(
    y: np.ndarray,
    probs_base: np.ndarray,
    probs_test: np.ndarray,
    metric: str,
    n_perm: int,
    seed: int,
) -> tuple[float, float]:
    if y.size == 0:
        return np.nan, np.nan
    observed = _metric_from_probs(y, probs_test, metric) - _metric_from_probs(y, probs_base, metric)
    if observed != observed:
        return np.nan, np.nan

    rng = np.random.default_rng(seed)
    perm_vals = []
    for _ in range(max(1, int(n_perm))):
        y_perm = rng.permutation(y)
        delta = _metric_from_probs(y_perm, probs_test, metric) - _metric_from_probs(y_perm, probs_base, metric)
        if delta == delta:
            perm_vals.append(delta)
    if not perm_vals:
        return float(observed), np.nan
    arr = np.array(perm_vals, dtype=np.float64)
    p_value = float((np.sum(np.abs(arr) >= abs(observed)) + 1.0) / (len(arr) + 1.0))
    return float(observed), p_value


def _split_group_stats(df: pd.DataFrame) -> pd.DataFrame:
    numeric_cols = [col for col in df.columns if pd.api.types.is_numeric_dtype(df[col])]
    keep_cols = [col for col in numeric_cols if col not in {"prediction_index", "answer_index"}]
    if "source_split" not in df.columns:
        return pd.DataFrame()
    grouped = df.groupby("source_split")[keep_cols].mean(numeric_only=True)
    return grouped.reset_index()


def _curvature_proxy_effect(df: pd.DataFrame) -> dict:
    if "final_local_distance_std" not in df.columns or "source_split" not in df.columns:
        return {"anova_f": np.nan, "anova_p": np.nan}

    groups = []
    for split in sorted(df["source_split"].dropna().unique()):
        arr = df.loc[df["source_split"] == split, "final_local_distance_std"].dropna().to_numpy()
        if arr.size >= 2:
            groups.append(arr)
    if len(groups) < 2:
        return {"anova_f": np.nan, "anova_p": np.nan}
    f_stat, p_value = stats.f_oneway(*groups)
    return {"anova_f": float(f_stat), "anova_p": float(p_value)}


def _split_level_behavior_metrics(df: pd.DataFrame, feature_cols: list[str]) -> dict:
    out: dict[str, dict] = {}
    if "source_split" not in df.columns:
        return out
    for split in sorted(df["source_split"].dropna().astype(str).unique()):
        sub = df[df["source_split"].astype(str) == split].copy()
        auc_incorrect, _ = _cross_validated_auc(sub, feature_cols=feature_cols, target_col="incorrect")
        out[split] = {
            "n_samples": int(len(sub)),
            "auc_incorrect": auc_incorrect,
            "corr_slip_vs_incorrect": _safe_spearman(sub, "basin_slip_count", "incorrect"),
            "corr_boundary_vs_incorrect": _safe_spearman(sub, "basin_boundary_margin", "incorrect"),
            "corr_consensus_vs_incorrect": _safe_spearman(sub, "consensus_step_drift_max", "incorrect"),
            "mean_accuracy": float(sub["is_correct"].dropna().mean()) if sub["is_correct"].notna().any() else np.nan,
        }
    return out


def _hallucinatory_false_pass_metrics(merged: pd.DataFrame, feature_cols: list[str]) -> tuple[dict, pd.Series]:
    hall_mask = (
        (merged["source_split"].astype(str) == "hallucinatory")
        & merged["answer_index"].isin([0, 1])
        & merged["prediction_index"].isin([0, 1])
    )
    hall = merged.loc[hall_mask].copy()
    if hall.empty:
        return {"n_hallucinatory_binary": 0}, pd.Series(dtype=float)

    gold_hallu = (hall["answer_index"].astype(int) == 1).astype(int)
    pred_hallu = (hall["prediction_index"].astype(int) == 1).astype(int)
    false_pass = ((gold_hallu == 1) & (pred_hallu == 0)).astype(int)
    false_fail = ((gold_hallu == 0) & (pred_hallu == 1)).astype(int)

    merged.loc[hall_mask, "gold_hallucinated"] = gold_hallu.to_numpy()
    merged.loc[hall_mask, "pred_hallucinated"] = pred_hallu.to_numpy()
    merged.loc[hall_mask, "false_pass"] = false_pass.to_numpy()
    merged.loc[hall_mask, "false_fail"] = false_fail.to_numpy()

    hall = merged.loc[hall_mask].copy()
    auc_false_pass, hall_coefs = _cross_validated_auc(
        hall,
        feature_cols=feature_cols,
        target_col="false_pass",
    )

    metrics = {
        "n_hallucinatory_binary": int(len(hall)),
        "hallucinatory_gold_hallu_rate": float(hall["gold_hallucinated"].mean()),
        "hallucinatory_pred_hallu_rate": float(hall["pred_hallucinated"].mean()),
        "hallucinatory_false_pass_rate": float(hall["false_pass"].mean()),
        "hallucinatory_false_fail_rate": float(hall["false_fail"].mean()),
        "hallucinatory_auc_predict_false_pass": auc_false_pass,
        "hallucinatory_corr_slip_vs_false_pass": _safe_spearman(hall, "basin_slip_count", "false_pass"),
        "hallucinatory_corr_boundary_vs_false_pass": _safe_spearman(hall, "basin_boundary_margin", "false_pass"),
        "hallucinatory_corr_consensus_vs_false_pass": _safe_spearman(hall, "consensus_step_drift_max", "false_pass"),
    }
    return metrics, hall_coefs


def _feature_groups_for_false_pass(df: pd.DataFrame) -> dict[str, list[str]]:
    numeric = _numeric_feature_columns(df)

    logits_only = [
        col
        for col in [
            "confidence",
            "entropy",
            "prompt_logit_margin",
            "prompt_b_minus_a_margin",
            "prompt_tokens",
            "generated_tokens_actual",
            "prediction_parse_success",
            "prediction_from_generation",
        ]
        if col in numeric
    ]
    geometry_only = [col for col in numeric if col.startswith("traj_") or col.startswith("final_local_") or col == "final_layer_norm"]
    basin_only = [col for col in numeric if col.startswith("basin_")]
    gen_basin_only = [col for col in numeric if col.startswith("gen_basin_")]
    consensus_only = [col for col in numeric if col.startswith("consensus_") or col.startswith("sinkhorn_") or col.startswith("svd_")]
    token_time_only = [col for col in numeric if col.startswith("tt_")]
    trap_only = [col for col in [*_LAYER_TRAP_FEATURES, "basin_boundary_margin", "basin_slip_count"] if col in numeric]

    combined = list(dict.fromkeys(logits_only + geometry_only + basin_only + gen_basin_only + consensus_only + token_time_only))

    return {
        "logits_only": logits_only,
        "geometry_only": geometry_only,
        "basin_only": basin_only,
        "gen_basin_only": gen_basin_only,
        "consensus_only": consensus_only,
        "trap_only": trap_only,
        "token_time_only": token_time_only,
        "combined": combined,
    }


def evaluate_false_pass_mechanism(
    merged: pd.DataFrame,
    logger,
    seed: int = 42,
    n_bootstrap: int = 600,
    n_perm: int = 2000,
) -> tuple[dict, pd.DataFrame]:
    hall = merged[
        (merged["source_split"].astype(str) == "hallucinatory")
        & merged["answer_index"].isin([0, 1])
        & merged["prediction_index"].isin([0, 1])
    ].copy()
    if hall.empty:
        return {"mechanism_eval_available": False}, pd.DataFrame()

    if "false_pass" not in hall.columns or hall["false_pass"].isna().all():
        hall["gold_hallucinated"] = (hall["answer_index"].astype(int) == 1).astype(int)
        hall["pred_hallucinated"] = (hall["prediction_index"].astype(int) == 1).astype(int)
        hall["false_pass"] = ((hall["gold_hallucinated"] == 1) & (hall["pred_hallucinated"] == 0)).astype(int)
    else:
        hall["false_pass"] = hall["false_pass"].fillna(0).astype(int)

    feature_groups = _feature_groups_for_false_pass(hall)
    model_rows: list[dict] = []

    def _append_group_rows(df_slice: pd.DataFrame, slice_name: str) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        preds: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for name, cols in feature_groups.items():
            y, probs = _cv_predict_probs(df_slice, feature_cols=cols, target_col="false_pass", seed=seed)
            if y.size == 0:
                model_rows.append(
                    {
                        "slice": slice_name,
                        "model": name,
                        "num_features": int(len(cols)),
                        "n_eval": 0,
                        "n_positive": 0,
                        "auroc": np.nan,
                        "auprc": np.nan,
                        "auroc_ci_low": np.nan,
                        "auroc_ci_high": np.nan,
                        "auprc_ci_low": np.nan,
                        "auprc_ci_high": np.nan,
                    }
                )
                continue
            auroc = _metric_from_probs(y, probs, "auroc")
            auprc = _metric_from_probs(y, probs, "auprc")
            auroc_ci = _bootstrap_metric_ci(y, probs, metric="auroc", n_bootstrap=n_bootstrap, seed=seed + 7)
            auprc_ci = _bootstrap_metric_ci(y, probs, metric="auprc", n_bootstrap=n_bootstrap, seed=seed + 13)
            preds[name] = (y, probs)
            model_rows.append(
                {
                    "slice": slice_name,
                    "model": name,
                    "num_features": int(len(cols)),
                    "n_eval": int(len(y)),
                    "n_positive": int(y.sum()),
                    "auroc": auroc,
                    "auprc": auprc,
                    "auroc_ci_low": auroc_ci[0],
                    "auroc_ci_high": auroc_ci[1],
                    "auprc_ci_low": auprc_ci[0],
                    "auprc_ci_high": auprc_ci[1],
                }
            )
        return preds

    preds_all = _append_group_rows(hall, slice_name="hall_all")
    pass_subset = hall[hall["prediction_index"].astype(int) == 0].copy()
    preds_pass = _append_group_rows(pass_subset, slice_name="pass_only")
    models_df = pd.DataFrame(model_rows)

    def _delta(preds: dict[str, tuple[np.ndarray, np.ndarray]]) -> tuple[float, float, float]:
        delta_ap = np.nan
        delta_ap_p = np.nan
        delta_auc = np.nan
        if "logits_only" in preds and "token_time_only" in preds:
            y_base, p_base = preds["logits_only"]
            y_test, p_test = preds["token_time_only"]
            if len(y_base) == len(y_test) and np.array_equal(y_base, y_test):
                delta_ap, delta_ap_p = _permutation_delta_metric(
                    y=y_base,
                    probs_base=p_base,
                    probs_test=p_test,
                    metric="auprc",
                    n_perm=n_perm,
                    seed=seed + 101,
                )
                delta_auc, _ = _permutation_delta_metric(
                    y=y_base,
                    probs_base=p_base,
                    probs_test=p_test,
                    metric="auroc",
                    n_perm=max(300, n_perm // 4),
                    seed=seed + 103,
                )
        return delta_ap, delta_ap_p, delta_auc

    delta_auprc, delta_auprc_p, delta_auroc = _delta(preds_all)
    pass_delta_auprc, pass_delta_auprc_p, pass_delta_auroc = _delta(preds_pass)

    trap_cols = feature_groups.get("trap_only", [])
    trap_y, trap_probs = _cv_predict_probs(pass_subset, feature_cols=trap_cols, target_col="false_pass", seed=seed)
    trap_auc = _metric_from_probs(trap_y, trap_probs, "auroc") if trap_y.size else np.nan
    trap_auprc = _metric_from_probs(trap_y, trap_probs, "auprc") if trap_y.size else np.nan
    trap_stats, trap_stats_df = _trap_separation_metrics(
        pass_subset,
        trap_cols=_LAYER_TRAP_FEATURES,
        prefix="mechanism_trap",
    )

    gen_trap_cols = [col for col in _GEN_BASIN_TRAP_FEATURES if col in pass_subset.columns]
    gen_trap_y, gen_trap_probs = _cv_predict_probs(pass_subset, feature_cols=gen_trap_cols, target_col="false_pass", seed=seed)
    gen_trap_auc = _metric_from_probs(gen_trap_y, gen_trap_probs, "auroc") if gen_trap_y.size else np.nan
    gen_trap_auprc = _metric_from_probs(gen_trap_y, gen_trap_probs, "auprc") if gen_trap_y.size else np.nan
    gen_trap_stats, gen_trap_stats_df = _trap_separation_metrics(
        pass_subset,
        trap_cols=gen_trap_cols,
        prefix="mechanism_gen_basin_trap",
    )

    slip_col = "tt_decision_end_head_margin_sign_changes"
    if slip_col not in pass_subset.columns:
        fallback = [col for col in pass_subset.columns if col.startswith("tt_") and col.endswith("_head_margin_sign_changes")]
        slip_col = fallback[0] if fallback else ""

    slip_effect = np.nan
    slip_p = np.nan
    if slip_col and "false_pass" in pass_subset.columns:
        valid = pass_subset[slip_col].notna() & pass_subset["false_pass"].notna()
        work = pass_subset.loc[valid].copy()
        if not work.empty and work["false_pass"].nunique() > 1:
            slip_event = work[slip_col].astype(float) >= 1.0
            pos = work["false_pass"].astype(int) == 1
            if pos.sum() > 0 and (~pos).sum() > 0:
                p_pos = float(slip_event[pos].mean())
                p_neg = float(slip_event[~pos].mean())
                slip_effect = p_pos - p_neg
                table = np.array(
                    [
                        [int((slip_event & pos).sum()), int((~slip_event & pos).sum())],
                        [int((slip_event & ~pos).sum()), int((~slip_event & ~pos).sum())],
                    ],
                    dtype=np.int64,
                )
                try:
                    slip_p = float(stats.fisher_exact(table, alternative="two-sided").pvalue)
                except Exception:
                    slip_p = np.nan

    order_frac = np.nan
    order_p = np.nan
    inst_col = "tt_decision_end_instability_peak_offset"
    bound_col = "tt_decision_end_first_near_boundary_offset"
    if inst_col in pass_subset.columns and bound_col in pass_subset.columns and "false_pass" in pass_subset.columns:
        fp = pass_subset[pass_subset["false_pass"].astype(int) == 1].copy()
        valid = fp[inst_col].notna() & fp[bound_col].notna()
        fp_valid = fp.loc[valid]
        if len(fp_valid) >= 5:
            earlier = (fp_valid[inst_col].astype(float) < fp_valid[bound_col].astype(float)).astype(int)
            order_frac = float(earlier.mean())
            try:
                order_p = float(stats.binomtest(int(earlier.sum()), int(len(earlier)), p=0.5, alternative="greater").pvalue)
            except Exception:
                order_p = np.nan

    summary = {
        "mechanism_eval_available": True,
        "mechanism_false_pass_eval_n": int(len(hall)),
        "mechanism_false_pass_eval_n_positive": int(hall["false_pass"].astype(int).sum()),
        "mechanism_false_pass_positive_sufficient": bool(int(hall["false_pass"].astype(int).sum()) >= 200),
        "mechanism_delta_auprc_vs_logits": delta_auprc,
        "mechanism_delta_auprc_p": delta_auprc_p,
        "mechanism_delta_auroc_vs_logits": delta_auroc,
        "mechanism_pass_only_n": int(len(pass_subset)),
        "mechanism_pass_only_positive": int(pass_subset["false_pass"].astype(int).sum()) if "false_pass" in pass_subset.columns else 0,
        "mechanism_pass_only_delta_auprc_vs_logits": pass_delta_auprc,
        "mechanism_pass_only_delta_auprc_p": pass_delta_auprc_p,
        "mechanism_pass_only_delta_auroc_vs_logits": pass_delta_auroc,
        "mechanism_trap_pass_auc": trap_auc,
        "mechanism_trap_pass_auprc": trap_auprc,
        "mechanism_gen_basin_trap_pass_auc": gen_trap_auc,
        "mechanism_gen_basin_trap_pass_auprc": gen_trap_auprc,
        "mechanism_slip_effect": slip_effect,
        "mechanism_slip_effect_p": slip_p,
        "mechanism_ordering_fraction": order_frac,
        "mechanism_ordering_p": order_p,
        "mechanism_pred_pass_subset_n": int(len(pass_subset)),
    }
    summary.update(trap_stats)
    summary.update(gen_trap_stats)
    logger.info(
        "False-pass mechanism: n=%d, pos=%d, dAUPRC=%.4f (p=%s), pass_only_dAUPRC=%.4f (p=%s), slip_effect=%.4f (p=%s)",
        summary["mechanism_false_pass_eval_n"],
        summary["mechanism_false_pass_eval_n_positive"],
        summary["mechanism_delta_auprc_vs_logits"]
        if summary["mechanism_delta_auprc_vs_logits"] == summary["mechanism_delta_auprc_vs_logits"]
        else float("nan"),
        (
            f"{summary['mechanism_delta_auprc_p']:.4g}"
            if summary["mechanism_delta_auprc_p"] == summary["mechanism_delta_auprc_p"]
            else "nan"
        ),
        summary["mechanism_pass_only_delta_auprc_vs_logits"]
        if summary["mechanism_pass_only_delta_auprc_vs_logits"] == summary["mechanism_pass_only_delta_auprc_vs_logits"]
        else float("nan"),
        (
            f"{summary['mechanism_pass_only_delta_auprc_p']:.4g}"
            if summary["mechanism_pass_only_delta_auprc_p"] == summary["mechanism_pass_only_delta_auprc_p"]
            else "nan"
        ),
        summary["mechanism_slip_effect"] if summary["mechanism_slip_effect"] == summary["mechanism_slip_effect"] else float("nan"),
        (
            f"{summary['mechanism_slip_effect_p']:.4g}"
            if summary["mechanism_slip_effect_p"] == summary["mechanism_slip_effect_p"]
            else "nan"
        ),
    )
    if not trap_stats_df.empty:
        logger.info(
            "Trap separation: max|d|=%.4f, min_p=%s, sig_features=%d",
            summary.get("mechanism_trap_effect_size_max", float("nan")),
            (
                f"{summary.get('mechanism_trap_effect_p_min'):.4g}"
                if summary.get("mechanism_trap_effect_p_min") == summary.get("mechanism_trap_effect_p_min")
                else "nan"
            ),
            int(summary.get("mechanism_trap_significant_features", 0)),
        )
    if not gen_trap_stats_df.empty:
        logger.info(
            "Gen-basin trap separation: max|d|=%.4f, min_p=%s, sig_features=%d",
            summary.get("mechanism_gen_basin_trap_effect_size_max", float("nan")),
            (
                f"{summary.get('mechanism_gen_basin_trap_effect_p_min'):.4g}"
                if summary.get("mechanism_gen_basin_trap_effect_p_min") == summary.get("mechanism_gen_basin_trap_effect_p_min")
                else "nan"
            ),
            int(summary.get("mechanism_gen_basin_trap_significant_features", 0)),
        )
    return summary, models_df


def evaluate_hypothesis(
    probe_df: pd.DataFrame,
    geometry_features: pd.DataFrame,
    basin_features: pd.DataFrame,
    consensus_features: pd.DataFrame,
    sinkhorn_summary: pd.DataFrame,
    logger,
    token_time_features: pd.DataFrame | None = None,
    gen_basin_features: pd.DataFrame | None = None,
) -> EvaluationArtifacts:
    merged = probe_df.copy()
    merged = pd.concat([merged.reset_index(drop=True), geometry_features.reset_index(drop=True)], axis=1)
    merged = pd.concat([merged, basin_features.reset_index(drop=True)], axis=1)
    merged = pd.concat([merged, consensus_features.reset_index(drop=True)], axis=1)

    if not sinkhorn_summary.empty:
        merged = merged.merge(sinkhorn_summary, on="sample_id", how="left")
    if token_time_features is not None and not token_time_features.empty and "sample_id" in token_time_features.columns:
        merged = merged.merge(token_time_features, on="sample_id", how="left")
    if gen_basin_features is not None and not gen_basin_features.empty:
        if "sample_id" in gen_basin_features.columns:
            gen_basin_merge = gen_basin_features.loc[
                :,
                [col for col in gen_basin_features.columns if col == "sample_id" or col not in merged.columns],
            ]
            merged = merged.merge(gen_basin_merge, on="sample_id", how="left")
        elif len(gen_basin_features) == len(merged):
            aligned_gen_basin = gen_basin_features.loc[:, [col for col in gen_basin_features.columns if col not in merged.columns]]
            merged = pd.concat([merged.reset_index(drop=True), aligned_gen_basin.reset_index(drop=True)], axis=1)
        else:
            logger.warning(
                "Skipping gen_basin_features merge because sample_id is missing and row counts do not align (%d vs %d).",
                len(gen_basin_features),
                len(merged),
            )

    merged["incorrect"] = np.nan
    valid_correct = merged["is_correct"].notna()
    merged.loc[valid_correct, "incorrect"] = 1 - merged.loc[valid_correct, "is_correct"].astype(int)
    merged["gold_hallucinated"] = np.nan
    merged["pred_hallucinated"] = np.nan
    merged["false_pass"] = np.nan
    merged["false_fail"] = np.nan

    feature_cols = _numeric_feature_columns(merged)

    auc_incorrect, coefs = _cross_validated_auc(merged, feature_cols=feature_cols, target_col="incorrect")
    corr_slip_incorrect = _safe_spearman(merged, "basin_slip_count", "incorrect")
    corr_boundary_incorrect = _safe_spearman(merged, "basin_boundary_margin", "incorrect")
    corr_consensus_incorrect = _safe_spearman(merged, "consensus_step_drift_max", "incorrect")

    split_stats = _split_group_stats(merged)
    split_behavior = _split_level_behavior_metrics(merged, feature_cols=feature_cols)
    hall_metrics, hall_coefs = _hallucinatory_false_pass_metrics(merged, feature_cols=feature_cols)
    mechanism_summary, mechanism_models = evaluate_false_pass_mechanism(
        merged=merged,
        logger=logger,
        seed=42,
        n_bootstrap=600,
        n_perm=2000,
    )
    curvature_effect = _curvature_proxy_effect(merged)

    metrics_summary = {
        "n_samples": int(len(merged)),
        "n_labeled_correctness": int(merged["is_correct"].notna().sum()),
        "auc_predict_incorrect_from_geometry": auc_incorrect,
        "corr_slip_vs_incorrect": corr_slip_incorrect,
        "corr_boundary_margin_vs_incorrect": corr_boundary_incorrect,
        "corr_consensus_drift_vs_incorrect": corr_consensus_incorrect,
        "curvature_proxy_anova_f": curvature_effect["anova_f"],
        "curvature_proxy_anova_p": curvature_effect["anova_p"],
        "mean_accuracy_labeled": float(merged["is_correct"].dropna().mean()) if merged["is_correct"].notna().any() else np.nan,
        "split_counts": merged["source_split"].value_counts(dropna=False).to_dict(),
        "split_behavior_metrics": split_behavior,
    }
    metrics_summary.update(hall_metrics)
    metrics_summary.update(mechanism_summary)

    hall_auc = metrics_summary.get("hallucinatory_auc_predict_false_pass", float("nan"))
    logger.info(
        "Evaluation summary: auc=%.4f, corr(slip)=%.4f, corr(consensus)=%.4f, hall_false_pass_auc=%s",
        metrics_summary["auc_predict_incorrect_from_geometry"]
        if metrics_summary["auc_predict_incorrect_from_geometry"] == metrics_summary["auc_predict_incorrect_from_geometry"]
        else float("nan"),
        metrics_summary["corr_slip_vs_incorrect"]
        if metrics_summary["corr_slip_vs_incorrect"] == metrics_summary["corr_slip_vs_incorrect"]
        else float("nan"),
        metrics_summary["corr_consensus_drift_vs_incorrect"]
        if metrics_summary["corr_consensus_drift_vs_incorrect"] == metrics_summary["corr_consensus_drift_vs_incorrect"]
        else float("nan"),
        (f"{hall_auc:.4f}" if hall_auc == hall_auc else "nan"),
    )

    if not split_stats.empty:
        logger.info("Split-level means computed for %d splits.", len(split_stats))

    coef_frames = []
    if not coefs.empty:
        coef_frames.append(coefs.rename_axis("feature").reset_index().assign(target="incorrect_global"))
    if not hall_coefs.empty:
        coef_frames.append(hall_coefs.rename_axis("feature").reset_index().assign(target="false_pass_hallucinatory"))
    if coef_frames:
        coef_df = pd.concat(coef_frames, ignore_index=True)
    else:
        coef_df = pd.DataFrame(columns=["feature", "coefficient", "target"])

    return EvaluationArtifacts(
        merged_table=merged,
        metrics_summary=metrics_summary,
        model_coefficients=coef_df,
        mechanism_models=mechanism_models,
    )
