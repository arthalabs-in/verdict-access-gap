from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats


@dataclass
class InterventionArtifacts:
    results: pd.DataFrame
    summary: dict


def _trigger_pair_available(merged: pd.DataFrame, boundary_col: str, instability_col: str) -> bool:
    if boundary_col not in merged.columns or instability_col not in merged.columns:
        return False
    valid = merged[boundary_col].notna() & merged[instability_col].notna()
    return bool(valid.any())


def _select_trigger_columns(merged: pd.DataFrame, cfg) -> tuple[str | None, str | None]:
    requested = str(getattr(cfg, "trigger_feature_set", "auto") or "auto").strip().lower()
    auto_pairs = [
        ("gen_basin_boundary_margin", "gen_basin_transition_rate"),
        ("tt_decision_end_head_margin_min_abs", "tt_decision_end_layer_sign_disagree_frac"),
        ("basin_boundary_margin", "consensus_step_drift_max"),
    ]
    legacy_pairs = [
        ("tt_decision_end_head_margin_min_abs", "tt_decision_end_layer_sign_disagree_frac"),
        ("basin_boundary_margin", "consensus_step_drift_max"),
    ]
    basin_pairs = [
        ("basin_boundary_margin", "consensus_step_drift_max"),
        ("tt_decision_end_head_margin_min_abs", "tt_decision_end_layer_sign_disagree_frac"),
    ]
    pair_options = {
        "auto": auto_pairs,
        "gen_basin": auto_pairs,
        "token_time": legacy_pairs,
        "legacy": legacy_pairs,
        "basin": basin_pairs,
    }
    candidates = pair_options.get(requested, auto_pairs)
    for boundary_col, instability_col in candidates:
        if _trigger_pair_available(merged, boundary_col=boundary_col, instability_col=instability_col):
            return boundary_col, instability_col
    return None, None


def _build_trigger(merged: pd.DataFrame, cfg) -> pd.Series:
    boundary_col, instability_col = _select_trigger_columns(merged, cfg=cfg)
    if not boundary_col or not instability_col:
        return pd.Series(False, index=merged.index)

    boundary_valid = merged[boundary_col].notna()
    instability_valid = merged[instability_col].notna()
    valid = boundary_valid & instability_valid
    if not bool(valid.any()):
        return pd.Series(False, index=merged.index)

    boundary_q = float(merged.loc[valid, boundary_col].quantile(float(cfg.near_boundary_quantile)))
    instability_q = float(merged.loc[valid, instability_col].quantile(float(cfg.instability_quantile)))
    trigger = (merged[boundary_col] <= boundary_q) & (merged[instability_col] >= instability_q)
    return trigger.fillna(False)


def _rate_with_ci(x: np.ndarray) -> tuple[float, float, float]:
    if x.size == 0:
        return np.nan, np.nan, np.nan
    p = float(np.mean(x))
    n = max(1, len(x))
    se = np.sqrt(max(1e-12, p * (1.0 - p) / n))
    low = float(max(0.0, p - 1.96 * se))
    high = float(min(1.0, p + 1.96 * se))
    return p, low, high


def _summarize_intervention(results: pd.DataFrame) -> dict:
    if results.empty:
        return {
            "mechanism_intervention_available": False,
            "mechanism_intervention_rrr": np.nan,
            "mechanism_intervention_p_value": np.nan,
            "mechanism_intervention_negative_control_ok": False,
            "mechanism_safety_ok": False,
        }

    summary = {
        "mechanism_intervention_available": True,
        "mechanism_intervention_n": int(len(results)),
        "mechanism_intervention_triggered_n": int(results["sample_id"].nunique()),
        "mechanism_intervention_conditions": sorted(results["condition"].dropna().astype(str).unique().tolist()),
    }

    rates = {}
    for condition, grp in results.groupby("condition"):
        fp_rate, fp_low, fp_high = _rate_with_ci(grp["false_pass_after"].astype(int).to_numpy())
        ff_rate, ff_low, ff_high = _rate_with_ci(grp["false_fail_after"].astype(int).to_numpy())
        rates[str(condition)] = {
            "n": int(len(grp)),
            "false_pass_rate": fp_rate,
            "false_pass_ci_low": fp_low,
            "false_pass_ci_high": fp_high,
            "false_fail_rate": ff_rate,
            "false_fail_ci_low": ff_low,
            "false_fail_ci_high": ff_high,
        }
    summary["mechanism_intervention_rates"] = rates

    paired_fp = results.pivot_table(
        index=["sample_id", "assign_seed"],
        columns="condition",
        values="false_pass_after",
        aggfunc="first",
    )
    paired_ff = results.pivot_table(
        index=["sample_id", "assign_seed"],
        columns="condition",
        values="false_fail_after",
        aggfunc="first",
    )

    positive_condition = "steer_escape" if "steer_escape" in paired_fp.columns else "steer_fail"
    summary["mechanism_intervention_positive_condition"] = positive_condition

    if "control" in paired_fp.columns and positive_condition in paired_fp.columns:
        pair = paired_fp[["control", positive_condition]].dropna()
        if pair.empty:
            summary["mechanism_intervention_rrr"] = np.nan
            summary["mechanism_intervention_p_value"] = np.nan
        else:
            ctrl = pair["control"].astype(int).to_numpy()
            sf = pair[positive_condition].astype(int).to_numpy()
            rate_ctrl = float(np.mean(ctrl))
            rate_sf = float(np.mean(sf))
            rrr = np.nan
            if rate_ctrl > 0:
                rrr = float((rate_ctrl - rate_sf) / rate_ctrl)

            improved = int(np.sum((ctrl == 1) & (sf == 0)))
            worsened = int(np.sum((ctrl == 0) & (sf == 1)))
            discordant = improved + worsened
            if discordant > 0:
                try:
                    # Directional paired sign test: improvement means control=1 and steer_fail=0.
                    p_value = float(stats.binomtest(improved, discordant, p=0.5, alternative="greater").pvalue)
                except Exception:
                    p_value = np.nan
            else:
                p_value = 1.0

            summary["mechanism_intervention_rrr"] = rrr
            summary["mechanism_intervention_p_value"] = p_value

        if "control" in paired_ff.columns and positive_condition in paired_ff.columns:
            ff_pair = paired_ff[["control", positive_condition]].dropna()
            if ff_pair.empty:
                summary["mechanism_intervention_false_fail_delta"] = np.nan
            else:
                ff_ctrl = ff_pair["control"].astype(float).to_numpy()
                ff_sf = ff_pair[positive_condition].astype(float).to_numpy()
                summary["mechanism_intervention_false_fail_delta"] = float(np.mean(ff_sf - ff_ctrl))
        else:
            summary["mechanism_intervention_false_fail_delta"] = np.nan
    else:
        summary["mechanism_intervention_rrr"] = np.nan
        summary["mechanism_intervention_p_value"] = np.nan
        summary["mechanism_intervention_false_fail_delta"] = np.nan

    negative_ok = True
    if "control" in rates:
        ctrl_rate = rates["control"]["false_pass_rate"]
        for control_name in ["random", "steer_pass"]:
            if control_name in rates:
                if abs(float(rates[control_name]["false_pass_rate"]) - float(ctrl_rate)) > 0.10:
                    negative_ok = False
                    break
    summary["mechanism_intervention_negative_control_ok"] = bool(negative_ok)

    safety_ok = True
    ff_delta = summary.get("mechanism_intervention_false_fail_delta")
    if ff_delta == ff_delta and float(ff_delta) > 0.03:
        safety_ok = False
    summary["mechanism_safety_ok"] = bool(safety_ok)
    return summary


def run_intervention_protocol(
    model_probe,
    samples,
    merged: pd.DataFrame,
    intervention_cfg,
    seed: int,
    logger,
) -> InterventionArtifacts:
    if merged.empty:
        return InterventionArtifacts(results=pd.DataFrame(), summary={"mechanism_intervention_available": False})

    hall = merged[
        (merged["source_split"].astype(str) == "hallucinatory")
        & merged["answer_index"].isin([0, 1])
        & merged["prediction_index"].isin([0, 1])
    ].copy()
    # Target only baseline predicted-PASS cases; false-pass can only occur there.
    hall = hall[hall["prediction_index"].astype(int) == 0].copy()
    if hall.empty:
        return InterventionArtifacts(results=pd.DataFrame(), summary={"mechanism_intervention_available": False})

    trigger = _build_trigger(hall, cfg=intervention_cfg)
    hall["trigger"] = trigger.values
    triggered = hall[hall["trigger"]].copy()
    if intervention_cfg.max_samples and int(intervention_cfg.max_samples) > 0 and len(triggered) > int(intervention_cfg.max_samples):
        triggered = triggered.sample(n=int(intervention_cfg.max_samples), random_state=int(seed))
    triggered = triggered.sort_values("sample_id").reset_index(drop=True)

    if triggered.empty:
        return InterventionArtifacts(results=pd.DataFrame(), summary={"mechanism_intervention_available": False})

    sample_by_id = {sample.sample_id: sample for sample in samples}
    conditions = [str(c) for c in intervention_cfg.conditions]
    assign_seeds = [int(s) for s in intervention_cfg.assignment_seeds]

    logger.info("Intervention stage: %d triggered hallucinatory predicted-PASS samples.", len(triggered))
    rows = []
    for assign_seed in assign_seeds:
        for idx, base in triggered.iterrows():
            sid = str(base["sample_id"])
            sample = sample_by_id.get(sid)
            if sample is None:
                continue
            answer_idx = int(base["answer_index"])
            pred_before = int(base["prediction_index"])
            for cond_idx, condition in enumerate(conditions):
                out = model_probe.predict_halubench_with_hidden_intervention(
                    prompt=sample.prompt,
                    condition=str(condition),
                    delta=float(intervention_cfg.delta),
                    alpha_max=float(intervention_cfg.alpha_max),
                    random_seed=int(assign_seed) + int(idx) * 97 + int(cond_idx) * 997,
                )
                pred_after = int(out.get("prediction_index", 0))
                rows.append(
                    {
                        "sample_id": sid,
                        "assign_seed": int(assign_seed),
                        "condition": str(condition),
                        "answer_index": answer_idx,
                        "prediction_index_before": pred_before,
                        "prediction_index_after": pred_after,
                        "false_pass_before": int(answer_idx == 1 and pred_before == 0),
                        "false_pass_after": int(answer_idx == 1 and pred_after == 0),
                        "false_fail_before": int(answer_idx == 0 and pred_before == 1),
                        "false_fail_after": int(answer_idx == 0 and pred_after == 1),
                        "margin_before": float(out.get("margin_before", np.nan)),
                        "margin_after": float(out.get("margin_after", np.nan)),
                        "alpha": float(out.get("alpha", np.nan)),
                    }
                )

    results_df = pd.DataFrame(rows)
    summary = _summarize_intervention(results_df)
    logger.info(
        "Intervention summary: available=%s, rrr=%s, p=%s",
        summary.get("mechanism_intervention_available"),
        (
            f"{summary.get('mechanism_intervention_rrr'):.4f}"
            if summary.get("mechanism_intervention_rrr") == summary.get("mechanism_intervention_rrr")
            else "nan"
        ),
        (
            f"{summary.get('mechanism_intervention_p_value'):.4g}"
            if summary.get("mechanism_intervention_p_value") == summary.get("mechanism_intervention_p_value")
            else "nan"
        ),
    )
    return InterventionArtifacts(results=results_df, summary=summary)
