from __future__ import annotations

import math


def _is_number(value) -> bool:
    return value is not None and not (isinstance(value, float) and math.isnan(value))


def generate_verdict(metrics: dict) -> dict:
    reasons = []
    n_false_pass_eval = metrics.get("mechanism_false_pass_eval_n")
    n_false_pass_pos = metrics.get("mechanism_false_pass_eval_n_positive")
    no_positive_target = (
        _is_number(n_false_pass_eval)
        and _is_number(n_false_pass_pos)
        and int(n_false_pass_eval) > 0
        and int(n_false_pass_pos) == 0
    )
    positive_sufficient = bool(metrics.get("mechanism_false_pass_positive_sufficient", False))

    delta_auprc = metrics.get("mechanism_delta_auprc_vs_logits")
    delta_auprc_p = metrics.get("mechanism_delta_auprc_p")
    trap_auc = metrics.get("mechanism_trap_pass_auc")
    trap_effect = metrics.get("mechanism_trap_effect_size_max")
    trap_p = metrics.get("mechanism_trap_effect_p_min")
    trap_sig = metrics.get("mechanism_trap_significant_features")
    rrr = metrics.get("mechanism_intervention_rrr")
    rrr_p = metrics.get("mechanism_intervention_p_value")
    neg_control_ok = bool(metrics.get("mechanism_intervention_negative_control_ok", False))
    safety_ok = bool(metrics.get("mechanism_safety_ok", False))
    intervention_available = bool(metrics.get("mechanism_intervention_available", False))

    precursor_pass = (
        _is_number(delta_auprc)
        and _is_number(delta_auprc_p)
        and float(delta_auprc) >= 0.05
        and float(delta_auprc_p) < 0.01
    )
    trap_pass = (
        _is_number(trap_effect)
        and _is_number(trap_p)
        and _is_number(trap_auc)
        and float(trap_effect) >= 0.35
        and float(trap_p) < 0.01
        and float(trap_auc) >= 0.60
        and int(trap_sig or 0) >= 1
    )
    intervention_pass = (
        intervention_available
        and _is_number(rrr)
        and _is_number(rrr_p)
        and float(rrr) >= 0.25
        and float(rrr_p) < 0.05
        and neg_control_ok
    )

    if no_positive_target:
        reasons.append(
            "False-pass target unavailable in this run "
            "(hallucinatory positives = 0). Treating as incomplete evidence."
        )
    elif not positive_sufficient:
        reasons.append(
            "False-pass positives below minimum threshold for robust mechanistic testing "
            f"(n_pos={int(n_false_pass_pos) if _is_number(n_false_pass_pos) else 'nan'}; required>=200)."
        )

    if _is_number(delta_auprc):
        delta_p_str = f"{float(delta_auprc_p):.4g}" if _is_number(delta_auprc_p) else "nan"
        reasons.append(
            f"Token-time uplift vs logits: dAUPRC={float(delta_auprc):.3f}, "
            f"p={delta_p_str}"
        )
    else:
        reasons.append("Token-time uplift unavailable.")

    if _is_number(trap_effect):
        trap_p_str = f"{float(trap_p):.4g}" if _is_number(trap_p) else "nan"
        trap_auc_str = f"{float(trap_auc):.3f}" if _is_number(trap_auc) else "nan"
        reasons.append(
            f"Trap separation (PASS-only): max|d|={float(trap_effect):.3f}, "
            f"p_min={trap_p_str}, trap_auc={trap_auc_str}, sig_features={int(trap_sig or 0)}"
        )
    else:
        reasons.append("Trap-separation metrics unavailable.")

    if intervention_available:
        if _is_number(rrr):
            rrr_p_str = f"{float(rrr_p):.4g}" if _is_number(rrr_p) else "nan"
            reasons.append(
                f"Intervention RRR(false-pass): {float(rrr):.3f}, "
                f"p={rrr_p_str}, "
                f"negative_controls_ok={neg_control_ok}, safety_ok={safety_ok}"
            )
        else:
            reasons.append("Intervention ran but RRR metric unavailable.")
    else:
        reasons.append("Intervention stage unavailable.")

    if no_positive_target or not positive_sufficient:
        status = "mixed_or_incomplete"
    elif trap_pass and intervention_pass and safety_ok:
        status = "supports_hypothesis"
    else:
        hard_fail = (not trap_pass) or (not intervention_pass) or (not safety_ok)
        if hard_fail:
            status = "disconfirms_hypothesis"
        else:
            status = "mixed_or_incomplete"

    score = int(precursor_pass) + int(trap_pass) + int(intervention_pass) + int(bool(safety_ok))
    return {
        "status": status,
        "score": score,
        "criteria_notes": reasons,
        "raw_metrics": metrics,
    }
