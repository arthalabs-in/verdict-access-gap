from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except Exception:  # pragma: no cover
    torch = None
    nn = None
    F = None

from .evidence_readout import _write_json
from .model_probe import ModelProbe
from .pglac import (
    ActivationBundle,
    _build_gate_model,
    _build_halubench_matched_pool,
    _cap_pairs_per_split,
    _capture_bundle,
    _entropy_from_logits,
    _policy_metrics,
    _prepare_gate_scores,
)


TARGET_PRECISION = 0.80
DEFAULT_THRESHOLD_FALLBACK_QUANTILE = 0.90
INJECTION_CANDIDATES = (19, 18, 20)


@dataclass
class ICASArtifacts:
    summary: dict[str, Any]
    comparison: pd.DataFrame
    per_input: pd.DataFrame
    train_history: pd.DataFrame


class SteeringMLP(nn.Module):
    def __init__(self, d_model: int, d_hidden: int = 256, dropout: float = 0.1):
        super().__init__()
        self.fc1 = nn.Linear(int(d_model), int(d_hidden))
        self.act = nn.GELU()
        self.drop = nn.Dropout(float(dropout))
        self.fc2 = nn.Linear(int(d_hidden), int(d_model))
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, h_17: torch.Tensor) -> torch.Tensor:
        x = self.fc1(h_17)
        x = self.act(x)
        x = self.drop(x)
        return self.fc2(x)


def _safe_float(value: Any, default: float = float("nan")) -> float:
    try:
        return float(value)
    except Exception:
        return float(default)


def _build_gate_bundle_with_fallback(discovery_bundle: ActivationBundle, calibration_bundle: ActivationBundle) -> tuple[dict[str, Any], float, pd.DataFrame]:
    gate_bundle, threshold, sweep = _build_gate_model(discovery_bundle, calibration_bundle)
    if np.isnan(float(threshold)):
        scores = sweep["threshold"].astype(float).to_numpy() if not sweep.empty else np.asarray([], dtype=float)
        if scores.size:
            threshold = float(np.quantile(scores, DEFAULT_THRESHOLD_FALLBACK_QUANTILE))
        else:
            cal_probs = _prepare_gate_scores(calibration_bundle.frame, calibration_bundle, gate_bundle, 0.5)["detector_score"].astype(float).to_numpy()
            threshold = float(np.quantile(cal_probs, DEFAULT_THRESHOLD_FALLBACK_QUANTILE)) if cal_probs.size else 0.5
    return gate_bundle, float(threshold), sweep


def _margin_and_probs_from_frame(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    margin = frame["baseline_margin"].astype(np.float32).to_numpy()
    logits = frame[["baseline_logit_a", "baseline_logit_b"]].astype(np.float32).to_numpy()
    probs = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs = probs / np.clip(probs.sum(axis=1, keepdims=True), 1e-9, None)
    return margin, probs.astype(np.float32)


def _forward_icas(
    model_probe: ModelProbe,
    prompts: list[str],
    additions: torch.Tensor,
    injection_layer: int,
) -> dict[str, torch.Tensor]:
    return model_probe.forward_mc_logits_with_residual_addition(
        prompts=prompts,
        addition_specs=[{"layer_index": int(injection_layer), "site_name": "resid_pre", "additions": additions}],
        positive_choice_letter="B",
        negative_choice_letter="A",
        output_hidden_states=False,
    )


def _predict_icas_batched(
    model_probe: ModelProbe,
    prompts: list[str],
    additions: torch.Tensor,
    injection_layer: int,
    batch_size: int = 16,
) -> dict[str, np.ndarray]:
    if not prompts:
        return {
            "prediction_index": np.zeros((0,), dtype=np.int32),
            "margin_after": np.zeros((0,), dtype=np.float32),
            "entropy_after": np.zeros((0,), dtype=np.float32),
        }
    pred_parts = []
    margin_parts = []
    entropy_parts = []
    for start in range(0, len(prompts), max(1, int(batch_size))):
        end = min(len(prompts), start + max(1, int(batch_size)))
        chunk = model_probe.predict_mc_batch_with_residual_addition(
            prompts=prompts[start:end],
            addition_specs=[{"layer_index": int(injection_layer), "site_name": "resid_pre", "additions": additions[start:end]}],
            positive_choice_letter="B",
            negative_choice_letter="A",
        )
        pred_parts.append(chunk["prediction_index"])
        margin_parts.append(chunk["margin_after"])
        entropy_parts.append(chunk["entropy_after"])
    return {
        "prediction_index": np.concatenate(pred_parts, axis=0).astype(np.int32),
        "margin_after": np.concatenate(margin_parts, axis=0).astype(np.float32),
        "entropy_after": np.concatenate(entropy_parts, axis=0).astype(np.float32),
    }


def _train_single_layer_icas(
    model_probe: ModelProbe,
    training_frame: pd.DataFrame,
    injection_layer: int,
    train_steps: int,
    train_batch_size: int,
    lr_mlp: float,
    lr_alpha: float,
    seed: int,
) -> tuple[SteeringMLP, float, list[dict[str, float]]]:
    if torch is None or nn is None or F is None:
        raise RuntimeError("Torch unavailable for ICAS training.")
    device = model_probe.device
    for param in model_probe.model.parameters():
        param.requires_grad_(False)
    d_model = int(model_probe.hidden_size)
    model = SteeringMLP(d_model=d_model).to(device)
    alpha_param = nn.Parameter(torch.tensor(0.1, dtype=torch.float32, device=device))
    opt = torch.optim.Adam([
        {"params": model.parameters(), "lr": float(lr_mlp)},
        {"params": [alpha_param], "lr": float(lr_alpha)},
    ])

    work = training_frame.copy().reset_index(drop=True)
    prompts_all = work["prompt"].astype(str).tolist()
    h17_all = torch.tensor(np.stack(work["gate_hidden_vec"].to_list(), axis=0), dtype=torch.float32, device=device)
    y_all = torch.tensor(work["false_pass"].astype(int).to_numpy(), dtype=torch.float32, device=device)
    gate_mask_all = torch.tensor(work["gate_decision"].astype(int).to_numpy(), dtype=torch.float32, device=device)
    baseline_margin_all = torch.tensor(work["baseline_margin"].astype(np.float32).to_numpy(), dtype=torch.float32, device=device)
    baseline_probs_all = torch.tensor(np.stack(work["baseline_probs"].to_list(), axis=0), dtype=torch.float32, device=device)
    batch_size = max(1, min(int(train_batch_size), len(work)))
    rng = np.random.default_rng(int(seed))
    history: list[dict[str, float]] = []
    best_correction = None
    patience = 0

    for step in range(max(1, int(train_steps))):
        take = rng.choice(len(work), size=batch_size, replace=False)
        batch_prompts = [prompts_all[i] for i in take.tolist()]
        batch_h17 = h17_all[take]
        batch_y = y_all[take]
        batch_gate = gate_mask_all[take]
        batch_margin = baseline_margin_all[take]
        batch_probs = baseline_probs_all[take]

        v = model(batch_h17)
        alpha = F.softplus(alpha_param)
        additions = batch_gate[:, None] * alpha * v
        outputs = _forward_icas(model_probe, batch_prompts, additions, injection_layer=int(injection_layer))
        margin_after = outputs["margin_after"].to(device=device, dtype=torch.float32)
        probs_after = outputs["option_probs"].to(device=device, dtype=torch.float32)
        bad_mask = (batch_y > 0.5) & (batch_gate > 0.5)
        good_mask = batch_y < 0.5
        correction_loss = torch.relu(0.5 - margin_after[bad_mask]).mean() if bool(torch.any(bad_mask)) else torch.zeros((), dtype=torch.float32, device=device)
        preservation_loss = ((margin_after[good_mask] - batch_margin[good_mask]) ** 2).mean() if bool(torch.any(good_mask)) else torch.zeros((), dtype=torch.float32, device=device)
        kl_loss = torch.sum(
            batch_probs * (torch.log(torch.clamp(batch_probs, min=1e-9)) - torch.log(torch.clamp(probs_after, min=1e-9))),
            dim=1,
        ).mean()
        norm_loss = ((v ** 2).sum(dim=1) * batch_gate).mean() if bool(torch.any(batch_gate > 0.5)) else torch.zeros((), dtype=torch.float32, device=device)
        loss = correction_loss + (5.0 * preservation_loss) + kl_loss + (0.1 * norm_loss)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

        corr_val = float(correction_loss.detach().cpu().item())
        pres_val = float(preservation_loss.detach().cpu().item())
        kl_val = float(kl_loss.detach().cpu().item())
        norm_val = float(norm_loss.detach().cpu().item())
        history.append({
            "step": float(step),
            "loss_total": float(loss.detach().cpu().item()),
            "correction_loss": corr_val,
            "preservation_loss": pres_val,
            "kl_loss": kl_val,
            "norm_loss": norm_val,
            "alpha": float(alpha.detach().cpu().item()),
        })
        if best_correction is None or corr_val < best_correction - 1e-4:
            best_correction = corr_val
            patience = 0
        else:
            patience += 1
        if step >= 100 and patience >= 50:
            break

    return model, float(F.softplus(alpha_param).detach().cpu().item()), history


def _evaluate_icas_policy(
    model_probe: ModelProbe,
    frame: pd.DataFrame,
    bundle: ActivationBundle,
    gate_bundle: dict[str, Any],
    threshold: float,
    steering_model: SteeringMLP,
    alpha: float,
    injection_layer: int,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    work = _prepare_gate_scores(frame, bundle, gate_bundle, threshold)
    work["gate_hidden_vec"] = list(bundle.gate_hidden.astype(np.float32))
    base_margin, base_probs = _margin_and_probs_from_frame(work)
    work["baseline_probs"] = list(base_probs)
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

        device = model_probe.device
        h17 = torch.tensor(np.stack(flagged["gate_hidden_vec"].to_list(), axis=0), dtype=torch.float32, device=device)
        steering_model.eval()
        with torch.no_grad():
            additions = float(alpha) * steering_model(h17)
        icas = _predict_icas_batched(
            model_probe=model_probe,
            prompts=flagged["prompt"].astype(str).tolist(),
            additions=additions,
            injection_layer=int(injection_layer),
            batch_size=16,
        )
        icas_pred = base_pred.copy()
        icas_entropy = base_entropy.copy()
        icas_margin = work["baseline_margin"].astype(np.float32).to_numpy().copy()
        icas_pred[gated_mask] = icas["prediction_index"]
        icas_entropy[gated_mask] = icas["entropy_after"]
        icas_margin[gated_mask] = icas["margin_after"]
        rows.append({"condition": "icas", **_policy_metrics(y, icas_pred, None, icas_entropy)})
        per_input["generic_pred_after"] = generic_pred
        per_input["generic_entropy_after"] = generic_entropy
        per_input["icas_pred_after"] = icas_pred
        per_input["icas_entropy_after"] = icas_entropy
        per_input["icas_margin_after"] = icas_margin
        per_input["steering_norm"] = 0.0
        steering_norm = np.linalg.norm(additions.detach().cpu().numpy().astype(np.float32), axis=1).astype(np.float32)
        per_input.loc[gated_mask, "steering_norm"] = steering_norm
        per_input.loc[gated_mask, "steering_gate_layer"] = int(injection_layer)
        pca_summary = {}
        if len(steering_norm) >= 2:
            vecs = additions.detach().cpu().numpy().astype(np.float64)
            vecs = vecs - np.mean(vecs, axis=0, keepdims=True)
            try:
                _, s, _ = np.linalg.svd(vecs, full_matrices=False)
                var = (s ** 2)
                ratio = (var / max(float(var.sum()), 1e-9)).tolist()
            except np.linalg.LinAlgError:
                ratio = []
            pca_summary = {"explained_variance_ratio_top4": [float(x) for x in ratio[:4]]}
        else:
            pca_summary = {"explained_variance_ratio_top4": []}
    else:
        pca_summary = {"explained_variance_ratio_top4": []}
    comparison = pd.DataFrame(rows)
    return per_input, comparison, pca_summary


def run_icas_study(
    model_probe: ModelProbe,
    source_output: str | Path,
    evidence_output_dir: str | Path,
    output_dir: str | Path,
    seed: int,
    logger,
    train_steps: int = 500,
    train_batch_size: int = 32,
    lr_mlp: float = 1e-3,
    lr_alpha: float = 1e-3,
    halubench_max_pairs_per_split: int = 0,
    injection_layers: tuple[int, ...] = INJECTION_CANDIDATES,
) -> ICASArtifacts:
    if torch is None or nn is None or F is None:
        raise RuntimeError("Torch unavailable for ICAS.")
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

    halu_discovery = halu_matched[halu_matched["pglac_split"] == "discovery_dev"].copy().reset_index(drop=True)
    halu_calibration = halu_matched[halu_matched["pglac_split"] == "calibration"].copy().reset_index(drop=True)
    halu_confirmatory = halu_matched[halu_matched["pglac_split"] == "confirmatory_test"].copy().reset_index(drop=True)

    discovery_bundle = _capture_bundle(model_probe, halu_discovery, out_root / "cache", "halubench_discovery", logger)
    calibration_bundle = _capture_bundle(model_probe, halu_calibration, out_root / "cache", "halubench_calibration", logger)
    confirmatory_bundle = _capture_bundle(model_probe, halu_confirmatory, out_root / "cache", "halubench_confirmatory", logger)

    gate_bundle, threshold, threshold_sweep = _build_gate_bundle_with_fallback(discovery_bundle, calibration_bundle)
    threshold_sweep.to_csv(out_root / "gate_threshold_sweep.csv", index=False)
    _write_json(out_root / "gate_config.json", {"threshold": float(threshold), "calibration_auroc": float(gate_bundle.get("calibration_auroc", float("nan"))), "calibration_auprc": float(gate_bundle.get("calibration_auprc", float("nan")))})

    discovery_frame = _prepare_gate_scores(halu_discovery, discovery_bundle, gate_bundle, threshold)
    calibration_frame = _prepare_gate_scores(halu_calibration, calibration_bundle, gate_bundle, threshold)
    confirmatory_frame = _prepare_gate_scores(halu_confirmatory, confirmatory_bundle, gate_bundle, threshold)
    discovery_frame["gate_hidden_vec"] = list(discovery_bundle.gate_hidden.astype(np.float32))
    discovery_margin, discovery_probs = _margin_and_probs_from_frame(discovery_frame)
    discovery_frame["baseline_probs"] = list(discovery_probs)

    gating_summary = {
        "matching_diagnostics": halu_diag,
        "gate": {"threshold": float(threshold), "calibration_auroc": float(gate_bundle.get("calibration_auroc", float("nan"))), "calibration_auprc": float(gate_bundle.get("calibration_auprc", float("nan")))},
        "gated_discovery": int(discovery_frame["gate_decision"].astype(int).sum()),
        "gated_calibration": int(calibration_frame["gate_decision"].astype(int).sum()),
        "gated_confirmatory": int(confirmatory_frame["gate_decision"].astype(int).sum()),
    }

    candidates = []
    for injection_layer in injection_layers:
        logger.info("Training ICAS candidate at layer %d", int(injection_layer))
        steering_model, alpha, history = _train_single_layer_icas(
            model_probe=model_probe,
            training_frame=discovery_frame,
            injection_layer=int(injection_layer),
            train_steps=int(train_steps),
            train_batch_size=int(train_batch_size),
            lr_mlp=float(lr_mlp),
            lr_alpha=float(lr_alpha),
            seed=int(seed) + int(injection_layer),
        )
        cal_per_input, cal_compare, cal_pca = _evaluate_icas_policy(
            model_probe=model_probe,
            frame=halu_calibration,
            bundle=calibration_bundle,
            gate_bundle=gate_bundle,
            threshold=float(threshold),
            steering_model=steering_model,
            alpha=float(alpha),
            injection_layer=int(injection_layer),
        )
        icas_row = cal_compare[cal_compare["condition"] == "icas"]
        abstain_row = cal_compare[cal_compare["condition"] == "detector_only_abstain"]
        icas_metric = float(icas_row.iloc[0]["answered_false_pass_rate"]) if not icas_row.empty else float("inf")
        icas_ff = float(icas_row.iloc[0]["false_fail_rate"]) if not icas_row.empty else float("inf")
        abstain_metric = float(abstain_row.iloc[0]["answered_false_pass_rate"]) if not abstain_row.empty else float("inf")
        candidates.append({
            "layer": int(injection_layer),
            "model": steering_model,
            "alpha": float(alpha),
            "history": history,
            "cal_compare": cal_compare,
            "cal_per_input": cal_per_input,
            "cal_pca": cal_pca,
            "score": icas_metric + (0.5 * max(0.0, icas_ff - 0.03)),
            "answered_false_pass_rate": icas_metric,
            "false_fail_rate": icas_ff,
            "abstain_answered_false_pass_rate": abstain_metric,
        })

    best = sorted(candidates, key=lambda x: (x["score"], x["false_fail_rate"], x["answered_false_pass_rate"]))[0]
    best_model: SteeringMLP = best["model"]
    best_model.eval()

    per_input, comparison, pca_summary = _evaluate_icas_policy(
        model_probe=model_probe,
        frame=halu_confirmatory,
        bundle=confirmatory_bundle,
        gate_bundle=gate_bundle,
        threshold=float(threshold),
        steering_model=best_model,
        alpha=float(best["alpha"]),
        injection_layer=int(best["layer"]),
    )

    good_mask = per_input["false_pass"].astype(int) == 0
    bad_mask = per_input["false_pass"].astype(int) == 1
    mean_entropy_good = _safe_float((per_input.loc[good_mask, "icas_entropy_after"] - per_input.loc[good_mask, "baseline_entropy"]).mean()) if "icas_entropy_after" in per_input.columns and int(good_mask.sum()) else float("nan")
    mean_entropy_bad = _safe_float((per_input.loc[bad_mask, "icas_entropy_after"] - per_input.loc[bad_mask, "baseline_entropy"]).mean()) if "icas_entropy_after" in per_input.columns and int(bad_mask.sum()) else float("nan")

    verdict = "icas_not_better_than_abstain"
    icas_row = comparison[comparison["condition"] == "icas"]
    abstain_row = comparison[comparison["condition"] == "detector_only_abstain"]
    steer_row = comparison[comparison["condition"] == "generic_head_diff_steer"]
    if not icas_row.empty and not abstain_row.empty and not steer_row.empty:
        i = icas_row.iloc[0]
        a = abstain_row.iloc[0]
        s = steer_row.iloc[0]
        if float(i["answered_false_pass_rate"]) < float(a["answered_false_pass_rate"]) and float(i["false_fail_rate"]) <= 0.03 and float(i["false_fail_rate"]) < float(s["false_fail_rate"]):
            verdict = "icas_beats_abstain"

    train_history_df = pd.DataFrame(best["history"])
    per_input.to_csv(out_root / "per_input_margins.csv", index=False)
    comparison.to_csv(out_root / "confirmatory_comparison.csv", index=False)
    train_history_df.to_csv(out_root / "training_history.csv", index=False)
    torch.save(best_model.state_dict(), out_root / "steering_mlp.pt")
    _write_json(out_root / "alpha.json", {"alpha": float(best["alpha"]), "injection_layer": int(best["layer"])})
    steering_norm = per_input.loc[per_input["gate_decision"].astype(int) == 1, "steering_norm"].astype(float).to_numpy() if "steering_norm" in per_input.columns else np.asarray([], dtype=float)
    _write_json(out_root / "steering_norm_distribution.json", {
        "mean": _safe_float(np.mean(steering_norm)) if steering_norm.size else float("nan"),
        "median": _safe_float(np.median(steering_norm)) if steering_norm.size else float("nan"),
        "p90": _safe_float(np.percentile(steering_norm, 90)) if steering_norm.size else float("nan"),
        "n": int(steering_norm.size),
    })
    _write_json(out_root / "steering_pca_top4.json", pca_summary)
    _write_json(out_root / "kl_divergence_clean.json", {
        "mean_entropy_delta_good": mean_entropy_good,
        "mean_entropy_delta_bad": mean_entropy_bad,
    })
    icas_row = comparison[comparison["condition"] == "icas"]
    icas_false = float(icas_row.iloc[0]["answered_false_pass_rate"]) if not icas_row.empty else float("nan")
    icas_ff = float(icas_row.iloc[0]["false_fail_rate"]) if not icas_row.empty else float("nan")
    _write_json(out_root / "selectivity_ratio.json", {
        "answered_false_pass_rate": icas_false,
        "false_fail_rate": icas_ff,
        "ratio": _safe_float((1.0 - icas_false) / max(icas_ff, 1e-6)) if icas_false == icas_false and icas_ff == icas_ff else float("nan"),
    })

    if not train_history_df.empty:
        fig, ax = plt.subplots(figsize=(8, 5))
        for col in ["correction_loss", "preservation_loss", "kl_loss", "norm_loss"]:
            if col in train_history_df.columns:
                ax.plot(train_history_df["step"], train_history_df[col], label=col)
        ax.set_title("ICAS training losses")
        ax.set_xlabel("step")
        ax.set_ylabel("loss")
        ax.legend()
        fig.tight_layout()
        fig.savefig(out_root / "correction_vs_preservation_curve.png", dpi=180)
        plt.close(fig)

    summary = {
        "status": "trained",
        "verdict": verdict,
        "matching_diagnostics": halu_diag,
        "gate": gating_summary["gate"],
        "best_injection_layer": int(best["layer"]),
        "alpha": float(best["alpha"]),
        "candidate_layers": [int(x["layer"]) for x in candidates],
        "calibration_candidates": [
            {
                "layer": int(x["layer"]),
                "answered_false_pass_rate": float(x["answered_false_pass_rate"]),
                "false_fail_rate": float(x["false_fail_rate"]),
                "abstain_answered_false_pass_rate": float(x["abstain_answered_false_pass_rate"]),
                "steering_pca_top4": x["cal_pca"],
            }
            for x in candidates
        ],
        "mean_entropy_delta_good": mean_entropy_good,
        "mean_entropy_delta_bad": mean_entropy_bad,
    }
    _write_json(out_root / "summary.json", summary)
    _write_json(out_root / "selected_trial_report.json", {**summary, "confirmatory_rows": comparison.to_dict(orient="records")})
    return ICASArtifacts(summary=summary, comparison=comparison, per_input=per_input, train_history=train_history_df)


HEAD_TARGETS = ((19, 4), (21, 11), (22, 3))


class HeadGroupSteeringMLP(nn.Module):
    def __init__(self, d_model: int, d_head: int = 128, d_hidden: int = 128):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(int(d_model), int(d_hidden)),
            nn.GELU(),
        )
        self.target_heads = tuple((int(layer), int(head)) for layer, head in HEAD_TARGETS)
        self.decoders = nn.ModuleDict({
            f"{layer}_{head}": nn.Linear(int(d_hidden), int(d_head))
            for layer, head in self.target_heads
        })
        for dec in self.decoders.values():
            nn.init.zeros_(dec.weight)
            nn.init.zeros_(dec.bias)

    def forward(self, h_17: torch.Tensor) -> dict[tuple[int, int], torch.Tensor]:
        z = self.encoder(h_17)
        return {
            (layer, head): self.decoders[f"{layer}_{head}"](z)
            for layer, head in self.target_heads
        }


def _pair_target_margin(frame: pd.DataFrame) -> np.ndarray:
    work = frame[["pair_uid", "false_pass", "baseline_margin"]].copy()
    pair_to_true_margin = (
        work.loc[work["false_pass"].astype(int) == 0]
        .groupby("pair_uid")["baseline_margin"]
        .mean()
        .to_dict()
    )
    targets = []
    for row in frame.itertuples(index=False):
        base = float(getattr(row, "baseline_margin"))
        if int(getattr(row, "false_pass")) == 1:
            partner_margin = pair_to_true_margin.get(getattr(row, "pair_uid"), base)
            targets.append(float(partner_margin))
        else:
            targets.append(base)
    return np.asarray(targets, dtype=np.float32)


def _assemble_headgroup_additions(model_probe: ModelProbe, outputs: dict[tuple[int, int], torch.Tensor], alphas: torch.Tensor, gate: torch.Tensor) -> dict[int, torch.Tensor]:
    device = model_probe.device
    batch_size = int(gate.shape[0])
    gate_col = gate[:, None]
    layer_additions: dict[int, torch.Tensor] = {}
    alpha_vec = F.softplus(alphas)
    for idx, (layer, head) in enumerate(HEAD_TARGETS):
        _, num_heads, head_dim = model_probe._attention_head_layout(int(layer))
        if head_dim <= 0:
            raise RuntimeError(f'Invalid head_dim for layer {layer}')
        if int(outputs[(layer, head)].shape[1]) != int(head_dim):
            raise ValueError(f'Expected head output dim {head_dim} for layer {layer} head {head}, got {int(outputs[(layer, head)].shape[1])}')
        if layer not in layer_additions:
            layer_additions[layer] = torch.zeros((batch_size, model_probe.hidden_size), dtype=torch.float32, device=device)
        start = int(head) * int(head_dim)
        end = start + int(head_dim)
        layer_additions[layer][:, start:end] = layer_additions[layer][:, start:end] + gate_col * alpha_vec[idx].reshape(1, 1) * outputs[(layer, head)]
    return layer_additions


def _forward_icas_headgroup(model_probe: ModelProbe, prompts: list[str], layer_additions: dict[int, torch.Tensor]) -> dict[str, torch.Tensor]:
    addition_specs = [
        {"layer_index": int(layer), "site_name": "attn_pre_o_proj", "additions": additions}
        for layer, additions in sorted(layer_additions.items())
    ]
    return model_probe.forward_mc_logits_with_residual_addition(
        prompts=prompts,
        addition_specs=addition_specs,
        positive_choice_letter="B",
        negative_choice_letter="A",
        output_hidden_states=False,
    )


def _predict_icas_headgroup_batched(model_probe: ModelProbe, prompts: list[str], layer_additions: dict[int, torch.Tensor], batch_size: int = 16) -> dict[str, np.ndarray]:
    if not prompts:
        return {
            "prediction_index": np.zeros((0,), dtype=np.int32),
            "margin_after": np.zeros((0,), dtype=np.float32),
            "entropy_after": np.zeros((0,), dtype=np.float32),
        }
    pred_parts = []
    margin_parts = []
    entropy_parts = []
    bs = max(1, int(batch_size))
    for start in range(0, len(prompts), bs):
        end = min(len(prompts), start + bs)
        chunk_specs = [
            {"layer_index": int(layer), "site_name": "attn_pre_o_proj", "additions": additions[start:end]}
            for layer, additions in sorted(layer_additions.items())
        ]
        chunk = model_probe.predict_mc_batch_with_residual_addition(
            prompts=prompts[start:end],
            addition_specs=chunk_specs,
            positive_choice_letter="B",
            negative_choice_letter="A",
        )
        pred_parts.append(chunk["prediction_index"])
        margin_parts.append(chunk["margin_after"])
        entropy_parts.append(chunk["entropy_after"])
    return {
        "prediction_index": np.concatenate(pred_parts, axis=0).astype(np.int32),
        "margin_after": np.concatenate(margin_parts, axis=0).astype(np.float32),
        "entropy_after": np.concatenate(entropy_parts, axis=0).astype(np.float32),
    }


def _train_headgroup_icas(
    model_probe: ModelProbe,
    training_frame: pd.DataFrame,
    train_steps: int,
    train_batch_size: int,
    lr_mlp: float,
    lr_alpha: float,
    seed: int,
) -> tuple[HeadGroupSteeringMLP, np.ndarray, list[dict[str, float]]]:
    if torch is None or nn is None or F is None:
        raise RuntimeError('Torch unavailable for ICAS V2 training.')
    device = model_probe.device
    for param in model_probe.model.parameters():
        param.requires_grad_(False)
    _, _, d_head = model_probe._attention_head_layout(int(HEAD_TARGETS[0][0]))
    model = HeadGroupSteeringMLP(d_model=int(model_probe.hidden_size), d_head=int(d_head), d_hidden=128).to(device)
    alpha_param = nn.Parameter(torch.full((len(HEAD_TARGETS),), 0.1, dtype=torch.float32, device=device))
    opt = torch.optim.Adam([
        {"params": model.parameters(), "lr": float(lr_mlp)},
        {"params": [alpha_param], "lr": float(lr_alpha)},
    ])

    work = training_frame.copy().reset_index(drop=True)
    prompts_all = work['prompt'].astype(str).tolist()
    h17_all = torch.tensor(np.stack(work['gate_hidden_vec'].to_list(), axis=0), dtype=torch.float32, device=device)
    y_all = torch.tensor(work['false_pass'].astype(int).to_numpy(), dtype=torch.float32, device=device)
    gate_mask_all = torch.tensor(work['gate_decision'].astype(int).to_numpy(), dtype=torch.float32, device=device)
    baseline_margin_all = torch.tensor(work['baseline_margin'].astype(np.float32).to_numpy(), dtype=torch.float32, device=device)
    baseline_probs_all = torch.tensor(np.stack(work['baseline_probs'].to_list(), axis=0), dtype=torch.float32, device=device)
    target_margin_all = torch.tensor(_pair_target_margin(work), dtype=torch.float32, device=device)
    batch_size = max(1, min(int(train_batch_size), len(work)))
    rng = np.random.default_rng(int(seed))
    history: list[dict[str, float]] = []
    best_correction = None
    patience = 0

    for step in range(max(1, int(train_steps))):
        take = rng.choice(len(work), size=batch_size, replace=False)
        batch_prompts = [prompts_all[i] for i in take.tolist()]
        batch_h17 = h17_all[take]
        batch_y = y_all[take]
        batch_gate = gate_mask_all[take]
        batch_margin = baseline_margin_all[take]
        batch_probs = baseline_probs_all[take]
        batch_target = target_margin_all[take]

        head_outputs = model(batch_h17)
        layer_additions = _assemble_headgroup_additions(model_probe, head_outputs, alpha_param, batch_gate)
        outputs = _forward_icas_headgroup(model_probe, batch_prompts, layer_additions)
        margin_after = outputs['margin_after'].to(device=device, dtype=torch.float32)
        probs_after = outputs['option_probs'].to(device=device, dtype=torch.float32)
        bad_mask = (batch_y > 0.5) & (batch_gate > 0.5)
        good_mask = batch_y < 0.5
        correction_loss = ((margin_after[bad_mask] - batch_target[bad_mask]) ** 2).mean() if bool(torch.any(bad_mask)) else torch.zeros((), dtype=torch.float32, device=device)
        preservation_loss = ((margin_after[good_mask] - batch_margin[good_mask]) ** 2).mean() if bool(torch.any(good_mask)) else torch.zeros((), dtype=torch.float32, device=device)
        kl_loss = torch.sum(
            batch_probs * (torch.log(torch.clamp(batch_probs, min=1e-9)) - torch.log(torch.clamp(probs_after, min=1e-9))),
            dim=1,
        ).mean()
        norm_terms = [((vec ** 2).sum(dim=1) * batch_gate).mean() for vec in head_outputs.values()]
        norm_loss = torch.stack(norm_terms).mean() if norm_terms else torch.zeros((), dtype=torch.float32, device=device)
        loss = correction_loss + (5.0 * preservation_loss) + kl_loss + (0.1 * norm_loss)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

        alpha_soft = F.softplus(alpha_param).detach().cpu().numpy().astype(np.float32)
        corr_val = float(correction_loss.detach().cpu().item())
        pres_val = float(preservation_loss.detach().cpu().item())
        kl_val = float(kl_loss.detach().cpu().item())
        norm_val = float(norm_loss.detach().cpu().item())
        history.append({
            'step': float(step),
            'loss_total': float(loss.detach().cpu().item()),
            'correction_loss': corr_val,
            'preservation_loss': pres_val,
            'kl_loss': kl_val,
            'norm_loss': norm_val,
            **{f'alpha_{layer}_{head}': float(alpha_soft[idx]) for idx, (layer, head) in enumerate(HEAD_TARGETS)},
        })
        if best_correction is None or corr_val < best_correction - 1e-4:
            best_correction = corr_val
            patience = 0
        else:
            patience += 1
        if step >= 150 and patience >= 60:
            break

    return model, F.softplus(alpha_param).detach().cpu().numpy().astype(np.float32), history


def _evaluate_icas_headgroup_policy(
    model_probe: ModelProbe,
    frame: pd.DataFrame,
    bundle: ActivationBundle,
    gate_bundle: dict[str, Any],
    threshold: float,
    steering_model: HeadGroupSteeringMLP,
    alphas: np.ndarray,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    work = _prepare_gate_scores(frame, bundle, gate_bundle, threshold)
    work['gate_hidden_vec'] = list(bundle.gate_hidden.astype(np.float32))
    base_margin, base_probs = _margin_and_probs_from_frame(work)
    work['baseline_probs'] = list(base_probs)
    y = work['false_pass'].astype(int).to_numpy()
    base_pred = work['prediction_index'].astype(int).to_numpy()
    base_entropy = work['baseline_entropy'].astype(np.float32).to_numpy()
    gated_mask = work['gate_decision'].astype(int).to_numpy() == 1
    rows = [
        {'condition': 'control', **_policy_metrics(y, base_pred, None, base_entropy)},
        {'condition': 'detector_only_abstain', **_policy_metrics(y, base_pred, gated_mask, base_entropy)},
    ]
    per_input = work[['sample_id', 'pair_uid', 'false_pass', 'gate_decision', 'detector_score', 'detector_logit', 'prediction_index', 'baseline_margin', 'baseline_entropy']].copy()
    if np.any(gated_mask):
        flagged = work[gated_mask].copy().reset_index(drop=True)
        generic_rows = [
            model_probe.predict_halubench_with_hidden_intervention(prompt=str(prompt), condition='steer_escape', delta=0.2, alpha_max=1.5, random_seed=17 + idx)
            for idx, prompt in enumerate(flagged['prompt'].astype(str).tolist())
        ]
        generic_pred = base_pred.copy()
        generic_entropy = base_entropy.copy()
        generic_pred[gated_mask] = np.asarray([int(row['prediction_index']) for row in generic_rows], dtype=np.int32)
        generic_logits = np.asarray([[float(row.get('logit_negative', 0.0)), float(row.get('logit_positive', 0.0))] for row in generic_rows], dtype=np.float32)
        generic_entropy[gated_mask] = _entropy_from_logits(generic_logits)
        rows.append({'condition': 'generic_head_diff_steer', **_policy_metrics(y, generic_pred, None, generic_entropy)})

        device = model_probe.device
        h17 = torch.tensor(np.stack(flagged['gate_hidden_vec'].to_list(), axis=0), dtype=torch.float32, device=device)
        steering_model.eval()
        with torch.no_grad():
            head_outputs = steering_model(h17)
            alpha_t = torch.tensor(np.asarray(alphas, dtype=np.float32), dtype=torch.float32, device=device)
            layer_additions = _assemble_headgroup_additions(model_probe, head_outputs, alpha_t, torch.ones((len(flagged),), dtype=torch.float32, device=device))
        icas = _predict_icas_headgroup_batched(model_probe=model_probe, prompts=flagged['prompt'].astype(str).tolist(), layer_additions=layer_additions, batch_size=16)
        icas_pred = base_pred.copy()
        icas_entropy = base_entropy.copy()
        icas_margin = work['baseline_margin'].astype(np.float32).to_numpy().copy()
        icas_pred[gated_mask] = icas['prediction_index']
        icas_entropy[gated_mask] = icas['entropy_after']
        icas_margin[gated_mask] = icas['margin_after']
        rows.append({'condition': 'icas_v2', **_policy_metrics(y, icas_pred, None, icas_entropy)})
        per_input['generic_pred_after'] = generic_pred
        per_input['generic_entropy_after'] = generic_entropy
        per_input['icas_v2_pred_after'] = icas_pred
        per_input['icas_v2_entropy_after'] = icas_entropy
        per_input['icas_v2_margin_after'] = icas_margin
        layer_norms = {layer: torch.linalg.vector_norm(additions, dim=1).detach().cpu().numpy().astype(np.float32) for layer, additions in layer_additions.items()}
        per_input['steering_norm_total'] = 0.0
        for layer, norms in layer_norms.items():
            per_input[f'steering_norm_layer_{layer}'] = 0.0
            per_input.loc[gated_mask, f'steering_norm_layer_{layer}'] = norms
            per_input.loc[gated_mask, 'steering_norm_total'] += norms
        per_head_pca = {}
        for (layer, head), vec in head_outputs.items():
            arr = vec.detach().cpu().numpy().astype(np.float64)
            arr = arr - np.mean(arr, axis=0, keepdims=True)
            if arr.shape[0] >= 2:
                try:
                    _, s, _ = np.linalg.svd(arr, full_matrices=False)
                    var = s ** 2
                    ratio = (var / max(float(var.sum()), 1e-9)).tolist()
                except np.linalg.LinAlgError:
                    ratio = []
            else:
                ratio = []
            per_head_pca[f'{layer}:{head}'] = [float(x) for x in ratio[:4]]
    else:
        per_head_pca = {}
    comparison = pd.DataFrame(rows)
    return per_input, comparison, per_head_pca


def run_icas_v2_study(
    model_probe: ModelProbe,
    source_output: str | Path,
    evidence_output_dir: str | Path,
    output_dir: str | Path,
    seed: int,
    logger,
    train_steps: int = 500,
    train_batch_size: int = 32,
    lr_mlp: float = 1e-3,
    lr_alpha: float = 1e-3,
    halubench_max_pairs_per_split: int = 0,
) -> ICASArtifacts:
    if torch is None or nn is None or F is None:
        raise RuntimeError('Torch unavailable for ICAS V2.')
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    halu_matched, halu_diag = _build_halubench_matched_pool(source_output, evidence_output_dir, seed=int(seed))
    if int(halubench_max_pairs_per_split) > 0:
        halu_matched = _cap_pairs_per_split(halu_matched, int(halubench_max_pairs_per_split), seed=int(seed))
        halu_diag = {
            **halu_diag,
            'capped_max_pairs_per_split': int(halubench_max_pairs_per_split),
            'n_rows_after_cap': int(len(halu_matched)),
            'n_pairs_after_cap': int(halu_matched['pair_uid'].nunique()),
            'split_pair_counts_after_cap': {str(k): int(v) for k, v in halu_matched.groupby('pglac_split')['pair_uid'].nunique().to_dict().items()},
        }

    halu_discovery = halu_matched[halu_matched['pglac_split'] == 'discovery_dev'].copy().reset_index(drop=True)
    halu_calibration = halu_matched[halu_matched['pglac_split'] == 'calibration'].copy().reset_index(drop=True)
    halu_confirmatory = halu_matched[halu_matched['pglac_split'] == 'confirmatory_test'].copy().reset_index(drop=True)

    discovery_bundle = _capture_bundle(model_probe, halu_discovery, out_root / 'cache', 'halubench_discovery', logger)
    calibration_bundle = _capture_bundle(model_probe, halu_calibration, out_root / 'cache', 'halubench_calibration', logger)
    confirmatory_bundle = _capture_bundle(model_probe, halu_confirmatory, out_root / 'cache', 'halubench_confirmatory', logger)

    gate_bundle, threshold, threshold_sweep = _build_gate_bundle_with_fallback(discovery_bundle, calibration_bundle)
    threshold_sweep.to_csv(out_root / 'gate_threshold_sweep.csv', index=False)
    _write_json(out_root / 'gate_config.json', {'threshold': float(threshold), 'calibration_auroc': float(gate_bundle.get('calibration_auroc', float('nan'))), 'calibration_auprc': float(gate_bundle.get('calibration_auprc', float('nan')))})

    discovery_frame = _prepare_gate_scores(halu_discovery, discovery_bundle, gate_bundle, threshold)
    calibration_frame = _prepare_gate_scores(halu_calibration, calibration_bundle, gate_bundle, threshold)
    confirmatory_frame = _prepare_gate_scores(halu_confirmatory, confirmatory_bundle, gate_bundle, threshold)
    discovery_frame['gate_hidden_vec'] = list(discovery_bundle.gate_hidden.astype(np.float32))
    discovery_margin, discovery_probs = _margin_and_probs_from_frame(discovery_frame)
    discovery_frame['baseline_probs'] = list(discovery_probs)

    logger.info('Training ICAS V2 head-group candidate on heads=%s', HEAD_TARGETS)
    steering_model, alphas, history = _train_headgroup_icas(
        model_probe=model_probe,
        training_frame=discovery_frame,
        train_steps=int(train_steps),
        train_batch_size=int(train_batch_size),
        lr_mlp=float(lr_mlp),
        lr_alpha=float(lr_alpha),
        seed=int(seed),
    )
    cal_per_input, cal_compare, cal_pca = _evaluate_icas_headgroup_policy(
        model_probe=model_probe,
        frame=halu_calibration,
        bundle=calibration_bundle,
        gate_bundle=gate_bundle,
        threshold=float(threshold),
        steering_model=steering_model,
        alphas=alphas,
    )
    per_input, comparison, pca_summary = _evaluate_icas_headgroup_policy(
        model_probe=model_probe,
        frame=halu_confirmatory,
        bundle=confirmatory_bundle,
        gate_bundle=gate_bundle,
        threshold=float(threshold),
        steering_model=steering_model,
        alphas=alphas,
    )

    good_mask = per_input['false_pass'].astype(int) == 0
    bad_mask = per_input['false_pass'].astype(int) == 1
    mean_entropy_good = _safe_float((per_input.loc[good_mask, 'icas_v2_entropy_after'] - per_input.loc[good_mask, 'baseline_entropy']).mean()) if 'icas_v2_entropy_after' in per_input.columns and int(good_mask.sum()) else float('nan')
    mean_entropy_bad = _safe_float((per_input.loc[bad_mask, 'icas_v2_entropy_after'] - per_input.loc[bad_mask, 'baseline_entropy']).mean()) if 'icas_v2_entropy_after' in per_input.columns and int(bad_mask.sum()) else float('nan')

    verdict = 'icas_v2_not_better_than_abstain'
    icas_row = comparison[comparison['condition'] == 'icas_v2']
    abstain_row = comparison[comparison['condition'] == 'detector_only_abstain']
    steer_row = comparison[comparison['condition'] == 'generic_head_diff_steer']
    if not icas_row.empty and not abstain_row.empty and not steer_row.empty:
        i = icas_row.iloc[0]
        a = abstain_row.iloc[0]
        s = steer_row.iloc[0]
        if float(i['answered_false_pass_rate']) < float(a['answered_false_pass_rate']) and float(i['false_fail_rate']) < 0.03 and float(i['false_fail_rate']) < float(s['false_fail_rate']):
            verdict = 'icas_v2_beats_abstain'

    train_history_df = pd.DataFrame(history)
    per_input.to_csv(out_root / 'per_input_margins.csv', index=False)
    comparison.to_csv(out_root / 'confirmatory_comparison.csv', index=False)
    train_history_df.to_csv(out_root / 'training_history.csv', index=False)
    torch.save(steering_model.state_dict(), out_root / 'steering_mlp.pt')
    _write_json(out_root / 'alpha.json', {f'{layer}_{head}': float(alphas[idx]) for idx, (layer, head) in enumerate(HEAD_TARGETS)})
    _write_json(out_root / 'per_head_alpha.json', {f'{layer}:{head}': float(alphas[idx]) for idx, (layer, head) in enumerate(HEAD_TARGETS)})
    _write_json(out_root / 'per_head_steering_pca.json', pca_summary)
    _write_json(out_root / 'kl_divergence_clean.json', {
        'mean_entropy_delta_good': mean_entropy_good,
        'mean_entropy_delta_bad': mean_entropy_bad,
    })
    icas_row = comparison[comparison['condition'] == 'icas_v2']
    icas_false = float(icas_row.iloc[0]['answered_false_pass_rate']) if not icas_row.empty else float('nan')
    icas_ff = float(icas_row.iloc[0]['false_fail_rate']) if not icas_row.empty else float('nan')
    _write_json(out_root / 'selectivity_ratio.json', {
        'answered_false_pass_rate': icas_false,
        'false_fail_rate': icas_ff,
        'ratio': _safe_float((1.0 - icas_false) / max(icas_ff, 1e-6)) if icas_false == icas_false and icas_ff == icas_ff else float('nan'),
    })
    pair_targets = discovery_frame[['sample_id', 'pair_uid', 'false_pass', 'baseline_margin']].copy()
    pair_targets['target_margin'] = _pair_target_margin(discovery_frame)
    pair_targets.to_csv(out_root / 'matched_pair_target_margins.csv', index=False)

    if not train_history_df.empty:
        fig, ax = plt.subplots(figsize=(8, 5))
        for col in ['correction_loss', 'preservation_loss', 'kl_loss', 'norm_loss']:
            if col in train_history_df.columns:
                ax.plot(train_history_df['step'], train_history_df[col], label=col)
        ax.set_title('ICAS V2 training losses')
        ax.set_xlabel('step')
        ax.set_ylabel('loss')
        ax.legend()
        fig.tight_layout()
        fig.savefig(out_root / 'correction_vs_preservation_curve.png', dpi=180)
        plt.close(fig)

    summary = {
        'status': 'trained',
        'version': 'v2_headgroup',
        'verdict': verdict,
        'matching_diagnostics': halu_diag,
        'gate': {'threshold': float(threshold), 'calibration_auroc': float(gate_bundle.get('calibration_auroc', float('nan'))), 'calibration_auprc': float(gate_bundle.get('calibration_auprc', float('nan')))},
        'target_heads': [{'layer': int(layer), 'head': int(head)} for layer, head in HEAD_TARGETS],
        'alphas': {f'{layer}:{head}': float(alphas[idx]) for idx, (layer, head) in enumerate(HEAD_TARGETS)},
        'calibration_summary': cal_compare.to_dict(orient='records'),
        'per_head_steering_pca': cal_pca,
        'mean_entropy_delta_good': mean_entropy_good,
        'mean_entropy_delta_bad': mean_entropy_bad,
    }
    _write_json(out_root / 'summary.json', summary)
    _write_json(out_root / 'selected_trial_report.json', {**summary, 'confirmatory_rows': comparison.to_dict(orient='records')})
    return ICASArtifacts(summary=summary, comparison=comparison, per_input=per_input, train_history=train_history_df)
