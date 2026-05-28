from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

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
from .icas import _build_gate_bundle_with_fallback, _margin_and_probs_from_frame
from .model_probe import ModelProbe
from .pglac import (
    ActivationBundle,
    _build_halubench_matched_pool,
    _cap_pairs_per_split,
    _capture_bundle,
    _entropy_from_logits,
    _policy_metrics,
    _prepare_gate_scores,
)


LAYER_START = 3
TARGET_PRECISION = 0.80
DEFAULT_THRESHOLD_FALLBACK_QUANTILE = 0.90


@dataclass
class DRASArtifacts:
    summary: dict[str, Any]
    comparison: pd.DataFrame
    per_input: pd.DataFrame
    train_history: pd.DataFrame


class DistributedSteering(nn.Module):
    def __init__(self, d_model: int, layer_indices: list[int], rank: int = 2):
        super().__init__()
        self.layer_indices = [int(x) for x in layer_indices]
        self.rank = int(rank)
        self.projectors = nn.ModuleDict()
        self.injectors = nn.ModuleDict()
        self.alphas = nn.Parameter(torch.full((len(self.layer_indices),), 0.01, dtype=torch.float32))
        for layer in self.layer_indices:
            key = str(int(layer))
            self.projectors[key] = nn.Linear(int(d_model), int(rank), bias=False)
            self.injectors[key] = nn.Linear(int(rank), int(d_model), bias=False)
            nn.init.zeros_(self.injectors[key].weight)

    def forward(self, h_17: torch.Tensor) -> dict[int, torch.Tensor]:
        outputs: dict[int, torch.Tensor] = {}
        for idx, layer in enumerate(self.layer_indices):
            key = str(int(layer))
            z = self.projectors[key](h_17)
            v = self.injectors[key](z)
            outputs[int(layer)] = self.alphas[idx].reshape(1, 1) * v
        return outputs


def _safe_float(value: Any, default: float = float("nan")) -> float:
    try:
        return float(value)
    except Exception:
        return float(default)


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
            targets.append(float(pair_to_true_margin.get(getattr(row, "pair_uid"), base)))
        else:
            targets.append(base)
    return np.asarray(targets, dtype=np.float32)


def _assemble_layer_additions(
    outputs: dict[int, torch.Tensor],
    gate: torch.Tensor,
) -> dict[int, torch.Tensor]:
    gate_col = gate[:, None]
    return {
        int(layer): gate_col * vec
        for layer, vec in outputs.items()
    }


def _forward_dras(
    model_probe: ModelProbe,
    prompts: list[str],
    layer_additions: dict[int, torch.Tensor],
) -> dict[str, torch.Tensor]:
    addition_specs = [
        {"layer_index": int(layer), "site_name": "resid_pre", "additions": additions}
        for layer, additions in sorted(layer_additions.items())
    ]
    return model_probe.forward_mc_logits_with_residual_addition(
        prompts=prompts,
        addition_specs=addition_specs,
        positive_choice_letter="B",
        negative_choice_letter="A",
        output_hidden_states=False,
    )


def _predict_dras_batched(
    model_probe: ModelProbe,
    prompts: list[str],
    layer_additions: dict[int, torch.Tensor],
    batch_size: int = 16,
) -> dict[str, np.ndarray]:
    if not prompts:
        return {
            "prediction_index": np.zeros((0,), dtype=np.int32),
            "margin_after": np.zeros((0,), dtype=np.float32),
            "entropy_after": np.zeros((0,), dtype=np.float32),
        }
    pred_parts: list[np.ndarray] = []
    margin_parts: list[np.ndarray] = []
    entropy_parts: list[np.ndarray] = []
    bs = max(1, int(batch_size))
    for start in range(0, len(prompts), bs):
        end = min(len(prompts), start + bs)
        chunk_specs = [
            {"layer_index": int(layer), "site_name": "resid_pre", "additions": additions[start:end]}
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


def _train_dras(
    model_probe: ModelProbe,
    training_frame: pd.DataFrame,
    train_steps: int,
    train_batch_size: int,
    lr: float,
    rank: int,
    seed: int,
) -> tuple[DistributedSteering, list[dict[str, float]]]:
    if torch is None or nn is None or F is None:
        raise RuntimeError("Torch unavailable for DRAS training.")
    device = model_probe.device
    for param in model_probe.model.parameters():
        param.requires_grad_(False)
    layer_indices = list(range(LAYER_START, int(model_probe.num_layers)))
    model = DistributedSteering(d_model=int(model_probe.hidden_size), layer_indices=layer_indices, rank=int(rank)).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=float(lr))

    work = training_frame.copy().reset_index(drop=True)
    prompts_all = work["prompt"].astype(str).tolist()
    h17_all = torch.tensor(np.stack(work["gate_hidden_vec"].to_list(), axis=0), dtype=torch.float32, device=device)
    y_all = torch.tensor(work["false_pass"].astype(int).to_numpy(), dtype=torch.float32, device=device)
    gate_all = torch.tensor(work["gate_decision"].astype(int).to_numpy(), dtype=torch.float32, device=device)
    margin_all = torch.tensor(work["baseline_margin"].astype(np.float32).to_numpy(), dtype=torch.float32, device=device)
    probs_all = torch.tensor(np.stack(work["baseline_probs"].to_list(), axis=0), dtype=torch.float32, device=device)
    target_all = torch.tensor(_pair_target_margin(work), dtype=torch.float32, device=device)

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
        batch_gate = gate_all[take]
        batch_margin = margin_all[take]
        batch_probs = probs_all[take]
        batch_target = target_all[take]

        outputs = model(batch_h17)
        layer_additions = _assemble_layer_additions(outputs, batch_gate)
        forward = _forward_dras(model_probe, batch_prompts, layer_additions)
        margin_after = forward["margin_after"].to(device=device, dtype=torch.float32)
        probs_after = forward["option_probs"].to(device=device, dtype=torch.float32)
        bad_mask = (batch_y > 0.5) & (batch_gate > 0.5)
        good_mask = batch_y < 0.5

        correction_loss = ((margin_after[bad_mask] - batch_target[bad_mask]) ** 2).mean() if bool(torch.any(bad_mask)) else torch.zeros((), dtype=torch.float32, device=device)
        preservation_loss = ((margin_after[good_mask] - batch_margin[good_mask]) ** 2).mean() if bool(torch.any(good_mask)) else torch.zeros((), dtype=torch.float32, device=device)
        kl_loss = torch.sum(
            batch_probs * (torch.log(torch.clamp(batch_probs, min=1e-9)) - torch.log(torch.clamp(probs_after, min=1e-9))),
            dim=1,
        ).mean()
        sparsity_loss = torch.mean(model.alphas ** 2)
        loss = correction_loss + (5.0 * preservation_loss) + kl_loss + sparsity_loss

        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

        corr_val = float(correction_loss.detach().cpu().item())
        pres_val = float(preservation_loss.detach().cpu().item())
        kl_val = float(kl_loss.detach().cpu().item())
        sparse_val = float(sparsity_loss.detach().cpu().item())
        alpha_cpu = model.alphas.detach().cpu().numpy().astype(np.float32)
        step_row = {
            "step": float(step),
            "loss_total": float(loss.detach().cpu().item()),
            "correction_loss": corr_val,
            "preservation_loss": pres_val,
            "kl_loss": kl_val,
            "sparsity_loss": sparse_val,
        }
        for idx, layer in enumerate(model.layer_indices):
            step_row[f"alpha_{layer}"] = float(alpha_cpu[idx])
        history.append(step_row)

        if best_correction is None or corr_val < best_correction - 1e-4:
            best_correction = corr_val
            patience = 0
        else:
            patience += 1
        if step >= 150 and patience >= 60:
            break

    return model, history


def _evaluate_dras_policy(
    model_probe: ModelProbe,
    frame: pd.DataFrame,
    bundle: ActivationBundle,
    gate_bundle: dict[str, Any],
    threshold: float,
    steering_model: DistributedSteering,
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
    per_input = work[["sample_id", "pair_uid", "false_pass", "gate_decision", "detector_score", "detector_logit", "prediction_index", "baseline_margin", "baseline_entropy"]].copy()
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
            outputs = steering_model(h17)
            layer_additions = _assemble_layer_additions(
                outputs,
                torch.ones((len(flagged),), dtype=torch.float32, device=device),
            )
        dras = _predict_dras_batched(
            model_probe=model_probe,
            prompts=flagged["prompt"].astype(str).tolist(),
            layer_additions=layer_additions,
            batch_size=16,
        )
        dras_pred = base_pred.copy()
        dras_entropy = base_entropy.copy()
        dras_margin = work["baseline_margin"].astype(np.float32).to_numpy().copy()
        dras_pred[gated_mask] = dras["prediction_index"]
        dras_entropy[gated_mask] = dras["entropy_after"]
        dras_margin[gated_mask] = dras["margin_after"]
        rows.append({"condition": "dras", **_policy_metrics(y, dras_pred, None, dras_entropy)})

        per_input["generic_pred_after"] = generic_pred
        per_input["generic_entropy_after"] = generic_entropy
        per_input["dras_pred_after"] = dras_pred
        per_input["dras_entropy_after"] = dras_entropy
        per_input["dras_margin_after"] = dras_margin
        total_norm = np.zeros((len(flagged),), dtype=np.float32)
        per_layer_pca = {}
        for layer, additions in layer_additions.items():
            arr = additions.detach().cpu().numpy().astype(np.float32)
            norms = np.linalg.norm(arr, axis=1).astype(np.float32)
            total_norm += norms
            per_input[f"dras_norm_layer_{layer}"] = 0.0
            per_input.loc[gated_mask, f"dras_norm_layer_{layer}"] = norms
            centered = arr.astype(np.float64) - np.mean(arr.astype(np.float64), axis=0, keepdims=True)
            if centered.shape[0] >= 2:
                try:
                    _, s, _ = np.linalg.svd(centered, full_matrices=False)
                    var = s ** 2
                    ratio = (var / max(float(var.sum()), 1e-9)).tolist()
                except np.linalg.LinAlgError:
                    ratio = []
            else:
                ratio = []
            per_layer_pca[str(int(layer))] = [float(x) for x in ratio[:4]]
        per_input["dras_norm_total"] = 0.0
        per_input.loc[gated_mask, "dras_norm_total"] = total_norm
    else:
        per_layer_pca = {}
    return per_input, pd.DataFrame(rows), per_layer_pca


def save_grassmannian_result_summary(
    output_dir: str | Path,
    source_dir: str | Path = Path("outputs") / "pglac_full_halu_only_v2",
) -> dict[str, Any]:
    source_root = Path(source_dir)
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    grass = pd.read_json(source_root / "grassmannian_stability.json", typ="series").to_dict()
    proj = pd.read_csv(source_root / "projection_diagnostics.csv")

    best_stable_key = None
    best_stable = None
    for key, row in grass.items():
        auroc_match = proj[(proj["layer_index"] == int(key.split("_")[1])) & (proj["rank"] == int(key.split("_")[3]))]
        auroc = _safe_float(auroc_match["calibration_auroc"].iloc[0]) if not auroc_match.empty else float("nan")
        record = {
            "key": key,
            "mean_chordal_distance": _safe_float(row.get("mean_chordal_distance")),
            "stable_rank": int(row.get("stable_rank", 0)),
            "calibration_auroc": auroc,
        }
        if best_stable is None or (record["mean_chordal_distance"], -record["calibration_auroc"]) < (best_stable["mean_chordal_distance"], -best_stable["calibration_auroc"]):
            best_stable = record
            best_stable_key = key

    best_discriminative_row = proj.sort_values(["calibration_auroc", "explained_variance"], ascending=[False, False]).iloc[0].to_dict()
    summary = {
        "status": "stable_but_non_discriminative_late_subspace",
        "source_dir": str(source_root),
        "best_stable_subspace": best_stable,
        "best_discriminative_candidate": {
            "layer_index": int(best_discriminative_row["layer_index"]),
            "rank": int(best_discriminative_row["rank"]),
            "calibration_auroc": _safe_float(best_discriminative_row["calibration_auroc"]),
            "calibration_auprc": _safe_float(best_discriminative_row["calibration_auprc"]),
            "explained_variance": _safe_float(best_discriminative_row["explained_variance"]),
            "mean_chordal_distance": _safe_float(best_discriminative_row["mean_chordal_distance"]),
            "stable_rank": int(best_discriminative_row["stable_rank"]),
        },
        "conclusion": "Late layers contain a reproducible low-dimensional routing subspace, but the most stable subspace does not separate false-pass from true-pass well enough to support selective editing.",
    }
    _write_json(out_root / "grassmannian_result_summary.json", summary)
    md = [
        "# Grassmannian Result",
        "",
        f"Status: `{summary['status']}`",
        "",
        "## Best stable subspace",
        f"- key: `{best_stable_key}`",
        f"- mean chordal distance: `{best_stable['mean_chordal_distance']:.4f}`",
        f"- stable rank: `{best_stable['stable_rank']}`",
        f"- calibration AUROC: `{best_stable['calibration_auroc']:.4f}`",
        "",
        "## Best discriminative candidate",
        f"- layer/rank: `{summary['best_discriminative_candidate']['layer_index']}/{summary['best_discriminative_candidate']['rank']}`",
        f"- calibration AUROC: `{summary['best_discriminative_candidate']['calibration_auroc']:.4f}`",
        f"- explained variance: `{summary['best_discriminative_candidate']['explained_variance']:.4f}`",
        f"- mean chordal distance: `{summary['best_discriminative_candidate']['mean_chordal_distance']:.4f}`",
        "",
        summary["conclusion"],
        "",
    ]
    (out_root / "grassmannian_result_summary.md").write_text("\n".join(md), encoding="utf-8")
    return summary


def run_dras_study(
    model_probe: ModelProbe,
    source_output: str | Path,
    evidence_output_dir: str | Path,
    output_dir: str | Path,
    seed: int,
    logger,
    train_steps: int = 500,
    train_batch_size: int = 32,
    lr: float = 5e-4,
    rank: int = 2,
    halubench_max_pairs_per_split: int = 0,
) -> DRASArtifacts:
    if torch is None or nn is None or F is None:
        raise RuntimeError("Torch unavailable for DRAS.")
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    save_grassmannian_result_summary(out_root)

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
    _write_json(
        out_root / "gate_config.json",
        {
            "threshold": float(threshold),
            "calibration_auroc": float(gate_bundle.get("calibration_auroc", float("nan"))),
            "calibration_auprc": float(gate_bundle.get("calibration_auprc", float("nan"))),
        },
    )

    discovery_frame = _prepare_gate_scores(halu_discovery, discovery_bundle, gate_bundle, threshold)
    calibration_frame = _prepare_gate_scores(halu_calibration, calibration_bundle, gate_bundle, threshold)
    confirmatory_frame = _prepare_gate_scores(halu_confirmatory, confirmatory_bundle, gate_bundle, threshold)
    discovery_frame["gate_hidden_vec"] = list(discovery_bundle.gate_hidden.astype(np.float32))
    discovery_frame["baseline_probs"] = list(_margin_and_probs_from_frame(discovery_frame)[1])

    logger.info("Training DRAS on layers %d-%d rank=%d", LAYER_START, int(model_probe.num_layers) - 1, int(rank))
    steering_model, history = _train_dras(
        model_probe=model_probe,
        training_frame=discovery_frame,
        train_steps=int(train_steps),
        train_batch_size=int(train_batch_size),
        lr=float(lr),
        rank=int(rank),
        seed=int(seed),
    )

    per_input, comparison, per_layer_pca = _evaluate_dras_policy(
        model_probe=model_probe,
        frame=halu_confirmatory,
        bundle=confirmatory_bundle,
        gate_bundle=gate_bundle,
        threshold=float(threshold),
        steering_model=steering_model,
    )

    good_mask = per_input["false_pass"].astype(int) == 0
    bad_mask = per_input["false_pass"].astype(int) == 1
    mean_entropy_good = _safe_float((per_input.loc[good_mask, "dras_entropy_after"] - per_input.loc[good_mask, "baseline_entropy"]).mean()) if "dras_entropy_after" in per_input.columns and int(good_mask.sum()) else float("nan")
    mean_entropy_bad = _safe_float((per_input.loc[bad_mask, "dras_entropy_after"] - per_input.loc[bad_mask, "baseline_entropy"]).mean()) if "dras_entropy_after" in per_input.columns and int(bad_mask.sum()) else float("nan")

    verdict = "dras_not_better_than_abstain"
    dras_row = comparison[comparison["condition"] == "dras"]
    abstain_row = comparison[comparison["condition"] == "detector_only_abstain"]
    if not dras_row.empty and not abstain_row.empty:
        d = dras_row.iloc[0]
        a = abstain_row.iloc[0]
        if float(d["answered_false_pass_rate"]) < float(a["answered_false_pass_rate"]) and float(d["false_fail_rate"]) < 0.03:
            verdict = "dras_beats_abstain"

    train_history_df = pd.DataFrame(history)
    per_input.to_csv(out_root / "per_input_margins.csv", index=False)
    comparison.to_csv(out_root / "confirmatory_comparison.csv", index=False)
    train_history_df.to_csv(out_root / "training_history.csv", index=False)
    torch.save(steering_model.state_dict(), out_root / "dras_model.pt")
    _write_json(out_root / "alpha_by_layer.json", {str(layer): float(steering_model.alphas[idx].detach().cpu().item()) for idx, layer in enumerate(steering_model.layer_indices)})
    _write_json(out_root / "per_layer_steering_pca.json", per_layer_pca)
    _write_json(out_root / "kl_divergence_clean.json", {"mean_entropy_delta_good": mean_entropy_good, "mean_entropy_delta_bad": mean_entropy_bad})
    if "dras_norm_total" in per_input.columns:
        norms = per_input.loc[per_input["gate_decision"].astype(int) == 1, "dras_norm_total"].astype(float).to_numpy()
    else:
        norms = np.asarray([], dtype=float)
    _write_json(
        out_root / "steering_norm_distribution.json",
        {
            "mean": _safe_float(np.mean(norms)) if norms.size else float("nan"),
            "median": _safe_float(np.median(norms)) if norms.size else float("nan"),
            "p90": _safe_float(np.percentile(norms, 90)) if norms.size else float("nan"),
            "n": int(norms.size),
        },
    )
    if not train_history_df.empty:
        fig, ax = plt.subplots(figsize=(8, 5))
        for col in ["correction_loss", "preservation_loss", "kl_loss", "sparsity_loss"]:
            if col in train_history_df.columns:
                ax.plot(train_history_df["step"], train_history_df[col], label=col)
        ax.set_title("DRAS training losses")
        ax.set_xlabel("step")
        ax.set_ylabel("loss")
        ax.legend()
        fig.tight_layout()
        fig.savefig(out_root / "correction_vs_preservation_curve.png", dpi=180)
        plt.close(fig)

    summary = {
        "status": "trained",
        "version": "dras_v1",
        "verdict": verdict,
        "matching_diagnostics": halu_diag,
        "gate": {
            "threshold": float(threshold),
            "calibration_auroc": float(gate_bundle.get("calibration_auroc", float("nan"))),
            "calibration_auprc": float(gate_bundle.get("calibration_auprc", float("nan"))),
        },
        "rank": int(rank),
        "active_layer_start": int(LAYER_START),
        "active_layer_end": int(model_probe.num_layers) - 1,
        "mean_entropy_delta_good": mean_entropy_good,
        "mean_entropy_delta_bad": mean_entropy_bad,
    }
    _write_json(out_root / "summary.json", summary)
    _write_json(out_root / "selected_trial_report.json", {**summary, "confirmatory_rows": comparison.to_dict(orient="records")})
    return DRASArtifacts(summary=summary, comparison=comparison, per_input=per_input, train_history=train_history_df)
