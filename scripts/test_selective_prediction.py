"""
Live end-to-end selective prediction evaluation on HaluBench.

Two modes:

  matched_pairs (default)
    Evaluates on the internal confirmatory split (40% test, 50/50 balanced
    by matched-pair construction). Useful for comparing across own methods.

  full_halubench
    Evaluates on ALL rows in sample_level_metrics.csv at the natural class
    balance. Directly comparable to published HaluBench leaderboard results.
    No model loading needed — uses pre-computed detector scores from
    best_layer_probe_prob. Reports accuracy, F1, AUROC, and selective
    prediction curves.

Usage:
    # Matched-pairs mode (default) — runs live forward passes
    python scripts/test_selective_prediction.py \\
        --config configs/experiment_qwen25_1p5b_clean_bs4.yaml \\
        --source-output outputs/clean_run_bs4 \\
        --evidence-output outputs/evidence_readout_bs4 \\
        --output-dir outputs/selective_prediction_live

    # Full HaluBench mode (leaderboard-comparable) — no GPU needed
    python scripts/test_selective_prediction.py \\
        --evidence-output outputs/evidence_readout_bs4 \\
        --output-dir outputs/selective_prediction_full_halu \\
        --mode full_halubench
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import auc, f1_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from manifold_pipeline.config import load_config
from manifold_pipeline.logging_utils import setup_logging
from manifold_pipeline.model_probe import ModelProbe
from manifold_pipeline.pglac import (
    _build_gate_model,
    _build_halubench_matched_pool,
    _capture_bundle,
    _prepare_gate_scores,
    _policy_metrics,
)


N_THRESHOLD_STEPS = 50


def _write_json(path: Path, data: object) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def _compute_accuracy_coverage_curve(
    y_true: np.ndarray,
    pred: np.ndarray,
    detector_scores: np.ndarray,
    n_steps: int = N_THRESHOLD_STEPS,
) -> pd.DataFrame:
    """
    Sweep τ from 0 to 1. At each τ:
        - answered = inputs where detector_score < τ  (score low → not flagged → answered)
        - abstained = inputs where detector_score ≥ τ (score high → flagged → abstained)
        - coverage = answered / total
        - accuracy = correct among answered / answered
    """
    thresholds = np.linspace(0.0, 1.0, n_steps + 1)
    rows = []
    n_total = len(y_true)
    for tau in thresholds:
        answered_mask = detector_scores < float(tau)
        n_answered = int(answered_mask.sum())
        coverage = n_answered / max(1, n_total)
        if n_answered == 0:
            rows.append({"tau": float(tau), "n_answered": 0, "n_abstained": n_total,
                         "coverage": 0.0, "accuracy": float("nan"), "f1": float("nan"),
                         "error_rate": float("nan"), "false_pass_rate_answered": float("nan"),
                         "false_fail_rate_answered": float("nan")})
            continue
        correct = (y_true[answered_mask] == pred[answered_mask].astype(int))
        accuracy = float(correct.mean())
        f1 = float(f1_score(y_true[answered_mask], pred[answered_mask].astype(int), zero_division=0))
        fp = ((y_true[answered_mask] == 1) & (pred[answered_mask] == 0))
        ff = ((y_true[answered_mask] == 0) & (pred[answered_mask] == 1))
        rows.append({
            "tau": float(tau), "n_answered": n_answered, "n_abstained": n_total - n_answered,
            "coverage": coverage, "accuracy": accuracy, "f1": f1, "error_rate": 1.0 - accuracy,
            "false_pass_rate_answered": float(fp.mean()),
            "false_fail_rate_answered": float(ff.mean()),
        })
    return pd.DataFrame(rows)


def _find_operating_point(curve: pd.DataFrame, tau: float) -> pd.Series:
    idx = (curve["tau"] - tau).abs().argmin()
    return curve.iloc[idx]


def _plot_accuracy_coverage(curve: pd.DataFrame, operating_tau: float,
                             baseline_accuracy: float, out_path: Path) -> None:
    op = _find_operating_point(curve, operating_tau)
    valid = curve.dropna(subset=["accuracy"])
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.plot(valid["coverage"], valid["accuracy"], color="#4C8EF7", linewidth=2.5, label="Selective accuracy")
    ax.axhline(baseline_accuracy, color="#E05C5C", linewidth=1.5, linestyle="--",
               label=f"Baseline (no abstain): {baseline_accuracy:.3f}")
    ax.scatter([op["coverage"]], [op["accuracy"]], color="#F7A84C", s=120, zorder=5,
               label=f"Op. point τ={operating_tau:.3f}  cov={op['coverage']:.3f}  acc={op['accuracy']:.3f}")
    ax.set_xlabel("Coverage (fraction answered)", fontsize=13)
    ax.set_ylabel("Accuracy on answered inputs", fontsize=13)
    ax.set_title("Selective Prediction: Accuracy–Coverage Curve\nQwen2.5-1.5B + Hidden-State Detector on HaluBench", fontsize=13)
    ax.legend(fontsize=11); ax.set_xlim(0, 1.05); ax.set_ylim(0, 1.05); ax.grid(True, alpha=0.3)
    fig.tight_layout(); fig.savefig(out_path, dpi=180); plt.close(fig)


def _plot_error_coverage(curve: pd.DataFrame, operating_tau: float,
                          baseline_error: float, out_path: Path) -> None:
    op = _find_operating_point(curve, operating_tau)
    valid = curve.dropna(subset=["error_rate"])
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.plot(valid["coverage"], valid["error_rate"], color="#E05C5C", linewidth=2.5, label="Error rate on answered")
    ax.axhline(baseline_error, color="#4C8EF7", linewidth=1.5, linestyle="--",
               label=f"Baseline (no abstain): {baseline_error:.3f}")
    ax.scatter([op["coverage"]], [op["error_rate"]], color="#F7A84C", s=120, zorder=5,
               label=f"Op. point τ={operating_tau:.3f}  cov={op['coverage']:.3f}  err={op['error_rate']:.3f}")
    ax.set_xlabel("Coverage (fraction answered)", fontsize=13)
    ax.set_ylabel("Error rate on answered inputs", fontsize=13)
    ax.set_title("Selective Prediction: Error–Coverage Curve\nQwen2.5-1.5B + Hidden-State Detector on HaluBench", fontsize=13)
    ax.legend(fontsize=11); ax.set_xlim(0, 1.05); ax.set_ylim(0, 1.05); ax.grid(True, alpha=0.3)
    fig.tight_layout(); fig.savefig(out_path, dpi=180); plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Live selective prediction evaluation on HaluBench.")
    parser.add_argument("--config", type=str, default="configs/experiment_qwen25_1p5b_clean_bs4.yaml")
    parser.add_argument("--source-output", type=str, default="outputs/clean_run_bs4")
    parser.add_argument("--evidence-output", type=str, default="outputs/evidence_readout_bs4")
    parser.add_argument("--output-dir", type=str, default="outputs/selective_prediction_live")
    parser.add_argument("--seed", type=int, default=20260311)
    parser.add_argument("--n-threshold-steps", type=int, default=N_THRESHOLD_STEPS)
    parser.add_argument(
        "--mode", type=str, choices=["matched_pairs", "full_halubench"],
        default="matched_pairs",
        help=(
            "matched_pairs: internal 50/50 confirmatory split (default, needs GPU). "
            "full_halubench: all HaluBench rows at natural class balance, "
            "no GPU needed, leaderboard-comparable."
        ),
    )
    return parser.parse_args()


# ── Full HaluBench mode (leaderboard-comparable) ────────────────────────────

def _run_full_halubench(args: argparse.Namespace, out_root: Path) -> None:
    """
    Evaluate on all rows in sample_level_metrics.csv.
    No model loading — uses pre-computed best_layer_probe_prob as detector score.
    gold_hallucinated=1 → answer IS hallucinated (FAIL).
    prediction_index=1 → model predicted FAIL (B).
    """
    import logging
    log = logging.getLogger("manifold_pipeline")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | manifold_pipeline | %(message)s")

    csv_path = Path(args.evidence_output) / "sample_level_metrics.csv"
    log.info("Loading full HaluBench from %s", csv_path)
    df = pd.read_csv(csv_path)

    y_gold    = df["gold_hallucinated"].astype(int).to_numpy()   # 1 = hallucination
    y_pred    = df["prediction_index"].astype(int).to_numpy()    # 1 = predicted FAIL
    probe_score = df["best_layer_probe_prob"].astype(float).to_numpy()  # detector

    # Drop rows with NaN detector scores (e.g. outputs where probe failed)
    valid_mask = np.isfinite(probe_score)
    n_dropped = int((~valid_mask).sum())
    if n_dropped:
        log.warning("Dropping %d rows with NaN probe score", n_dropped)
    y_gold = y_gold[valid_mask]
    y_pred = y_pred[valid_mask]
    probe_score = probe_score[valid_mask]

    n_total = len(y_gold)
    n_pos   = int(y_gold.sum())
    n_neg   = n_total - n_pos
    log.info("Full HaluBench: n=%d hallucinated=%d (%.1f%%) faithful=%d (%.1f%%)",
             n_total, n_pos, 100*n_pos/n_total, n_neg, 100*n_neg/n_total)

    # ── Baseline: raw model, no detector ─────────────────────────────────────
    baseline_acc = float((y_gold == y_pred).mean())
    baseline_f1  = float(f1_score(y_gold, y_pred, zero_division=0))
    # Detector measures how well probe_score predicts hallucination
    detector_auroc = float(roc_auc_score(y_gold, probe_score)) if np.unique(y_gold).size > 1 else float("nan")
    detector_auprc_note = "use sklearn.metrics.average_precision_score for AUPRC"
    from sklearn.metrics import average_precision_score
    detector_auprc = float(average_precision_score(y_gold, probe_score)) if np.unique(y_gold).size > 1 else float("nan")

    log.info("Baseline — acc=%.4f  F1=%.4f  detector_AUROC=%.4f  detector_AUPRC=%.4f",
             baseline_acc, baseline_f1, detector_auroc, detector_auprc)

    # ── Sweep ─────────────────────────────────────────────────────────────────
    # At τ: abstain on inputs WHERE probe_score >= τ
    log.info("Sweeping accuracy-coverage curve (%d steps)...", args.n_threshold_steps)
    curve = _compute_accuracy_coverage_curve(y_gold, y_pred, probe_score, n_steps=args.n_threshold_steps)
    curve.to_csv(out_root / "accuracy_coverage_curve_full.csv", index=False)

    # Operating point closest to 45.6% coverage (same as matched-pairs op point)
    valid = curve.dropna(subset=["accuracy"])
    op = valid.iloc[(valid["coverage"] - 0.456).abs().argmin()] if not valid.empty else pd.Series(dtype=float)
    best = valid.iloc[valid["accuracy"].argmax()] if not valid.empty else pd.Series(dtype=float)

    op_tau = float(op.get("tau", float("nan")))
    _plot_accuracy_coverage(curve, op_tau, baseline_acc, out_root / "accuracy_coverage_curve_full.png")
    _plot_error_coverage(curve, op_tau, 1.0 - baseline_acc, out_root / "error_coverage_curve_full.png")

    summary = {
        "mode": "full_halubench",
        "n_total": n_total,
        "n_dropped_nan": n_dropped,
        "class_balance": {
            "n_hallucinated": n_pos, "n_faithful": n_neg,
            "pct_hallucinated": float(n_pos / n_total),
        },
        "baseline": {
            "accuracy": baseline_acc, "f1": baseline_f1,
            "error_rate": 1.0 - baseline_acc,
        },
        "detector": {
            "probe_auroc": detector_auroc,
            "probe_auprc": detector_auprc,
        },
        "operating_point_approx45pct_coverage": {
            "tau": float(op.get("tau", float("nan"))),
            "coverage": float(op.get("coverage", float("nan"))),
            "accuracy": float(op.get("accuracy", float("nan"))),
            "f1": float(op.get("f1", float("nan"))),
        },
        "best_sweep_point": {
            "tau": float(best.get("tau", float("nan"))),
            "coverage": float(best.get("coverage", float("nan"))),
            "accuracy": float(best.get("accuracy", float("nan"))),
            "f1": float(best.get("f1", float("nan"))),
        },
    }
    _write_json(out_root / "selective_prediction_summary.json", summary)

    print("\n" + "=" * 70)
    print("SELECTIVE PREDICTION — FULL HALUBENCH (LEADERBOARD-COMPARABLE)")
    print("=" * 70)
    print(f"  Total rows: {n_total}  |  hallucinated: {n_pos} ({100*n_pos/n_total:.1f}%)  |  faithful: {n_neg} ({100*n_neg/n_total:.1f}%)")
    print(f"  Model baseline (no detector): acc={baseline_acc:.4f}  F1={baseline_f1:.4f}")
    print(f"  Detector (probe_score → gold label): AUROC={detector_auroc:.4f}  AUPRC={detector_auprc:.4f}")
    print(f"  At ~{float(op.get('coverage', 0)):.1%} coverage:")
    print(f"    accuracy = {float(op.get('accuracy', float('nan'))):.4f}  F1 = {float(op.get('f1', float('nan'))):.4f}")
    print(f"  Best sweep: τ={float(best.get('tau', float('nan'))):.4f}  cov={float(best.get('coverage', float('nan'))):.4f}  acc={float(best.get('accuracy', float('nan'))):.4f}")
    print("=" * 70 + "\n")
    log.info("Full HaluBench eval complete. See %s", out_root)


# ── Matched-pairs mode (existing, runs live forward passes) ─────────────────

def _run_matched_pairs(args: argparse.Namespace, out_root: Path, config, logger) -> None:
    logger.info("Loading HaluBench matched pool...")
    halu_matched, _ = _build_halubench_matched_pool(args.source_output, args.evidence_output, seed=args.seed)
    halu_discovery    = halu_matched[halu_matched["pglac_split"] == "discovery_dev"].copy().reset_index(drop=True)
    halu_calibration  = halu_matched[halu_matched["pglac_split"] == "calibration"].copy().reset_index(drop=True)
    halu_confirmatory = halu_matched[halu_matched["pglac_split"] == "confirmatory_test"].copy().reset_index(drop=True)
    logger.info("HaluBench splits — discovery: %d  calibration: %d  confirmatory: %d",
                len(halu_discovery), len(halu_calibration), len(halu_confirmatory))

    model_probe = ModelProbe(config=config, logger=logger, dry_run=False)
    cache_dir = out_root / "cache"

    logger.info("Running forward passes on discovery split...")
    discovery_bundle = _capture_bundle(model_probe, halu_discovery, cache_dir, "halubench_discovery", logger)
    logger.info("Running forward passes on calibration split...")
    calibration_bundle = _capture_bundle(model_probe, halu_calibration, cache_dir, "halubench_calibration", logger)
    logger.info("Running forward passes on confirmatory split...")
    confirmatory_bundle = _capture_bundle(model_probe, halu_confirmatory, cache_dir, "halubench_confirmatory", logger)

    logger.info("Building detector gate...")
    gate_bundle, threshold, threshold_sweep = _build_gate_model(discovery_bundle, calibration_bundle)
    threshold_sweep.to_csv(out_root / "gate_threshold_sweep.csv", index=False)
    _write_json(out_root / "gate_config.json", {
        "threshold": float(threshold),
        "calibration_auroc": float(gate_bundle.get("calibration_auroc", float("nan"))),
        "calibration_auprc": float(gate_bundle.get("calibration_auprc", float("nan"))),
    })
    logger.info("Gate: threshold=%.4f  AUROC=%.4f  AUPRC=%.4f",
                threshold, gate_bundle.get("calibration_auroc", float("nan")),
                gate_bundle.get("calibration_auprc", float("nan")))

    confirmatory_frame = _prepare_gate_scores(halu_confirmatory, confirmatory_bundle, gate_bundle, threshold)
    y_true         = confirmatory_frame["false_pass"].astype(int).to_numpy()
    pred           = confirmatory_frame["prediction_index"].astype(int).to_numpy()
    scores         = confirmatory_frame["detector_score"].astype(float).to_numpy()
    gate_decisions = confirmatory_frame["gate_decision"].astype(int).to_numpy()

    per_input = confirmatory_frame[["sample_id", "false_pass", "prediction_index",
                                    "detector_score", "detector_logit", "gate_decision",
                                    "baseline_margin", "baseline_entropy"]].copy()
    per_input["abstained"] = (gate_decisions == 1)
    answered_mask = ~per_input["abstained"]
    per_input["correct"] = False
    per_input.loc[answered_mask, "correct"] = (
        per_input.loc[answered_mask, "false_pass"].astype(int) ==
        per_input.loc[answered_mask, "prediction_index"].astype(int)
    )
    per_input.to_csv(out_root / "per_input_results.csv", index=False)
    logger.info("Saved per_input_results.csv (%d rows)", len(per_input))

    n_total           = len(y_true)
    no_abstain        = _policy_metrics(y_true, pred, None, confirmatory_bundle.entropy)
    baseline_accuracy = float((y_true == pred).mean())
    baseline_error    = 1.0 - baseline_accuracy

    abstain_mask  = gate_decisions == 1
    op_metrics    = _policy_metrics(y_true, pred, abstain_mask, confirmatory_bundle.entropy)
    n_answered    = int(op_metrics["answered_n"])
    sel_accuracy  = float(per_input.loc[answered_mask, "correct"].sum() / max(1, n_answered))
    sel_coverage  = float(n_answered / max(1, n_total))
    logger.info("Operating point: τ=%.4f  coverage=%.4f  accuracy=%.4f  answered=%d/%d",
                threshold, sel_coverage, sel_accuracy, n_answered, n_total)

    logger.info("Computing accuracy–coverage curve (%d steps)...", args.n_threshold_steps)
    curve = _compute_accuracy_coverage_curve(y_true, pred, scores, n_steps=args.n_threshold_steps)
    curve.to_csv(out_root / "accuracy_coverage_curve.csv", index=False)

    valid = curve.dropna(subset=["accuracy"]).sort_values("coverage")
    ausc  = float(auc(valid["coverage"].to_numpy(), valid["accuracy"].to_numpy())) if len(valid) > 1 else float("nan")
    valid_rows = curve.dropna(subset=["accuracy"])
    best_row   = valid_rows.iloc[valid_rows["accuracy"].argmax()]

    _plot_accuracy_coverage(curve, threshold, baseline_accuracy, out_root / "accuracy_coverage_curve.png")
    _plot_error_coverage(curve, threshold, baseline_error, out_root / "error_coverage_curve.png")
    logger.info("Saved plots.")

    summary = {
        "mode": "matched_pairs",
        "dataset": "halubench_confirmatory",
        "n_total": n_total,
        "note": "50/50 class balance by matched-pair construction. Not directly comparable to leaderboard. Use --mode full_halubench for that.",
        "gate": {"threshold": float(threshold),
                 "calibration_auroc": float(gate_bundle.get("calibration_auroc", float("nan"))),
                 "calibration_auprc": float(gate_bundle.get("calibration_auprc", float("nan")))},
        "baseline": {"coverage": 1.0, "accuracy": baseline_accuracy, "error_rate": baseline_error,
                     "false_pass_rate": float(no_abstain["false_pass_rate"]),
                     "false_fail_rate": float(no_abstain["false_fail_rate"])},
        "operating_point": {"tau": float(threshold), "n_answered": n_answered,
                            "n_abstained": n_total - n_answered, "coverage": sel_coverage,
                            "selective_accuracy": sel_accuracy,
                            "false_pass_rate": float(op_metrics["false_pass_rate"]),
                            "false_fail_rate": float(op_metrics["false_fail_rate"]),
                            "answered_false_pass_rate": float(op_metrics["answered_false_pass_rate"])},
        "best_sweep_point": {"tau": float(best_row["tau"]), "coverage": float(best_row["coverage"]),
                             "accuracy": float(best_row["accuracy"]), "n_answered": int(best_row["n_answered"])},
        "area_under_selective_curve": ausc,
        "headline": f"At {sel_coverage:.1%} coverage, detector achieves {sel_accuracy:.1%} accuracy vs {baseline_accuracy:.1%} baseline at full coverage.",
    }
    _write_json(out_root / "selective_prediction_summary.json", summary)

    print("\n" + "=" * 60)
    print("SELECTIVE PREDICTION — HALUBENCH CONFIRMATORY SPLIT (50/50)")
    print("=" * 60)
    print(f"  Baseline (full coverage):  accuracy = {baseline_accuracy:.4f}")
    print(f"  Operating point (τ={threshold:.4f}):")
    print(f"    coverage  = {sel_coverage:.4f}  ({n_answered}/{n_total} answered)")
    print(f"    accuracy  = {sel_accuracy:.4f}    error = {1.0 - sel_accuracy:.4f}")
    print(f"  Best sweep: τ={best_row['tau']:.4f}  coverage={best_row['coverage']:.4f}  accuracy={best_row['accuracy']:.4f}")
    print(f"  AUC of accuracy-coverage curve: {ausc:.4f}")
    print("=" * 60)
    print(f"\n  {summary['headline']}\n")
    logger.info("Matched-pairs eval complete. See %s", out_root)


def main() -> None:
    args = parse_args()
    out_root = Path(args.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    if args.mode == "full_halubench":
        _run_full_halubench(args, out_root)
        return

    # matched_pairs mode needs model + config
    config = load_config(args.config)
    config = replace(
        config,
        runtime=replace(config.runtime, output_dir=str(out_root),
                        checkpoint_dir=str(out_root / "checkpoints"),
                        figures_dir=str(out_root / "figures"),
                        reports_dir=str(out_root), resume=False),
        model=replace(config.model, local_files_only=True),
    )
    logger = setup_logging(config.runtime.log_level, str(out_root))
    logger.info("Starting selective prediction eval. mode=%s source=%s evidence=%s output=%s",
                args.mode, args.source_output, args.evidence_output, args.output_dir)
    _run_matched_pairs(args, out_root, config, logger)


if __name__ == "__main__":
    main()
