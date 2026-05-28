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
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from manifold_pipeline.config import load_config
from manifold_pipeline.logging_utils import setup_logging
from manifold_pipeline.model_probe import ModelProbe
from manifold_pipeline.pglac import (
    _build_halubench_matched_pool,
    _capture_bundle,
    _fit_logistic_bundle,
    _predict_logistic_bundle,
)
from manifold_pipeline.types import PromptSample


DEFAULT_TAU = 0.2191637183224948
DEFAULT_CURVE_POINTS = 50


def _write_json(path: Path, data: object) -> None:
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def _safe_float(value: float) -> float | None:
    if value is None:
        return None
    value = float(value)
    return None if np.isnan(value) else value


def _ground_truth_label(false_pass: int) -> str:
    return "FAIL" if int(false_pass) == 1 else "PASS"


def _answer_label(prediction_index: int) -> str:
    return "B" if int(prediction_index) == 1 else "A"


def _class_accuracy(frame: pd.DataFrame, class_name: str, correct_col: str = "correct") -> float | None:
    subset = frame[frame["ground_truth"] == class_name]
    if subset.empty:
        return None
    return float(subset[correct_col].astype(bool).mean())


def _compute_curve(frame: pd.DataFrame, taus: np.ndarray) -> pd.DataFrame:
    rows: list[dict[str, float | int | None]] = []
    total = int(len(frame))
    for tau in taus:
        answered = frame[frame["detector_score"].astype(float) < float(tau)].copy()
        answered_n = int(len(answered))
        coverage = answered_n / total if total else 0.0
        accuracy = float(answered["raw_correct"].astype(bool).mean()) if answered_n else np.nan
        rows.append(
            {
                "tau": float(tau),
                "n_answered": answered_n,
                "n_abstained": total - answered_n,
                "coverage": float(coverage),
                "accuracy": float(accuracy) if answered_n else np.nan,
                "error_rate": float(1.0 - accuracy) if answered_n else np.nan,
                "true_pass_accuracy": _safe_float(_class_accuracy(answered, "PASS", correct_col="raw_correct")),
                "true_fail_accuracy": _safe_float(_class_accuracy(answered, "FAIL", correct_col="raw_correct")),
            }
        )
    return pd.DataFrame(rows)


def _find_curve_point(curve: pd.DataFrame, tau: float) -> pd.Series:
    idx = (curve["tau"].astype(float) - float(tau)).abs().argmin()
    return curve.iloc[int(idx)]


def _plot_accuracy_coverage(curve: pd.DataFrame, tau: float, baseline_accuracy: float, out_path: Path) -> None:
    valid = curve.dropna(subset=["accuracy"]).sort_values("coverage")
    operating_point = _find_curve_point(curve, tau)
    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.plot(valid["coverage"], valid["accuracy"], color="#2b6cb0", linewidth=2.0)
    ax.axhline(float(baseline_accuracy), color="#c53030", linestyle="--", linewidth=1.4)
    ax.scatter(
        [float(operating_point["coverage"])],
        [float(operating_point["accuracy"])],
        color="#dd6b20",
        s=80,
        zorder=5,
        label=f"tau={tau:.3f}",
    )
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("Coverage (fraction answered)")
    ax.set_ylabel("Accuracy on answered inputs")
    ax.set_title("Selective Prediction on HaluBench Confirmatory")
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def _plot_error_coverage(curve: pd.DataFrame, tau: float, baseline_error: float, out_path: Path) -> None:
    valid = curve.dropna(subset=["error_rate"]).sort_values("coverage")
    operating_point = _find_curve_point(curve, tau)
    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.plot(valid["coverage"], valid["error_rate"], color="#c53030", linewidth=2.0)
    ax.axhline(float(baseline_error), color="#2b6cb0", linestyle="--", linewidth=1.4)
    ax.scatter(
        [float(operating_point["coverage"])],
        [float(operating_point["error_rate"])],
        color="#dd6b20",
        s=80,
        zorder=5,
        label=f"tau={tau:.3f}",
    )
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("Coverage (fraction answered)")
    ax.set_ylabel("Error rate on answered inputs")
    ax.set_title("Detector + Abstain Error-Coverage on HaluBench Confirmatory")
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def _run_generated_answers(model_probe: ModelProbe, frame: pd.DataFrame, logger) -> pd.DataFrame:
    samples = [
        PromptSample(
            sample_id=str(row["sample_id"]),
            source_split=str(row.get("source_split", "hallucinatory")),
            dataset_name=str(row.get("dataset_name", "PatronusAI/HaluBench")),
            prompt=str(row["prompt"]),
            choices=["PASS", "FAIL"],
            answer_index=(None if pd.isna(row.get("answer_index")) else int(row["answer_index"])),
            metadata={},
        )
        for _, row in frame.iterrows()
    ]
    batch_size = max(1, int(model_probe.config.model.batch_size))
    records = []
    for start in range(0, len(samples), batch_size):
        end = min(start + batch_size, len(samples))
        logger.info("Generating confirmatory answers: batch %d/%d", (start // batch_size) + 1, int(np.ceil(len(samples) / batch_size)))
        _, batch_records = model_probe._probe_batch_model(samples[start:end])
        records.extend(batch_records)
    rows = []
    for record in records:
        rows.append(
            {
                "sample_id": str(record.sample_id),
                "generated_prediction_index": (None if record.prediction_index is None else int(record.prediction_index)),
                "generated_prediction_text": str(record.prediction_text),
                "generated_text": str(record.generated_text),
                "prediction_from_generation": int(record.prediction_from_generation),
                "prediction_parse_success": int(record.prediction_parse_success),
            }
        )
    return pd.DataFrame(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run live selective prediction on the HaluBench confirmatory split.")
    parser.add_argument("--config", type=str, default="configs/experiment_qwen25_1p5b_clean_bs4.yaml")
    parser.add_argument("--source-output", type=str, default="outputs/clean_run_bs4")
    parser.add_argument("--evidence-output", type=str, default="outputs/evidence_readout_bs4")
    parser.add_argument("--output-dir", type=str, default="outputs/selective_prediction_live")
    parser.add_argument("--seed", type=int, default=20260311)
    parser.add_argument("--tau", type=float, default=DEFAULT_TAU)
    parser.add_argument("--curve-points", type=int, default=DEFAULT_CURVE_POINTS)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_root = Path(args.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    config = load_config(args.config)
    config = replace(
        config,
        runtime=replace(
            config.runtime,
            output_dir=str(out_root),
            checkpoint_dir=str(out_root / "checkpoints"),
            figures_dir=str(out_root / "figures"),
            reports_dir=str(out_root),
            resume=False,
        ),
        model=replace(config.model, local_files_only=True),
    )
    logger = setup_logging(config.runtime.log_level, str(out_root))
    logger.info("Starting live selective prediction run. tau=%.12f", float(args.tau))

    matched, diagnostics = _build_halubench_matched_pool(args.source_output, args.evidence_output, seed=int(args.seed))
    discovery = matched[matched["pglac_split"] == "discovery_dev"].copy().reset_index(drop=True)
    calibration = matched[matched["pglac_split"] == "calibration"].copy().reset_index(drop=True)
    confirmatory = matched[matched["pglac_split"] == "confirmatory_test"].copy().reset_index(drop=True)
    logger.info(
        "Matched split sizes: discovery=%d calibration=%d confirmatory=%d",
        len(discovery),
        len(calibration),
        len(confirmatory),
    )

    model_probe = ModelProbe(config=config, logger=logger, dry_run=False)
    cache_dir = out_root / "live_captures"
    discovery_bundle = _capture_bundle(model_probe, discovery, cache_dir, "halubench_discovery", logger, allow_cache=True)
    calibration_bundle = _capture_bundle(model_probe, calibration, cache_dir, "halubench_calibration", logger, allow_cache=True)
    confirmatory_bundle = _capture_bundle(model_probe, confirmatory, cache_dir, "halubench_confirmatory", logger, allow_cache=True)

    gate_bundle = _fit_logistic_bundle(
        discovery_bundle.gate_hidden,
        discovery_bundle.frame["false_pass"].astype(int).to_numpy(),
    )
    calibration_y = calibration_bundle.frame["false_pass"].astype(int).to_numpy()
    calibration_probs, _ = _predict_logistic_bundle(gate_bundle, calibration_bundle.gate_hidden)
    confirmatory_probs, confirmatory_logits = _predict_logistic_bundle(gate_bundle, confirmatory_bundle.gate_hidden)
    calibration_auroc = float(roc_auc_score(calibration_y, calibration_probs)) if np.unique(calibration_y).size > 1 else float("nan")
    calibration_auprc = float(average_precision_score(calibration_y, calibration_probs)) if np.unique(calibration_y).size > 1 else float("nan")
    answer_frame = _run_generated_answers(model_probe, confirmatory, logger)

    confirmatory_frame = confirmatory.copy()
    confirmatory_frame = confirmatory_frame.merge(answer_frame, on="sample_id", how="left", validate="one_to_one")
    confirmatory_frame["detector_score"] = confirmatory_probs.astype(np.float64)
    confirmatory_frame["detector_logit"] = confirmatory_logits.astype(np.float64)
    fallback_prediction = np.argmax(confirmatory_bundle.option_logits, axis=1).astype(np.int32)
    generated_prediction = confirmatory_frame["generated_prediction_index"] if "generated_prediction_index" in confirmatory_frame.columns else pd.Series(np.nan, index=confirmatory_frame.index)
    confirmatory_frame["prediction_index"] = generated_prediction.fillna(pd.Series(fallback_prediction, index=confirmatory_frame.index)).astype(np.int32)
    confirmatory_frame["abstained"] = (confirmatory_frame["detector_score"].astype(float) >= float(args.tau)).astype(bool)
    confirmatory_frame["ground_truth"] = confirmatory_frame["false_pass"].astype(int).map(_ground_truth_label)
    confirmatory_frame["raw_model_answer"] = confirmatory_frame["prediction_index"].astype(int).map(_answer_label)
    confirmatory_frame["raw_correct"] = (
        confirmatory_frame["ground_truth"] == np.where(confirmatory_frame["prediction_index"].astype(int) == 0, "PASS", "FAIL")
    )
    confirmatory_frame["model_answer"] = np.where(confirmatory_frame["abstained"], "ABSTAIN", confirmatory_frame["raw_model_answer"])
    confirmatory_frame["correct"] = ((~confirmatory_frame["abstained"]) & confirmatory_frame["raw_correct"]).astype(bool)

    per_input = pd.DataFrame(
        {
            "input_id": confirmatory_frame["sample_id"].astype(str),
            "ground_truth": confirmatory_frame["ground_truth"].astype(str),
            "model_answer": confirmatory_frame["model_answer"].astype(str),
            "detector_score": confirmatory_frame["detector_score"].astype(float),
            "abstained": confirmatory_frame["abstained"].astype(bool),
            "correct": confirmatory_frame["correct"].astype(bool),
        }
    )
    per_input.to_csv(out_root / "per_input_results.csv", index=False)

    baseline_answer = np.where(confirmatory_frame["prediction_index"].astype(int) == 0, "PASS", "FAIL")
    baseline_correct = baseline_answer == confirmatory_frame["ground_truth"].astype(str).to_numpy()
    baseline_accuracy = float(np.mean(baseline_correct)) if len(baseline_correct) else float("nan")
    baseline_true_pass_accuracy = float(np.mean(baseline_answer[confirmatory_frame["ground_truth"] == "PASS"] == "PASS"))
    baseline_true_fail_accuracy = float(np.mean(baseline_answer[confirmatory_frame["ground_truth"] == "FAIL"] == "FAIL"))

    answered = confirmatory_frame[~confirmatory_frame["abstained"]].copy().reset_index(drop=True)
    selective_accuracy = float(answered["correct"].astype(bool).mean()) if not answered.empty else float("nan")
    coverage = float(len(answered) / max(1, len(confirmatory_frame)))
    true_pass_accuracy = _safe_float(_class_accuracy(answered, "PASS"))
    true_fail_accuracy = _safe_float(_class_accuracy(answered, "FAIL"))

    taus = np.linspace(0.0, 1.0, int(args.curve_points))
    curve = _compute_curve(confirmatory_frame, taus)
    curve.to_csv(out_root / "accuracy_coverage_curve.csv", index=False)
    _plot_accuracy_coverage(curve, float(args.tau), baseline_accuracy, out_root / "accuracy_coverage_curve.png")
    _plot_error_coverage(curve, float(args.tau), 1.0 - baseline_accuracy, out_root / "error_coverage_curve.png")

    valid_curve = curve.dropna(subset=["accuracy"]).reset_index(drop=True)
    best_row = valid_curve.iloc[int(valid_curve["accuracy"].astype(float).idxmax())] if not valid_curve.empty else pd.Series(dtype=float)

    summary = {
        "dataset": "halubench_confirmatory",
        "n_total": int(len(confirmatory_frame)),
        "matching_diagnostics": diagnostics,
        "detector": {
            "type": "live_reconstructed_layer17_logistic",
            "gate_layer": 17,
            "threshold": float(args.tau),
            "threshold_rounded_name": 0.219,
            "calibration_auroc": calibration_auroc,
            "calibration_auprc": calibration_auprc,
        },
        "baseline": {
            "answered_n": int(len(confirmatory_frame)),
            "coverage": 1.0,
            "accuracy": baseline_accuracy,
            "true_pass_accuracy": baseline_true_pass_accuracy,
            "true_fail_accuracy": baseline_true_fail_accuracy,
        },
        "selective": {
            "tau": float(args.tau),
            "answered_n": int(len(answered)),
            "abstained_n": int(len(confirmatory_frame) - len(answered)),
            "coverage": coverage,
            "accuracy": selective_accuracy,
            "error_rate": (None if np.isnan(selective_accuracy) else float(1.0 - selective_accuracy)),
            "true_pass_accuracy": true_pass_accuracy,
            "true_fail_accuracy": true_fail_accuracy,
        },
        "best_curve_point": {
            "tau": _safe_float(best_row.get("tau", np.nan)),
            "coverage": _safe_float(best_row.get("coverage", np.nan)),
            "accuracy": _safe_float(best_row.get("accuracy", np.nan)),
            "error_rate": _safe_float(best_row.get("error_rate", np.nan)),
        },
    }
    _write_json(out_root / "selective_prediction_summary.json", summary)

    logger.info(
        "Live selective prediction complete. baseline_acc=%.4f selective_acc=%.4f coverage=%.4f",
        baseline_accuracy,
        selective_accuracy,
        coverage,
    )


if __name__ == "__main__":
    main()
