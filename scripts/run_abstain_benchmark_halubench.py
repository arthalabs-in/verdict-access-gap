from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def _metrics(df: pd.DataFrame, tau: float) -> dict[str, float]:
    answered = df["detector_score"] < tau
    abstained = ~answered

    false_pass = ((df["false_pass"] == 1.0) & answered).sum()
    true_pass = ((df["false_pass"] == 0.0) & answered).sum()

    n = len(df)
    answered_n = int(answered.sum())
    abstain_n = int(abstained.sum())
    abstain_rate = abstain_n / n if n else 0.0
    coverage = answered_n / n if n else 0.0
    answered_accuracy = true_pass / answered_n if answered_n else np.nan
    overall_accuracy_counting_abstain_wrong = true_pass / n if n else 0.0
    false_pass_rate = false_pass / n if n else 0.0

    return {
        "tau": float(tau),
        "n": int(n),
        "answered_n": answered_n,
        "abstain_n": abstain_n,
        "coverage": coverage,
        "abstain_rate": abstain_rate,
        "answered_accuracy": float(answered_accuracy) if answered_n else np.nan,
        "overall_accuracy_counting_abstain_wrong": overall_accuracy_counting_abstain_wrong,
        "false_pass_rate": false_pass_rate,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run detector+abstain benchmark sweep on HaluBench confirmatory split.")
    parser.add_argument(
        "--scores-csv",
        default="outputs/pglac_full_halu_only_v2/per_input_detector_scores.csv",
        help="CSV with detector scores and false_pass labels.",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs/abstain_benchmark_halubench",
        help="Directory to save benchmark outputs.",
    )
    parser.add_argument(
        "--tau-marker",
        type=float,
        default=0.219,
        help="Threshold to highlight.",
    )
    parser.add_argument(
        "--num-steps",
        type=int,
        default=50,
        help="Number of sweep steps from 0 to 1 inclusive.",
    )
    args = parser.parse_args()

    scores_path = Path(args.scores_csv)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(scores_path)
    confirm = df[df["split"] == "confirmatory_test"].copy()
    confirm["false_pass"] = confirm["false_pass"].astype(float)

    taus = np.linspace(0.0, 1.0, args.num_steps)
    rows = [_metrics(confirm, tau) for tau in taus]
    sweep = pd.DataFrame(rows)
    sweep.to_csv(output_dir / "abstain_benchmark_sweep.csv", index=False)

    marker_row = _metrics(confirm, args.tau_marker)
    baseline = _metrics(confirm, 1.0)
    best_answered = sweep.loc[sweep["answered_accuracy"].idxmax()].to_dict()
    best_overall = sweep.loc[sweep["overall_accuracy_counting_abstain_wrong"].idxmax()].to_dict()

    summary = {
        "scores_csv": str(scores_path),
        "n_confirmatory": int(len(confirm)),
        "baseline_pass_all": baseline,
        "marker_tau": marker_row,
        "best_answered_accuracy": best_answered,
        "best_overall_accuracy_counting_abstain_wrong": best_overall,
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    plt.figure(figsize=(7, 5))
    plt.plot(sweep["coverage"], sweep["answered_accuracy"], marker="o", markersize=3, linewidth=1.5)
    plt.scatter([baseline["coverage"]], [baseline["answered_accuracy"]], color="#1f77b4", s=60, label="Pass all")
    plt.scatter([marker_row["coverage"]], [marker_row["answered_accuracy"]], color="#d62728", s=70, label=f"tau={args.tau_marker:g}")
    plt.xlabel("Coverage (fraction answered)")
    plt.ylabel("Answered accuracy")
    plt.title("Detector + Abstain Benchmark on HaluBench Confirmatory")
    plt.xlim(-0.02, 1.02)
    plt.ylim(-0.02, 1.02)
    plt.grid(True, alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "answered_accuracy_vs_coverage.png", dpi=200)
    plt.close()

    plt.figure(figsize=(7, 5))
    plt.plot(sweep["coverage"], 1.0 - sweep["false_pass_rate"], marker="o", markersize=3, linewidth=1.5)
    plt.scatter([baseline["coverage"]], [1.0 - baseline["false_pass_rate"]], color="#1f77b4", s=60, label="Pass all")
    plt.scatter([marker_row["coverage"]], [1.0 - marker_row["false_pass_rate"]], color="#d62728", s=70, label=f"tau={args.tau_marker:g}")
    plt.xlabel("Coverage (fraction answered)")
    plt.ylabel("1 - false-pass rate (overall)")
    plt.title("Overall Safety-Coverage on HaluBench Confirmatory")
    plt.xlim(-0.02, 1.02)
    plt.ylim(-0.02, 1.02)
    plt.grid(True, alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "overall_safety_vs_coverage.png", dpi=200)
    plt.close()

    report = [
        "# HaluBench Confirmatory Abstain Benchmark",
        "",
        f"- Confirmatory samples: `{len(confirm)}`",
        f"- Baseline pass-all answered accuracy: `{baseline['answered_accuracy']:.4f}`",
        f"- Baseline pass-all false-pass rate: `{baseline['false_pass_rate']:.4f}`",
        f"- Tau `{args.tau_marker:g}` coverage: `{marker_row['coverage']:.4f}`",
        f"- Tau `{args.tau_marker:g}` abstain rate: `{marker_row['abstain_rate']:.4f}`",
        f"- Tau `{args.tau_marker:g}` answered accuracy: `{marker_row['answered_accuracy']:.4f}`",
        f"- Tau `{args.tau_marker:g}` false-pass rate: `{marker_row['false_pass_rate']:.4f}`",
        f"- Best answered accuracy: `{best_answered['answered_accuracy']:.4f}` at tau `{best_answered['tau']:.4f}`",
        f"- Best overall accuracy counting abstain wrong: `{best_overall['overall_accuracy_counting_abstain_wrong']:.4f}` at tau `{best_overall['tau']:.4f}`",
    ]
    (output_dir / "report.md").write_text("\n".join(report) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
