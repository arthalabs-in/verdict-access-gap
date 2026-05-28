from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def _compute_curve(df: pd.DataFrame, taus: np.ndarray) -> pd.DataFrame:
    rows: list[dict[str, float | int | None]] = []
    total = len(df)
    for tau in taus:
        answered = df[df["detector_score"] < tau]
        answered_n = len(answered)
        coverage = answered_n / total if total else 0.0
        accuracy = float(1.0 - answered["false_pass"].mean()) if answered_n else np.nan
        rows.append(
            {
                "tau": float(tau),
                "answered_n": answered_n,
                "coverage": coverage,
                "accuracy": accuracy,
            }
        )
    return pd.DataFrame(rows)


def _load_policy_points(output_root: Path, selective_marker: dict[str, float | int | None]) -> pd.DataFrame:
    rows: list[dict[str, float | str]] = [
        {
            "policy": "base_qwen_control",
            "source": "selective_curve",
            "coverage": 1.0,
            "accuracy": 0.5,
            "threshold": 1.0,
        },
        {
            "policy": "detector_abstain_tau_0.219",
            "source": "selective_curve",
            "coverage": float(selective_marker["coverage"]),
            "accuracy": float(selective_marker["accuracy"]),
            "threshold": float(selective_marker["tau"]),
        },
    ]

    policy_sources = [
        ("outputs/icas_full_3layers/confirmatory_comparison.csv", "icas_full_3layers"),
        ("outputs/dras_full_halu/confirmatory_comparison.csv", "dras_full_halu"),
    ]
    for rel_path, source_name in policy_sources:
        path = output_root / rel_path
        if not path.exists():
            continue
        df = pd.read_csv(path)
        for _, row in df.iterrows():
            coverage = float(row["answered_n"]) / float(row["n"]) if float(row["n"]) else 0.0
            if row["answered_n"] > 0 and coverage > 0:
                accuracy = 1.0 - (float(row["false_pass_rate"]) + float(row.get("false_fail_rate", 0.0))) / coverage
            else:
                accuracy = np.nan
            rows.append(
                {
                    "policy": str(row["condition"]),
                    "source": source_name,
                    "coverage": coverage,
                    "accuracy": accuracy,
                    "threshold": np.nan,
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute selective prediction accuracy-coverage curve.")
    parser.add_argument(
        "--scores-csv",
        default="outputs/pglac_full_halu_only_v2/per_input_detector_scores.csv",
        help="CSV with detector scores and false_pass labels.",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs/selective_prediction_halubench",
        help="Directory to save outputs.",
    )
    parser.add_argument(
        "--tau-marker",
        type=float,
        default=0.219,
        help="Threshold to highlight on the curve.",
    )
    parser.add_argument(
        "--num-steps",
        type=int,
        default=50,
        help="Number of threshold steps between 0 and 1 inclusive.",
    )
    args = parser.parse_args()

    scores_path = Path(args.scores_csv)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(scores_path)
    confirm = df[df["split"] == "confirmatory_test"].copy()
    confirm["false_pass"] = confirm["false_pass"].astype(float)

    taus = np.linspace(0.0, 1.0, args.num_steps)
    curve = _compute_curve(confirm, taus)
    curve.to_csv(output_dir / "accuracy_coverage_curve.csv", index=False)

    baseline_accuracy = float(1.0 - confirm["false_pass"].mean())
    baseline_coverage = 1.0

    marker_answered = confirm[confirm["detector_score"] < args.tau_marker]
    marker_coverage = len(marker_answered) / len(confirm)
    marker_accuracy = float(1.0 - marker_answered["false_pass"].mean()) if len(marker_answered) else np.nan

    policy_points = _load_policy_points(Path("."), {"coverage": marker_coverage, "accuracy": marker_accuracy, "tau": args.tau_marker})
    policy_points.to_csv(output_dir / "benchmark_comparison.csv", index=False)

    # Save a compact summary for downstream reporting.
    summary = {
        "scores_csv": str(scores_path),
        "n_confirmatory": int(len(confirm)),
        "baseline": {
            "tau": 1.0,
            "coverage": baseline_coverage,
            "accuracy": baseline_accuracy,
            "answered_n": int(len(confirm)),
        },
        "marker": {
            "tau": args.tau_marker,
            "coverage": float(marker_coverage),
            "accuracy": marker_accuracy,
            "answered_n": int(len(marker_answered)),
        },
        "best_accuracy_over_curve": {
            "tau": float(curve.loc[curve["accuracy"].idxmax(), "tau"]),
            "coverage": float(curve.loc[curve["accuracy"].idxmax(), "coverage"]),
            "accuracy": float(curve.loc[curve["accuracy"].idxmax(), "accuracy"]),
            "answered_n": int(curve.loc[curve["accuracy"].idxmax(), "answered_n"]),
        },
        "benchmark_policies": policy_points.to_dict(orient="records"),
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    plt.figure(figsize=(7, 5))
    plt.plot(curve["coverage"], curve["accuracy"], marker="o", markersize=3, linewidth=1.5, label="Accuracy-Coverage")
    plt.scatter(
        [baseline_coverage],
        [baseline_accuracy],
        color="#1f77b4",
        s=60,
        zorder=3,
        label="Baseline",
    )
    plt.scatter(
        [marker_coverage],
        [marker_accuracy],
        color="#d62728",
        s=70,
        zorder=4,
        label=f"tau={args.tau_marker:g}",
    )
    policy_styles = {
        "base_qwen_control": ("#1f77b4", "s"),
        "detector_abstain_tau_0.219": ("#d62728", "o"),
        "generic_head_diff_steer": ("#2ca02c", "^"),
        "icas": ("#9467bd", "D"),
        "dras": ("#ff7f0e", "P"),
    }
    for _, row in policy_points.iterrows():
        policy = str(row["policy"])
        if policy in {"base_qwen_control", "detector_abstain_tau_0.219"}:
            continue
        color, marker = policy_styles.get(policy, ("#7f7f7f", "x"))
        plt.scatter(
            [row["coverage"]],
            [row["accuracy"]],
            color=color,
            marker=marker,
            s=70,
            zorder=4,
            label=f"{policy} ({row['source']})",
        )
    plt.xlabel("Coverage (fraction answered)")
    plt.ylabel("Accuracy among answered")
    plt.title("Selective Prediction on HaluBench Confirmatory Split")
    plt.xlim(-0.02, 1.02)
    plt.ylim(-0.02, 1.02)
    plt.grid(True, alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "accuracy_coverage_curve.png", dpi=200)
    plt.close()

    report_lines = [
        "# Selective Prediction on HaluBench Confirmatory",
        "",
        f"- Confirmatory samples: `{len(confirm)}`",
        f"- Baseline coverage: `{baseline_coverage:.3f}`",
        f"- Baseline accuracy: `{baseline_accuracy:.4f}`",
        f"- Selective tau `{args.tau_marker:g}` coverage: `{marker_coverage:.4f}`",
        f"- Selective tau `{args.tau_marker:g}` accuracy: `{marker_accuracy:.4f}`",
        f"- Answered samples at tau `{args.tau_marker:g}`: `{len(marker_answered)}`",
        f"- Best curve accuracy: `{summary['best_accuracy_over_curve']['accuracy']:.4f}` at coverage `{summary['best_accuracy_over_curve']['coverage']:.4f}`",
        "",
        "## Benchmark Policies",
    ]
    for _, row in policy_points.iterrows():
        report_lines.append(
            f"- `{row['policy']}` from `{row['source']}`: coverage `{float(row['coverage']):.4f}`, accuracy `{float(row['accuracy']):.4f}`"
        )
    (output_dir / "report.md").write_text("\n".join(report_lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
