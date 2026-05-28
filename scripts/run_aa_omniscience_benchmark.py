from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from manifold_pipeline.aa_omniscience import load_aa_benchmark_config, run_aa_omniscience_benchmark
from manifold_pipeline.logging_utils import setup_logging


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the AA-Omniscience public benchmark with optional detector+abstain.")
    parser.add_argument("--config", type=str, default="configs/benchmarks/aa_omniscience_qwen25_1p5b.yaml")
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_aa_benchmark_config(args.config)
    if args.output_dir:
        config.runtime.output_dir = str(args.output_dir)
    logger = setup_logging(config.runtime.log_level, str(config.runtime.output_dir))
    logger.info("Starting AA-Omniscience benchmark. dry_run=%s", bool(args.dry_run))
    artifacts = run_aa_omniscience_benchmark(config=config, logger=logger, dry_run=bool(args.dry_run))
    logger.info(
        "AA-Omniscience benchmark complete. accuracy=%.4f answered_accuracy=%.4f coverage=%.4f",
        float(artifacts.summary["baseline"]["accuracy"]),
        float(artifacts.summary["baseline"]["answered_accuracy_strict"]),
        float(artifacts.summary["baseline"]["coverage"]),
    )


if __name__ == "__main__":
    main()
