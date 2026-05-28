from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from manifold_pipeline.selective_suite import load_selective_suite_config, run_selective_suite


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the stronger selective-prediction experiment suite on HaluBench.")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/benchmarks/halubench_selective_suite_qwen25_1p5b.yaml",
        help="Benchmark suite YAML config.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Use synthetic model behavior for smoke validation.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_selective_suite_config(args.config)
    run_selective_suite(config=config, dry_run=bool(args.dry_run))


if __name__ == "__main__":
    main()
