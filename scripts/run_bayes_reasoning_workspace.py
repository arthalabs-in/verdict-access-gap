from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from manifold_pipeline.logging_utils import setup_logging
from manifold_pipeline.workspaces.bayes_reasoning import load_workspace_config, run_bayes_reasoning_workspace


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the Bayes reasoning workspace.")
    parser.add_argument("--config", type=str, default="configs/workspaces/bayes_reasoning_qwen25_1p5b.yaml")
    parser.add_argument("--output-dir", type=str, default=None, help="Optional override for the workspace output directory.")
    parser.add_argument("--dry-run", action="store_true", help="Use synthetic data and synthetic activations.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_workspace_config(args.config)
    if args.output_dir:
        config.output_dir = str(args.output_dir)
    logger = setup_logging("INFO", str(Path(config.output_dir)))
    run_bayes_reasoning_workspace(config, logger=logger, dry_run=bool(args.dry_run))


if __name__ == "__main__":
    main()
