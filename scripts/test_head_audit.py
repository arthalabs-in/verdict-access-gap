from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from manifold_pipeline.config import load_config
from manifold_pipeline.head_audit import run_head_audit
from manifold_pipeline.logging_utils import setup_logging
from manifold_pipeline.model_probe import ModelProbe


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run whole-model attention head audit on the hallucinatory predicted-PASS slice.")
    parser.add_argument("--config", type=str, default="configs/experiment_qwen25_1p5b_clean_bs4.yaml")
    parser.add_argument("--source-output", type=str, default="outputs/clean_run_bs4")
    parser.add_argument("--output-dir", type=str, default="outputs/head_audit_qwen25_1p5b_full")
    parser.add_argument("--seed", type=int, default=20260311)
    parser.add_argument("--max-samples", type=int, default=0)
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
    logger.info("Starting whole-model head audit. source_output=%s output_dir=%s max_samples=%d", args.source_output, args.output_dir, int(args.max_samples))
    model_probe = ModelProbe(config=config, logger=logger, dry_run=False)
    artifacts = run_head_audit(
        model_probe=model_probe,
        source_output=args.source_output,
        output_dir=out_root,
        seed=int(args.seed),
        max_samples=int(args.max_samples),
        logger=logger,
    )
    logger.info("Head audit complete. best_safe_head=%s best_overall_head=%s", artifacts.summary.get("best_safe_head"), artifacts.summary.get("best_overall_head"))


if __name__ == "__main__":
    main()
