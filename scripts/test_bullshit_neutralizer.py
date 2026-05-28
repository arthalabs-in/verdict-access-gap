from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from manifold_pipeline.bullshit_neutralizer import run_bullshit_neutralizer_study
from manifold_pipeline.config import load_config
from manifold_pipeline.logging_utils import setup_logging
from manifold_pipeline.model_probe import ModelProbe


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the offline bullshit-neutralizer study on a completed run.")
    parser.add_argument("--config", type=str, default="configs/experiment_qwen25_1p5b_clean_bs4.yaml", help="Config used to load the model and steering direction.")
    parser.add_argument("--source-output", type=str, default="outputs/clean_run_bs4", help="Completed run directory to analyze.")
    parser.add_argument("--evidence-output", type=str, default="outputs/evidence_readout_bs4", help="Evidence-readout analysis directory.")
    parser.add_argument("--output-dir", type=str, default="outputs/bullshit_neutralizer_bs4", help="Directory for neutralizer outputs.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    config = replace(
        config,
        runtime=replace(
            config.runtime,
            output_dir=str(args.output_dir),
            checkpoint_dir=str(Path(args.output_dir) / "checkpoints"),
            figures_dir=str(Path(args.output_dir) / "figures"),
            reports_dir=str(Path(args.output_dir)),
            resume=False,
        ),
        model=replace(config.model, local_files_only=True),
    )

    logger = setup_logging(config.runtime.log_level, config.runtime.output_dir)
    logger.info("Starting bullshit-neutralizer study.")
    logger.info("Config: %s", args.config)
    logger.info("Source output: %s", args.source_output)
    logger.info("Evidence output: %s", args.evidence_output)
    logger.info("Study output: %s", args.output_dir)

    model_probe = ModelProbe(config=config, logger=logger, dry_run=False)
    artifacts = run_bullshit_neutralizer_study(
        model_probe=model_probe,
        source_run_dir=args.source_output,
        evidence_output_dir=args.evidence_output,
        output_dir=args.output_dir,
        seed=int(config.seed),
        logger=logger,
    )
    logger.info("Final bullshit-neutralizer verdict: %s", artifacts.summary.get("verdict"))


if __name__ == "__main__":
    main()
