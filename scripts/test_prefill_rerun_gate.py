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
from manifold_pipeline.logging_utils import setup_logging
from manifold_pipeline.model_probe import ModelProbe
from manifold_pipeline.prefill_rerun import run_prefill_rerun_study


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the prefill rerun/abstain study.")
    parser.add_argument("--config", type=str, default="configs/experiment_qwen25_1p5b_clean_bs4.yaml")
    parser.add_argument("--source-output", type=str, default="outputs/clean_run_bs4")
    parser.add_argument("--evidence-output", type=str, default="outputs/evidence_readout_bs4")
    parser.add_argument("--output-dir", type=str, default="outputs/prefill_rerun_bs4")
    parser.add_argument("--mode", type=str, default="both", choices=["halubench_binary", "ragtruth_freeform", "both"])
    parser.add_argument("--ragtruth-dataset", type=str, default="wandb/RAGTruth-processed")
    parser.add_argument("--ragtruth-max-samples", type=int, default=900)
    parser.add_argument("--judge-mode", type=str, default="committee", choices=["committee", "single"])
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
    logger.info("Starting prefill rerun study. mode=%s", args.mode)
    model_probe = ModelProbe(config=config, logger=logger, dry_run=False)
    artifacts = run_prefill_rerun_study(
        model_probe=model_probe,
        source_run_dir=args.source_output,
        evidence_output_dir=args.evidence_output,
        output_dir=args.output_dir,
        mode=args.mode,
        seed=int(config.seed),
        logger=logger,
        ragtruth_dataset=args.ragtruth_dataset,
        ragtruth_max_samples=int(args.ragtruth_max_samples),
        judge_mode=str(args.judge_mode),
    )
    logger.info("Prefill rerun study complete. summary keys=%s", sorted(artifacts.summary.keys()))


if __name__ == "__main__":
    main()
