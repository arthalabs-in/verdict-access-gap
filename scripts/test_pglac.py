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
from manifold_pipeline.pglac import run_pglac_study


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the standalone PGLAC study.")
    parser.add_argument("--config", type=str, default="configs/experiment_qwen25_1p5b_clean_bs4.yaml")
    parser.add_argument("--source-output", type=str, default="outputs/clean_run_bs4")
    parser.add_argument("--evidence-output", type=str, default="outputs/evidence_readout_bs4")
    parser.add_argument("--output-dir", type=str, default="outputs/pglac_bs4")
    parser.add_argument("--seed", type=int, default=20260311)
    parser.add_argument("--ragtruth-dataset", type=str, default="wandb/RAGTruth-processed")
    parser.add_argument("--ragtruth-max-samples", type=int, default=120)
    parser.add_argument("--judge-mode", type=str, default="committee", choices=["committee", "single"])
    parser.add_argument("--train-steps", type=int, default=80)
    parser.add_argument("--train-batch-size", type=int, default=12)
    parser.add_argument("--lr-u", type=float, default=0.01)
    parser.add_argument("--lr-alpha", type=float, default=0.02)
    parser.add_argument("--halubench-max-pairs-per-split", type=int, default=0)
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
    logger.info("Starting PGLAC study. source_output=%s evidence_output=%s output_dir=%s", args.source_output, args.evidence_output, args.output_dir)
    model_probe = ModelProbe(config=config, logger=logger, dry_run=False)
    artifacts = run_pglac_study(
        model_probe=model_probe,
        source_output=args.source_output,
        evidence_output_dir=args.evidence_output,
        output_dir=out_root,
        seed=int(args.seed),
        logger=logger,
        ragtruth_dataset=args.ragtruth_dataset,
        ragtruth_max_samples=int(args.ragtruth_max_samples),
        judge_mode=str(args.judge_mode),
        train_steps=int(args.train_steps),
        train_batch_size=int(args.train_batch_size),
        lr_u=float(args.lr_u),
        lr_alpha=float(args.lr_alpha),
        halubench_max_pairs_per_split=int(args.halubench_max_pairs_per_split),
    )
    logger.info("PGLAC complete. status=%s verdict=%s", artifacts.summary.get("status"), artifacts.summary.get("verdict"))


if __name__ == "__main__":
    main()
