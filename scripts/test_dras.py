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
from manifold_pipeline.dras import run_dras_study
from manifold_pipeline.logging_utils import setup_logging
from manifold_pipeline.model_probe import ModelProbe


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run DRAS verdict-access steering on HaluBench groundedness.")
    parser.add_argument("--config", type=str, default="configs/experiment_qwen25_1p5b_clean_bs4.yaml")
    parser.add_argument("--source-output", type=str, default="outputs/clean_run_bs4")
    parser.add_argument("--evidence-output", type=str, default="outputs/evidence_readout_bs4")
    parser.add_argument("--output-dir", type=str, default="outputs/dras_bs4")
    parser.add_argument("--seed", type=int, default=20260312)
    parser.add_argument("--train-steps", type=int, default=300)
    parser.add_argument("--train-batch-size", type=int, default=24)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--rank", type=int, default=2)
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
    logger.info(
        "Starting DRAS study. source_output=%s evidence_output=%s output_dir=%s",
        args.source_output,
        args.evidence_output,
        args.output_dir,
    )
    model_probe = ModelProbe(config=config, logger=logger, dry_run=False)
    artifacts = run_dras_study(
        model_probe=model_probe,
        source_output=args.source_output,
        evidence_output_dir=args.evidence_output,
        output_dir=out_root,
        seed=int(args.seed),
        logger=logger,
        train_steps=int(args.train_steps),
        train_batch_size=int(args.train_batch_size),
        lr=float(args.lr),
        rank=int(args.rank),
        halubench_max_pairs_per_split=int(args.halubench_max_pairs_per_split),
    )
    logger.info("DRAS complete. verdict=%s", artifacts.summary.get("verdict"))


if __name__ == "__main__":
    main()
