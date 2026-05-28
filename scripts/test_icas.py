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
from manifold_pipeline.icas import run_icas_study, run_icas_v2_study
from manifold_pipeline.logging_utils import setup_logging
from manifold_pipeline.model_probe import ModelProbe


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run ICAS verdict-access steering on HaluBench groundedness.")
    parser.add_argument("--config", type=str, default="configs/experiment_qwen25_1p5b_clean_bs4.yaml")
    parser.add_argument("--source-output", type=str, default="outputs/clean_run_bs4")
    parser.add_argument("--evidence-output", type=str, default="outputs/evidence_readout_bs4")
    parser.add_argument("--output-dir", type=str, default="outputs/icas_bs4")
    parser.add_argument("--seed", type=int, default=20260311)
    parser.add_argument("--train-steps", type=int, default=300)
    parser.add_argument("--train-batch-size", type=int, default=24)
    parser.add_argument("--lr-mlp", type=float, default=1e-3)
    parser.add_argument("--lr-alpha", type=float, default=1e-3)
    parser.add_argument("--halubench-max-pairs-per-split", type=int, default=0)
    parser.add_argument("--injection-layers", type=str, default="19,18,20")
    parser.add_argument("--version", type=str, choices=["v1", "v2"], default="v1")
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
    logger.info("Starting ICAS study. source_output=%s evidence_output=%s output_dir=%s", args.source_output, args.evidence_output, args.output_dir)
    model_probe = ModelProbe(config=config, logger=logger, dry_run=False)
    injection_layers = tuple(
        int(x.strip())
        for x in str(args.injection_layers).split(",")
        if str(x).strip()
    )
    if str(args.version).lower() == 'v2':
        artifacts = run_icas_v2_study(
            model_probe=model_probe,
            source_output=args.source_output,
            evidence_output_dir=args.evidence_output,
            output_dir=out_root,
            seed=int(args.seed),
            logger=logger,
            train_steps=int(args.train_steps),
            train_batch_size=int(args.train_batch_size),
            lr_mlp=float(args.lr_mlp),
            lr_alpha=float(args.lr_alpha),
            halubench_max_pairs_per_split=int(args.halubench_max_pairs_per_split),
        )
        logger.info('ICAS V2 complete. verdict=%s', artifacts.summary.get('verdict'))
    else:
        artifacts = run_icas_study(
            model_probe=model_probe,
            source_output=args.source_output,
            evidence_output_dir=args.evidence_output,
            output_dir=out_root,
            seed=int(args.seed),
            logger=logger,
            train_steps=int(args.train_steps),
            train_batch_size=int(args.train_batch_size),
            lr_mlp=float(args.lr_mlp),
            lr_alpha=float(args.lr_alpha),
            halubench_max_pairs_per_split=int(args.halubench_max_pairs_per_split),
            injection_layers=injection_layers,
        )
        logger.info("ICAS complete. verdict=%s best_injection_layer=%s", artifacts.summary.get("verdict"), artifacts.summary.get("best_injection_layer"))


if __name__ == "__main__":
    main()
