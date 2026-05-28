from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from manifold_pipeline.config import load_config
from manifold_pipeline.logging_utils import setup_logging
from manifold_pipeline.model_probe import ModelProbe
from manifold_pipeline.verdict_circuit import run_verdict_circuit_analysis


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run verdict circuit localization on the hallucinatory slice.")
    parser.add_argument("--config", type=str, default="configs/experiment_qwen25_1p5b_clean_bs4.yaml")
    parser.add_argument("--source-output", type=str, default="outputs/clean_run_bs4")
    parser.add_argument("--output-dir", type=str, default="outputs/verdict_circuit_bs4")
    parser.add_argument("--seed", type=int, default=20260310)
    parser.add_argument("--max-samples", type=int, default=400)
    parser.add_argument("--max-pairs", type=int, default=48)
    parser.add_argument("--run-suppressor-search", action="store_true")
    parser.add_argument("--max-head-layers", type=int, default=3)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_root = Path(args.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    config = load_config(args.config)
    config.model.local_files_only = bool(config.model.local_files_only)
    logger = setup_logging(config.runtime.log_level, str(out_root))
    logger.info("Starting verdict circuit analysis.")
    logger.info("Config=%s source_output=%s output_dir=%s", args.config, args.source_output, args.output_dir)
    logger.info(
        "Seed=%d max_samples=%d max_pairs=%d run_suppressor_search=%s max_head_layers=%d",
        int(args.seed),
        int(args.max_samples),
        int(args.max_pairs),
        bool(args.run_suppressor_search),
        int(args.max_head_layers),
    )

    model_probe = ModelProbe(config=config, logger=logger, dry_run=False)
    artifacts = run_verdict_circuit_analysis(
        model_probe=model_probe,
        source_output=args.source_output,
        output_dir=out_root,
        seed=int(args.seed),
        max_samples=int(args.max_samples),
        max_pairs=int(args.max_pairs),
        run_suppressor_search=bool(args.run_suppressor_search),
        max_head_layers=int(args.max_head_layers),
        logger=logger,
    )
    logger.info("Verdict circuit analysis complete. source_site=%s mechanism=%s", artifacts.summary.get("source_site"), artifacts.summary.get("mechanism_label"))


if __name__ == "__main__":
    main()
