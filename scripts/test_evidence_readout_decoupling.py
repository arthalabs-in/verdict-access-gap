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
from manifold_pipeline.evidence_readout import load_completed_run_inputs, run_evidence_readout_analysis
from manifold_pipeline.logging_utils import setup_logging
from manifold_pipeline.model_probe import ModelProbe


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Test the evidence-readout decoupling hypothesis on a completed run.")
    parser.add_argument("--config", type=str, default="configs/experiment_qwen25_1p5b_clean_bs4.yaml", help="Config used to load the model and reproduce prompt-end hidden states.")
    parser.add_argument("--source-output", type=str, default="outputs/clean_run_bs4", help="Completed run directory to analyze.")
    parser.add_argument("--output-dir", type=str, default="outputs/evidence_readout_bs4", help="Directory for analysis outputs.")
    parser.add_argument("--batch-size", type=int, default=0, help="Optional prompt re-forward batch size override. Uses config batch size when 0.")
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
    logger.info("Starting evidence-readout decoupling analysis.")
    logger.info("Config: %s", args.config)
    logger.info("Source output: %s", args.source_output)
    logger.info("Analysis output: %s", args.output_dir)

    hall_df, _, intervention_df, hall_samples = load_completed_run_inputs(args.source_output)
    logger.info(
        "Loaded hallucinatory inputs: n=%d, intervention_rows=%d, unique_triggered=%d",
        len(hall_df),
        len(intervention_df),
        intervention_df["sample_id"].nunique() if not intervention_df.empty else 0,
    )

    model_probe = ModelProbe(config=config, logger=logger, dry_run=False)
    artifacts = run_evidence_readout_analysis(
        model_probe=model_probe,
        hall_df=hall_df,
        intervention_df=intervention_df,
        hall_samples=hall_samples,
        output_dir=args.output_dir,
        source_run_dir=args.source_output,
        seed=int(config.seed),
        batch_size=(None if int(args.batch_size) <= 0 else int(args.batch_size)),
        config_conditions=[str(x) for x in config.mechanism.intervention.conditions],
        logger=logger,
    )
    logger.info("Final evidence-readout verdict: %s", artifacts.summary.get("verdict"))


if __name__ == "__main__":
    main()
