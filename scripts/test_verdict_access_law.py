from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from manifold_pipeline.evidence_readout import load_completed_run_inputs
from manifold_pipeline.logging_utils import setup_logging
from manifold_pipeline.verdict_access_law import ModelLawResult, aggregate_panel, build_shared_split_manifest, evaluate_model_law


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the verdict-access empirical law campaign.")
    parser.add_argument("--source-output", type=str, default="outputs/clean_run_bs4", help="Completed source run used as the shared hallucinatory manifest.")
    parser.add_argument("--config-dir", type=str, default="configs/law_panel", help="Directory containing per-model panel configs.")
    parser.add_argument("--output-dir", type=str, default="outputs/verdict_access_law", help="Output directory for the law campaign.")
    parser.add_argument("--models", type=str, default="", help="Optional comma-separated list of model config stems to run.")
    parser.add_argument("--max-samples", type=int, default=0, help="Optional stratified cap on hallucinatory prompts for smoke runs.")
    parser.add_argument("--seed", type=int, default=20260309, help="Shared split seed.")
    parser.add_argument("--skip-existing", action="store_true", help="Skip models that already have model_summary.json.")
    parser.add_argument("--single-model", type=str, default="", help="Internal mode: evaluate one model in a fresh subprocess.")
    return parser.parse_args()


def _select_configs(config_dir: Path, model_arg: str) -> list[Path]:
    config_paths = sorted(config_dir.glob("*.yaml"))
    if model_arg.strip():
        wanted = {item.strip().lower() for item in model_arg.split(",") if item.strip()}
        config_paths = [path for path in config_paths if path.stem.lower() in wanted]
    return config_paths


def _load_result(summary_path: Path) -> ModelLawResult:
    payload = json.loads(summary_path.read_text(encoding="utf-8"))
    return ModelLawResult(
        model_key=str(payload["model_key"]),
        model_name=str(payload["model_name"]),
        status=str(payload["status"]),
        successful=bool(payload["successful"]),
        passed_primary=bool(payload["passed_primary"]),
        panel_bucket="pass" if bool(payload["passed_primary"]) else ("unresolved_low_support" if not bool(payload["successful"]) else "fail"),
        summary=payload,
    )


def _run_single_model(args: argparse.Namespace, logger) -> None:
    config_dir = Path(args.config_dir)
    config_paths = _select_configs(config_dir, args.single_model)
    if len(config_paths) != 1:
        raise RuntimeError(f"Expected exactly one config for --single-model={args.single_model}, found {len(config_paths)}.")
    hall_df, _, _, _ = load_completed_run_inputs(args.source_output)
    split_df = build_shared_split_manifest(hall_df, output_root=Path(args.output_dir), seed=int(args.seed), max_samples=int(args.max_samples))
    result = evaluate_model_law(
        model_key=config_paths[0].stem,
        config_path=config_paths[0],
        split_df=split_df,
        source_output=args.source_output,
        output_root=Path(args.output_dir),
        seed=int(args.seed),
        logger=logger,
    )
    logger.info("Single-model run complete: %s status=%s passed_primary=%s", result.model_key, result.status, result.passed_primary)


def main() -> None:
    args = parse_args()
    output_root = Path(args.output_dir)
    output_root.mkdir(parents=True, exist_ok=True)
    logger = setup_logging("INFO", str(output_root))

    if args.single_model.strip():
        logger.info("Running single-model subprocess mode for %s", args.single_model)
        _run_single_model(args, logger)
        return

    logger.info("Starting verdict-access law campaign.")
    logger.info("Source output: %s", args.source_output)
    logger.info("Config dir: %s", args.config_dir)
    logger.info("Output dir: %s", args.output_dir)
    logger.info("Max samples: %d", int(args.max_samples))

    hall_df, _, _, _ = load_completed_run_inputs(args.source_output)
    split_df = build_shared_split_manifest(hall_df, output_root=output_root, seed=int(args.seed), max_samples=int(args.max_samples))
    logger.info("Shared split manifest ready: n=%d, counts=%s", len(split_df), split_df["law_split"].value_counts().sort_index().to_dict())

    config_dir = Path(args.config_dir)
    config_paths = _select_configs(config_dir, args.models)
    if not config_paths:
        raise RuntimeError("No panel configs matched the requested selection.")

    results: list[ModelLawResult] = []
    for config_path in config_paths:
        model_key = config_path.stem
        summary_path = output_root / "per_model" / model_key / "model_summary.json"
        if args.skip_existing and summary_path.exists():
            logger.info("Skipping %s because %s already exists.", model_key, summary_path)
            results.append(_load_result(summary_path))
            continue
        logger.info("Launching fresh subprocess for panel model: %s", model_key)
        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--source-output",
            str(args.source_output),
            "--config-dir",
            str(args.config_dir),
            "--output-dir",
            str(args.output_dir),
            "--seed",
            str(int(args.seed)),
            "--max-samples",
            str(int(args.max_samples)),
            "--single-model",
            model_key,
        ]
        completed = subprocess.run(cmd, cwd=str(ROOT), check=False)
        if completed.returncode != 0:
            logger.error("Model %s subprocess exited with code %d", model_key, int(completed.returncode))
        if summary_path.exists():
            results.append(_load_result(summary_path))
        else:
            logger.error("Model %s did not produce %s", model_key, summary_path)

    if not results:
        raise RuntimeError("No panel model completed successfully.")
    panel = aggregate_panel(results, output_root=output_root)
    logger.info("Final panel verdict: %s", panel.get("panel_verdict"))


if __name__ == "__main__":
    main()
