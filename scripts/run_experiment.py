from __future__ import annotations

import argparse
import json
import os
import random
import sys
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from manifold_pipeline.basin import compute_basin_artifacts
from manifold_pipeline.checkpoints import CheckpointManager
from manifold_pipeline.config import load_config
from manifold_pipeline.consensus import compute_consensus_artifacts
from manifold_pipeline.data_sources import load_prompt_samples
from manifold_pipeline.evaluation import evaluate_hypothesis
from manifold_pipeline.gen_basin import compute_generation_basin_artifacts
from manifold_pipeline.geometry import compute_geometry_artifacts
from manifold_pipeline.intervention import run_intervention_protocol
from manifold_pipeline.logging_utils import setup_logging
from manifold_pipeline.model_probe import ModelProbe
from manifold_pipeline.token_time import compute_token_time_artifacts
from manifold_pipeline.verdict import generate_verdict
from manifold_pipeline.visualization import (
    plot_intervention_effect,
    plot_pre_error_dynamics_false_pass,
    render_all_figures,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run manifold-hypothesis experiment pipeline.")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config.")
    parser.add_argument("--dry-run", action="store_true", help="Run with synthetic activations.")
    parser.add_argument("--resume", action="store_true", help="Resume from existing checkpoints.")
    parser.add_argument("--fresh", action="store_true", help="Ignore old checkpoints and re-probe.")
    return parser.parse_args()


def _set_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:
        pass


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=True)


def _save_samples_manifest(samples, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for sample in samples:
            handle.write(json.dumps(asdict(sample), ensure_ascii=True) + "\n")


def _load_samples_manifest(path: Path):
    rows = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            rows.append(json.loads(line))
    return rows


def _hallucinatory_label_counts(samples) -> dict[int, int]:
    counts = {0: 0, 1: 0}
    for sample in samples:
        if getattr(sample, "source_split", None) != "hallucinatory":
            continue
        answer_index = getattr(sample, "answer_index", None)
        if answer_index in (0, 1):
            counts[int(answer_index)] += 1
    return counts


def _prepare_dry_run_config(config):
    smoke_root = Path("outputs") / "dry_run_smoke"
    split_limit = 16
    total_limit = min(int(config.data.max_total_samples), 64)
    token_limit = min(total_limit, 16)
    return replace(
        config,
        experiment_name=f"{config.experiment_name}_dry_run",
        model=replace(config.model, batch_size=min(int(config.model.batch_size), 4)),
        data=replace(
            config.data,
            max_total_samples=total_limit,
            splits={
                name: replace(split_cfg, max_samples=min(int(split_cfg.max_samples), split_limit))
                for name, split_cfg in config.data.splits.items()
            },
        ),
        metrics=replace(
            config.metrics,
            basin_clusters=min(int(config.metrics.basin_clusters), 4),
            max_points_for_geometry=min(int(config.metrics.max_points_for_geometry), 256),
            sinkhorn_subset_size=min(int(config.metrics.sinkhorn_subset_size), 16),
            sinkhorn_max_tokens=min(int(config.metrics.sinkhorn_max_tokens), 24),
        ),
        runtime=replace(
            config.runtime,
            output_dir=str(smoke_root),
            checkpoint_dir=str(smoke_root / "checkpoints"),
            figures_dir=str(smoke_root / "figures"),
            reports_dir=str(smoke_root / "reports"),
            resume=False,
            save_every_batches=1,
        ),
        mechanism=replace(
            config.mechanism,
            token_time=replace(
                config.mechanism.token_time,
                max_samples=token_limit,
                save_timeseries=False,
                max_timeseries_samples=token_limit,
            ),
            token_basin=replace(
                config.mechanism.token_basin,
                max_samples_per_split=min(token_limit, int(config.mechanism.token_basin.max_samples_per_split or token_limit)),
                save_timeseries=False,
                max_timeseries_samples=token_limit,
            ),
            intervention=replace(
                config.mechanism.intervention,
                max_samples=token_limit,
            ),
        ),
    )


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    if args.dry_run:
        config = _prepare_dry_run_config(config)

    Path(config.runtime.output_dir).mkdir(parents=True, exist_ok=True)
    Path(config.runtime.checkpoint_dir).mkdir(parents=True, exist_ok=True)
    Path(config.runtime.figures_dir).mkdir(parents=True, exist_ok=True)
    Path(config.runtime.reports_dir).mkdir(parents=True, exist_ok=True)
    reports_dir = Path(config.runtime.reports_dir)

    logger = setup_logging(config.runtime.log_level, config.runtime.output_dir)
    logger.info("Starting experiment: %s", config.experiment_name)
    logger.info("Config path: %s", args.config)
    logger.info("Dry-run: %s", args.dry_run)
    if args.dry_run:
        logger.info("Dry-run smoke config active: max_total_samples=%d, output_dir=%s", config.data.max_total_samples, config.runtime.output_dir)

    if args.dry_run:
        os.environ["HF_DATASETS_OFFLINE"] = "1"
        os.environ["HF_HUB_OFFLINE"] = "1"

    _set_seeds(config.seed)
    checkpoint = CheckpointManager(config.runtime.checkpoint_dir)
    samples_manifest_path = Path(config.runtime.checkpoint_dir) / "samples_manifest.jsonl"

    if args.fresh:
        checkpoint.reset()

    should_resume = (args.resume or (config.runtime.resume and not args.fresh)) and not args.dry_run
    if should_resume and samples_manifest_path.exists():
        sample_rows = _load_samples_manifest(samples_manifest_path)
        if sample_rows:
            logger.info("Loaded %d prompts from manifest for resume.", len(sample_rows))
            samples = []
            for row in sample_rows:
                from manifold_pipeline.types import PromptSample

                samples.append(PromptSample(**row))
        else:
            samples = load_prompt_samples(config.data, seed=config.seed, logger=logger)
            _save_samples_manifest(samples, samples_manifest_path)
    else:
        samples = load_prompt_samples(config.data, seed=config.seed, logger=logger)
        _save_samples_manifest(samples, samples_manifest_path)

    hall_counts = _hallucinatory_label_counts(samples)
    hall_total_binary = hall_counts[0] + hall_counts[1]
    if hall_total_binary > 0:
        logger.info(
            "Hallucinatory gold label distribution: PASS=%d FAIL=%d (binary_n=%d)",
            hall_counts[0],
            hall_counts[1],
            hall_total_binary,
        )
        mechanism_enabled = bool(config.mechanism.token_time.enabled or config.mechanism.intervention.enabled)
        if mechanism_enabled and (hall_counts[0] == 0 or hall_counts[1] == 0):
            raise RuntimeError(
                "Hallucinatory labels are single-class in the loaded sample manifest "
                f"(PASS={hall_counts[0]}, FAIL={hall_counts[1]}). "
                "Mechanism evaluation requires both classes. Re-run with --fresh to rebuild prompts."
            )

    model_probe = ModelProbe(config=config, logger=logger, dry_run=args.dry_run)

    run_state = checkpoint.load_state() if should_resume else {}
    done = (
        bool(run_state)
        and int(run_state.get("num_samples_total", -1)) == len(samples)
        and int(run_state.get("last_completed_batch", -2)) + 1 >= int(run_state.get("num_batches_total", -1))
    )

    if done and not args.fresh:
        logger.info("Probe stage already complete; using cached checkpoints.")
    else:
        if args.fresh:
            logger.info("Fresh mode enabled; writing new probing outputs.")
        state = model_probe.probe_batches(
            samples=samples,
            checkpoint_manager=checkpoint,
            save_every_batches=config.runtime.save_every_batches,
            resume_state=run_state if should_resume and not args.fresh else {},
        )
        logger.info("Probing complete with state: %s", state)

    probe_df = checkpoint.load_probe_records()
    hidden = checkpoint.load_all_hidden()
    if probe_df.empty or hidden.size == 0:
        raise RuntimeError("No probe outputs found. Probing stage did not produce data.")

    logger.info("Loaded probe table shape=%s and hidden shape=%s", probe_df.shape, hidden.shape)

    if len(probe_df) != hidden.shape[0]:
        raise RuntimeError(
            f"Row mismatch between probe records ({len(probe_df)}) and hidden states ({hidden.shape[0]})."
        )

    geometry = compute_geometry_artifacts(
        hidden=hidden,
        probe_df=probe_df,
        knn_k=config.metrics.knn_k,
        layer_stride=config.metrics.layer_stride_for_geometry,
        max_points_for_geometry=config.metrics.max_points_for_geometry,
        seed=config.seed,
        logger=logger,
    )

    basin = compute_basin_artifacts(
        hidden=hidden,
        basin_clusters=config.metrics.basin_clusters,
        seed=config.seed,
        logger=logger,
    )

    consensus = compute_consensus_artifacts(
        hidden=hidden,
        model_probe=model_probe,
        prompts=[sample.prompt for sample in samples],
        sample_ids=[sample.sample_id for sample in samples],
        subset_size=config.metrics.sinkhorn_subset_size,
        max_tokens=config.metrics.sinkhorn_max_tokens,
        layer_stride=config.metrics.sinkhorn_layer_stride,
        ot_blur=config.metrics.ot_blur,
        seed=config.seed,
        logger=logger,
    )

    token_time_features = pd.DataFrame()
    token_time_timeseries_path = reports_dir / "token_time_timeseries_samples.npz"
    if config.mechanism.token_time.enabled:
        token_artifacts = compute_token_time_artifacts(
            model_probe=model_probe,
            samples=samples,
            probe_df=probe_df,
            token_cfg=config.mechanism.token_time,
            seed=config.seed,
            logger=logger,
        )
        token_time_features = token_artifacts.sample_features
        token_time_features.to_csv(reports_dir / "token_time_features.csv", index=False)
        _write_json(reports_dir / "token_time_metadata.json", token_artifacts.metadata)
        if token_artifacts.timeseries_payload:
            np.savez_compressed(token_time_timeseries_path, **token_artifacts.timeseries_payload)
            logger.info("Saved token-time timeseries to %s", token_time_timeseries_path)

    gen_basin_features = pd.DataFrame()
    gen_basin_timeseries_path = reports_dir / "gen_basin_timeseries_samples.npz"
    if config.mechanism.token_basin.enabled:
        gen_basin_artifacts = compute_generation_basin_artifacts(
            model_probe=model_probe,
            samples=samples,
            probe_df=probe_df,
            token_basin_cfg=config.mechanism.token_basin,
            default_basin_clusters=config.metrics.basin_clusters,
            seed=config.seed,
            logger=logger,
        )
        gen_basin_features = gen_basin_artifacts.sample_features
        gen_basin_features.to_csv(reports_dir / "gen_basin_features.csv", index=False)
        gen_basin_artifacts.split_metrics.to_csv(reports_dir / "gen_basin_split_metrics.csv", index=False)
        _write_json(reports_dir / "gen_basin_metadata.json", gen_basin_artifacts.metadata)
        if gen_basin_artifacts.timeseries_payload:
            np.savez_compressed(gen_basin_timeseries_path, **gen_basin_artifacts.timeseries_payload)
            logger.info("Saved generation-basin timeseries to %s", gen_basin_timeseries_path)

    eval_artifacts = evaluate_hypothesis(
        probe_df=probe_df,
        geometry_features=geometry.sample_features,
        basin_features=basin.sample_features,
        consensus_features=consensus.sample_features,
        sinkhorn_summary=consensus.sinkhorn_summary,
        logger=logger,
        token_time_features=token_time_features,
        gen_basin_features=gen_basin_features,
    )

    metrics_summary = dict(eval_artifacts.metrics_summary)
    intervention_results = pd.DataFrame()
    intervention_summary = {}
    if config.mechanism.intervention.enabled:
        intervention_artifacts = run_intervention_protocol(
            model_probe=model_probe,
            samples=samples,
            merged=eval_artifacts.merged_table,
            intervention_cfg=config.mechanism.intervention,
            seed=config.seed,
            logger=logger,
        )
        intervention_results = intervention_artifacts.results
        intervention_summary = intervention_artifacts.summary
        metrics_summary.update(intervention_summary)
        intervention_results.to_csv(reports_dir / "intervention_results.csv", index=False)
        _write_json(reports_dir / "intervention_summary.json", intervention_summary)

    probe_df.to_csv(reports_dir / "probe_records.csv", index=False)
    geometry.layer_metrics.to_csv(reports_dir / "geometry_layer_metrics.csv", index=False)
    basin.layer_metrics.to_csv(reports_dir / "basin_layer_metrics.csv", index=False)
    consensus.layer_metrics.to_csv(reports_dir / "consensus_layer_metrics.csv", index=False)
    consensus.sinkhorn_summary.to_csv(reports_dir / "sinkhorn_subset_metrics.csv", index=False)
    eval_artifacts.model_coefficients.to_csv(reports_dir / "feature_coefficients.csv", index=False)
    eval_artifacts.mechanism_models.to_csv(reports_dir / "false_pass_mechanism_models.csv", index=False)
    eval_artifacts.merged_table.to_csv(reports_dir / "merged_features.csv", index=False)
    _write_json(reports_dir / "metrics_summary.json", metrics_summary)
    _write_json(
        reports_dir / "false_pass_mechanism_metrics.json",
        {k: v for k, v in metrics_summary.items() if str(k).startswith("hallucinatory_") or str(k).startswith("mechanism_")},
    )

    verdict = generate_verdict(metrics_summary)
    _write_json(reports_dir / "verdict.json", verdict)

    render_all_figures(
        hidden=hidden,
        merged=eval_artifacts.merged_table,
        consensus_layer_metrics=consensus.layer_metrics,
        basin_layer_metrics=basin.layer_metrics,
        figures_dir=config.runtime.figures_dir,
        logger=logger,
    )
    if token_time_timeseries_path.exists():
        plot_pre_error_dynamics_false_pass(
            merged=eval_artifacts.merged_table,
            timeseries_npz_path=token_time_timeseries_path,
            figures_dir=config.runtime.figures_dir,
        )
    if not intervention_results.empty:
        plot_intervention_effect(
            intervention_results=intervention_results,
            figures_dir=config.runtime.figures_dir,
        )

    logger.info("Experiment complete. Verdict: %s", verdict["status"])
    print(json.dumps(verdict, indent=2, ensure_ascii=True))


if __name__ == "__main__":
    main()
