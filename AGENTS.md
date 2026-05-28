# AGENTS.md

## Project Overview

This repository is a config-driven research pipeline for testing whether hidden-state geometry in `Qwen/Qwen2.5-1.5B` predicts correctness and hallucination-like failures. The main workflow loads prompt datasets, probes model activations, computes geometry and basin features, evaluates predictive signals, and writes reports, figures, and checkpoints.

Treat this as an experiment codebase, not a product app. Prefer changes that preserve reproducibility, keep experiment behavior explicit in config, and avoid hidden defaults.

## Current Project State

- The original basin-trap hypothesis is no longer the leading theory.
- The strongest supported result is a **verdict-access gap**:
  - prefill hidden states contain stronger unsupportedness-related signal than the final `PASS/FAIL` readout expresses
  - this signal is detectable before generation
- The strongest operational result is **detector + abstain** on the HaluBench confirmatory split.
- Several intervention/editor families have already been implemented and tested:
  - `Heretic`-style weight surgery
  - `PGLAC`
  - `ICAS` v1
  - `ICAS` v2 head-group
  - `DRAS`
- The current honest result of those intervention lines is:
  - they can change behavior
  - they do **not** beat detector + abstain cleanly
  - treat them as meaningful negative results unless a new run clearly overturns that
- The current mechanistic picture is:
  - early source-like unsupportedness signal
  - late distributed verdict bottleneck
  - but no validated selective editor yet

## Current Best Artifacts

- Evidence/readout result:
  - `outputs/evidence_readout_bs4/summary.json`
- Best operational policy:
  - `outputs/abstain_benchmark_halubench/summary.json`
  - `outputs/selective_prediction_halubench/summary.json`
- Binary rerun result:
  - `outputs/prefill_rerun_bs4/summary.json`
- Circuit / bottleneck localization:
  - `outputs/verdict_circuit_qwen25_1p5b_combo_audit_fullpass/mechanism_summary.json`
- Grassmannian / late-subspace negative result:
  - `outputs/dras_full_halu/grassmannian_result_summary.json`
- Latest intervention negative results:
  - `outputs/pglac_full_halu_only_v2/summary.json`
  - `outputs/icas_full_3layers/summary.json`
  - `outputs/icas_v2_headgroup_full/summary.json`
  - `outputs/dras_full_halu/summary.json`

## Repository Layout

- `scripts/run_experiment.py`: canonical entrypoint that orchestrates loading config, probing, feature computation, evaluation, verdict generation, and figure rendering.
- `src/manifold_pipeline/`: pipeline implementation modules such as config loading, dataset preparation, probing, geometry, basin, consensus, intervention, evaluation, and visualization.
- `configs/`: experiment presets, including `configs/experiment_qwen25_1p5b.yaml` and related variants.
- `outputs/`: generated artifacts from runs.
- `outputs/checkpoints/`: resumable probe state and hidden-state artifacts.
- `outputs/reports/`: CSV and JSON summaries such as `metrics_summary.json` and `verdict.json`.
- `outputs/figures/`: generated plots and visual summaries.

## Preferred Commands

Install dependencies:

```bash
pip install -r requirements.txt
```

Run a fast smoke test with offline-friendly synthetic behavior:

```bash
python scripts/run_experiment.py --config configs/experiment_qwen25_1p5b.yaml --dry-run
```

Run the full experiment:

```bash
python scripts/run_experiment.py --config configs/experiment_qwen25_1p5b.yaml
```

Resume from existing checkpoints when continuing an interrupted run:

```bash
python scripts/run_experiment.py --config configs/experiment_qwen25_1p5b.yaml --resume
```

Ignore old checkpoints and rebuild probe outputs from scratch:

```bash
python scripts/run_experiment.py --config configs/experiment_qwen25_1p5b.yaml --fresh
```

Run the current live abstain benchmark:

```bash
python scripts/run_abstain_benchmark_halubench.py
```

Recompute the selective prediction curve from cached detector scores:

```bash
python scripts/compute_selective_prediction_halubench.py
```

## Working Norms

- Read repo-local code and config before inferring behavior from filenames or prior assumptions.
- Prefer changing YAML config values over hardcoding experiment parameters in Python.
- Keep edits focused and reproducible; avoid broad refactors unless the task explicitly calls for them.
- Preserve the dry-run path when possible so future agents can validate changes without full model or dataset access.
- Treat optional dependencies as optional. Some metrics and plots degrade gracefully when libraries such as `GraphRicciCurvature`, `geomloss`, `hdbscan`, or `umap-learn` are unavailable.
- When changing pipeline behavior, keep entrypoint semantics stable unless the task explicitly requires a workflow change.
- Before inventing a new intervention family, check whether the repo already contains a tested negative result in:
  - `outputs/pglac_*`
  - `outputs/icas_*`
  - `outputs/dras_*`
  - `outputs/verdict_circuit_*`
- Default to **using the detector and abstain** as the benchmark baseline unless the user explicitly asks for a different policy.
- If you are extending intervention work, prefer:
  - new evidence or new mechanistic diagnostics
  - or a clearly different intervention family
  over small variants of already-failed fixed-direction steering.

## Experiment Safety Notes

- Do not edit generated files under `outputs/` or checkpoint contents under `outputs/checkpoints/` unless the task is specifically about output inspection, cleanup, or post-processing.
- Be careful with `--resume` versus `--fresh`: resume should preserve existing manifests and checkpoints, while fresh should intentionally invalidate prior probe state.
- Keep offline compatibility in mind. The code supports dry-run mode and synthetic fallback data when remote datasets or model assets are unavailable.
- Avoid introducing hidden environment assumptions about GPUs, cached Hugging Face snapshots, or internet access without documenting the constraint in code or config.

## Validation Expectations

- For code changes, run at least the dry-run entrypoint when feasible:

```bash
python scripts/run_experiment.py --config configs/experiment_qwen25_1p5b.yaml --dry-run
```

- For post-processing / benchmark-only changes, prefer reusing cached outputs and avoid unnecessary full model reruns.
- If you claim a new intervention beats the current baseline, compare it explicitly against:
  - base Qwen / pass-all
  - detector + abstain
- If changing config parsing, entrypoint wiring, or stage orchestration, verify the experiment still loads config successfully and reaches the expected execution stage.
- If full execution is not feasible because model weights, datasets, optional libraries, or hardware are unavailable, state that clearly and name the limiting dependency in your handoff.
- Before finalizing doc or workflow edits, confirm referenced paths and commands match the current repository structure.
