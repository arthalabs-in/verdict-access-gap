# Manifold Hypothesis Experiment Pipeline

This repository studies hallucination-like false passes in grounded verification tasks, primarily with `Qwen/Qwen2.5-1.5B` on HaluBench-style binary `PASS/FAIL` prompts.

> **Current status:** The original basin-trap / manifold hypothesis is **disconfirmed** as the main explanation. The strongest supported result is the **verdict-access gap**: prefill hidden states contain strong unsupportedness-related signal that the model's own final `PASS/FAIL` readout dramatically underuses.

## What it actually found

- **Verdict-access gap (strongest positive result):** A frozen logistic probe at layer 17 achieves AUPRC 0.922 for false-pass detection, while the model's own readout achieves only 0.425 on the same subset. The signal appears as early as layer 3 MLP.
- **Detector + abstain is the best operational policy:** Abstaining on flagged inputs improves answered-case accuracy from ~50% to ~84% while keeping false-pass rate under 8%.
- **Prompt-end detectors outperform generation-time features:** The core signal is present before generation begins, enabling pre-generation routing decisions.
- **Five intervention families tested — all honest negative results:** Heretic (rank-1 surgery), PGLAC (fixed low-rank), ICAS v1/v2 (learned steering), and DRAS (dynamic residual) all change behavior but do **not** cleanly beat detector + abstain. These modules are preserved in the codebase as markers for failed experimental lines.
- **Late selective editing remains unvalidated:** The mechanism appears to be distributed and input-conditional, not a clean fixed-direction or low-rank target.

## Quick start

1. Install dependencies:

```bash
pip install -r requirements.txt
```

2. Run a fast synthetic smoke test (no GPU or dataset download required):

```bash
python scripts/run_experiment.py --config configs/experiment_qwen25_1p5b.yaml --dry-run
```

3. Run the full experiment:

```bash
python scripts/run_experiment.py --config configs/experiment_qwen25_1p5b.yaml
```

4. Run the live abstain benchmark (current best operational policy):

```bash
python scripts/run_abstain_benchmark_halubench.py
```

5. Recompute selective prediction curve from cached detector scores:

```bash
python scripts/compute_selective_prediction_halubench.py
```

## Main outputs

- `outputs/checkpoints/`: serialized intermediate artifacts and probe states.
- `outputs/reports/metrics_summary.json`: key numbers for hypothesis testing.
- `outputs/reports/verdict.json`: automated support / partial / disconfirm verdict.
- `outputs/figures/`: manifold and consensus plots.

The full `outputs/` tree is intentionally not tracked in Git because it contains large generated caches and repeated runs. Small publishable copies of the key summaries live in [`results/`](results/).

## Canonical result artifacts

These are the most important output directories and what they mean:

| Artifact | Location | What it shows |
|----------|----------|---------------|
| Original falsification | `outputs/clean_run_bs4/reports/verdict.json` | Basin-trap hypothesis disconfirmed |
| Verdict-access gap | `outputs/evidence_readout_bs4/summary.json` | Strongest positive scientific result |
| Mechanism audit | `outputs/verdict_circuit_qwen25_1p5b_combo_audit_fullpass/mechanism_summary.json` | Early onset, late bottleneck, unresolved |
| Detector + abstain (cached) | `outputs/selective_prediction_halubench/summary.json` | Best operational baseline |
| Detector + abstain (live) | `outputs/selective_prediction_live/selective_prediction_summary.json` | End-to-end live rerun |
| Prompt-only detector | `outputs/prefill_rerun_bs4/summary.json` | Prefill signal > token-time signal |

For the GitHub-visible evidence packet, see [`results/README.md`](results/README.md).

For a full synthesis, see [`FINDINGS.md`](FINDINGS.md).

## Notes

- The default model target is `Qwen/Qwen2.5-1.5B`.
- If optional libraries are missing (`GraphRicciCurvature`, `geomloss`, `hdbscan`, `umap-learn`), the pipeline falls back to simpler alternatives and logs what changed.
- Use `--resume` to continue from previous checkpoints. Use `--fresh` to ignore old checkpoints and rebuild probe outputs from scratch.
- Failed intervention families (`icas`, `pglac`, `dras`, `heretic`) are preserved in `src/` and `external/` as explicit markers of tested negative results. Do not treat them as active development lines unless a new run clearly overturns the existing negative results.
- For the current honest mechanistic picture and what is still open, read [`AGENT_GUIDE.md`](AGENT_GUIDE.md) and [`AGENTS.md`](AGENTS.md).

## Honest bottom line

If someone asks what this project has really found, the answer is:
- the original basin-trap hypothesis did not hold up as the main explanation
- prefill hidden states contain strong unsupportedness signal that the final verdict underuses
- a frozen layer-17 detector can exploit that signal well
- abstaining on flagged inputs is the strongest operational policy we currently have
- selective editing remains an honest negative-result area, not a solved mechanism
