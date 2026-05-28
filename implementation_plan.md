# ARQB Implementation Plan

Implement Attention Routing Repair via Probe-Guided QK Bias Injection (ARQB) as a staged experiment, not as a full intervention package on day one.

The goal is to test a specific hypothesis:

- false-pass failures persist partly because late verdict-relevant attention heads do not read the right evidence-bearing prompt tokens
- a small learned bias on the verdict token's attention row can improve the final `PASS/FAIL` readout without collapsing correct behavior

This plan is intentionally narrower than a "full feature" rollout. It is structured to fail fast if the current backend or falsification checks do not support the intervention.

## Design Principles

- Reproducibility first: all experiment choices live in config or are written into run metadata.
- Small surface area: start with the minimum code needed to prove the intervention path is viable.
- No hidden coupling to private helpers in other interventions.
- No architectural sprawl before the attention-score interception path is proven on the current Qwen backend.
- Detector + abstain remains the benchmark baseline unless confirmatory results beat it explicitly.

## Scope

### In Scope

- A backend-specific ARQB path for the currently used Qwen/Qwen2.5-1.5B setup
- Read-only capture of verdict-row attention distributions for a small set of late heads
- An oracle-bias falsification stage
- A learned bias model only if the backend spike and falsification stage pass
- Confirmatory evaluation against:
  - base Qwen / pass-all
  - detector + abstain
  - a generic late-head residual steering control

### Out of Scope for V1

- General support for arbitrary model families or attention backends
- Large new framework abstractions
- Multiple intervention families in one plan
- Claims of success based only on coverage increase without matched-risk comparison

## Proposed Architecture

Use a small, flat implementation instead of a large subpackage.

### [NEW] `src/manifold_pipeline/arqb.py`

Single orchestration module for:

- `ARQBConfig`
- `ARQBArtifacts`
- `run_arqb_study(...)`
- config validation
- falsification orchestration
- training orchestration
- confirmatory evaluation
- artifact writing

This should mirror the role of `icas.py` and `pglac.py` rather than creating a many-file subpackage before the idea is validated.

### [NEW] `src/manifold_pipeline/arqb_hooks.py`

Backend-specific attention capture and injection utilities:

1. `capture_layer17_prompt_and_tokens(model_probe, prompts)`
   - one forward pass
   - captures layer-17 hidden states at:
     - prompt end: `[batch, d_model]`
     - all prompt token positions: `[batch, seq_len, d_model]`
   - prompt tokens only, not generated-answer tokens

2. `capture_verdict_row_attention(model_probe, prompts, target_heads)`
   - returns attention distributions for the verdict token row only
   - output shape per head:
     - `[batch, seq_len]`
   - captures post-softmax attention over prompt tokens only

3. `forward_mc_logits_with_attention_bias(model_probe, prompts, bias_specs, positive_choice_letter="B", negative_choice_letter="A")`
   - applies additive bias only to the verdict token's attention row for configured heads
   - returns the same output contract as `forward_mc_logits_with_residual_addition`

This module is allowed to be backend-specific. If the model is not running in the supported attention mode, it must raise a clear error and terminate the ARQB run before training.

### [MODIFY] `src/manifold_pipeline/model_probe.py`

Add one minimal helper only:

- `get_attention_backend_info() -> dict[str, Any]`

It should report only what ARQB needs to make a go/no-go decision, for example:

- attention implementation name
- whether verdict-row interception is supported
- decoder-layer access path

Do not move ARQB logic into `model_probe.py`. Keep the heavy lifting in `arqb_hooks.py`.

### [NEW] `scripts/test_arqb.py`

CLI entrypoint matching existing intervention scripts:

- `--config`
- `--source-output`
- `--evidence-output`
- `--output-dir`
- `--seed`
- `--dry-run`
- optional overrides for:
  - `--train-steps`
  - `--train-batch-size`
  - `--lr`
  - `--alpha-init`
  - `--skip-falsification`

The script should load config, build `ModelProbe`, and call `run_arqb_study(...)`.

## Config Plan

Do not hardcode experimental knobs in Python.

Add a dedicated ARQB config block to a benchmark config or a dedicated ARQB preset YAML:

```yaml
arqb:
  enabled: true
  gate_layer: 17
  target_heads:
    - [19, 4]
    - [21, 10]
    - [21, 5]
  supported_attention_backend: eager
  alpha_init: 0.0
  train_steps: 500
  train_batch_size: 32
  learning_rate: 1.0e-3
  loss_weights:
    routing: 1.0
    preservation: 5.0
    kl_logit: 1.0
    bias_norm: 0.1
  falsification:
    min_jsd: 0.05
    min_reference_topk_fraction: 0.60
    topk: 5
    oracle_min_false_pass_reduction: 0.30
    oracle_max_false_fail_rate: 0.05
  evaluation:
    policy_mode: matched_coverage_vs_abstain
    target_coverages: [0.25, 0.50, 0.75]
```

The run summary must write the resolved ARQB config into output metadata.

## Staged Execution Plan

### Phase 0: Backend Viability Spike

This phase is mandatory. If it fails, the run exits with `backend_unsupported` and no training starts.

Deliverables:

- confirm the current Qwen attention backend is the expected supported mode
- prove we can capture the verdict-row attention distribution for one target head
- prove we can inject a no-op bias and recover identical predictions to baseline
- prove hooks/patches are installed and removed cleanly across repeated calls

Required acceptance checks:

- identical logits under zero bias within numerical tolerance
- identical predictions under zero bias
- no persistent monkey-patch state after the forward call
- clear error when the backend is unsupported

### Phase 1: Falsification Checks

Only proceed to learned training if all falsification checks pass on discovery data.

#### 1. Attention Divergence Check

`check_attention_divergence(...)`

- input:
  - matched false-pass / true-pass pairs from the HaluBench matched pool
- measurement:
  - capture verdict-row attention distributions for each target head
  - compute Jensen-Shannon divergence between the two prompt-token distributions within each pair
- pass condition:
  - mean JSD across pairs is greater than `arqb.falsification.min_jsd` for at least one target head

#### 2. Reference-Token Read Check

`check_reference_token_alignment(...)`

Define this explicitly:

- "reference/context tokens" are the prompt-token indices belonging to the quoted or retrieved evidence passage span used in the HaluBench prompt template
- token spans must be derived from the exact final prompt string after tokenization
- if the prompt was truncated, the stored span must reflect the truncated token indices actually seen by the model

Measurement:

- on true-pass examples only
- for each target head, take the top-`k` verdict-row attended prompt-token positions
- compute the fraction that fall inside the reference/context token span

Pass condition:

- mean fraction across true-pass rows is at least `arqb.falsification.min_reference_topk_fraction` for at least one target head

#### 3. Oracle Bias Check

`check_oracle_bias(...)`

Define oracle bias explicitly:

- for a matched pair and one head:
  - `oracle_bias = attention_true_pass - attention_false_pass`
- bias is applied only on the verdict token row and only over prompt tokens

Evaluation protocol:

- fit nothing new here
- apply oracle bias on the discovery split only
- compare against the ungated control on predicted-pass cases

Pass condition:

- false-pass rate is reduced by at least `oracle_min_false_pass_reduction`
- false-fail rate among true-pass cases remains below `oracle_max_false_fail_rate`

If any falsification check fails:

- write `falsification_results.json`
- write summary verdict `arqb_falsified_pretraining`
- stop the run

### Phase 2: Learned Bias Model

Only starts if Phases 0 and 1 pass.

Implement one minimal model:

- `AttentionRoutingBias(nn.Module)`
  - verdict encoder: `Linear(d_model -> d_hidden)`
  - token encoder: `Linear(d_model -> d_hidden)`
  - one small scorer per target head
  - scalar output per prompt token per target head
  - zero-initialized final layer

Inputs:

- layer-17 prompt-end state
- layer-17 prompt-token states

Outputs:

- one additive bias vector `[batch, seq_len]` per target head

Training rules:

- freeze the base model
- train on discovery only
- all hyperparameters come from config
- write training history every run

Initial loss structure:

- routing loss:
  - reduce false-pass verdict margin on false-pass rows
- preservation loss:
  - preserve baseline verdict margin on true-pass rows
- KL logit loss:
  - keep overall option distribution near baseline
- bias norm penalty:
  - discourage large indiscriminate bias fields

The exact loss formula must be written into the summary artifact for reproducibility.

### Phase 3: Confirmatory Evaluation

Evaluate on confirmatory only after all model selection is complete.

Compare these policies:

1. `control`
   - base model, no abstention
2. `detector_only_abstain`
   - frozen detector with threshold selected on calibration
3. `generic_head_diff_steer`
   - existing late-head residual steering control if available
4. `arqb`
   - learned attention bias intervention, no abstention
5. `arqb_plus_detector_abstain`
   - ARQB answer when detector allows, abstain otherwise

Primary confirmatory metrics:

- overall accuracy
- false-pass rate
- true-pass accuracy
- true-fail accuracy
- selective accuracy
- coverage
- matched-coverage comparison against detector + abstain

Success criteria for a positive result:

- ARQB or ARQB+detector must beat detector + abstain on confirmatory selective accuracy at matched or higher coverage
- the result must not be driven by a large increase in false fails

If this bar is not met, the verdict should remain some form of:

- `arqb_not_better_than_abstain`

## Data and Split Policy

Use the existing HaluBench matched-pair workflow already used in intervention studies.

Requirements:

- deterministic pair split into discovery, calibration, confirmatory
- pair integrity preserved across splits
- any capping is per split and recorded in metadata
- no confirmatory labels used for:
  - target-head selection
  - threshold selection
  - loss tuning
  - model selection

Do not directly import private helpers from `pglac.py` if that creates tight coupling.

If common pair-splitting or bundle-capture logic is needed, first extract the truly shared pieces into a small neutral helper module, then reuse that helper from both ARQB and existing interventions.

## Artifact Plan

Write these artifacts under the ARQB output directory:

- `backend_check.json`
- `falsification_results.json`
- `discovery_training_history.csv`
- `calibration_summary.json`
- `confirmatory_comparison.csv`
- `per_input_confirmatory.csv`
- `summary.json`

Recommended summary fields:

- `status`
- `verdict`
- `supported_attention_backend`
- `target_heads`
- `falsification_passed`
- `best_calibration_setting`
- `confirmatory_accuracy`
- `confirmatory_false_pass_rate`
- `confirmatory_selective_accuracy`
- `confirmatory_coverage`
- `beats_detector_abstain`

## Verification Plan

### Automated Checks

1. Import check

```bash
python -c "from manifold_pipeline.arqb import run_arqb_study; print('imports OK')"
```

2. Bias model shape check

```bash
python -c "
import torch
from manifold_pipeline.arqb import AttentionRoutingBias
m = AttentionRoutingBias(d_model=1536, d_hidden=128, target_heads=[(19, 4), (21, 10), (21, 5)])
h_v = torch.randn(2, 1536)
h_all = torch.randn(2, 50, 1536)
out = m(h_v, h_all)
assert set(out.keys()) == {(19, 4), (21, 10), (21, 5)}
assert all(v.shape == (2, 50) for v in out.values())
print('shapes OK')
"
```

3. No-op bias identity test

- zero bias must preserve logits and predictions to numerical tolerance

4. Hook cleanup test

- repeated ARQB forward calls must not accumulate wrappers or change behavior

5. Unsupported-backend failure test

- the run must exit cleanly with a machine-readable status

6. Deterministic falsification test

- same seed and same matched pool must reproduce the same falsification outputs

### Manual Validation

Dry-run path should still work and must stop before unsupported live-only steps if necessary:

```bash
python scripts/test_arqb.py \
  --config configs/experiment_qwen25_1p5b_clean_bs4.yaml \
  --source-output outputs/clean_run_bs4 \
  --evidence-output outputs/evidence_readout_bs4 \
  --output-dir outputs/arqb_bs4_dryrun \
  --seed 20260320 \
  --dry-run
```

Full live run:

```bash
python scripts/test_arqb.py \
  --config configs/experiment_qwen25_1p5b_clean_bs4.yaml \
  --source-output outputs/clean_run_bs4 \
  --evidence-output outputs/evidence_readout_bs4 \
  --output-dir outputs/arqb_bs4 \
  --seed 20260320
```

Success is determined by:

- `backend_check.json` says verdict-row interception is supported
- `falsification_results.json` shows all gates passed
- `summary.json` reports the confirmatory verdict
- `confirmatory_comparison.csv` shows explicit comparison against detector + abstain

## Go / No-Go Rule

Proceed with full ARQB implementation only if:

1. Phase 0 proves the attention interception path is stable on the current backend
2. all falsification checks pass
3. the confirmatory protocol is wired to compare explicitly against detector + abstain

If any of those three are not satisfied, stop and record a negative result rather than expanding the intervention code further.
