# Agent Guide

Last updated: 2026-04-21

This file is the shortest practical guide to what this repository is doing, what the important runs mean, and where the project currently stands.

Use this before proposing new experiments or repeating old intervention variants.

## What This Repo Is About

This repository studies hallucination-like **false passes** on grounded verification prompts, mainly with `Qwen/Qwen2.5-1.5B` on HaluBench-style binary `PASS/FAIL` tasks.

The original idea was that a geometry / basin / trap mechanism explained the failures.

That is no longer the main story.

The strongest current story is the **verdict-access gap**:
- prompt-end hidden states contain strong unsupportedness signal
- the model's own final `PASS/FAIL` verdict underuses that signal
- external probes can decode that signal much better than the raw verdict readout

## Current Project State

If you need the one-paragraph version, it is this:

- the original basin/manifold hypothesis is disconfirmed as the main explanation
- the strongest positive result is the verdict-access gap
- the best operational baseline is **detector + abstain**
- several intervention families change behavior but do **not** cleanly beat detector + abstain
- the strongest recent generalization check is that the **signal replicated on `Qwen/Qwen3.5-0.8B-Base`**

## What To Trust Most

These are the most important artifacts in the repo.

### 1. `outputs/clean_run_bs4`

What it is:
- the canonical clean HaluBench run for the original geometry/mechanism story

Why it matters:
- this is where the original basin/manifold hypothesis was effectively falsified

Read first:
- [verdict.json](/C:/Users/Harsh/Desktop/AI%20for%2011th/manifold_hypothesise/outputs/clean_run_bs4/reports/verdict.json)
- [metrics_summary.json](/C:/Users/Harsh/Desktop/AI%20for%2011th/manifold_hypothesise/outputs/clean_run_bs4/reports/metrics_summary.json)

Interpretation:
- use this when someone asks whether the original manifold/basin theory still stands
- the answer is no

### 2. `outputs/evidence_readout_bs4`

What it is:
- the strongest direct evidence for the verdict-access gap

Why it matters:
- this is the clearest positive scientific result in the repo

Read first:
- [summary.json](/C:/Users/Harsh/Desktop/AI%20for%2011th/manifold_hypothesise/outputs/evidence_readout_bs4/summary.json)

Interpretation:
- hidden-state probes on predicted-pass cases strongly outperform the model's own final readout
- this is the main evidence that the model internally represents unsupportedness more strongly than it expresses it

### 3. `outputs/verdict_circuit_qwen25_1p5b_combo_audit_fullpass`

What it is:
- circuit/mechanism audit for where the signal starts and how late layers participate

Why it matters:
- this refines the mechanism story after the raw evidence-gap result

Read first:
- [mechanism_summary.json](/C:/Users/Harsh/Desktop/AI%20for%2011th/manifold_hypothesise/outputs/verdict_circuit_qwen25_1p5b_combo_audit_fullpass/mechanism_summary.json)

Interpretation:
- evidence onset appears early
- late attention layers matter
- final label is still `mechanism_unresolved`

### 4. `outputs/selective_prediction_halubench`

What it is:
- cached-score selective prediction benchmark for detector + abstain

Why it matters:
- this is the fastest summary of the current best operational policy

Read first:
- [summary.json](/C:/Users/Harsh/Desktop/AI%20for%2011th/manifold_hypothesise/outputs/selective_prediction_halubench/summary.json)

Interpretation:
- high-risk abstention materially improves answered-case accuracy
- this is the benchmark every proposed fix should beat

### 5. `outputs/selective_prediction_live`

What it is:
- live end-to-end detector + abstain rerun, not dependent on cached detector-only summaries

Why it matters:
- this is the strongest honest live operational benchmark

Read first:
- [selective_prediction_summary.json](/C:/Users/Harsh/Desktop/AI%20for%2011th/manifold_hypothesise/outputs/selective_prediction_live/selective_prediction_summary.json)

Interpretation:
- if someone asks for a reproducible live result rather than cached post-processing, point here

### 6. `outputs/selective_prediction_stronger_suite`

What it is:
- stronger control suite for matched-coverage abstention baselines, prompt-only vs answer-conditioned checks, style/logprob controls, layer sweep, domain holdout, and partial cross-model checks

Why it matters:
- this is the main anti-bullshit control bundle

Read first:
- [selective_suite_summary.json](/C:/Users/Harsh/Desktop/AI%20for%2011th/manifold_hypothesise/outputs/selective_prediction_stronger_suite/selective_suite_summary.json)
- [prompt_vs_answer_conditioned_summary.json](/C:/Users/Harsh/Desktop/AI%20for%2011th/manifold_hypothesise/outputs/selective_prediction_stronger_suite/prompt_vs_answer_conditioned_summary.json)
- [matched_coverage_head_to_head.csv](/C:/Users/Harsh/Desktop/AI%20for%2011th/manifold_hypothesise/outputs/selective_prediction_stronger_suite/matched_coverage_head_to_head.csv)

Interpretation:
- the prompt-end signal is real and strong
- but strong simple abstention baselines can still be competitive or stronger operationally

### 7. `outputs/prefill_rerun_bs4`

What it is:
- prompt-only, token-time, and rerun-under-stricter-grounding comparisons

Why it matters:
- this is the cleanest source for “prompt-end signal is already strong” and “rerun does not beat abstain”

Read first:
- [summary.json](/C:/Users/Harsh/Desktop/AI%20for%2011th/manifold_hypothesise/outputs/prefill_rerun_bs4/summary.json)

Interpretation:
- prompt-end signal is already most of the story
- rerun is weaker than abstain

## What The Intervention Families Mean

These runs are mostly meaningful negative results unless a later run clearly overturns them.

### `outputs/pglac_*`

Meaning:
- PGLAC tests whether a late low-rank activation correction can selectively fix false passes

Current status:
- detector works
- editor does not

Primary artifact:
- [summary.json](/C:/Users/Harsh/Desktop/AI%20for%2011th/manifold_hypothesise/outputs/pglac_full_halu_only_v2/summary.json)

Interpretation:
- stable late fixed-subspace editing is not validated

### `outputs/icas_*`

Meaning:
- ICAS tries learned input-conditional steering instead of pure fixed-direction correction

Current status:
- does not beat abstain
- v1 collapses toward a near-fixed steering direction

Primary artifacts:
- [summary.json](/C:/Users/Harsh/Desktop/AI%20for%2011th/manifold_hypothesise/outputs/icas_full_3layers/summary.json)
- [summary.json](/C:/Users/Harsh/Desktop/AI%20for%2011th/manifold_hypothesise/outputs/icas_v2_headgroup_full/summary.json)
- [icas_v1_review.md](/C:/Users/Harsh/Desktop/AI%20for%2011th/manifold_hypothesise/icas_v1_review.md)

Interpretation:
- “learn a steer” is not by itself enough

### `outputs/dras_*`

Meaning:
- DRAS tests late-subspace / dynamic residual steering ideas

Current status:
- not better than abstain
- Grassmannian result says the stable late subspace is not discriminative enough

Primary artifacts:
- [summary.json](/C:/Users/Harsh/Desktop/AI%20for%2011th/manifold_hypothesise/outputs/dras_full_halu/summary.json)
- [grassmannian_result_summary.json](/C:/Users/Harsh/Desktop/AI%20for%2011th/manifold_hypothesise/outputs/dras_full_halu/grassmannian_result_summary.json)

Interpretation:
- stability is not enough; the late stable region is not the right selective-edit target

### `outputs/workspaces/domain_readout_*`

Meaning:
- tests whether a frozen correctness probe can gate a lightweight LoRA adapter trained on conversational data, with the hope that the learned correction transfers to multiple-choice reasoning

Current status:
- chat CE improves, but MMLU and MMLU-Pro accuracy stay flat
- calibration gets worse: confidence inflates on wrong answers
- this is detection != correction again, now in readout-adapter form

Primary artifacts:
- `outputs/workspaces/domain_readout_qwen35_0p8b_base/summary.json`
- `outputs/workspaces/domain_readout_qwen35_0p8b_base/mmlu_eval_cached_all.json`
- `outputs/workspaces/domain_readout_qwen35_0p8b_base/mmlu_confidence_diagnostics.json`

Interpretation:
- even a valid detector signal + a learned conditional head cannot bridge the gap cross-domain
- the learned correction is task-bound

### `outputs/verdict_access_law*`

Meaning:
- model family generalization campaign for the verdict-access-gap claim

Current status:
- historically used to test the scoped “law” story across models
- the evidence-gap clause is more important than the steering clause

Interpretation:
- use this for cross-model signal generalization claims
- do not confuse “full law failed” with “signal failed”

## Latest Important Result

The latest high-value update is the Qwen3.5 replication:

- [QWEN35_VERDICT_ACCESS_REPLICATION.md](/C:/Users/Harsh/Desktop/AI%20for%2011th/manifold_hypothesise/QWEN35_VERDICT_ACCESS_REPLICATION.md)

Main takeaway:
- on `Qwen/Qwen3.5-0.8B-Base`, the evidence-gap signal still replicated strongly
- probe AUPRC: `0.8662`
- readout AUPRC: `0.4554`
- delta: `+0.4108`
- steering still failed

Interpretation:
- the signal claim got stronger
- the fix claim did not

## Where We Are Right Now

The most honest current position is:

### Strong claims
- prompt-end hidden states contain strong unsupportedness / false-pass signal
- the model's own final verdict underuses that signal
- this is a real verdict-access gap, not just a one-run artifact
- detector + abstain is a strong operational baseline
- the signal also replicated on a newer Qwen3.5 checkpoint

### Medium-strength claims
- the effect survives several controls
- some model-family generalization exists
- the bottleneck is likely late and readout-related rather than “the model never had the information”

### Weak or unsupported claims
- we have a validated causal fix
- any current steering/intervention family beats abstain
- the original basin/manifold trap story still explains the failures
- we have isolated one clean, final mechanism
- a frozen correctness probe can gate a cross-domain learned correction that fixes reasoning

## What Not To Say

Do not say:
- “we solved hallucinations”
- “the model knows it is hallucinating” without qualification
- “the basin hypothesis was right”
- “our steering method fixed the problem”
- “the hidden-state detector is clearly the best baseline in every setting”
- “a gated readout adapter can fix the gap” — the signal transfers, the correction does not

Safer phrasing:
- hidden states encode unsupportedness more strongly than the final verdict expresses
- the model appears to underuse internally available evidence
- the strongest current result is mechanistic plus abstention, not causal repair

## If You Need One Starting Point

If you only have time to read three things, read these in order:

1. [FINDINGS.md](/C:/Users/Harsh/Desktop/AI%20for%2011th/manifold_hypothesise/FINDINGS.md)
2. [summary.json](/C:/Users/Harsh/Desktop/AI%20for%2011th/manifold_hypothesise/outputs/evidence_readout_bs4/summary.json)
3. [QWEN35_VERDICT_ACCESS_REPLICATION.md](/C:/Users/Harsh/Desktop/AI%20for%2011th/manifold_hypothesise/QWEN35_VERDICT_ACCESS_REPLICATION.md)

That gives:
- the old story that failed
- the main signal result
- the strongest newer-model replication
