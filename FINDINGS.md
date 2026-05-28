# Findings

Last updated: 2026-04-21

This document is the current honest synthesis of what this repository has established about hallucination-like false passes in `Qwen/Qwen2.5-1.5B`, and what the original manifold/basin hypothesis now looks like after the later mechanistic and intervention work.

## Bottom line

The original basin-trap story is no longer the best explanation.

The strongest supported result is a **verdict-access gap**:
- the model's prefill hidden states contain strong unsupportedness-related signal before generation
- the final `PASS/FAIL` readout underuses that signal
- external probing can recover it well enough to support a strong detector
- **detector + abstain** is the current best operational policy

The current honest state of the project is:
- hidden-state geometry contains useful predictive signal
- a simple frozen detector at layer 17 works well
- late selective editing remains unvalidated
- the best intervention families tested so far do **not** cleanly beat detector + abstain

## Established findings

### 1. The original basin-trap / manifold hypothesis is disconfirmed as the main explanation

Canonical verdict from [verdict.json](/C:/Users/Harsh/Desktop/AI%20for%2011th/manifold_hypothesise/outputs/clean_run_bs4/reports/verdict.json): `disconfirms_hypothesis`.

Important supporting numbers from [metrics_summary.json](/C:/Users/Harsh/Desktop/AI%20for%2011th/manifold_hypothesise/outputs/clean_run_bs4/reports/metrics_summary.json):
- `mechanism_trap_pass_auc = 0.4893`
- `mechanism_gen_basin_trap_pass_auc = 0.4954`
- `mechanism_slip_effect = 0.0`
- `mechanism_ordering_fraction = 0.0031`
- `mechanism_trap_significant_features = 0`
- `mechanism_gen_basin_trap_significant_features = 0`

Interpretation:
- simple basin/slip/trap features are not separating false-pass from true-pass in the way the original hypothesis predicted
- geometry helps as a predictor in aggregate, but the specific basin-trap mechanism did not survive the later checks

### 2. The strongest positive result is the verdict-access gap

From [summary.json](/C:/Users/Harsh/Desktop/AI%20for%2011th/manifold_hypothesise/outputs/evidence_readout_bs4/summary.json):
- best layer for false-pass signal: `layer 17`
- `best_layer_pred_pass_auprc = 0.9222`
- model readout on the same predicted-pass subset: `recomputed_readout_pred_pass_auprc = 0.4254`
- low-rank final evidence readout still strong: `final_rank4_pred_pass_auprc = 0.8563`
- mechanistic delta over logits: `+0.3455 AUPRC`
- joint mechanistic + token-time delta over token-time alone: `+0.1531 AUPRC`

Interpretation:
- unsupportedness-like signal is present well before the final verdict token
- the model is not fully bottlenecked by lack of information; it is bottlenecked by how that information reaches the readout
- this is the clearest positive scientific finding in the repo

### 3. Evidence of unsupportedness appears early, but the final verdict bottleneck is late and unresolved

From [mechanism_summary.json](/C:/Users/Harsh/Desktop/AI%20for%2011th/manifold_hypothesise/outputs/verdict_circuit_qwen25_1p5b_combo_audit_fullpass/mechanism_summary.json):
- representational onset appears at `3.mlp_out`
- onset delta: `+0.1254 AUPRC`, `p = 2.22e-11`
- best residual layer in the late stack: `21`
- late suppressor search found causal heads/components, but the final label remained `mechanism_unresolved`

Interpretation:
- the relevant evidence is present surprisingly early
- late attention layers matter causally for the final verdict
- but the mechanism is not a clean one-direction late veto or a validated low-rank editor target

### 4. Detector + abstain is the best operational baseline we currently have

There are two benchmark views and both matter:

Cached-score confirmatory benchmark from [summary.json](/C:/Users/Harsh/Desktop/AI%20for%2011th/manifold_hypothesise/outputs/selective_prediction_halubench/summary.json) and [summary.json](/C:/Users/Harsh/Desktop/AI%20for%2011th/manifold_hypothesise/outputs/abstain_benchmark_halubench/summary.json):
- full coverage baseline accuracy: `0.5000`
- at `tau = 0.219`, coverage: `0.4559`
- answered accuracy: `0.8403`
- false-pass rate at that operating point: `0.0728`
- best answered-accuracy point on the cached curve: `0.8423` at coverage `0.4617`

Latest fully live end-to-end rerun from [selective_prediction_summary.json](/C:/Users/Harsh/Desktop/AI%20for%2011th/manifold_hypothesise/outputs/selective_prediction_live/selective_prediction_summary.json):
- baseline live accuracy: `0.4751`
- selective live accuracy at `tau = 0.2191637183224948`: `0.6513`
- coverage: `0.4559`
- best live curve point: accuracy `0.6556` at coverage `0.4617`

Interpretation:
- the exact metric level depends on the evaluation setup
- but across both cached and live views, the same operational story survives: **abstaining on high-risk inputs materially improves accuracy on answered cases while roughly halving coverage**
- this remains the strongest deployable result in the repo

### 5. Prompt-end / prefill detectors are genuinely strong

From [summary.json](/C:/Users/Harsh/Desktop/AI%20for%2011th/manifold_hypothesise/outputs/prefill_rerun_bs4/summary.json):
- `prompt_only_full` detector: `AUPRC 0.8517`, `AUROC 0.8667`
- `prompt_only_mech_core` detector: `AUPRC 0.8576`, `AUROC 0.8687`
- `token_time_only` is weaker: `AUPRC 0.7176`, `AUROC 0.7389`
- `joint_oracle` is best overall: `AUPRC 0.8700`, `AUROC 0.8762`

Interpretation:
- prompt-end information already carries most of the usable signal
- token-time features help, but they are not the main story
- the core result is not “generation dynamics reveal hallucination,” but rather “prefill representations already know more than the verdict readout expresses”

### 6. Rerun / stricter grounding does not beat abstention

From [summary.json](/C:/Users/Harsh/Desktop/AI%20for%2011th/manifold_hypothesise/outputs/prefill_rerun_bs4/summary.json):
- baseline unsafe-pass count: `654`
- abstain unsafe-pass count: `185`
- rerun strict-grounding unsafe-pass count: `391`

Interpretation:
- asking the model to try again under stricter grounding is worse than simply abstaining on the flagged cases
- the model does not reliably self-correct enough to justify rerun over abstain

### 7. PGLAC is an honest negative result so far

From [summary.json](/C:/Users/Harsh/Desktop/AI%20for%2011th/manifold_hypothesise/outputs/pglac_full_halu_only_v2/summary.json):
- status: `editor_underidentified`
- gate still excellent: calibration `AUROC 0.8870`, `AUPRC 0.8932`
- precheck found no eligible late correction subspace

From [grassmannian_result_summary.json](/C:/Users/Harsh/Desktop/AI%20for%2011th/manifold_hypothesise/outputs/dras_full_halu/grassmannian_result_summary.json):
- status: `stable_but_non_discriminative_late_subspace`
- conclusion: stable late subspace exists, but it does not separate false-pass from true-pass well enough for selective editing

Interpretation:
- the detector part works
- the late fixed-subspace editor part does not
- this pushes the mechanism away from “there is a clean low-rank late edit” and toward “the late routing is input-conditional or distributed”

### 8. ICAS v1 and v2 do not beat abstain

From [summary.json](/C:/Users/Harsh/Desktop/AI%20for%2011th/manifold_hypothesise/outputs/icas_full_3layers/summary.json):
- verdict: `icas_not_better_than_abstain`
- best injection layer: `19`

From [summary.json](/C:/Users/Harsh/Desktop/AI%20for%2011th/manifold_hypothesise/outputs/icas_v2_headgroup_full/summary.json):
- verdict: `icas_v2_not_better_than_abstain`

Additional interpretation from [icas_v1_review.md](/C:/Users/Harsh/Desktop/AI%20for%2011th/manifold_hypothesise/icas_v1_review.md):
- the learned steering vectors collapse toward a near-fixed direction
- this makes ICAS behave more like a softened generic steer than a truly input-conditional correction

Interpretation:
- ICAS can change behavior
- it does not provide a clean selective correction that dominates detector + abstain
- the v1 collapse result is important because it says “learning a steering MLP” is not automatically enough to escape the fixed-direction failure mode

### 9. DRAS does not beat abstain either

From [summary.json](/C:/Users/Harsh/Desktop/AI%20for%2011th/manifold_hypothesise/outputs/dras_full_halu/summary.json):
- verdict: `dras_not_better_than_abstain`

Interpretation:
- the late-subspace and dynamic residual steering route also failed to cleanly overtake the abstain baseline

### 10. Signal-gated domain-readout LoRA does not transfer from chat to multiple-choice reasoning

From `outputs/workspaces/domain_readout_qwen35_0p8b_base/`:
- frozen correctness probe (layer 16, trained on MMLU) gates a tiny rank-8 readout adapter
- adapters trained on `ultrachat_200k`, `sciq`, and `Magicoder-OSS-Instruct-75K` conversations, plus a unified round-robin mix
- chat-domain eval CE improved (e.g., unified: 1.4739 -> 1.4193; science: 1.4511 -> 1.0826)
- **regular MMLU accuracy flat**: instruct 0.23325 -> 0.23325, science 0.23325 -> 0.23250, code 0.23325 -> 0.23250, unified 0.23325 -> 0.23300
- **MMLU-Pro flat or near-flat**: best bump instruct +0.00075, others +0.00050
- calibration diagnostics (`mmlu_confidence_diagnostics.json`) show the adapter inflates confidence on wrong answers rather than improving it:
  - unified wrong-answer mean confidence: 0.8191 -> 0.8274
  - ECE: 0.5878 -> 0.5955
  - confidence AUPRC for correctness: 0.2541 -> 0.2491
  - science and code adapters are even worse on calibration

Interpretation:
- the frozen probe signal transfers enough to activate the gate on conversational data
- the adapter learns real next-token behavior for chat, but that learned correction **does not transfer into better multiple-choice decision geometry**
- this is **detection != correction** in a new form: even a valid detector + a learned conditional head cannot bridge the verdict-access gap cross-domain
- adds to the convergent negative result: the relevant computation is task-bound and not separable into a lightweight add-on module

## Current mechanistic picture

The most defensible current story is:
- evidence of unsupportedness is represented early and strongly enough to be externally decoded
- the final verdict path does not cleanly expose that evidence in the model's own `PASS/FAIL` output
- late attention layers are causally important, but the correction target is not a simple fixed low-rank direction
- the likely failure mode is some combination of distributed routing, input-conditional computation, and a late verdict bottleneck

In shorter form:
- **early evidence signal, late verdict bottleneck, no validated selective editor**

## What we should stop saying

We should stop describing the project as if any of the following were still the leading claim:
- hallucinations are mainly explained by a basin trap or slip-style manifold mechanism
- there is already a validated late low-rank editor that can safely fix false-passes
- rerun-under-stricter-grounding is better than abstention
- any current intervention family has clearly surpassed detector + abstain
- a frozen correctness signal can gate a cross-domain learned readout correction that fixes MC reasoning

## What is still open

These are still live questions, but they are not yet positive findings:
- whether an input-conditional editor, attention-pattern intervention, or routing-level intervention can beat detector + abstain
- whether larger discovery pools or different datasets materially change the late-subspace picture
- whether the same verdict-access gap replicates as cleanly outside HaluBench under official external grading

## Practical conclusion

If someone asks what this project has really found, the clean answer is:
- the original basin-trap hypothesis did not hold up as the main explanation
- prefill hidden states contain strong unsupportedness signal that the final verdict underuses
- a frozen layer-17 detector can exploit that signal well
- abstaining on flagged inputs is the strongest operational policy we currently have
- selective editing remains an honest negative-result area, not a solved mechanism

## Primary source artifacts

The main artifacts behind this summary are:
- [verdict.json](/C:/Users/Harsh/Desktop/AI%20for%2011th/manifold_hypothesise/outputs/clean_run_bs4/reports/verdict.json)
- [metrics_summary.json](/C:/Users/Harsh/Desktop/AI%20for%2011th/manifold_hypothesise/outputs/clean_run_bs4/reports/metrics_summary.json)
- [summary.json](/C:/Users/Harsh/Desktop/AI%20for%2011th/manifold_hypothesise/outputs/evidence_readout_bs4/summary.json)
- [summary.json](/C:/Users/Harsh/Desktop/AI%20for%2011th/manifold_hypothesise/outputs/abstain_benchmark_halubench/summary.json)
- [summary.json](/C:/Users/Harsh/Desktop/AI%20for%2011th/manifold_hypothesise/outputs/selective_prediction_halubench/summary.json)
- [selective_prediction_summary.json](/C:/Users/Harsh/Desktop/AI%20for%2011th/manifold_hypothesise/outputs/selective_prediction_live/selective_prediction_summary.json)
- [summary.json](/C:/Users/Harsh/Desktop/AI%20for%2011th/manifold_hypothesise/outputs/prefill_rerun_bs4/summary.json)
- [mechanism_summary.json](/C:/Users/Harsh/Desktop/AI%20for%2011th/manifold_hypothesise/outputs/verdict_circuit_qwen25_1p5b_combo_audit_fullpass/mechanism_summary.json)
- [summary.json](/C:/Users/Harsh/Desktop/AI%20for%2011th/manifold_hypothesise/outputs/pglac_full_halu_only_v2/summary.json)
- [grassmannian_result_summary.json](/C:/Users/Harsh/Desktop/AI%20for%2011th/manifold_hypothesise/outputs/dras_full_halu/grassmannian_result_summary.json)
- [summary.json](/C:/Users/Harsh/Desktop/AI%20for%2011th/manifold_hypothesise/outputs/icas_full_3layers/summary.json)
- [summary.json](/C:/Users/Harsh/Desktop/AI%20for%2011th/manifold_hypothesise/outputs/icas_v2_headgroup_full/summary.json)
- [summary.json](/C:/Users/Harsh/Desktop/AI%20for%2011th/manifold_hypothesise/outputs/dras_full_halu/summary.json)
- [technical_review.md](/C:/Users/Harsh/Desktop/AI%20for%2011th/manifold_hypothesise/technical_review.md)
- [pglac_review.md](/C:/Users/Harsh/Desktop/AI%20for%2011th/manifold_hypothesise/pglac_review.md)
- [icas_v1_review.md](/C:/Users/Harsh/Desktop/AI%20for%2011th/manifold_hypothesise/icas_v1_review.md)
- `outputs/workspaces/domain_readout_qwen35_0p8b_base/summary.json`
- `outputs/workspaces/domain_readout_qwen35_0p8b_base/mmlu_eval_cached_all.json`
- `outputs/workspaces/domain_readout_qwen35_0p8b_base/mmlu_confidence_diagnostics.json`
