# Qwen3.5 Verdict-Access Replication

Last updated: 2026-04-19

This note records the live replication run of the verdict-access-gap experiment on `Qwen/Qwen3.5-0.8B-Base`.

## Bottom line

The **signal claim replicated strongly** on a newer Qwen-family model.

What held up:
- prompt-end hidden states still contain much stronger unsupportedness signal than the model's final `PASS/FAIL`-style readout expresses
- the effect is large, statistically strong, and consistent between discovery and confirmatory splits

What did not hold up:
- the steering / causal-fix clause still failed
- this is evidence for the **signal**, not evidence that we can reliably exploit it with the current intervention

## Run

Command used:

```bash
python scripts/test_verdict_access_law.py --output-dir outputs/verdict_access_law_qwen35_0p8b_base --models qwen35_0p8b_base
```

Primary config:
- [qwen35_0p8b_base.yaml](/C:/Users/Harsh/Desktop/AI%20for%2011th/manifold_hypothesise/configs/law_panel/qwen35_0p8b_base.yaml)

Primary outputs:
- [model_summary.json](/C:/Users/Harsh/Desktop/AI%20for%2011th/manifold_hypothesise/outputs/verdict_access_law_qwen35_0p8b_base/per_model/qwen35_0p8b_base/model_summary.json)
- [evidence_gap_summary.json](/C:/Users/Harsh/Desktop/AI%20for%2011th/manifold_hypothesise/outputs/verdict_access_law_qwen35_0p8b_base/per_model/qwen35_0p8b_base/evidence_gap_summary.json)
- [causal_steer_summary.json](/C:/Users/Harsh/Desktop/AI%20for%2011th/manifold_hypothesise/outputs/verdict_access_law_qwen35_0p8b_base/per_model/qwen35_0p8b_base/causal_steer_summary.json)
- [panel_summary.json](/C:/Users/Harsh/Desktop/AI%20for%2011th/manifold_hypothesise/outputs/verdict_access_law_qwen35_0p8b_base/panel_summary.json)

## Headline numbers

From [evidence_gap_summary.json](/C:/Users/Harsh/Desktop/AI%20for%2011th/manifold_hypothesise/outputs/verdict_access_law_qwen35_0p8b_base/per_model/qwen35_0p8b_base/evidence_gap_summary.json):
- best layer: `23`
- confirmatory predicted-pass count: `1200`
- hidden-state probe AUPRC: `0.8662`
- final readout AUPRC: `0.4554`
- hidden-state probe AUROC: `0.8813`
- final readout AUROC: `0.5217`
- delta AUPRC: `+0.4108`
- permutation `p = 0.00049975`
- discovery delta AUPRC: `+0.4097`
- matched-pair decoupled enrichment: `4.4`
- matched-pair Fisher `p = 6.93e-100`
- `clause_a_pass = true`

Interpretation:
- the prompt-end hidden state carries a large amount of unsupportedness signal
- the final readout is dramatically weaker on the same problem
- the result is not a tiny edge case; it is a large gap with a very small p-value

## Steering result

From [causal_steer_summary.json](/C:/Users/Harsh/Desktop/AI%20for%2011th/manifold_hypothesise/outputs/verdict_access_law_qwen35_0p8b_base/per_model/qwen35_0p8b_base/causal_steer_summary.json):
- evaluation set size: `152`
- false-pass control rate: `0.4013`
- false-pass steer rate: `0.4013`
- false-pass reduction: `0.0`
- false-fail delta: `0.0`
- `clause_b_pass = false`
- `clause_c_pass = true`

Interpretation:
- the evidence/readout gap replicated
- the current steer still did nothing
- this strengthens the claim that the **signal exists**, but weakens any claim that the current intervention is the right causal fix

## Overall status

From [model_summary.json](/C:/Users/Harsh/Desktop/AI%20for%2011th/manifold_hypothesise/outputs/verdict_access_law_qwen35_0p8b_base/per_model/qwen35_0p8b_base/model_summary.json):
- `successful = true`
- `status = fail`
- `passed_primary = false`

Why it is marked as a fail:
- the full law requires both the evidence-gap clause and the causal-steering clause
- this model passed the evidence-gap clause and failed the steering clause

That means:
- **strong positive replication of the signal claim**
- **not** a full positive replication of the entire causal law package

## Honest takeaway

The right summary is:

- the verdict-access-gap signal is **not** just a one-model artifact of `Qwen/Qwen2.5-1.5B`
- it also appears strongly on `Qwen/Qwen3.5-0.8B-Base`
- the current intervention still fails, so the strongest supported story remains:
  - the model internally represents unsupportedness more strongly than its final verdict expresses
  - but we do not yet have a validated selective editor or causal repair

## Scope note

Important caveat:
- `Qwen/Qwen3.5-0.8B-Base` is an official Qwen3.5 checkpoint, but it is a multimodal conditional-generation architecture rather than a perfectly scope-matched text-only decoder baseline

So this run should be treated as:
- strong supportive generalization evidence for the signal claim

and not as:
- a perfect architecture-matched replication of every part of the original law statement

## Repo changes needed for this run

To make the live Qwen3.5 run possible in this repo, the following changes were required:
- add [qwen35_0p8b_base.yaml](/C:/Users/Harsh/Desktop/AI%20for%2011th/manifold_hypothesise/configs/law_panel/qwen35_0p8b_base.yaml)
- update bf16-to-NumPy casting in [evidence_readout.py](/C:/Users/Harsh/Desktop/AI%20for%2011th/manifold_hypothesise/src/manifold_pipeline/evidence_readout.py)
- update the corresponding cast/import in [verdict_access_law.py](/C:/Users/Harsh/Desktop/AI%20for%2011th/manifold_hypothesise/src/manifold_pipeline/verdict_access_law.py)

## Short version

If this result is summarized in one sentence, it should be:

`Qwen/Qwen3.5-0.8B-Base` still shows a large prompt-end hidden-state vs final-readout gap on unsupportedness detection (`0.866` vs `0.455` AUPRC), so the signal claim replicated, even though the steering/fix claim still failed.
