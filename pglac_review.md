# PGLAC V1 Technical Review: Honest Negative Results & Next Move

> Math-first review of the PGLAC precheck failure, grounded in the actual artifact data.

---

## 1. Reality Check

**Yes, "strong detector, underidentified late correction subspace" is the correct reading.**

The data are unambiguous:

| Layer | Rank | Cal AUROC | Chordal dist | Expl var | Passes |
|-------|------|-----------|-------------|----------|--------|
| 19 | 2 | 0.561 | 0.212 | 0.463 | 0 |
| 19 | 4 | 0.567 | 0.436 | 0.602 | 0 |
| 19 | 6 | 0.564 | 0.628 | 0.685 | 0 |
| 20 | 2 | 0.567 | 0.365 | 0.429 | 0 |
| 20 | 4 | 0.579 | 0.534 | 0.590 | 0 |
| 20 | 6 | **0.647** | 0.640 | 0.683 | 0 |
| 21 | 2 | 0.571 | 0.373 | 0.570 | 0 |
| 21 | 4 | 0.577 | **0.413** | **0.693** | 0 |
| 21 | 6 | 0.575 | 0.823 | 0.755 | 0 |

Zero of 9 entries pass. The gate is AUROC ≥ 0.60 AND chordal < 0.50 AND explained variance ≥ 0.40. The problem is that **these three conditions never co-occur at any layer×rank**.

Meanwhile, the gate detector is excellent:
- Calibration AUROC = **0.887**
- Calibration AUPRC = **0.893**
- Threshold = 0.219

The detector knows *which* inputs are false-passes. The correction subspace doesn't know *what direction to push them in*. This is consistent with the root cause identified in the prior review: the hallucination signal at late attention outputs is input-conditional and multi-rank in a way that is not captured by a fixed low-rank subspace.

The mixed HaluBench+RAGTruth run fell back to identical HaluBench-only data (RAGTruth failed with `'prediction_index'` error), so it provides no additional information.

---

## 2. PGLAC Precheck Review

### Are the gates correct?

**The AUROC gate is correct.** A calibration AUROC of 0.60 means the subspace direction separates false-pass from true-pass better than chance on held-out data. Training an editor on a direction with AUROC < 0.60 is training on noise. The best entry (L20r6 at 0.647) *does* pass this gate.

**The stability gate is correct.** Chordal distance < 0.50 means the subspace is reproducible across bootstrap resamples. L21r4 at 0.413 *does* pass this gate.

**The explained variance gate is correct.** ≥ 0.40 ensures the subspace captures a meaningful fraction of the paired difference structure. Most entries pass this easily.

**The problem is the conjunction.** No single layer×rank passes all three simultaneously:
- L20r6 passes AUROC (0.647) and variance (0.683), **fails stability** (0.640 > 0.50)
- L21r4 passes stability (0.413) and variance (0.693), **fails AUROC** (0.577 < 0.60)

### Is the L20-almost/L21-stable interpretation correct?

**Partially, but with an important nuance.** Looking at the principal angles:

**Layer 21, rank 4:** Median angles = [2.9°, 7.1°, 10.6°, 17.9°]. P90 angles = [3.6°, 8.5°, 13.2°, 25.1°]. All four dimensions are reasonably stable (the worst p90 is 25°). Stable rank = 4. But calibration AUROC is only 0.577 — the subspace is *stable but doesn't separate the classes*.

**Layer 20, rank 6:** Median angles = [3.3°, 5.4°, 6.9°, 9.1°, 13.8°, 27.5°]. P90 = [3.7°, 6.4°, 8.0°, 10.5°, 15.4°, **69.4°**]. Five dimensions are stable, the 6th is garbage (p90 = 69°). Stable rank = 5. Calibration AUROC is 0.647 — the subspace *does separate*, but loses that 6th dimension across resamples.

**So the story is:**
- L21 has a geometrically stable 4D subspace that doesn't actually point in a discriminative direction
- L20 has a discriminative 5D subspace that isn't fully stable in its outer dimensions

**This is not "almost there."** L20r6 at 0.647 AUROC is concerning because rank 6 needs 5 stable directions and only gets them when you're lucky with the bootstrap. L20r4 drops to AUROC 0.579 — adding the 5th and 6th dimensions is where the separation comes from, but those are precisely the unstable dimensions. This is a sign that the discrimination lives in the **noisy tail** of the subspace, not the stable core.

---

## 3. Mechanistic Implication

This result constrains the hypothesis space significantly.

**What we now know:**
1. The model's layer-17 residual stream clearly separates false-pass from true-pass (AUROC 0.887). The *representation* is there.
2. The late attention outputs at layers 19–21 do NOT carry this signal in a stable low-rank subspace.
3. Circuit ablation proves these late attention heads are causally necessary for the PASS readout.

**What this implies:**

The signal at layer 17 is **not transmitted via a fixed subspace** through the late attention layers. Instead, the late attention layers **re-compute** the verdict using input-conditional routing — different attention patterns over different context positions for different inputs. The "hallucination signal" isn't a direction in the attention output; it's **which context tokens the attention heads attend to**, which varies per input.

This points toward **input-conditional routing**, not higher-rank fixed subspace or wrong intervention site.

Here's the evidence:
- If it were just higher rank, L20r6 should work (it has enough variance). But its AUROC improvement from r4→r6 (0.579→0.647) comes from unstable directions — the extra discrimination is noise-correlated.
- If it were wrong site entirely, the circuit ablation wouldn't show such strong causal effects at these exact layers.
- If it were purely input-conditional, you'd expect: stable subspace (the computation structure is fixed) + weak separation on any fixed projection (the content within that structure is input-dependent). That matches L21r4 exactly: stable (chordal 0.413), weak separation (AUROC 0.577).

### Updated one-sentence hypothesis

> The late attention layers (19–21) use a structurally stable computation pathway (stable subspace) that performs input-conditional evidence routing (weak fixed-direction separation), making the verdict-relevant signal accessible only through input-conditional or attention-pattern-level interventions, not through fixed activation-space subtractive corrections.

---

## 4. Best Next Move

### What to eliminate now

| Move | Why not |
|------|---------|
| Relax the gate and train anyway | L20r6's discrimination is in the unstable tail. Training on it is training on noise. You'll get a "result" that doesn't replicate. |
| Abandon PGLAC entirely for abstain-only | Premature. The detector works. The failure is specifically in the correction direction, not the gating. |
| Switch to a different site (MLP, earlier layers) | Circuit data shows late MLPs are ineffective. Earlier layer subspaces would need to propagate through the same bottleneck. |

### The strongest next move: **Fix the RAGTruth bug first, then decide**

Here's why this is the correct order:

Your discovery set has **262 pairs** (half of 654, after the 40/20/40 split). On Gr(4, d_reduced), with 262 samples, you are in exactly the regime where:
- Stable subspaces appear stable (they're well-estimated with 262 samples)
- Discriminative subspaces appear non-discriminative (not enough statistical power to detect AUROC > 0.60 if the true AUROC is, say, 0.62–0.65)

The current AUROC gate failure could be a **power problem**, not a signal-absence problem. L20r6 at 0.647 AUROC on 131 calibration pairs has a confidence interval width of roughly ±0.08 (binomial approximation). The true AUROC could be anywhere from 0.57 to 0.73.

**Doubling the discovery pool via RAGTruth would:**
1. Narrow the calibration AUROC confidence interval
2. Give the PCA more samples to find the true paired-difference subspace
3. Potentially push L20r5 (stable rank) above the AUROC gate if the signal is real but currently underpowered

**If RAGTruth augmentation pushes no layer×rank past all three gates, THEN you know it's genuinely not there**, and the right conclusion is:
- PGLAC-style fixed subspace correction cannot work for this task
- The detector+abstain pipeline is the terminal operational result
- Further intervention work requires attention-pattern-level edits (modifying *what* the heads attend to, not *subtracting a direction from their output*)

### Concrete: fix the `prediction_index` bug

From the log excerpt: RAGTruth loaded 20 rows, retained 8, generated answers for 8, judged 8, probed 6, then crashed on `'prediction_index'`. This is likely a column-name mismatch between the RAGTruth adapter's output DataFrame and the PGLAC capture code's expected schema. It should be a ~10-line fix in the RAGTruth-to-binary-prompt conversion function — probably a missing column rename or a merge key that doesn't exist in the RAGTruth branch.

But **20 rows is too few.** RAGTruth has thousands of QA pairs. The adapter should be loading the full RAGTruth QA + Summarization splits, not 20 rows. Check whether there's a debug limit or a filter that's too aggressive.

---

## 5. If We Stay With PGLAC After RAGTruth Fix

### Recommended variant

**Layer 20 only, head-group subspace, calibration-selected stable rank.**

Why:
- L20 is the only layer where AUROC showed life (0.647 at r6). L19 and L21 gave AUROC ≤ 0.577 at all ranks.
- Layer-wide attention output averages over 12 heads. The circuit data identified specific heads (L20H11, L20H7) as the most causally relevant. Computing the correction subspace **per head group** (e.g., H7+H11 jointly) rather than the full layer output would:
  - Reduce the effective dimensionality from 1536 to 256 (2 heads × 128 per head for Qwen2.5-1.5B)
  - Make the d/n ratio much more favorable (262 samples in 256 dimensions instead of 1536)
  - Focus on the causally relevant components

### Exact spec

- **Site**: Pre-`o_proj` output of heads H7 and H11 at layer 20 (concatenated as a 256-dim vector)
- **Rank**: Use the stable rank from Check B. Start with r=2 (the Grassmannian data shows rank-2 is consistently the most stable across all layers). If the AUROC gate passes at r=2, use it. If not, try r=3 (L20r4 had stable_rank=3).
- **Layer 20 only**: Do not edit L19 or L21 in v2. If L20 head-group works, v3 can add L21 heads.
- **Threshold**: From the gate sweep, not the generic 90th-percentile rule. The current τ=0.219 is already calibrated.
- **Current AUROC/stability thresholds**: Keep them. 0.60 AUROC and 0.50 chordal distance are already lenient. The problem isn't the thresholds, it's the signal.

### What the head-group variant changes

Instead of:
```
x_L' = x_L - α_L U_L U_LᵀT x_L       # x_L ∈ ℝ¹⁵³⁶ (full layer output)
```

Do:
```
x_L,heads' = x_L,heads - α U U^T x_L,heads  # x_L,heads ∈ ℝ²⁵⁶ (H7+H11 only)
```

Where `x_L,heads` is the concatenation of the pre-o_proj outputs of heads H7 and H11 only, and U ∈ ℝ^{256×r}. The other 10 heads are left untouched.

---

## 6. Explainability Artifacts

Same manifest as the prior review, plus:

| Additional artifact | Format | Purpose |
|---|---|---|
| `head_group_selection.json` | head indices + circuit-data justification | Proves the head selection is principled |
| `per_head_contribution_auroc.csv` | AUROC of each head's projection onto U | Shows which heads carry the discriminative signal |
| `full_layer_vs_head_group_comparison.json` | AUROC/stability for both variants | Proves head-group is better, not just different |
| `ragtruth_augmentation_manifest.csv` | per-source row counts, pair distances | Proves the augmented pool is not contaminated |

### The critical abort condition

If the head-group variant at L20 (H7+H11, r=2) fails AUROC ≥ 0.60 on HaluBench calibration **after** RAGTruth augmentation has provided ≥ 500 additional discovery pairs:

> **Stop.** The late attention output at this model is not correctable by fixed-subspace subtraction at any granularity. The detector+abstain pipeline is the terminal result. Further intervention work requires either attention-pattern editing (QK-sided, not output-sided) or a fundamentally different approach.

This is not a temporary setback — it would mean the verdict-access gap is caused by **routing** (which tokens get attended), not **representation** (what direction the output points in), and no output-space correction can fix a routing problem.
