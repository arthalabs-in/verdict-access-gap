# Deep Technical Review: Verdict-Access Gap & Intervention Failure in Qwen2.5-1.5B Groundedness

> Math-first, hostile-but-constructive review of the activation-vs-weight contradiction, the Heretic failure mode, and the strongest next move.

---

## 1. Reality Check: Is the Contradiction Real?

**Yes, but it is not a contradiction. It is the expected behavior of two genuinely different measurement regimes, and the data prove this cleanly.**

### What the activation-level experiments actually measured

Your circuit audit operates on **per-input, per-forward-pass activation tensors** at specific sites. The key intervention results from [intervention_compare.csv](file:///c:/Users/Harsh/Desktop/AI%20for%2011th/manifold_hypothesise/outputs/verdict_circuit_qwen25_1p5b_combo_audit_fullpass/intervention_compare.csv):

| Condition | False-pass after | False-fail after |
|---|---|---|
| Control (baseline) | 1.000 | 0.000 |
| Source amplification | 0.929 | 0.071 |
| Single late-head ablation | 0.714 | 0.286 |
| Multi-head ablation (L21H10+L21H5) | 0.286 | 0.786 |
| Source + multi-head | 0.286 | 0.786 |
| Generic head-diff steer | 0.214 | 0.714 |

Multi-head ablation drives false-pass from 1.0→0.286 — a real causal effect. But the critical row is `source_plus_multi_head`: it **does not improve** over multi-head alone. The source signal has *zero additive causal contribution* when the late bottleneck is already disrupted.

### What Heretic measures

Heretic computes `mean(bad residuals) - mean(good residuals)` across your 654 matched pairs, then asks: does projecting held-out activations onto this direction separate false-pass from true-pass? The answer is uniformly **no**:

- Best calibration AUROC across all direction methods and all layers: **~0.557** (L21, `mean_diff`)
- All below the 0.65 gate. All 14 direction families × 7 layers = 98 entries, zero eligible.

### Why this is expected, not contradictory

**Activation patching disrupts computation.** When you zero out heads L21H10+H5, you destroy whatever those heads contribute to the PASS readout — which includes the evidence-routing computation. This proves those heads are **causally necessary** for producing the PASS token on false-pass inputs.

**Weight-space direction editing asks a completely different question.** It asks: is there a *single fixed direction* in the residual stream at layer L that, **when projected out of the weight matrices**, removes the hallucination behavior while preserving everything else? This requires the hallucination signal to be **approximately rank-1 in weight space** at that layer.

The key mathematical gap:

$$\text{Activation patch: } h_\ell(x) \text{ is causal for } y \implies W_\ell \text{ encodes a separable direction?}$$

**This does not follow.** The implication fails whenever:

1. **The causal information is distributed across multiple non-collinear directions** (multi-rank signal)
2. **The causal information is input-conditional** — the *subspace* that matters rotates based on what the model read in the context/question
3. **The effect is gated** — the heads matter causally, but the *direction* of their contribution differs across false-pass vs true-pass in a way that is not captured by a single mean-difference vector

Your data strongly favor explanation (1) + (2). Here's why:

**Evidence for multi-rank:** The `mean_diff_cosine` in [direction_cosines.json](file:///c:/Users/Harsh/Desktop/AI%20for%2011th/manifold_hypothesise/outputs/heretic_hallucination_qwen25_1p5b_rerun/direction_cosines.json) is 1.0 for `mean_diff` at every layer — this means the mean-diff direction is perfectly aligned with the prior (i.e., it's dominated by norm/mean offset, not class structure). Meanwhile, Fisher/PCA ortho directions have cosines of 0.16–0.38 with the mean-diff direction, confirming the signal is spread across an **orthogonal subspace** that no single rank-1 vector can capture.

**Evidence for input-conditional rotation:** Your bootstrap analysis shows that `mean_diff` has high bootstrap cosine (0.83–0.87) but near-chance calibration AUROC (0.51–0.56). This is the signature of **a stable direction that doesn't actually separate classes** — it's pointing at a population-level offset (norm difference? positional embedding drift?) rather than the actual decision-relevant axis. The Fisher directions, which try harder to find separation, are unstable (bootstrap cos 0.50–0.69) — meaning the separating subspace rotates across bootstrap resamples, i.e., it is **instance-dependent**.

> [!IMPORTANT]
> **However, the bootstrap cosine metric may be measuring the wrong thing.** If the true separating signal lives in a stable *k-dimensional subspace* (k ≥ 2), individual basis vectors can rotate freely within that subspace across bootstrap resamples. Cosine between individual Fisher directions would read as 0.50–0.69 even if the subspace itself is perfectly stable. The correct stability metric is **Grassmannian geodesic distance** (or equivalently, principal angles) between bootstrap-resampled subspaces on Gr(k, 1536). This distinction is addressed in the Grassmannian falsification check in Section 5.

### Are we overreading the late bottleneck story?

**Partially.** The late bottleneck is real in the sense that ablating late heads *disrupts* the false-pass readout more than early interventions. But this is a necessary-component story ("these heads are needed to output PASS on hallucinated inputs"), not a discrete-veto story ("there is a single direction in these heads that encodes 'hallucinated'"). The mechanism summary itself labeled this `mechanism_unresolved`, which is honest.

The best single suppressor head (L20H11) achieves only 30.8% FP reduction with acceptable selectivity (ratio=4.0, safe=true). The jump to multi-head (L21H10+H5, 92.3% FP reduction) comes with selectivity=1.5 and safe=false — it is not a clean surgical edit, it is destroying the model's verdict-forming capacity in that layer.

---

## 2. Why Heretic Fails Here

### The exact hidden assumption that breaks

Heretic's editing algorithm rests on a specific claim:

> **For each edited layer L, there exists a low-rank subspace S_L such that projecting S_L out of W_{o\_proj} and W_{down\_proj} removes the unwanted behavior while preserving the wanted behavior.**

This requires: `∃ d ∈ ℝ^{d_model}, rank(d) = 1 : ⟨h_false(x), d⟩ ≫ ⟨h_true(x), d⟩ for most x`

Your projection diagnostics prove this does not hold. The *best* discovery AUROC across all Fisher/PCA variants is ~0.71 (Fisher k100, layer 4, source family), but this drops to **0.53 on calibration** — classic overfitting to the discovery split. The direction *learned on 327 pairs cannot generalize to held-out pairs*, which means the separating structure is not a stable low-dimensional subspace.

### Three structural reasons this task breaks Heretic

1. **Heretic was designed for refusal, where the behavior *is* approximately rank-1.** Refusal is a binary mode: the model either enters the refusal template or doesn't. This creates a clean behavioral direction because the model has a near-binary internal state (refuse vs. comply). Hallucination in groundedness is fundamentally different: the model needs to *evaluate evidence consistency*, which is a graded, context-dependent computation, not a binary mode switch.

2. **The false-pass/true-pass distinction is not about a behavior direction — it's about computation quality.** A false-pass doesn't happen because the model enters a "hallucination mode." It happens because the evidence-assessment circuit fails to detect the inconsistency. The residuals of false-pass and true-pass inputs are nearly identical in aggregate statistics (that's why the model incorrectly passes them), making mean-difference directions nearly uninformative.

3. **The O(1) direction assumption conflicts with O(N) context dependence.** Heretic removes a fixed direction. But whether the model can detect unsupportedness depends on *which specific facts* from the context need to be matched against *which specific claims* in the candidate answer. The relevant subspace is a function of the input, not a constant.

### Why calibration AUROC fails even when discovery AUROC is ~0.70

Discovery AUROC of 0.69–0.71 at layers 2–4 and 18–21 for Fisher PCA k80/k100 looks promising. But calibration drops to 0.51–0.56. This is not random noise — it is **systematic overfitting**. With 654 matched pairs (327 per class per split), Fisher discriminant analysis in 1536-dimensional space is in the `d >> n` regime where the optimal discriminant direction on the training set picks up noise correlations that don't replicate. The PCA pre-reduction to k=100 or k=80 still leaves you with 80–100 dimensions for ~327 samples, which is marginal at best. This is a **dimensionality problem**, not a data quality problem.

A Grassmannian framing doesn't solve this: Gr(k, 1536) has dimension k(1536 − k), which for k=4 is 6128 — higher than ℝ^1536. But it *does* change what stability you're measuring: whether the *subspace* generalizes, not whether individual vectors within it do. This is the relevant question for PGLAC.

---

## 3. Best Next Intervention Family

### What to eliminate

| Family | Why it fails here |
|---|---|
| Rank-1 bottleneck surgery | Proven non-separable at all layers |
| Source+bottleneck dual surgery | Source has zero additive causal contribution (intervention_compare) |
| Single direction at o_proj/down_proj | See above |
| Source amplification | 7.1% FP reduction, not useful |
| Attention pattern editing | Modifying QK patterns changes *what* gets attended, not *how* the attended information is used for verdict assessment — wrong level of abstraction for this task |

### What to build: **Multi-direction, input-conditional, activation-space steering**

The right family is **not weight editing**. It is **inference-time activation intervention gated by the prefill detector you already have**.

Here is the argument:

1. Your prefill detector (prompt_only_mech_core) already achieves AUPRC=0.858, AUROC=0.869. This is excellent. It identifies *which* inputs are likely false-passes.

2. Abstention already works (654→185 false passes, 71.7% reduction). But you want to do better than abstain — you want to *correct* the computation.

3. Weight editing cannot work because the direction is input-conditional. But **activation-level steering** can be input-conditional — you can compute the correction vector *at inference time* from the activations of the specific input.

### The specific proposal: **Contrastive Activation Steering (CAS) at Late Attention Outputs**

For each flagged input `x` (flagged by your prefill detector at the prompt-end position):

1. Compute `h_x = attn_out[L21](x)` — the attention output at layer 21 for input `x`
2. Project `h_x` onto a *learned correction subspace* `P ∈ ℝ^{d_model × r}` where `r` is small (4–8)
3. Subtract the projected component: `h_x' = h_x - α · P P^T h_x`
4. Continue the forward pass with the corrected activation

**The key difference from Heretic:** `P` is not a "behavior direction" computed from mean-diff. It is a subspace learned specifically to maximally shift the A/B logit margin toward FAIL *on false-pass inputs* while minimally affecting true-pass inputs. This is a *learned projection* trained with a proper loss function, not a descriptive statistic.

---

## 4. Strongest Mechanistic Hypothesis

### The defensible causal story

```
SUPPORTED BY EVIDENCE:
├── 1. The model's decision-relevant evidence assessment begins at layer 3 MLP
│   └── Evidence: representational onset at 3.mlp_out, ΔAUPRC=0.125, p=2.2e-11
│   └── Evidence: highest transport_corr from downstream audit (0.952 at 3.mlp_out)
│
├── 2. By layer 17, a hidden-state probe can distinguish false-pass from true-pass
│   with AUPRC=0.922, while the model's own readout achieves only 0.425
│   └── This is the verdict-access gap: the information EXISTS but is not USED
│
├── 3. Late attention layers 19-21 are causally necessary for PASS readout
│   └── Multi-head ablation at L21 (H10+H5) reduces FP by 92.3%
│   └── But with selectivity 1.5 — meaning it damages true-pass too
│
├── 4. The late-layer signal is NOT carried in a rank-1 subspace
│   └── All Heretic direction families fail at all layers
│   └── Fisher directions overfit (discovery 0.71 → calibration 0.53)
│   └── Mean-diff direction is dominated by norm, not class structure
│
└── 5. The prefill detector is operationally useful
    └── AUPRC=0.858 for gating; abstain reduces FP 71.7%
    └── Abstain > rerun (185 vs 391 residual false passes)

STILL AMBIGUOUS:
├── A. Is the verdict-access gap because the model CANNOT read the signal,
│   or because it CHOOSES not to (routing/attention allocation)?
│   └── The zero source-amplification additive effect suggests the signal
│       is present but the late layers' processing path ignores it
│   └── But this could also be saturation: amplifying an already-present signal
│       doesn't help if the bottleneck is computational, not representational
│
├── B. How many independent "evidence channels" carry the unsupportedness signal?
│   └── The Fisher instability suggests at least 4-8 directions matter
│   └── But we don't have a clean subspace identification yet
│
└── C. Is the signal genuinely "evidence of unsupportedness" or is it
    "evidence of computational uncertainty / underconfidence"?
    └── The decoupled_quadrant_enrichment (2.625, p=0.011) suggests the
        hidden signal adds real information beyond confidence/entropy
    └── But the trajectory check shows directionally_consistent=false,
        meaning the alignment signal does not evolve as expected across layers
```

### The one-sentence hypothesis

> The model computes evidence of unsupportedness by layer 3–17 in a multi-rank, input-conditional subspace, but the late attention layers (19–21) fail to route this information into the A/B logit readout, creating a verdict-access gap that is exploitable by external probing but not by rank-1 weight-space surgery.

---

## 5. Exact Implementation Recommendation

### Build: **Probe-Gated Low-Rank Activation Correction (PGLAC)**

#### Architecture

```
Input x
  ↓
Normal forward pass through layers 0–16
  ↓
At layer 17 prompt-end position:
  → extract h_17(x) ∈ ℝ^1536
  → run prefill detector: p(false_pass | h_17) = σ(w·h_17 + b)
  → if p < threshold τ: continue normally (no intervention)
  → if p ≥ τ: activate correction module
  ↓
Correction module (if activated):
  For each layer L ∈ {19, 20, 21}:
    For each attention head H in L:
      h_attn_out[L,H] → h_attn_out[L,H] - α_L · P_L P_L^T h_attn_out[L,H]
  ↓
Continue to final layer → read A/B logits
```

#### Target modules
- **Gate**: Layer 17 residual stream (prompt-end token)
- **Edit sites**: `attn.o_proj` output at layers 19, 20, 21 — the per-head attention output *before* residual addition
- Do NOT edit `mlp.down_proj` — circuit data shows late MLP suppression is ineffective (L19 MLP: only 7.7% FP reduction, p=0.29)

#### Target layers
- **Primary**: L21 (both H10 and H5 shown as strongest multi-head combo)
- **Secondary**: L19, L20 (19:8 appears in multiple high-performing multi-head combos)
- **Excluded**: L18 (weak effects in all analyses — the attn_out transport_corr at L18 is only 0.513, below L19's 0.628 and L20's 0.687)

#### Direction construction

Do **not** use mean-diff or Fisher discriminant. Instead:

1. **Collect activation pairs.** For each of your 654 matched pairs `(x_false, x_true)`, collect `h_attn_out[L](x_false)` and `h_attn_out[L](x_true)` at each target layer L.

2. **Learn P_L via contrastive optimization on the Stiefel manifold.** Define:

   ```
   L_correction = Σ_{x ∈ false_pass} max(0, margin_A - margin_B + δ)  // push toward FAIL
   L_preserve   = Σ_{x ∈ true_pass}  (margin_before - margin_after)²  // preserve PASS

   minimize: L_correction + λ_1 · L_preserve
   subject to: P_L ∈ St(r, 1536)  (columns of P are orthonormal)
   ```

   Where `margin = logit(A) - logit(B)` and the correction is applied via `h - α · P P^T h`.

3. **Optimize on the Stiefel manifold St(r, 1536) using Muon.** Muon's Newton-Schulz orthogonalization (`X ← X(3I - X^TX)/2`, 5 iterations) is a polar decomposition retraction onto the Stiefel manifold — smoother than QR retraction and handles momentum correctly without the adaptive step-size oscillation of Riemannian Adam near saddle points. Apply Muon to the `P_L ∈ ℝ^{1536×r}` correction matrices, with standard Adam for the unconstrained `α_L` scalars. Start with r=4, sweep to r=8.

4. **Per-layer `α_L` scalars** (not a triangular envelope). Initialize α=0.1, learn jointly on ℝ (these are unconstrained scalars, not on the manifold).

#### Optimization objective

```python
loss = (
    correction_loss(flagged_false_pass_margin_toward_FAIL)
    + lambda_preserve * preservation_loss(true_pass_margin_unchanged)
    + lambda_kl * kl_divergence(original_logits, edited_logits, on_clean_data)
    + lambda_rank * nuclear_norm(P)
)
```

- `lambda_preserve = 5.0` (aggressively preserve true-pass)
- `lambda_kl = 1.0` (KL on the full A/B distribution on clean, non-hallucinated data)
- `lambda_rank = 0.1`
- Optimize over: `P_L, α_L` for L ∈ {19, 20, 21}
- Use Adam, lr=1e-3, batch size=32, stop after 200 steps or when correction_loss plateaus

#### Safety constraints

1. **Hard gate**: Only intervene on inputs where `p(false_pass) ≥ τ`. Set `τ` at the 90th percentile of the detector's predicted probability on all predicted-PASS inputs. This means ~10% of predicted-PASS inputs get corrected.
2. **True-pass damage limit**: If `preservation_loss > 0.05 * mean_true_pass_margin`, abort and reduce α.
3. **KL budget**: Total KL divergence on a held-out clean set must be < 0.1 nats.
4. **Selectivity metric**: Track the selectivity ratio `(false_pass_fixed / true_pass_harmed)`. Require ≥ 3.0.

#### What to cache

1. `h_17(x)` for all evaluation inputs (n=1434) — this is the gate input
2. `attn_out[L,H](x)` for L ∈ {19,20,21}, all heads, for all 654 matched pairs — these are the training data for learning P
3. `logit_A(x), logit_B(x)` before and after correction — for optimization
4. The original model weights (frozen; P is a separate parameter)
5. Per-input detector scores `p(false_pass | x)` for all evaluation inputs

#### What to falsify first

**Before building PGLAC, run these checks:**

**Check 0 — Data scaling prerequisite:**

After PCA reduction to 50d, Gr(4, 50) has dimension 4 × 46 = 184. Stable subspace estimation requires n ≥ 5–10× the manifold dimension → **920–1840 pairs**. You currently have 654. Scale the hallucinatory sample pool from 3000 to ~7000–9000 (with the ~45.6% false-pass rate among predicted-PASS, this yields ~1400–1800 pairs). This is a dataset scaling run, not a methodology change — same pipeline, more prompts.

**Check A — Low-rank separability (PCA AUROC):**
1. Extract `attn_out[21]` for all matched pairs (false-pass and true-pass).
2. Fit PCA with k=8 on the *paired differences* `attn_out[21](x_false) - attn_out[21](x_true)`.
3. Compute explained variance ratio of top-4 PCs. **If < 40%, the correction subspace is not low-rank and PGLAC will overfit.**
4. Project both false-pass and true-pass onto top-8 PCs. Compute AUROC. **Gate: AUROC ≥ 0.60.**

**Check B — Grassmannian subspace stability:**
1. Run 50 bootstrap resamples of matched pairs.
2. For each resample, compute the top-r Fisher discriminant subspace at layers 19, 20, 21 (r=4).
3. For each pair of bootstrap subspaces at the same layer, compute the **individual principal angles** θ₁…θᵣ (ordered smallest to largest) and the aggregate chordal distance `d_chord = √(Σ sin²θᵢ)`.
4. Log **both** the individual angle distributions and the aggregate `mean_chordal_distance` across all 1225 pairs per layer. If θ₁, θ₂ < 15° but θ₃, θ₄ > 50°, this tells you the stable subspace is r=2, not r=4 — set r accordingly.
5. **Gate: `mean_chordal_distance < 0.5` at ≥ 1 target layer.**
6. **If both Check A and Check B fail**, abandon editing, commit to detector+abstain.

> [!TIP]
> Check B directly resolves the ambiguity in your Heretic bootstrap data. The Fisher directions had bootstrap cosine 0.50–0.69 (unstable *as individual vectors*), but this is consistent with a stable 4D subspace whose basis vectors rotate across resamples. The Grassmannian check distinguishes "unstable direction" from "stable subspace with rotating basis" — and only the latter supports PGLAC.

---

## 6. Explainability Constraints — Required Artifacts

Every run of PGLAC must save the following artifacts. Without these, the system is a black box.

### Per-run mandatory artifacts

| Artifact | Format | Purpose |
|---|---|---|
| `gate_threshold_τ.json` | scalar + detector family + calibration data | Proves the gate is principled, not cherry-picked |
| `learned_P_L.pt` | torch tensor per layer | The actual correction subspace — can be inspected as directions |
| `learned_alpha_L.json` | scalar per layer | The intervention strength — must be interpretable |
| `false_pass_correction_margins.csv` | per-input pre/post margin | Proves the correction pushed toward FAIL |
| `true_pass_preservation_margins.csv` | per-input pre/post margin | Proves true-pass was not harmed |
| `kl_divergence_clean.json` | scalar + distribution | Proves overall model behavior is preserved |
| `selectivity_ratio.json` | `(false_fixed, true_harmed, ratio)` | The primary safety metric |
| `P_L_top_singular_values.json` | singular values of each P_L | Proves the rank is actually low |
| `P_L_cosine_vs_mean_diff.json` | cosine between top-k singular vectors of P and the Heretic mean-diff direction | Tells you whether you're finding a *different* subspace or a better version of the same one |
| `falsification_auroc.json` | AUROC from Check A | Proves the low-rank subspace exists before you build on it |
| `grassmannian_stability.json` | per-layer mean chordal distance from Check B | Proves the correction subspace is bootstrap-stable on Gr(r, 1536) |
| `per_input_detector_scores.csv` | `(input_id, p_false_pass, gate_decision, pre_margin, post_margin)` | Full per-input audit trail |

### Per-run diagnostic plots

1. **Singular value spectrum** of each P_L — should show clear elbow at rank r
2. **Pre/post margin scatter** — x=pre-correction A-B margin, y=post-correction, colored by ground truth
3. **Detector ROC** on the gating decision — verifies the gate is well-calibrated
4. **Cumulative correction curve** — sort inputs by detector score, plot cumulative false-pass reduction as you lower the gate threshold

### Red-flag conditions (must trigger abort)

- Selectivity ratio < 2.0
- KL on clean data > 0.2 nats
- P_L top singular value < 0.01 (direction too weak to matter)
- All top-4 PCs of P_L have cosine > 0.9 with mean-diff direction (no new information beyond what Heretic already tried)
- Grassmannian chordal distance > 0.7 at all target layers (subspace is unstable, PGLAC will overfit)

---

## Summary

| Question | Answer |
|---|---|
| Is the contradiction real? | No — activation patching and weight-direction surgery measure fundamentally different things. The data are consistent. |
| Why does Heretic fail? | The hallucination signal is multi-rank and input-conditional, violating Heretic's rank-1 assumption. Fisher directions overfit in high-d/low-n regime. |
| Best next family? | Probe-gated, low-rank, *learned* activation correction at late attention outputs (not weight editing). |
| Mechanistic hypothesis | Evidence of unsupportedness is computed by L3–17 in a multi-rank subspace; late attention (L19–21) fails to route it into the readout — a verdict-access gap, not a binary mode. |
| What to build? | PGLAC: gate on layer 17 probe → correct attn_out at L19–21 via learned low-rank projection. |
| What to save? | Gate config, P matrices, per-input margins, KL, selectivity ratio, singular value spectra, and the falsification AUROC pre-check. |
