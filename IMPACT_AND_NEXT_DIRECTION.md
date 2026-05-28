# Impact Assessment & Proposed New Direction

---

## Part 1: How Impactful Is This Project?

### Short answer: Genuinely significant — but the significance is different from what was originally intended.

The project set out to test whether manifold geometry (basin traps, curvature, slip dynamics) explains hallucination in LLMs. That hypothesis was **rigorously disconfirmed**. What emerged instead is a more important and more general finding: the **verdict-access gap**.

---

### Impact Dimension 1: The Verdict-Access Gap Is a Novel Mechanistic Finding

**What it says:** The model's prefill hidden states contain strong unsupportedness signal (AUPRC 0.922 at layer 17) that the model's own PASS/FAIL readout dramatically underuses (readout AUPRC 0.425). The model "knows" more than it "says."

**Why this matters beyond this project:**

- This is not a Qwen-specific quirk. The overnight panel confirmed the gap across **4 of 5 models** including TinyLlama (a non-Qwen family), with delta AUPRC ranging from +0.36 to +0.50. This suggests the verdict-access gap may be a **general property of decoder-only transformers** performing grounded verification tasks.

- This reframes the hallucination problem. The dominant narrative in the field is "the model doesn't know it's hallucinating." This project provides concrete evidence for a different story: **the model's representations encode unsupportedness, but the final readout pathway fails to express it.** This is a routing/bottleneck problem, not a knowledge problem.

- The finding that the signal appears as early as **layer 3 MLP** (onset delta +0.125 AUPRC, p=2.2e-11) means the evidence assessment begins in the very early layers — much earlier than most interpretability work assumes for "reasoning" tasks.

**Comparable work in the field:** This is conceptually related to the "latent knowledge" line of work (Burns et al., "Discovering Latent Knowledge in Language Models Without Supervision," 2022; Li et al., "Inference-Time Intervention," 2023), but with a crucial difference: those works focus on truthfulness as a binary property, while this project demonstrates the gap specifically for **grounded verification** (checking claims against provided evidence), which is a harder and more practically relevant task.

**Impact rating: High.** If written up properly, the verdict-access gap finding — with its multi-model replication and precise layer-by-layer characterization — would be a strong contribution to ICML/NeurIPS-tier interpretability venues.

---

### Impact Dimension 2: The Operational Detector + Abstain Pipeline

**What it delivers:** A frozen logistic probe at layer 17 that, when used to abstain on flagged inputs, achieves:
- Answered accuracy: **84.0%** (up from 50% baseline)
- False-pass rate: **7.3%** (down from 50%)
- Coverage: **45.6%**

**Why this matters practically:**

- This is a **zero-training-cost, inference-time safety layer.** The detector is a single logistic regression on cached hidden states. It adds negligible latency and requires no model modification.

- The 84% answered accuracy at 45.6% coverage is a strong operating point for any system where "I don't know" is an acceptable answer (RAG pipelines, medical/legal QA, fact-checking assistants).

- The finding that **prompt-end features outperform token-time features** (AUPRC 0.858 vs 0.718) means the detector can fire *before generation even begins*, enabling pre-generation routing decisions (e.g., route uncertain queries to a stronger model or human reviewer).

**Impact rating: Medium-High.** Practically useful, but the specific detector is tied to Qwen2.5-1.5B and HaluBench. Generalization to other models/benchmarks would elevate this significantly.

---

### Impact Dimension 3: Five Honest Negative Results on Selective Editing

This is where the project's intellectual honesty becomes its most underappreciated contribution.

| Intervention Family | Core Assumption | Why It Failed | Lesson |
|---|---|---|---|
| Heretic (rank-1 weight surgery) | Hallucination is a binary mode with a rank-1 direction | Signal is multi-rank, input-conditional | Groundedness ≠ refusal; can't abliterate evidence assessment |
| PGLAC (fixed low-rank activation correction) | Stable separable subspace exists at late layers | Subspace is either stable-but-non-discriminative OR discriminative-but-unstable | The discrimination lives in the noisy tail, not the stable core |
| ICAS v1 (learned steering MLP) | MLP will learn input-conditional corrections | MLP collapses to near-rank-1 (77-96% variance in top PC) | Loss landscape rewards finding one universal push direction |
| ICAS v2 (head-group contrastive) | Separate head decoders prevent collapse | Still doesn't beat abstain on false-fail rate | Structural diversity alone isn't enough |
| DRAS (dynamic residual steering) | Late subspace carries discriminative signal | Stable late subspace is non-discriminative | Grassmannian stability ≠ class separation |

**Why this matters:**

- Each negative result **closes a door** that other researchers would otherwise spend months walking through. The ICAS v1 collapse result alone — showing that a learned steering MLP defaults to a fixed direction — is a cautionary finding for the entire activation steering community.

- The convergent failure mode across all five families points to a **fundamental constraint**: the groundedness computation is the model's core reasoning, not a separable behavior. You cannot subtract, project, or steer it with fixed or low-rank interventions because the relevant computation is distributed and input-conditional.

- The progression from "maybe rank-1" → "maybe low-rank fixed" → "maybe learned input-conditional" → "still collapses" is a clean **elimination argument** that constrains the remaining hypothesis space to attention-pattern-level interventions.

**Impact rating: High for the field, underappreciated.** Negative results are notoriously hard to publish, but this systematic elimination across five families with clear falsification criteria is exactly what the interpretability/alignment community needs.

---

### Impact Dimension 4: Methodological Rigor

The project demonstrates unusually strong experimental methodology for an ML research codebase:

- **Pre-registered falsification checks** (PCA AUROC gates, Grassmannian stability thresholds, selectivity ratios) with explicit abort conditions
- **Matched-pair experimental design** (654 false-pass/true-pass pairs) controlling for input difficulty
- **Discovery/calibration/confirmatory splits** (40/20/40) preventing overfitting to evaluation data
- **Multi-model replication panel** (5 models, 2 families) for the core finding
- **Explicit "what we should stop saying" section** in FINDINGS.md — rare intellectual honesty

**Impact rating: Medium.** Sets a good standard but is more about execution quality than novelty.

---

### Overall Impact Assessment

| Dimension | Rating | Notes |
|---|---|---|
| Verdict-access gap (scientific) | **High** | Novel, replicated, mechanistically precise |
| Detector + abstain (operational) | **Medium-High** | Practical but model/benchmark-specific |
| Five negative results (scientific) | **High** | Systematic elimination, saves community effort |
| Methodological rigor | **Medium** | Strong execution, good template |
| Original hypothesis (basin-trap) | **Low** | Disconfirmed, but the disconfirmation itself is informative |

**Bottom line:** This project's real contribution is not what it set out to find. It's the **verdict-access gap** as a general phenomenon, the **detector + abstain** as a practical tool, and the **systematic elimination of five intervention families** as a constraint on future work. If packaged correctly, this is a strong paper with a clear narrative: "LLMs know more than they say about their own hallucinations, but fixing the readout is much harder than detecting the gap."

---

## Part 2: A New Direction

### The Unaddressed Root Cause

Every intervention tested so far operates on the **value/output side** of the transformer:
- Heretic: edits `o_proj` and `down_proj` weight matrices
- PGLAC: subtracts from attention output activations
- ICAS: adds to the residual stream (which feeds into attention values)
- DRAS: steers residual stream dynamics
- Head ablation: zeros out head outputs

All of these modify **what information gets written** to the residual stream. None of them modify **what information gets read** — i.e., the attention patterns themselves.

The project's own evidence points directly at this gap:
- `pglac_review.md`: "the signal at layer 17 is not transmitted via a fixed subspace through the late attention layers. Instead, the late attention layers re-compute the verdict using **input-conditional routing** — different attention patterns over different context positions for different inputs."
- `pglac_review.md`: "Further intervention work requires **attention-pattern-level edits** (modifying what the heads attend to, not subtracting a direction from their output)"
- `icas_spec.md`: "the problem is that late heads don't attend to the right evidence tokens"

The root cause has been identified but never directly targeted.

---

### Proposed Direction: Attention Routing Repair via Probe-Guided QK Bias Injection (ARQB)

#### Core Idea

Instead of editing what the late attention heads *output*, edit what they *attend to*. Use the layer-17 detector to identify at-risk inputs, then inject a learned bias into the QK attention scores at layers 19-21 that redirects attention toward evidence-bearing context positions.

#### Why This Is Fundamentally Different

| Prior approaches | ARQB |
|---|---|
| Edit the residual stream (value side) | Edit the attention pattern (query-key side) |
| Fixed or collapsed-to-fixed correction direction | Position-dependent bias (different for each context token) |
| Operates in d_model space (1536-dim) | Operates in sequence-length space (n_tokens-dim) |
| Tries to override the model's computation | Tries to redirect the model's attention to the right evidence |

The key insight: **the model already has the evidence assessment capability** (proven by the layer-17 probe). The failure is that late attention heads don't look at the right context positions. ARQB doesn't try to inject new information — it tries to make the model's existing evidence-assessment circuit actually read the evidence.

#### Architecture

```
Input x (n tokens)
  ↓
Normal forward pass through layers 0-16
  ↓
Layer 17 (prompt-end token):
  → extract h_17(x) ∈ ℝ¹⁵³⁶
  → gate: p = σ(w·h_17 + b)           ← existing frozen detector
  → if p < τ: continue normally
  → if p ≥ τ: compute attention bias
  ↓
Attention Bias Network (if gated):
  → Also extract per-token hidden states h_17(x, t) for all t ∈ [1..n]
  → For each target head (L, H) in {L19H4, L21H10, L21H5}:
      bias(t) = MLP_route(h_17(x, prompt_end), h_17(x, t))  → scalar per token
      This produces an n-dimensional bias vector
  ↓
Injection at target heads' QK computation:
  attn_scores'[L,H][:, prompt_end, :] += α · bias
  (Only modify the attention FROM the prompt-end/verdict position TO all context positions)
  ↓
Continue layers 19-27 → read A/B logits
```

#### Attention Bias Network Spec

```python
class AttentionRoutingBias(nn.Module):
    """
    For each target head, produces a per-context-token attention bias
    that redirects the verdict token's attention toward evidence-bearing positions.
    """
    def __init__(self, d_model=1536, d_hidden=128, n_target_heads=3):
        super().__init__()
        # Encode the verdict-position state
        self.verdict_encoder = nn.Linear(d_model, d_hidden)
        # Encode each context token's state
        self.token_encoder = nn.Linear(d_model, d_hidden)
        # Per-head bias scorer
        self.head_scorers = nn.ModuleList([
            nn.Sequential(
                nn.Linear(d_hidden * 2, 64),
                nn.GELU(),
                nn.Linear(64, 1),
            )
            for _ in range(n_target_heads)
        ])
        # Zero-init final layers
        for scorer in self.head_scorers:
            nn.init.zeros_(scorer[-1].weight)
            nn.init.zeros_(scorer[-1].bias)

    def forward(self, h_verdict, h_all_tokens):
        """
        h_verdict: [batch, d_model] — layer-17 state at prompt-end
        h_all_tokens: [batch, seq_len, d_model] — layer-17 states at all positions
        Returns: dict of (layer, head) → [batch, seq_len] bias vectors
        """
        v_enc = self.verdict_encoder(h_verdict)          # [batch, d_hidden]
        t_enc = self.token_encoder(h_all_tokens)          # [batch, seq_len, d_hidden]
        v_exp = v_enc.unsqueeze(1).expand_as(t_enc)       # [batch, seq_len, d_hidden]
        combined = torch.cat([v_exp, t_enc], dim=-1)      # [batch, seq_len, 2*d_hidden]

        biases = {}
        for idx, (scorer, (layer, head)) in enumerate(
            zip(self.head_scorers, [(19, 4), (21, 10), (21, 5)])
        ):
            biases[(layer, head)] = scorer(combined).squeeze(-1)  # [batch, seq_len]
        return biases
```

**Parameters:** ~400K (comparable to ICAS v1, much smaller than the model).

#### Why This Avoids Prior Failure Modes

1. **Cannot collapse to a fixed direction.** The output is a per-token scalar bias, not a d_model-dimensional vector. There is no "direction" to collapse to. Different inputs with different context structures will naturally produce different bias patterns because the bias depends on the per-token hidden states.

2. **Addresses routing directly.** If the problem is "late heads attend to the wrong tokens," this directly fixes what they attend to. No intermediate hope that residual-stream edits will propagate correctly through the attention mechanism.

3. **Preserves the model's computation.** The model's value vectors, MLP computations, and weight matrices are completely untouched. Only the attention routing is adjusted. This means the model's evidence-assessment capability (which we know exists) is preserved — we're just helping it look at the right evidence.

4. **Input-conditional by construction.** The bias depends on both the verdict-position state AND each context token's state. Two inputs with different contexts will get different bias patterns even if their verdict-position states are similar.

#### Training

**Data:** Same matched pairs from HaluBench (654+ pairs).

**Key training signal:** For each matched pair (false-pass x_f, true-pass x_t), extract the attention patterns at the target heads. Compute the attention difference:
```
Δ_attn[L,H](t) = attn_weight[L,H](x_t, verdict→t) - attn_weight[L,H](x_f, verdict→t)
```
This tells you: "for the true-pass version, the head attended MORE to token t; for the false-pass version, it attended LESS." The bias network should learn to produce biases that push the false-pass attention pattern toward the true-pass attention pattern.

**Loss:**
```python
loss = (
    # Push false-pass attention toward true-pass attention at target heads
    routing_loss    # KL(attn_after || attn_true_pass) for flagged false-pass inputs
    # Preserve true-pass attention patterns
    + 5.0 * preservation_loss  # KL(attn_after || attn_before) for true-pass inputs
    # Preserve final logit distribution on clean data
    + 1.0 * kl_logit_loss
    # Prefer small biases
    + 0.1 * bias_norm_loss     # mean(||bias||²)
)
```

**Optimizer:** Adam lr=1e-3, batch 32, max 500 steps.

#### Falsification Checks (Before Full Training)

**Check 1 — Attention pattern divergence exists:**
For the matched pairs, compute the attention patterns at L19H4, L21H10, L21H5. Measure the Jensen-Shannon divergence between false-pass and true-pass attention distributions. **Gate: mean JSD > 0.05 at ≥ 1 target head.** If the attention patterns are identical for false-pass and true-pass, the routing hypothesis is wrong and ARQB cannot work.

**Check 2 — Evidence tokens are identifiable:**
For true-pass inputs, identify the top-5 attended context positions at each target head. Check whether these positions correspond to evidence-bearing tokens (tokens from the reference/context passage that are relevant to the claim being verified). **Gate: ≥ 60% of top-5 positions are in the reference passage.** If the heads aren't attending to evidence even on true-pass inputs, the "redirect to evidence" story doesn't hold.

**Check 3 — Oracle attention bias works:**
Compute the oracle bias: `bias_oracle(t) = attn_true(t) - attn_false(t)` for each matched pair. Inject this oracle bias and re-evaluate. **Gate: oracle bias reduces false-pass rate by ≥ 30% with false-fail rate < 5%.** If even the perfect bias doesn't help, the problem isn't attention routing.

#### Success Condition

```
answered_false_pass_rate(ARQB) < answered_false_pass_rate(detector_only_abstain)
AND false_fail_rate(ARQB) < 0.03
AND coverage(ARQB) > coverage(detector_only_abstain)
```

The coverage condition is new and important: ARQB should allow the system to ANSWER more queries (higher coverage) while maintaining low false-pass, because it's correcting the computation rather than refusing to answer.

#### Why This Might Actually Work Where Others Failed

The fundamental asymmetry: all prior interventions tried to change the **content** of the computation (what values flow through the network). ARQB changes the **structure** of the computation (what information the network reads). The project's evidence consistently shows that the content (representations) is fine — the layer-17 probe proves the information exists. The failure is structural — the late heads don't read the right tokens. ARQB is the first approach that directly targets the structural failure.

#### Terminal Decision

If ARQB fails (oracle bias check fails, or trained bias doesn't beat abstain):
→ The verdict-access gap is caused by something deeper than attention routing — possibly the value/projection matrices themselves cannot represent the evidence-to-verdict mapping even when attending to the right tokens. At that point, **detector + abstain is definitively the terminal operational result**, and the remaining scientific question is purely mechanistic (understanding WHY the bottleneck exists, not fixing it).

If ARQB succeeds:
→ First intervention to beat abstain. The operational system becomes: detector gates → attention bias corrects routing → model's own evidence-assessment circuit produces correct verdict. This would be a significant result: proving that the verdict-access gap is a **routing failure** that can be repaired at inference time.
