# ICAS: Input-Conditional Activation Steering for Verdict-Access Repair

## Why This Exists

Three output-space interventions have failed:
- **Heretic** (rank-1 weight surgery) — hallucination signal is not rank-1
- **PGLAC** (fixed low-rank activation subtraction) — correction subspace is not simultaneously separable AND stable at any layer×rank
- **Head ablation** — every head is verdict-necessary, zero safe heads exist, selectivity ratios are ~1.1

All three fail for the same root cause: **the groundedness computation is NOT a bolt-on behavior (like refusal). It IS the model's core reasoning.** You cannot subtract it or ablate it — you can only steer it.

**What IS available:**
- Layer-17 probe separates false-pass from true-pass at **AUPRC 0.922**
- Individual heads carry the signal early: L2H8 signed AUROC **0.924**
- The signal exists but the late layers (19–21) fail to route it into the final readout

**ICAS connects these:** use the detector's read to generate an input-conditional steering vector injected directly at the decision site.

---

## Architecture

```
Input x
  ↓
Normal forward pass through layers 0–16
  ↓
Layer 17 (prompt-end token):
  → extract h_17(x) ∈ ℝ¹⁵³⁶
  → gate: p = σ(w·h_17 + b)       ← existing detector, frozen
  → if p < τ: continue normally
  → if p ≥ τ: compute steering vector
  ↓
Steering network (if gated):
  v(x) = MLP(h_17(x))              ← LEARNED, input-conditional
  v(x) ∈ ℝ¹⁵³⁶
  ↓
Injection at layer L_inject (between layer 18 and 19):
  residual_stream' = residual_stream + α · v(x)
  ↓
Continue layers 19–27 → read A/B logits
```

### Steering network spec

```python
class SteeringMLP(nn.Module):
    def __init__(self, d_model=1536, d_hidden=256, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_hidden, d_model),
        )
        # Initialize output layer near zero so initial steering is minimal
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, h_17):
        return self.net(h_17)
```

- **Input**: h_17(x), the layer-17 prompt-end residual (same features the detector uses)
- **Output**: v(x) ∈ ℝ¹⁵³⁶, the steering vector
- **Hidden dim**: 256 (compress from 1536, force bottleneck)
- **Zero-init output**: first forward passes produce near-zero steering, safety by default
- **Parameters**: 1536×256 + 256 + 256×1536 + 1536 ≈ **788K** (tiny)

---

## Why This Is Different From What Failed

| Approach | What it does | Why it failed |
|----------|-------------|--------------|
| Heretic | Subtract fixed direction from **weights** | Signal is not rank-1 in weight space |
| PGLAC | Subtract fixed subspace from **activations** at L19–21 | Subspace rotates per input; can't be simultaneously stable and separable |
| Source amplification | Boost existing signal at **L3** | Late layers ignore the source; attention routing doesn't change |
| **ICAS** | **Add** an input-conditional vector at **L19 residual stream**, computed from L17 features | Input-conditional (no fixed direction); injected at decision site (not source); adds new signal (not subtracting or amplifying) |

Key differences:
1. **Addition, not subtraction** — not trying to remove a "hallucination direction," but adding an "evidence reminder" signal
2. **Input-conditional** — the MLP produces a *different* steering vector for each input, because the detector features encode *what* the model got wrong
3. **Decision-site injection** — adding at L19 residual, where the late attention heads will read from it. Not at the source (L3) where it gets ignored.
4. **Bypasses the routing failure** — the problem is that late heads don't attend to the right evidence tokens. ICAS puts the evidence summary directly in the residual stream at the attention input, so it doesn't need to be attended to — it's already there.

---

## Training

### Data
- Use the same matched pairs from HaluBench (654 pairs minimum, RAGTruth-augmented if the bug is fixed)
- Split: same 40/20/40 discovery/calibration/confirmatory
- For each input, cache:
  - `h_17(x)` — detector input
  - `logit_A(x), logit_B(x)` before intervention — baseline margin
  - `p(false_pass | x)` — gate score

### Loss

```python
loss = (
    correction_loss          # flagged false-pass: push margin toward FAIL
    + 5.0 * preservation_loss  # true-pass: keep margin unchanged
    + 1.0 * kl_loss            # all inputs: keep overall distribution stable
    + 0.1 * norm_loss          # regularize ||v(x)|| to prefer weak interventions
)
```

Where:
```python
# On flagged false-pass inputs: push A-B margin negative (toward FAIL)
correction_loss = mean(max(0, margin_after + δ))  # δ = 0.5 margin target

# On true-pass inputs (even if gated): preserve original margin
preservation_loss = mean((margin_after - margin_before)²)

# On a held-out clean batch: KL between original and steered logit distributions
kl_loss = mean(KL(p_original || p_steered))

# Prefer small steering vectors
norm_loss = mean(||v(x)||²)
```

### Optimizer
- Adam for the SteeringMLP parameters, `lr=1e-3`
- `α` is a scalar learned jointly, initialized at 0.1
- Batch size 32, max 500 steps
- Early stop when `correction_loss` plateaus for 50 steps

### Gate
- Same detector from PGLAC: layer-17 residual, logistic probe
- Same threshold τ = 0.219 (already calibrated)
- **Frozen** — do not retrain the gate, only the steering network

---

## Prechecks (Much Simpler Than PGLAC)

ICAS doesn't need the Grassmannian stability or PCA separability checks because it's not assuming a fixed subspace exists. The prechecks are:

1. **Gate quality**: detector calibration AUROC ≥ 0.80 on HaluBench calibration split. ✅ Already confirmed: 0.887.

2. **Steering signal exists**: after 100 training steps, `correction_loss` must be decreasing. If not, the MLP can't learn to steer — abort.

3. **Preservation is not violated**: after 100 training steps, `preservation_loss < 0.1 × mean_true_pass_margin²`. If the steering network is damaging true-pass, reduce α or abort.

---

## Injection Site Selection

**Primary: layer 19 residual stream** (between layer 18 output and layer 19 attention input).

Why L19:
- Circuit data: L19–21 attention is causally necessary for verdict readout
- Head audit: L19H4 is the best overall head by ranking score
- Injecting at L19 gives the steering vector 9 layers of computation to propagate

**Fallback sweep**: if L19 doesn't work, try L18, L20. Do NOT inject later than L20 — too few layers remaining for the signal to propagate.

---

## Confirmatory Evaluation

Same as PGLAC spec:
- **Freeze** steering network + gate + α after calibration-set tuning
- **Run on HaluBench confirmatory split only** (261 pairs)
- Compare against:
  - `control` (no intervention)
  - `detector_only_abstain`
  - `generic_head_diff_steer` (from circuit audit)

### Success condition
- ICAS reduces false-pass rate more than `detector_only_abstain` on answered cases
- Added false-fails ≤ +0.03
- Less true-pass damage than `generic_head_diff_steer`

---

## Artifacts to Save

| Artifact | Format | Purpose |
|---|---|---|
| `steering_mlp.pt` | torch checkpoint | Learned steering network weights |
| `alpha.json` | scalar | Intervention strength |
| `gate_config.json` | threshold + detector family | Gate configuration (frozen from detector) |
| `per_input_steering_vectors.npz` | v(x) for all eval inputs | Inspect what the MLP produces per input |
| `steering_norm_distribution.json` | stats of `\|\|v(x)\|\|` | Verify steering vectors are small |
| `per_input_margins.csv` | `(input_id, p_false_pass, margin_before, margin_after, ground_truth)` | Full audit trail |
| `correction_vs_preservation_curve.png` | training loss curves | Verify optimization converged without trade-off collapse |
| `steering_pca_top4.json` | top-4 PCs of all v(x) vectors | Check if the MLP collapses to a fixed direction (would mean PGLAC should have worked) |
| `kl_divergence_clean.json` | KL on clean data | Overall behavior preservation |
| `selectivity_ratio.json` | `(false_fixed, true_harmed, ratio)` | Primary safety metric |

### Critical diagnostic: Does the MLP actually use input-conditional structure?

After training, compute PCA on all steering vectors `{v(x)}`. If the top-1 PC explains >80% of variance, the MLP collapsed to a fixed direction and you're back to PGLAC territory. **The value of ICAS is that different inputs get different steering vectors.** Report `explained_variance_ratio` of top-1, top-4 PCs.

---

## Abort Conditions

- Selectivity ratio < 2.0
- KL on clean data > 0.2 nats
- Steering vectors collapse to rank-1 (top-1 PCA >80% variance)
- Preservation loss grows >0.1 × baseline margin²
- Correction loss does not decrease after 100 steps

---

## Implementation Notes

- **New file**: `src/manifold_pipeline/icas.py`
- **Extends**: the existing capture hooks from `model_probe.py` (layer-17 residual, layer-19 residual)
- **New hook type**: injection hook at layer 19 that adds `α · v(x)` to the residual stream at the last prompt token
- **Test script**: `scripts/test_icas.py` with smoke path (n=50) and full path
- **Does NOT touch Heretic or PGLAC code** — standalone module

### Hook pattern

```python
def make_injection_hook(steering_mlp, alpha, h_17_cache, gate_scores, threshold):
    def hook(module, input, output):
        # output is the residual stream at layer 19 input
        # Only steer gated inputs
        gated = gate_scores >= threshold
        if gated.any():
            v = steering_mlp(h_17_cache[gated])
            output[gated] = output[gated] + alpha * v
        return output
    return hook
```

---

## Terminal Decision After ICAS

If ICAS **succeeds** (confirmatory evaluation passes):
→ Ship it. The operational system is: detector gates → steering MLP corrects → model outputs corrected verdict.

If ICAS **fails** (correction loss doesn't decrease, or selectivity < 2.0):
→ **The verdict-access gap is non-correctable by any activation-space method.** The problem is attention routing and cannot be addressed without changing the attention patterns (QK editing) or fine-tuning the model itself. The operational product is detector+abstain. This is a publishable mechanistic negative result.
