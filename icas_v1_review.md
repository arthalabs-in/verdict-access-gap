# ICAS V1 Results Review

> The MLP works but collapses to a near-fixed direction. What this means and what comes next.

---

## The Numbers

| Condition | False-pass rate | False-fail rate | Answered FP rate |
|-----------|----------------|-----------------|------------------|
| Control | 0.500 | 0.000 | 0.500 |
| Detector + abstain | 0.073 | 0.000 | 0.160 |
| Generic head-diff steer | 0.073 | **0.117** | 0.073 |
| **ICAS** | 0.079 | **0.111** | 0.079 |

ICAS reduces false-pass from 50% to 7.9% — a **massive** effect. Selectivity ratio = 8.3 (well above the 2.0 gate). KL divergence is tiny (entropy delta < 0.015 nats). Steering norms are small (mean 0.148, p90 0.197).

**But it does NOT beat abstain.** Abstain achieves 7.3% false-pass with **zero** false-fails. ICAS achieves 7.9% false-pass with **11.1%** false-fails. The false-fail damage makes it strictly worse than abstain on every metric that matters.

---

## Why ICAS Collapsed

The critical diagnostic:

| Layer | Top-1 PC variance | Top-2 | Top-3 | Top-4 |
|-------|--------------------|-------|-------|-------|
| 18 | **0.964** | 0.024 | 0.008 | 0.002 |
| 19 | **0.848** | 0.089 | 0.047 | 0.005 |
| 20 | **0.909** | 0.077 | 0.005 | 0.004 |
| Final (L19) | **0.769** | 0.145 | 0.062 | 0.009 |

At L18, the MLP produces essentially a **rank-1** output: 96.4% of variance in one direction. At L19 (best layer), it's 84.8%. The confirmatory steering vectors (final) are at 76.9%.

**The MLP collapsed to a softened fixed direction.** It's not doing input-conditional steering — it's doing approximately `v(x) ≈ c · d + ε(x)`, where `d` is a fixed direction and `ε` is small input-dependent noise. This means ICAS V1 is operationally equivalent to a gentler version of PGLAC **with addition instead of subtraction** — and it works about as well as generic head-diff steering, which also uses a fixed direction.

### Why the collapse happened

The correction loss pushes ALL false-pass inputs toward FAIL. The loss landscape has a strong global minimum at "find the single direction that most efficiently shifts A-B margin toward FAIL on average across all false-pass inputs." The MLP has no incentive to produce *different* vectors for different inputs — it just needs to find the one universal push that works best on average.

The preservation loss prevents damage to true-pass inputs but doesn't force input diversity. And the norm regularizer actually *encourages* collapse — minimizing ||v(x)||² while maximizing correction effect rewards finding a single efficient direction.

### What the 77% number means mechanistically

The MLP didn't learn to inject an "evidence summary" per input. It learned to inject a generic "make this FAIL" direction. This direction is similar to the generic head-diff steer (confirmatory comparison shows nearly identical false-pass rates: 7.3% vs 7.9%). The 23% input-conditional component adds a small amount of noise but not enough structure to selectively fix false-passes without also creating false-fails.

---

## What This Proves About the Problem

This is a significant negative result that constrains the remaining hypothesis space:

1. **Fixed-direction subtraction fails** (Heretic, PGLAC) — the signal isn't in one direction
2. **Fixed-direction addition also essentially fails** (ICAS V1) — the MLP collapses to finding a single push direction
3. **The model's response to both addition and subtraction of a fixed correction is non-selective** — it flips both false-pass and true-pass to FAIL with similar probability

This means the false-pass and true-pass populations **respond similarly to any fixed perturbation of the residual stream**, whether added or subtracted. The reason: both populations go through the same computation at the decision layers. A fixed perturbation doesn't target what's DIFFERENT about false-pass inputs — it just shifts the overall logit distribution.

---

## What To Try Next: ICAS V2

The collapse happened because the loss didn't incentivize input-conditional diversity. Here are three concrete modifications:

### 1. Contrastive per-input correction target

Instead of "push all false-pass toward FAIL," the correction target should be **per-input and relative to the matched true-pass partner**:

```python
# V1: generic push toward FAIL
correction_loss = mean(max(0, margin_after + δ))

# V2: push each false-pass toward its matched true-pass partner's margin
correction_loss = mean((margin_after_false - margin_of_matched_true)²)
```

This forces the MLP to learn: "for THIS specific false-pass input, push the margin to where it SHOULD be based on its matched pair." Different inputs have different matched-pair margins, so the MLP must produce different vectors.

### 2. Diverse-output regularizer

Explicitly penalize PCA collapse:

```python
# After computing all v(x) in a batch:
_, S, _ = torch.svd(V_batch)  # V_batch = [v(x_1), ..., v(x_B)]
diversity_loss = -sum(log(S[:4] + eps))  # encourage spread across 4+ directions
```

Combined loss:
```python
loss = correction + 5.0 * preservation + 1.0 * kl - 0.5 * diversity + 0.1 * norm
```

### 3. Head-group injection instead of residual stream

The current ICAS injects into the full 1536-dim residual stream. The MLP searches for the most efficient direction in 1536 dimensions and finds one. If instead you inject separately into 2-3 specific heads' contribution (128-dim each), the "most efficient single direction" per head is different, forcing structural diversity.

Inject at the pre-o_proj output of L19H4, L21H11, and L22H3 (the top late heads from the audit), separately:

```python
class HeadGroupSteeringMLP(nn.Module):
    def __init__(self, d_model=1536, d_head=128, n_heads=3, d_hidden=128):
        super().__init__()
        self.shared_encoder = nn.Linear(d_model, d_hidden)
        self.head_decoders = nn.ModuleList([
            nn.Sequential(nn.GELU(), nn.Linear(d_hidden, d_head))
            for _ in range(n_heads)
        ])

    def forward(self, h_17):
        z = self.shared_encoder(h_17)
        return [dec(z) for dec in self.head_decoders]
```

Three 128-dim injection targets instead of one 1536-dim target. Each head gets its own decoder, so they can't all collapse to the same direction.

---

## Recommendation

**Before any V2 work: check whether the 23% non-collapsed component of the current V1 is actually useful.**

Quick test: take the current trained MLP, subtract the top-1 PC from all steering vectors so they're orthogonal to the dominant direction, and re-evaluate. If the residual component has zero class-selective effect, then the 23% is noise. If it improves selectivity, V2 should amplify it.

If the residual is noise → the model genuinely doesn't have input-conditional correction structure at the residual level, and detector+abstain is the terminal result.

If the residual is signal → V2 with diversity regularizer + contrastive targeting should unlock it.

---

## Terminal Decision Update

The abort conditions from the ICAS spec:

| Condition | Status |
|-----------|--------|
| Selectivity ratio < 2.0 | ✅ Passes (8.3) |
| KL on clean data > 0.2 nats | ✅ Passes (< 0.015) |
| Steering vectors collapse to rank-1 (>80%) | ⚠️ **Borderline** (76.9% on confirmatory, 84.8–96.4% on individual layers) |
| Preservation loss violated | ✅ Passes |
| Correction loss doesn't decrease | ✅ Passes |

The system is borderline on the collapse criterion. It's not a hard abort but it explains why ICAS doesn't beat abstain.
