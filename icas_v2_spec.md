# ICAS V2: Head-Group Contrastive Steering

## Phase 1 — Cheap Falsification (Do This First)

**Cost**: ~10 minutes, no training.

Take the trained V1 model from `outputs/icas_full_3layers/steering_mlp.pt`. For the confirmatory set:

1. Compute all steering vectors `v(x)` for gated inputs
2. Compute top-1 PC of `{v(x)}`
3. Subtract the projection: `v_residual(x) = v(x) - (v(x)·PC1) PC1`
4. Re-run the confirmatory evaluation with `v_residual(x)` as the steering vectors (same α, same gate, same injection site)

**Read the result:**

| Outcome | Meaning | Action |
|---------|---------|--------|
| `v_residual` has no effect (FP ≈ control) | The 23% non-collapsed component is noise | **Stop.** Detector+abstain is terminal. No V2. |
| `v_residual` reduces FP slightly with lower FF than V1 | The residual component is selective but weak | **Proceed to V2.** The input-conditional signal exists but V1's loss buried it under the dominant push. |
| `v_residual` reduces FP comparably to V1 but with lower FF | The residual component does most of the useful work | **Proceed to V2 aggressively.** V1's dominant PC was counterproductive. |

```python
# Pseudocode for phase 1
V = torch.stack([steering_mlp(h17) for h17 in gated_h17s])  # [N, 1536]
_, _, Vt = torch.svd(V)
pc1 = Vt[:, 0]  # top PC
V_residual = V - (V @ pc1).unsqueeze(1) * pc1.unsqueeze(0)
# Re-evaluate with V_residual as steering vectors
```

---

## Phase 2 — ICAS V2 (Only If Phase 1 Shows Signal)

### Architecture change: Head-group injection

V1 injects one 1536-dim vector into the full residual stream. V2 injects three separate 128-dim vectors into specific heads.

**Target heads** (from head audit ranking + circuit data):
- **L19 H4** — best overall head by ranking score (0.301), signed AUROC 0.599
- **L21 H11** — signed AUROC 0.639, false-pass reduction 0.945
- **L22 H3** — signed AUROC 0.693, effect size 0.741

Each head in Qwen2.5-1.5B has `d_head = 128`. The injection is at the pre-`o_proj` output of each head.

```python
class HeadGroupSteeringMLP(nn.Module):
    def __init__(self, d_model=1536, d_head=128, d_hidden=128):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(d_model, d_hidden),
            nn.GELU(),
        )
        # One decoder per target head
        self.decoder_19_4 = nn.Linear(d_hidden, d_head)
        self.decoder_21_11 = nn.Linear(d_hidden, d_head)
        self.decoder_22_3 = nn.Linear(d_hidden, d_head)

        # Zero-init all decoder outputs
        for dec in [self.decoder_19_4, self.decoder_21_11, self.decoder_22_3]:
            nn.init.zeros_(dec.weight)
            nn.init.zeros_(dec.bias)

    def forward(self, h_17):
        z = self.encoder(h_17)
        return {
            (19, 4): self.decoder_19_4(z),
            (21, 11): self.decoder_21_11(z),
            (22, 3): self.decoder_22_3(z),
        }
```

**Parameters**: 1536×128 + 128 + 3×(128×128 + 128) ≈ **246K** (smaller than V1's 788K).

### Why head-group injection prevents collapse

Three separate 128-dim injection targets cannot all collapse to the same direction because they operate in different vector spaces. Each decoder can collapse within its own 128-dim space, but the three decoders together can't merge into one 1536-dim rank-1 direction. This is structural diversity, not regularizer-enforced diversity.

### Loss change: Matched-pair contrastive targets

V1's correction loss: "push ALL false-pass margins toward FAIL by δ" → MLP finds one universal FAIL-push direction.

V2's correction loss: "push EACH false-pass margin toward its matched true-pass partner's margin" → MLP must produce different corrections for different inputs because different matched pairs have different target margins.

```python
# V2 correction loss
# For each false-pass input x_i with matched true-pass partner x_i*:
# target_margin_i = margin(x_i*)  (what the margin SHOULD be)
correction_loss = mean((margin_after(x_i) - margin(x_i*))²)
```

This is a **regression target**, not a classification push. Each false-pass has a different target margin, forcing the MLP to learn input-dependent corrections.

### Full V2 loss

```python
loss = (
    correction_loss                    # matched-pair margin regression
    + 5.0 * preservation_loss          # true-pass margin preservation
    + 1.0 * kl_loss                    # overall distribution stability
    + 0.1 * sum(||v_head(x)||²)        # norm penalty per head
)
```

No diversity regularizer on the full residual stream — the head-group structure handles that.

### Training

- **Data**: same HaluBench discovery split (262 pairs). Each training sample uses both the false-pass input and its matched true-pass partner.
- **Gate**: frozen detector, same τ = 0.219
- **α**: one scalar per head (α_19_4, α_21_11, α_22_3), initialized 0.1, learned jointly
- **Optimizer**: Adam lr=1e-3, batch size 32, max 500 steps
- **Early stop**: when correction_loss plateaus for 50 steps

### Hooks

Three hooks, one per target head:

```python
def make_head_injection_hook(steering_mlp, alpha, h_17_cache, gate_mask,
                              layer_idx, head_idx, d_head=128):
    def hook(module, input, output):
        # output shape: [batch, seq, n_heads * d_head]
        if not gate_mask.any():
            return output
        corrections = steering_mlp(h_17_cache[gate_mask])
        v = corrections[(layer_idx, head_idx)]  # [n_gated, 128]
        start = head_idx * d_head
        end = start + d_head
        # Inject at last prompt token only
        output[gate_mask, -1, start:end] += alpha * v
        return output
    return hook
```

### Confirmatory evaluation

Same as V1:
- Freeze all parameters after calibration-split tuning
- Run on HaluBench confirmatory (261 pairs)
- Compare: control, detector_only_abstain, generic_head_diff_steer, icas_v1, **icas_v2**

### V2 success condition

```
answered_false_pass_rate(icas_v2) < answered_false_pass_rate(detector_only_abstain)
AND
false_fail_rate(icas_v2) < 0.03
AND
false_fail_rate(icas_v2) < false_fail_rate(generic_head_diff_steer)
```

The key bar is **false-fail < 0.03** (≈ 15 cases out of 522). V1 was at 0.111 (58 cases). Abstain is at 0.000.

---

## Artifacts

Same as V1, plus:

| Additional artifact | Purpose |
|---|---|
| `phase1_residual_eval.json` | Top-PC subtraction falsification result |
| `per_head_steering_pca.json` | Per-head decoder PCA to check collapse within each 128-dim space |
| `per_head_alpha.json` | Learned α per head — shows which heads the optimizer found useful |
| `matched_pair_target_margins.csv` | The regression targets, for auditability |

### Phase 1 abort: If the residual test shows the 23% is noise

Then save:
```json
{
  "status": "terminal_abstain",
  "reason": "ICAS V1 steering collapses to rank-1; residual component is non-selective. No activation-space correction method can beat detector+abstain for this model/task.",
  "operational_product": "detector + abstain pipeline",
  "publishable_negative": true
}
```

---

## File structure

- `src/manifold_pipeline/icas.py` — extend with `HeadGroupSteeringMLP` and head-injection hooks
- `scripts/test_icas.py` — add `--version v2` flag and phase-1 falsification mode
- New output dirs: `outputs/icas_v1_residual_test/`, `outputs/icas_v2_headgroup/`
