from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

try:
    import torch
except Exception:  # pragma: no cover
    torch = None

try:
    from geomloss import SamplesLoss
except Exception:  # pragma: no cover
    SamplesLoss = None


@dataclass
class ConsensusArtifacts:
    sample_features: pd.DataFrame
    layer_metrics: pd.DataFrame
    sinkhorn_summary: pd.DataFrame


def _cosine_to_final(hidden: np.ndarray) -> np.ndarray:
    hidden = hidden.astype(np.float32)
    final = hidden[:, -1, :]
    final_norm = np.linalg.norm(final, axis=1, keepdims=True) + 1e-9
    hidden_norm = np.linalg.norm(hidden, axis=2) + 1e-9
    dot = np.einsum("nld,nd->nl", hidden, final)
    return dot / (hidden_norm * final_norm)


def _representation_consensus(hidden: np.ndarray) -> tuple[pd.DataFrame, pd.DataFrame]:
    cos = _cosine_to_final(hidden)
    n_samples, n_layers = cos.shape
    steps = hidden[:, 1:, :].astype(np.float32) - hidden[:, :-1, :].astype(np.float32)
    step_norm = np.linalg.norm(steps, axis=2)

    threshold = np.nanpercentile(cos, 20.0)
    break_layer = np.full(n_samples, -1, dtype=np.int32)
    for sample_idx in range(n_samples):
        bad = np.where(cos[sample_idx] < threshold)[0]
        if bad.size:
            break_layer[sample_idx] = int(bad[0])

    sample_features = pd.DataFrame(
        {
            "consensus_cos_mean": cos.mean(axis=1),
            "consensus_cos_min": cos.min(axis=1),
            "consensus_cos_last3_mean": cos[:, max(0, n_layers - 3) :].mean(axis=1),
            "consensus_break_layer": break_layer,
            "consensus_step_drift_mean": step_norm.mean(axis=1),
            "consensus_step_drift_max": step_norm.max(axis=1),
        }
    )

    layer_metrics = pd.DataFrame(
        {
            "layer_index": np.arange(n_layers, dtype=np.int32),
            "consensus_cos_mean": cos.mean(axis=0),
            "consensus_cos_std": cos.std(axis=0),
        }
    )
    return sample_features, layer_metrics


def _svd_subspace_overlap(x: np.ndarray, y: np.ndarray, rank: int = 8) -> float:
    x = x - x.mean(axis=0, keepdims=True)
    y = y - y.mean(axis=0, keepdims=True)
    _, _, vx_t = np.linalg.svd(x, full_matrices=False)
    _, _, vy_t = np.linalg.svd(y, full_matrices=False)
    r = max(1, min(rank, vx_t.shape[0], vy_t.shape[0]))
    bx = vx_t[:r].T
    by = vy_t[:r].T
    s = np.linalg.svd(bx.T @ by, compute_uv=False)
    return float(np.clip(np.mean(s), 0.0, 1.0))


def _sinkhorn_distance(x: np.ndarray, y: np.ndarray, blur: float) -> float:
    if SamplesLoss is None or torch is None:
        return float(np.linalg.norm(x.mean(axis=0) - y.mean(axis=0)))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tx = torch.tensor(x, dtype=torch.float32, device=device)
    ty = torch.tensor(y, dtype=torch.float32, device=device)
    loss = SamplesLoss(loss="sinkhorn", p=2, blur=blur)
    value = loss(tx, ty)
    return float(value.detach().cpu().item())


def _token_hidden_states_for_prompt(model_probe, prompt: str, max_tokens: int):
    if model_probe.dry_run:
        layers = model_probe.num_layers + 1
        hidden = np.random.normal(0, 1, size=(layers, max_tokens, model_probe.hidden_size)).astype(np.float32)
        return hidden
    tokenizer = model_probe.tokenizer
    model = model_probe.model
    device = model_probe.device
    with torch.no_grad():
        enc = tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=max_tokens,
        )
        enc = {key: value.to(device) for key, value in enc.items()}
        outputs = model(**enc, output_hidden_states=True, use_cache=False)
        hidden_states = outputs.hidden_states
        # shape -> [layers, tokens, hidden]
        stack = torch.stack([h[0] for h in hidden_states], dim=0)
    return stack.detach().cpu().numpy().astype(np.float32)


def _sinkhorn_svd_subset(
    model_probe,
    prompts: list[str],
    sample_ids: list[str],
    subset_size: int,
    max_tokens: int,
    layer_stride: int,
    ot_blur: float,
    seed: int,
    logger,
) -> pd.DataFrame:
    if not prompts:
        return pd.DataFrame(columns=["sample_id", "sinkhorn_mean", "sinkhorn_max", "svd_overlap_mean", "svd_overlap_min"])

    rng = np.random.default_rng(seed)
    chosen = np.arange(len(prompts))
    if len(chosen) > subset_size:
        chosen = rng.choice(chosen, size=subset_size, replace=False)

    rows = []
    for i, idx in enumerate(chosen):
        if i % 25 == 0:
            logger.info("Consensus subset progress: %d/%d", i + 1, len(chosen))
        hidden = _token_hidden_states_for_prompt(model_probe, prompts[idx], max_tokens=max_tokens)
        n_layers = hidden.shape[0]
        sink_vals = []
        svd_vals = []
        for layer_idx in range(0, n_layers - 1, max(1, layer_stride)):
            x = hidden[layer_idx]
            y = hidden[layer_idx + 1]
            sink_vals.append(_sinkhorn_distance(x, y, blur=ot_blur))
            svd_vals.append(_svd_subspace_overlap(x, y, rank=8))
        rows.append(
            {
                "sample_id": sample_ids[idx],
                "sinkhorn_mean": float(np.mean(sink_vals)) if sink_vals else np.nan,
                "sinkhorn_max": float(np.max(sink_vals)) if sink_vals else np.nan,
                "svd_overlap_mean": float(np.mean(svd_vals)) if svd_vals else np.nan,
                "svd_overlap_min": float(np.min(svd_vals)) if svd_vals else np.nan,
            }
        )
    return pd.DataFrame(rows)


def compute_consensus_artifacts(
    hidden: np.ndarray,
    model_probe,
    prompts: list[str],
    sample_ids: list[str],
    subset_size: int,
    max_tokens: int,
    layer_stride: int,
    ot_blur: float,
    seed: int,
    logger,
) -> ConsensusArtifacts:
    sample_features, layer_metrics = _representation_consensus(hidden)
    sinkhorn_summary = _sinkhorn_svd_subset(
        model_probe=model_probe,
        prompts=prompts,
        sample_ids=sample_ids,
        subset_size=subset_size,
        max_tokens=max_tokens,
        layer_stride=layer_stride,
        ot_blur=ot_blur,
        seed=seed,
        logger=logger,
    )
    return ConsensusArtifacts(
        sample_features=sample_features,
        layer_metrics=layer_metrics,
        sinkhorn_summary=sinkhorn_summary,
    )
