from __future__ import annotations

import json
import random
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from ...config import load_config
from ...logging_utils import setup_logging
from ...model_probe import ModelProbe
from .config import DomainReadoutConfig
from .datasets import TokenizedConversation, load_domain_examples, tokenize_examples
from .modeling import FrozenCorrectnessProbe, GatedReadoutLoRA, gate_from_risk


def round_robin_domains(domains: list[str], steps: int) -> list[str]:
    if not domains:
        return []
    return [str(domains[idx % len(domains)]) for idx in range(int(steps))]


def _set_seed(seed: int) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def _write_json(path: str | Path, payload: dict[str, Any]) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=True), encoding="utf-8")


def _prepare_domain_data(model_probe: ModelProbe, config: DomainReadoutConfig, logger):
    max_tokens = int(config.max_input_tokens or model_probe.config.model.max_input_tokens)
    train_by_domain: dict[str, list[TokenizedConversation]] = {}
    eval_by_domain: dict[str, list[TokenizedConversation]] = {}
    for domain_idx, source in enumerate(config.domains or []):
        train_rows, eval_rows = load_domain_examples(source, seed=int(config.seed) + domain_idx)
        train_by_domain[source.name] = tokenize_examples(model_probe.tokenizer, train_rows, max_input_tokens=max_tokens)
        eval_by_domain[source.name] = tokenize_examples(model_probe.tokenizer, eval_rows, max_input_tokens=max_tokens)
        logger.info(
            "Prepared domain %s: train=%d eval=%d",
            source.name,
            len(train_by_domain[source.name]),
            len(eval_by_domain[source.name]),
        )
    return train_by_domain, eval_by_domain


def _sample_batch(samples: list[TokenizedConversation], batch_size: int) -> list[TokenizedConversation]:
    if not samples:
        return []
    n = min(len(samples), int(batch_size))
    indices = np.random.choice(len(samples), size=n, replace=(len(samples) < int(batch_size)))
    return [samples[int(idx)] for idx in indices]


def _collate_batch(samples: list[TokenizedConversation], pad_token_id: int, device: str) -> dict[str, torch.Tensor]:
    max_len = max(len(sample.input_ids) for sample in samples)
    input_ids = np.full((len(samples), max_len), int(pad_token_id), dtype=np.int64)
    attention_mask = np.zeros((len(samples), max_len), dtype=np.int64)
    target_mask = np.zeros((len(samples), max_len - 1), dtype=bool)
    for row_idx, sample in enumerate(samples):
        seq = np.asarray(sample.input_ids, dtype=np.int64)
        mask = np.asarray(sample.assistant_target_mask, dtype=bool)
        input_ids[row_idx, : len(seq)] = seq
        attention_mask[row_idx, : len(seq)] = 1
        target_mask[row_idx, : len(mask)] = mask
    return {
        "input_ids": torch.from_numpy(input_ids).to(device=device, dtype=torch.long),
        "attention_mask": torch.from_numpy(attention_mask).to(device=device, dtype=torch.long),
        "assistant_target_mask": torch.from_numpy(target_mask).to(device=device, dtype=torch.bool),
    }


def _compute_batch_metrics(
    model_probe: ModelProbe,
    probe: FrozenCorrectnessProbe,
    adapter: GatedReadoutLoRA,
    batch: dict[str, torch.Tensor],
    config: DomainReadoutConfig,
) -> tuple[torch.Tensor, dict[str, float]]:
    outputs = model_probe.model(
        input_ids=batch["input_ids"],
        attention_mask=batch["attention_mask"],
        output_hidden_states=True,
        use_cache=False,
    )
    hidden = outputs.hidden_states[int(probe.selected_layer)][:, :-1, :]
    logits = outputs.logits[:, :-1, :]
    targets = batch["input_ids"][:, 1:]
    token_mask = batch["assistant_target_mask"] & batch["attention_mask"][:, 1:].bool()
    if not bool(token_mask.any()):
        zero = logits.sum() * 0.0
        return zero, {
            "n_tokens": 0.0,
            "loss": 0.0,
            "base_ce": 0.0,
            "adapted_ce": 0.0,
            "mean_risk": 0.0,
            "mean_gate": 0.0,
        }

    token_hidden = hidden[token_mask].to(torch.float32)
    token_base_logits = logits[token_mask].to(torch.float32)
    token_targets = targets[token_mask]

    _, risk_prob = probe.score_torch(token_hidden)
    gate = gate_from_risk(risk_prob, threshold=float(config.risk_threshold), scale=float(config.gate_scale))
    adapted_logits, delta = adapter(token_hidden, token_base_logits, gate)

    adapted_ce = F.cross_entropy(adapted_logits, token_targets, reduction="none")
    base_ce = F.cross_entropy(token_base_logits.detach(), token_targets, reduction="none")
    token_weight = float(config.ce_weight_floor) + (1.0 - float(config.ce_weight_floor)) * gate

    base_prob = torch.softmax(token_base_logits.detach(), dim=-1)
    adapted_log_prob = torch.log_softmax(adapted_logits, dim=-1)
    kl_token = F.kl_div(adapted_log_prob, base_prob, reduction="none").sum(dim=-1)
    adapted_prob = adapted_log_prob.exp()
    entropy = -(adapted_prob * adapted_log_prob).sum(dim=-1)
    entropy_penalty = torch.relu(float(config.entropy_floor) - entropy)
    delta_norm = delta.pow(2).mean(dim=-1)

    total_loss = (
        (token_weight * adapted_ce)
        + (float(config.kl_weight) * (1.0 - gate) * kl_token)
        + (float(config.delta_weight) * (1.0 - gate) * delta_norm)
        + (float(config.entropy_weight) * gate * entropy_penalty)
    ).mean()

    metrics = {
        "n_tokens": float(token_targets.numel()),
        "loss": float(total_loss.detach().cpu().item()),
        "base_ce": float(base_ce.detach().cpu().mean().item()),
        "adapted_ce": float(adapted_ce.detach().cpu().mean().item()),
        "mean_risk": float(risk_prob.detach().cpu().mean().item()),
        "mean_gate": float(gate.detach().cpu().mean().item()),
    }
    return total_loss, metrics


def _evaluate_domain_group(
    model_probe: ModelProbe,
    probe: FrozenCorrectnessProbe,
    adapter: GatedReadoutLoRA,
    eval_samples: list[TokenizedConversation],
    config: DomainReadoutConfig,
) -> dict[str, float]:
    if not eval_samples:
        return {"n_examples": 0.0, "n_tokens": 0.0, "loss": float("nan"), "base_ce": float("nan"), "adapted_ce": float("nan")}
    rows: list[dict[str, float]] = []
    adapter.eval()
    with torch.no_grad():
        for sample in eval_samples:
            batch = _collate_batch([sample], pad_token_id=int(model_probe.tokenizer.pad_token_id), device=model_probe.device)
            _, metrics = _compute_batch_metrics(model_probe, probe, adapter, batch, config)
            rows.append(metrics)
    adapter.train()
    frame = pd.DataFrame(rows)
    return {
        "n_examples": float(len(eval_samples)),
        "n_tokens": float(frame["n_tokens"].sum()),
        "loss": float(frame["loss"].mean()),
        "base_ce": float(frame["base_ce"].mean()),
        "adapted_ce": float(frame["adapted_ce"].mean()),
        "adapted_minus_base_ce": float(frame["adapted_ce"].mean() - frame["base_ce"].mean()),
        "mean_risk": float(frame["mean_risk"].mean()),
        "mean_gate": float(frame["mean_gate"].mean()),
    }


def _save_adapter_bundle(path: str | Path, adapter: GatedReadoutLoRA, probe: FrozenCorrectnessProbe, config: DomainReadoutConfig) -> None:
    payload = {
        "state_dict": adapter.state_dict(),
        "rank": int(config.rank),
        "selected_layer": int(probe.selected_layer),
        "risk_threshold": float(config.risk_threshold),
        "gate_scale": float(config.gate_scale),
    }
    torch.save(payload, path)


def _train_one_adapter(
    name: str,
    train_by_domain: dict[str, list[TokenizedConversation]],
    eval_by_domain: dict[str, list[TokenizedConversation]],
    model_probe: ModelProbe,
    probe: FrozenCorrectnessProbe,
    config: DomainReadoutConfig,
    out_root: str | Path,
    logger,
) -> dict[str, Any]:
    train_domains = [str(name)] if str(name) != str(config.unified_name) else list(train_by_domain.keys())
    train_pools = {domain: train_by_domain[domain] for domain in train_domains}
    eval_pools = {domain: eval_by_domain[domain] for domain in train_domains}

    adapter = GatedReadoutLoRA(
        hidden_size=int(model_probe.hidden_size),
        vocab_size=int(model_probe.model.config.vocab_size),
        rank=int(config.rank),
        dropout_p=float(config.hidden_dropout),
    ).to(model_probe.device)
    optimizer = torch.optim.AdamW(adapter.parameters(), lr=float(config.learning_rate), weight_decay=float(config.weight_decay))

    schedule = round_robin_domains(list(train_pools.keys()), int(config.train_steps))
    history: list[dict[str, Any]] = []
    best_payload: dict[str, Any] | None = None
    best_state: dict[str, torch.Tensor] | None = None

    adapter.train()
    for step, domain_name in enumerate(schedule, start=1):
        batch_samples = _sample_batch(train_pools[domain_name], int(config.batch_size))
        batch = _collate_batch(batch_samples, pad_token_id=int(model_probe.tokenizer.pad_token_id), device=model_probe.device)
        optimizer.zero_grad(set_to_none=True)
        loss, metrics = _compute_batch_metrics(model_probe, probe, adapter, batch, config)
        loss.backward()
        optimizer.step()

        row = {"step": int(step), "sampled_domain": str(domain_name), **metrics}
        if step == 1 or step % int(config.eval_every) == 0 or step == int(config.train_steps):
            eval_summary = {
                domain: _evaluate_domain_group(model_probe, probe, adapter, eval_pools[domain], config)
                for domain in eval_pools
            }
            if len(eval_pools) > 1:
                combined = [sample for domain in eval_pools for sample in eval_pools[domain]]
                eval_summary["combined"] = _evaluate_domain_group(model_probe, probe, adapter, combined, config)
                selection_key = "combined"
            else:
                selection_key = next(iter(eval_pools.keys()))
            row["selection_adapted_ce"] = float(eval_summary[selection_key]["adapted_ce"])
            row["selection_delta_ce"] = float(eval_summary[selection_key]["adapted_minus_base_ce"])
            row["eval_summary"] = eval_summary
            if best_payload is None or row["selection_adapted_ce"] < float(best_payload["selection_adapted_ce"]):
                best_payload = row
                best_state = {key: value.detach().cpu().clone() for key, value in adapter.state_dict().items()}
        history.append(row)
        if step == 1 or step % int(config.eval_every) == 0 or step == int(config.train_steps):
            logger.info(
                "[%s] step %d/%d loss=%.4f adapted_ce=%.4f gate=%.4f",
                name,
                int(step),
                int(config.train_steps),
                float(metrics["loss"]),
                float(metrics["adapted_ce"]),
                float(metrics["mean_gate"]),
            )

    if best_state is None or best_payload is None:
        raise RuntimeError(f"Training {name} did not produce a selected checkpoint.")

    adapter.load_state_dict(best_state)
    adapter.eval()
    final_eval = {
        domain: _evaluate_domain_group(model_probe, probe, adapter, eval_pools[domain], config)
        for domain in eval_pools
    }
    if len(eval_pools) > 1:
        combined = [sample for domain in eval_pools for sample in eval_pools[domain]]
        final_eval["combined"] = _evaluate_domain_group(model_probe, probe, adapter, combined, config)

    run_root = Path(out_root) / str(name)
    run_root.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(history).drop(columns=["eval_summary"], errors="ignore").to_csv(run_root / "training_history.csv", index=False)
    _save_adapter_bundle(run_root / "adapter_state.pt", adapter, probe, config)

    summary = {
        "name": str(name),
        "train_domains": [str(x) for x in train_domains],
        "train_examples": {domain: int(len(train_pools[domain])) for domain in train_pools},
        "eval_examples": {domain: int(len(eval_pools[domain])) for domain in eval_pools},
        "selected_layer": int(probe.selected_layer),
        "selection": {
            "step": int(best_payload["step"]),
            "sampled_domain": str(best_payload["sampled_domain"]),
            "selection_adapted_ce": float(best_payload["selection_adapted_ce"]),
            "selection_delta_ce": float(best_payload["selection_delta_ce"]),
        },
        "final_eval": final_eval,
    }
    _write_json(run_root / "summary.json", summary)
    return summary


def run_training(config: DomainReadoutConfig) -> dict[str, Any]:
    out_root = Path(config.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    logger = setup_logging(config.log_level, str(out_root))
    _set_seed(int(config.seed))

    model_cfg = load_config(config.model_config)
    model_probe = ModelProbe(config=model_cfg, logger=logger, dry_run=False)
    probe = FrozenCorrectnessProbe.load(config.probe_state_path)

    for param in model_probe.model.parameters():
        param.requires_grad = False
    model_probe.model.eval()

    train_by_domain, eval_by_domain = _prepare_domain_data(model_probe, config, logger)
    summaries: dict[str, Any] = {}
    for domain_name in train_by_domain:
        summaries[domain_name] = _train_one_adapter(
            name=domain_name,
            train_by_domain=train_by_domain,
            eval_by_domain=eval_by_domain,
            model_probe=model_probe,
            probe=probe,
            config=config,
            out_root=out_root,
            logger=logger,
        )
    summaries[str(config.unified_name)] = _train_one_adapter(
        name=str(config.unified_name),
        train_by_domain=train_by_domain,
        eval_by_domain=eval_by_domain,
        model_probe=model_probe,
        probe=probe,
        config=config,
        out_root=out_root,
        logger=logger,
    )

    top_summary = {
        "config": asdict(config),
        "selected_layer": int(probe.selected_layer),
        "domains": summaries,
    }
    _write_json(out_root / "summary.json", top_summary)
    return top_summary
