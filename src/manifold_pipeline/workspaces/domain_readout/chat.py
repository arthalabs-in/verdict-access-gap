from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from ...config import load_config
from ...model_probe import ModelProbe
from .config import load_domain_readout_config
from .modeling import FrozenCorrectnessProbe, GatedReadoutLoRA, gate_from_risk


def trim_chat_history(history: list[dict[str, str]] | None, max_history_turns: int) -> list[dict[str, str]]:
    items = list(history or [])
    max_messages = max(0, int(max_history_turns) * 2)
    if max_messages <= 0 or len(items) <= max_messages:
        return items
    return items[-max_messages:]


def apply_domain_readout_adapter(
    adapter: GatedReadoutLoRA,
    hidden: torch.Tensor,
    logits: torch.Tensor,
    gate: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    return adapter(hidden, logits, gate)


def _load_domain_adapter(path: str | Path, hidden_size: int, vocab_size: int) -> tuple[GatedReadoutLoRA, dict[str, float | int]]:
    bundle = torch.load(path, map_location="cpu")
    state = bundle["state_dict"]
    rank = int(state["lora_a.weight"].shape[0])
    adapter = GatedReadoutLoRA(
        hidden_size=int(hidden_size),
        vocab_size=int(vocab_size),
        rank=int(rank),
        dropout_p=0.0,
    )
    adapter.load_state_dict(state)
    adapter.eval()
    meta = {
        "selected_layer": int(bundle["selected_layer"]),
        "risk_threshold": float(bundle["risk_threshold"]),
        "gate_scale": float(bundle["gate_scale"]),
        "rank": int(rank),
    }
    return adapter, meta


def _top_p_filter(logits: torch.Tensor, top_p: float) -> torch.Tensor:
    if float(top_p) >= 1.0:
        return logits
    sorted_logits, sorted_indices = torch.sort(logits, descending=True)
    sorted_probs = torch.softmax(sorted_logits, dim=-1)
    cumulative = torch.cumsum(sorted_probs, dim=-1)
    remove_mask = cumulative > float(top_p)
    remove_mask[1:] = remove_mask[:-1].clone()
    remove_mask[0] = False
    filtered = logits.clone()
    filtered[sorted_indices[remove_mask]] = float("-inf")
    return filtered


def _sample_next_token(logits: torch.Tensor, temperature: float, top_p: float) -> int:
    row = logits.to(torch.float32)
    if float(temperature) <= 0.0:
        return int(torch.argmax(row).item())
    row = row / max(float(temperature), 1e-5)
    row = _top_p_filter(row, top_p=float(top_p))
    probs = torch.softmax(row, dim=-1)
    token = torch.multinomial(probs, num_samples=1)
    return int(token.item())


@dataclass
class BranchResult:
    completion: str
    token_count: int
    finish_reason: str
    mean_gate: float
    mean_risk: float
    mean_delta_norm: float


class SideBySideDomainReadoutChat:
    def __init__(
        self,
        workspace_config_path: str | Path,
        adapter_name: str = "unified",
        system_prompt: str = "",
        max_history_turns: int = 6,
        max_new_tokens: int = 96,
        temperature: float = 0.0,
        top_p: float = 1.0,
    ):
        self.workspace_cfg = load_domain_readout_config(workspace_config_path)
        self.exp_cfg = load_config(self.workspace_cfg.model_config)
        self.probe = ModelProbe(config=self.exp_cfg, logger=_NullLogger(), dry_run=False)
        self.correctness_probe = FrozenCorrectnessProbe.load(self.workspace_cfg.probe_state_path)
        self.adapter_name = str(adapter_name)
        self.system_prompt = str(system_prompt).strip()
        self.max_history_turns = int(max_history_turns)
        self.max_new_tokens = int(max_new_tokens)
        self.temperature = float(temperature)
        self.top_p = float(top_p)
        self.max_input_tokens = int(self.workspace_cfg.max_input_tokens or self.exp_cfg.model.max_input_tokens)
        adapter_path = Path(self.workspace_cfg.output_dir) / self.adapter_name / "adapter_state.pt"
        self.adapter, self.adapter_meta = _load_domain_adapter(
            path=adapter_path,
            hidden_size=int(self.probe.hidden_size),
            vocab_size=int(self.probe.model.config.vocab_size),
        )
        self.adapter = self.adapter.to(self.probe.device)
        self.model = self.probe.model
        self.tokenizer = self.probe.tokenizer

    def _build_messages(self, user_message: str, history: list[dict[str, str]] | None = None) -> list[dict[str, str]]:
        messages: list[dict[str, str]] = []
        if self.system_prompt:
            messages.append({"role": "system", "content": self.system_prompt})
        messages.extend(trim_chat_history(history, max_history_turns=self.max_history_turns))
        messages.append({"role": "user", "content": str(user_message)})
        return messages

    def _render_chat_prompt(self, messages: list[dict[str, str]]) -> str:
        if hasattr(self.tokenizer, "apply_chat_template"):
            try:
                return str(
                    self.tokenizer.apply_chat_template(
                        messages,
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                )
            except Exception:
                pass
        lines: list[str] = []
        for msg in messages:
            role = str(msg.get("role", "user")).strip().lower()
            content = str(msg.get("content", ""))
            if role == "system":
                lines.append(f"System: {content}")
            elif role == "assistant":
                lines.append(f"Assistant: {content}")
            else:
                lines.append(f"User: {content}")
        lines.append("Assistant:")
        return "\n".join(lines)

    def _encode_prompt(self, prompt: str) -> dict[str, torch.Tensor]:
        enc = self.tokenizer(
            [prompt],
            return_tensors="pt",
            padding="longest",
            truncation=True,
            max_length=int(self.max_input_tokens),
        )
        return {key: value.to(self.probe.device) for key, value in enc.items()}

    def _generate_branch(self, user_message: str, history: list[dict[str, str]] | None, adapted: bool) -> BranchResult:
        messages = self._build_messages(user_message, history=history)
        prompt = self._render_chat_prompt(messages)
        enc = self._encode_prompt(prompt)
        generated_ids: list[int] = []
        gate_values: list[float] = []
        risk_values: list[float] = []
        delta_norm_values: list[float] = []
        finish_reason = "length"

        for _ in range(int(self.max_new_tokens)):
            with torch.inference_mode():
                outputs = self.model(
                    **enc,
                    output_hidden_states=True,
                    use_cache=False,
                )

            last_position = int((enc["attention_mask"].sum(dim=1) - 1).clamp(min=0)[0].item())
            logits_row = outputs.logits[0, last_position].detach().to(torch.float32)
            if adapted:
                hidden = outputs.hidden_states[int(self.adapter_meta["selected_layer"])][0, last_position].detach().to(torch.float32).unsqueeze(0)
                _, risk_prob = self.correctness_probe.score_torch(hidden)
                gate = gate_from_risk(
                    risk_prob,
                    threshold=float(self.adapter_meta["risk_threshold"]),
                    scale=float(self.adapter_meta["gate_scale"]),
                )
                adapted_logits, delta = apply_domain_readout_adapter(self.adapter, hidden, logits_row.unsqueeze(0), gate)
                logits_row = adapted_logits[0]
                gate_values.append(float(gate[0].detach().cpu().item()))
                risk_values.append(float(risk_prob[0].detach().cpu().item()))
                delta_norm_values.append(float(delta[0].detach().to(torch.float32).pow(2).mean().cpu().item()))

            next_token_id = _sample_next_token(logits_row, temperature=self.temperature, top_p=self.top_p)
            generated_ids.append(int(next_token_id))
            if self.tokenizer.eos_token_id is not None and int(next_token_id) == int(self.tokenizer.eos_token_id):
                finish_reason = "eos"
                break

            next_token = torch.tensor([[int(next_token_id)]], dtype=torch.long, device=self.probe.device)
            enc["input_ids"] = torch.cat([enc["input_ids"], next_token], dim=1)
            enc["attention_mask"] = torch.cat(
                [
                    enc["attention_mask"],
                    torch.ones((enc["attention_mask"].shape[0], 1), dtype=enc["attention_mask"].dtype, device=self.probe.device),
                ],
                dim=1,
            )
            if enc["input_ids"].shape[1] > int(self.max_input_tokens):
                enc["input_ids"] = enc["input_ids"][:, -int(self.max_input_tokens) :]
                enc["attention_mask"] = enc["attention_mask"][:, -int(self.max_input_tokens) :]

        completion = self.tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
        return BranchResult(
            completion=str(completion),
            token_count=int(len(generated_ids)),
            finish_reason=str(finish_reason),
            mean_gate=float(sum(gate_values) / len(gate_values)) if gate_values else 0.0,
            mean_risk=float(sum(risk_values) / len(risk_values)) if risk_values else 0.0,
            mean_delta_norm=float(sum(delta_norm_values) / len(delta_norm_values)) if delta_norm_values else 0.0,
        )

    def compare(
        self,
        user_message: str,
        base_history: list[dict[str, str]] | None = None,
        adapted_history: list[dict[str, str]] | None = None,
    ) -> dict[str, Any]:
        base = self._generate_branch(user_message, history=base_history, adapted=False)
        adapted = self._generate_branch(user_message, history=adapted_history, adapted=True)
        return {
            "base": {
                "completion": base.completion,
                "token_count": base.token_count,
                "finish_reason": base.finish_reason,
            },
            "adapted": {
                "completion": adapted.completion,
                "token_count": adapted.token_count,
                "finish_reason": adapted.finish_reason,
                "mean_gate": adapted.mean_gate,
                "mean_risk": adapted.mean_risk,
                "mean_delta_norm": adapted.mean_delta_norm,
            },
        }


class _NullLogger:
    def info(self, *_args, **_kwargs):
        return None

    def warning(self, *_args, **_kwargs):
        return None

    def error(self, *_args, **_kwargs):
        return None
