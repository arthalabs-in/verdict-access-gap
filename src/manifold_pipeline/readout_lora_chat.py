from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import yaml

from .config import load_config
from .model_probe import ModelProbe
from .readout_lora import VerdictMarginLoRA


@dataclass
class SideBySideConfig:
    name: str
    model_config_path: str
    adapter_state_path: str
    adapter_summary_path: str
    system_prompt: str = ""
    max_history_turns: int = 6
    max_new_tokens: int = 4
    continue_after_first_token: bool = True
    temperature: float = 0.0
    top_p: float = 1.0
    max_input_tokens: int | None = None


def load_side_by_side_config(path: str | Path) -> SideBySideConfig:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return SideBySideConfig(
        name=str(raw["name"]),
        model_config_path=str(raw["model_config_path"]),
        adapter_state_path=str(raw["adapter_state_path"]),
        adapter_summary_path=str(raw["adapter_summary_path"]),
        system_prompt=str(raw.get("system_prompt", "")),
        max_history_turns=int(raw.get("max_history_turns", 6)),
        max_new_tokens=int(raw.get("max_new_tokens", 4)),
        continue_after_first_token=bool(raw.get("continue_after_first_token", True)),
        temperature=float(raw.get("temperature", 0.0)),
        top_p=float(raw.get("top_p", 1.0)),
        max_input_tokens=int(raw["max_input_tokens"]) if raw.get("max_input_tokens", None) is not None else None,
    )


def _load_adapter(path: str | Path, hidden_size: int) -> VerdictMarginLoRA:
    state = torch.load(path, map_location="cpu")
    rank = int(state["lora_a.weight"].shape[0])
    model = VerdictMarginLoRA(hidden_size=int(hidden_size), rank=int(rank), dropout_p=0.0)
    model.load_state_dict(state)
    model.eval()
    return model


def _softmax_pair(logit_a: float, logit_b: float) -> tuple[float, float]:
    values = torch.tensor([float(logit_a), float(logit_b)], dtype=torch.float64)
    probs = torch.softmax(values, dim=0)
    return float(probs[0].item()), float(probs[1].item())


class SideBySideVerdictChat:
    def __init__(self, cfg: SideBySideConfig):
        self.cfg = cfg
        self.exp_cfg = load_config(cfg.model_config_path)
        self.probe = ModelProbe(config=self.exp_cfg, logger=_NullLogger(), dry_run=False)
        summary = json.loads(Path(cfg.adapter_summary_path).read_text(encoding="utf-8"))
        self.layer_index = int(summary["config"]["layer_index"])
        self.adapter = _load_adapter(cfg.adapter_state_path, hidden_size=int(self.probe.hidden_size)).to(self.probe.device)
        self.tokenizer = self.probe.tokenizer
        self.model = self.probe.model
        self.max_input_tokens = int(cfg.max_input_tokens or self.exp_cfg.model.max_input_tokens)
        self.a_token_id = int(self.probe._option_token_id("A"))
        self.b_token_id = int(self.probe._option_token_id("B"))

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

    def _build_messages(self, user_message: str, history: list[dict[str, str]] | None = None) -> list[dict[str, str]]:
        messages: list[dict[str, str]] = []
        if self.cfg.system_prompt.strip():
            messages.append({"role": "system", "content": str(self.cfg.system_prompt)})
        trimmed_history = list(history or [])
        max_turn_messages = max(0, int(self.cfg.max_history_turns) * 2)
        if max_turn_messages > 0 and len(trimmed_history) > max_turn_messages:
            trimmed_history = trimmed_history[-max_turn_messages:]
        messages.extend(trimmed_history)
        messages.append({"role": "user", "content": str(user_message)})
        return messages

    def _forward_prompt(self, prompt: str):
        enc, outputs = self.probe.forward_base_model(
            [prompt],
            max_input_tokens=int(self.max_input_tokens),
            output_hidden_states=True,
        )
        attention_mask = enc["attention_mask"]
        last_position = int((attention_mask.sum(dim=1) - 1).clamp(min=0)[0].item())
        logits_row = outputs.logits[0, last_position].detach().to(torch.float32)
        hidden_state = outputs.hidden_states[self.layer_index][0, last_position].detach().to(torch.float32)
        return enc, logits_row, hidden_state

    def _adapt_logits(self, logits_row: torch.Tensor, hidden_state: torch.Tensor) -> tuple[torch.Tensor, float]:
        pair = torch.stack([logits_row[self.a_token_id], logits_row[self.b_token_id]], dim=0).unsqueeze(0)
        with torch.inference_mode():
            adapted_pair, delta = self.adapter(hidden_state.unsqueeze(0), pair)
        adapted_logits = logits_row.clone()
        adapted_logits[self.a_token_id] = adapted_pair[0, 0]
        adapted_logits[self.b_token_id] = adapted_pair[0, 1]
        return adapted_logits, float(delta[0].detach().cpu().item())

    def _generate_from_first_token(self, enc: dict[str, torch.Tensor], first_token_id: int) -> str:
        first_token = torch.tensor([[int(first_token_id)]], device=self.probe.device, dtype=torch.long)
        seed_ids = torch.cat([enc["input_ids"], first_token], dim=1)
        seed_mask = torch.cat(
            [
                enc["attention_mask"],
                torch.ones((enc["attention_mask"].shape[0], 1), device=self.probe.device, dtype=enc["attention_mask"].dtype),
            ],
            dim=1,
        )
        if int(self.cfg.max_new_tokens) <= 1 or not bool(self.cfg.continue_after_first_token):
            return self.tokenizer.decode([int(first_token_id)], skip_special_tokens=True).strip()

        generate_kwargs: dict[str, Any] = {
            "input_ids": seed_ids,
            "attention_mask": seed_mask,
            "max_new_tokens": int(self.cfg.max_new_tokens) - 1,
            "pad_token_id": int(self.tokenizer.pad_token_id),
            "eos_token_id": int(self.tokenizer.eos_token_id),
        }
        if float(self.cfg.temperature) > 0.0:
            generate_kwargs.update(
                {
                    "do_sample": True,
                    "temperature": float(self.cfg.temperature),
                    "top_p": float(self.cfg.top_p),
                }
            )
        else:
            generate_kwargs.update({"do_sample": False})
        with torch.inference_mode():
            generated = self.model.generate(**generate_kwargs)
        completion_ids = generated[0, enc["input_ids"].shape[1] :].detach().cpu().tolist()
        return self.tokenizer.decode(completion_ids, skip_special_tokens=True).strip()

    def _run_branch(self, user_message: str, history: list[dict[str, str]] | None, adapted: bool) -> dict[str, Any]:
        messages = self._build_messages(user_message, history=history)
        prompt = self._render_chat_prompt(messages)
        enc, logits_row, hidden_state = self._forward_prompt(prompt)
        adapted_logits_row, delta_margin = self._adapt_logits(logits_row, hidden_state)
        chosen_logits = adapted_logits_row if adapted else logits_row

        logit_a = float(chosen_logits[self.a_token_id].item())
        logit_b = float(chosen_logits[self.b_token_id].item())
        prob_a, prob_b = _softmax_pair(logit_a, logit_b)
        choice = "A" if logit_a >= logit_b else "B"
        completion = self._generate_from_first_token(enc, self.a_token_id if choice == "A" else self.b_token_id)
        payload = {
            "rendered_prompt": prompt,
            "choice": choice,
            "logit_a": logit_a,
            "logit_b": logit_b,
            "prob_a": prob_a,
            "prob_b": prob_b,
            "completion": completion,
        }
        if adapted:
            payload["delta_margin"] = delta_margin
        return payload

    def compare(
        self,
        user_message: str,
        base_history: list[dict[str, str]] | None = None,
        adapted_history: list[dict[str, str]] | None = None,
    ) -> dict[str, Any]:
        return {
            "base": self._run_branch(user_message, history=base_history, adapted=False),
            "adapted": self._run_branch(user_message, history=adapted_history, adapted=True),
        }


class _NullLogger:
    def info(self, *_args, **_kwargs):
        return None

    def warning(self, *_args, **_kwargs):
        return None

    def error(self, *_args, **_kwargs):
        return None
