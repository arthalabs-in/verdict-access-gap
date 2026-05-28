from __future__ import annotations

import hashlib
import math
import os
import re
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Optional

import numpy as np

from .config import ExperimentConfig
from .types import ProbeRecord, PromptSample

try:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
except Exception:  # pragma: no cover
    torch = None
    AutoModelForCausalLM = None
    AutoTokenizer = None


DTYPE_MAP = {
    "float16": "float16",
    "bfloat16": "bfloat16",
    "float32": "float32",
}


def _torch_dtype(dtype_name: str):
    if torch is None:
        return None
    if dtype_name not in DTYPE_MAP:
        return torch.float16
    return {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }[dtype_name]


class ModelProbe:
    def __init__(self, config: ExperimentConfig, logger, dry_run: bool = False):
        self.config = config
        self.logger = logger
        self.dry_run = dry_run

        self.model = None
        self.tokenizer = None
        self.device = "cpu"
        self.hidden_size = 256
        self.num_layers = 24
        self._last_option_id_cache: dict[str, int] = {}

        if self.dry_run:
            self.logger.info("Dry-run mode enabled. Using synthetic activations, no model load.")
            return

        if torch is None or AutoModelForCausalLM is None or AutoTokenizer is None:
            raise RuntimeError("PyTorch/Transformers are unavailable but dry_run is disabled.")

        self.device = (
            self.config.device
            if self.config.device == "cpu" or torch.cuda.is_available()
            else "cpu"
        )
        if torch.cuda.is_available():
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            try:
                torch.set_float32_matmul_precision("high")
            except Exception:
                pass
        dtype = _torch_dtype(self.config.model.dtype)
        self.logger.info(
            "Loading model '%s' on %s with dtype=%s",
            self.config.model.model_name,
            self.device,
            self.config.model.dtype,
        )
        model_name = self.config.model.model_name
        fallback = self.config.model.fallback_model_name
        local_files_only = bool(self.config.model.local_files_only)

        try:
            if local_files_only:
                self._assert_local_snapshot_ready(model_name)
            self.tokenizer = self._load_tokenizer(model_name, local_files_only=local_files_only)
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name,
                torch_dtype=dtype,
                trust_remote_code=self.config.model.trust_remote_code,
                local_files_only=local_files_only,
            ).to(self.device)
        except Exception as exc:
            if not fallback:
                raise
            self.logger.warning(
                "Primary model load failed for '%s': %s. Falling back to '%s'.",
                model_name,
                exc,
                fallback,
            )
            if local_files_only:
                self._assert_local_snapshot_ready(fallback)
            self.tokenizer = self._load_tokenizer(fallback, local_files_only=local_files_only)
            self.model = AutoModelForCausalLM.from_pretrained(
                fallback,
                torch_dtype=dtype,
                trust_remote_code=self.config.model.trust_remote_code,
                local_files_only=local_files_only,
            ).to(self.device)

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        # Left truncation preserves the answer-format instructions placed at the end.
        self.tokenizer.truncation_side = "left"
        self.model.eval()

        self.hidden_size = int(self.model.config.hidden_size)
        self.num_layers = int(self.model.config.num_hidden_layers)
        self.logger.info(
            "Model loaded: layers=%d hidden=%d vocab=%d",
            self.num_layers,
            self.hidden_size,
            int(self.model.config.vocab_size),
        )

    def _load_tokenizer(self, model_name: str, local_files_only: bool):
        last_exc = None
        for use_fast in (True, False):
            try:
                return AutoTokenizer.from_pretrained(
                    model_name,
                    use_fast=use_fast,
                    local_files_only=local_files_only,
                    trust_remote_code=self.config.model.trust_remote_code,
                    fix_mistral_regex=False,
                )
            except Exception as exc:
                last_exc = exc
        if last_exc is not None:
            raise last_exc
        raise RuntimeError(f"Failed to load tokenizer for {model_name}.")

    @staticmethod
    def _hf_cache_snapshot_dir(model_name: str) -> Path:
        hf_home = os.environ.get("HF_HOME")
        if hf_home:
            hub_dir = Path(hf_home) / "hub"
        else:
            hub_dir = Path.home() / ".cache" / "huggingface" / "hub"
        model_key = model_name.replace("/", "--")
        return hub_dir / f"models--{model_key}" / "snapshots"

    def _assert_local_snapshot_ready(self, model_name: str) -> None:
        snapshots_dir = self._hf_cache_snapshot_dir(model_name)
        if not snapshots_dir.exists():
            raise RuntimeError(
                f"Local snapshot missing for '{model_name}' at '{snapshots_dir}'. "
                "Download the model once with internet access or disable local_files_only."
            )

        snapshot_files = list(snapshots_dir.rglob("*"))
        file_entries = [path for path in snapshot_files if path.is_file()]
        if not file_entries:
            raise RuntimeError(
                f"Local snapshot exists but has no files for '{model_name}' at '{snapshots_dir}'."
            )

        config_ok = False
        weight_ok = False
        tokenizer_ok = False
        for path in file_entries:
            size = path.stat().st_size
            name = path.name
            if name == "config.json" and size > 0:
                config_ok = True
            if (name.endswith(".safetensors") or name.endswith(".bin")) and size > 0:
                weight_ok = True
            if name in {"tokenizer.json", "tokenizer_config.json"} and size > 0:
                tokenizer_ok = True

        if not (config_ok and weight_ok and tokenizer_ok):
            raise RuntimeError(
                f"Local snapshot for '{model_name}' is incomplete "
                f"(config_ok={config_ok}, weight_ok={weight_ok}, tokenizer_ok={tokenizer_ok})."
            )

    def _option_token_id(self, option_letter: str) -> int:
        key = option_letter.upper()
        if key in self._last_option_id_cache:
            return self._last_option_id_cache[key]
        token_ids = self.tokenizer.encode(f" {key}", add_special_tokens=False)
        if not token_ids:
            token_ids = self.tokenizer.encode(key, add_special_tokens=False)
        if not token_ids:
            token_id = int(self.tokenizer.eos_token_id)
        else:
            token_id = int(token_ids[-1])
        self._last_option_id_cache[key] = token_id
        return token_id

    @staticmethod
    def _parse_mc_prediction(generated_text: str, n_choices: int) -> tuple[Optional[int], str, int]:
        if not generated_text:
            return None, "", 0
        upper = str(generated_text).strip().upper()
        if not upper:
            return None, "", 0

        patterns = [
            r"^\s*\(?\s*([A-Z])\s*[\).:\-]?",
            r"\b([A-Z])\b",
        ]
        max_letter = chr(ord("A") + max(0, int(n_choices) - 1))
        for pattern in patterns:
            match = re.search(pattern, upper)
            if not match:
                continue
            letter = match.group(1)
            if "A" <= letter <= max_letter:
                return ord(letter) - ord("A"), letter, 1
        return None, "", 0

    def _stable_sample_seed(self, sample_key: str, step_index: int) -> int:
        payload = f"{int(self.config.seed)}::{str(sample_key)}::{int(step_index)}".encode("utf-8")
        digest = hashlib.sha256(payload).digest()
        return int.from_bytes(digest[:8], byteorder="little", signed=False) % (2**32)

    @staticmethod
    def _sample_token_id_numpy(
        logits_row: np.ndarray,
        temperature: float,
        top_p: float,
        rng: np.random.Generator,
    ) -> int:
        logits_row = np.asarray(logits_row, dtype=np.float64)
        if logits_row.size == 0:
            return 0
        if float(temperature) <= 0.0:
            return int(np.argmax(logits_row))

        scaled = logits_row / max(float(temperature), 1e-5)
        scaled = scaled - float(np.max(scaled))
        probs = np.exp(scaled)
        probs = np.nan_to_num(probs, nan=0.0, posinf=0.0, neginf=0.0)
        total = float(probs.sum())
        if total <= 0.0:
            return int(np.argmax(logits_row))
        probs = probs / total

        top_p = float(np.clip(top_p, 1e-6, 1.0))
        if top_p < 0.999999:
            sorted_idx = np.argsort(probs)[::-1]
            sorted_probs = probs[sorted_idx]
            cdf = np.cumsum(sorted_probs)
            keep = cdf <= top_p
            if keep.size:
                keep[0] = True
            sorted_probs = sorted_probs * keep.astype(np.float64)
            filt_total = float(sorted_probs.sum())
            if filt_total <= 0.0:
                return int(sorted_idx[0])
            sorted_probs = sorted_probs / filt_total
            chosen = int(rng.choice(sorted_idx.size, p=sorted_probs))
            return int(sorted_idx[chosen])

        return int(rng.choice(logits_row.size, p=probs))

    def _sample_token_ids(
        self,
        logits: "torch.Tensor",
        temperature: float,
        top_p: float,
        sample_keys: Optional[list[str]] = None,
        step_index: int = 0,
    ) -> "torch.Tensor":
        if torch is None:
            raise RuntimeError("Torch unavailable in non-dry run.")
        if logits.ndim != 2 or logits.shape[0] == 0:
            return torch.empty((0,), dtype=torch.long, device=logits.device)
        if sample_keys and len(sample_keys) == int(logits.shape[0]):
            logits_np = logits.detach().to(torch.float32).cpu().numpy().astype(np.float32)
            sampled_ids = []
            for row_idx, sample_key in enumerate(sample_keys):
                rng = np.random.default_rng(self._stable_sample_seed(str(sample_key), step_index=step_index))
                sampled_ids.append(
                    self._sample_token_id_numpy(
                        logits_row=logits_np[row_idx],
                        temperature=temperature,
                        top_p=top_p,
                        rng=rng,
                    )
                )
            return torch.tensor(sampled_ids, dtype=torch.long, device=logits.device)

        if float(temperature) <= 0.0:
            return torch.argmax(logits, dim=-1).to(torch.long)

        scaled = logits / max(float(temperature), 1e-5)
        top_p = float(np.clip(top_p, 1e-6, 1.0))
        if top_p < 0.999999:
            sorted_logits, sorted_idx = torch.sort(scaled, dim=-1, descending=True)
            sorted_probs = torch.softmax(sorted_logits, dim=-1)
            cdf = torch.cumsum(sorted_probs, dim=-1)
            remove_mask = cdf > top_p
            remove_mask[:, 0] = False
            sorted_logits = sorted_logits.masked_fill(remove_mask, float("-inf"))
            filtered = torch.full_like(scaled, float("-inf"))
            filtered.scatter_(1, sorted_idx, sorted_logits)
            scaled = filtered

        probs = torch.softmax(scaled, dim=-1)
        probs = torch.nan_to_num(probs, nan=0.0, posinf=0.0, neginf=0.0)
        row_sum = probs.sum(dim=-1, keepdim=True)
        invalid = row_sum.squeeze(-1) <= 0
        if bool(invalid.any()):
            fallback = torch.argmax(logits[invalid], dim=-1)
            sampled = torch.multinomial(
                (probs[~invalid] / row_sum[~invalid].clamp(min=1e-9)).clamp(min=0.0, max=1.0),
                num_samples=1,
            ).squeeze(1)
            out = torch.empty((logits.shape[0],), dtype=torch.long, device=logits.device)
            out[~invalid] = sampled
            out[invalid] = fallback.to(torch.long)
            return out
        probs = probs / row_sum.clamp(min=1e-9)
        return torch.multinomial(probs, num_samples=1).squeeze(1).to(torch.long)

    def _resolve_generation_budget(self, split_name: str) -> tuple[int, int]:
        by_split_max = self.config.model.max_new_tokens_by_split or {}
        by_split_min = self.config.model.min_new_tokens_by_split or {}
        target_max = int(by_split_max.get(split_name, self.config.model.max_new_tokens))
        target_max = max(1, target_max)
        target_min = int(by_split_min.get(split_name, 0))
        target_min = max(0, min(target_min, target_max))
        return target_min, target_max

    def _eos_token_ids(self) -> set[int]:
        eos_ids: set[int] = set()
        if self.tokenizer is not None and self.tokenizer.eos_token_id is not None:
            eos_ids.add(int(self.tokenizer.eos_token_id))
        if self.model is not None and getattr(self.model, "generation_config", None) is not None:
            cfg_eos = getattr(self.model.generation_config, "eos_token_id", None)
            if isinstance(cfg_eos, int):
                eos_ids.add(int(cfg_eos))
            elif isinstance(cfg_eos, (list, tuple)):
                eos_ids.update(int(x) for x in cfg_eos)
        return eos_ids

    @staticmethod
    def _slice_past_key_values(past_key_values, index_tensor):
        sliced = []
        for layer_cache in past_key_values:
            if isinstance(layer_cache, (tuple, list)):
                parts = []
                for value in layer_cache:
                    if torch.is_tensor(value):
                        parts.append(value.index_select(0, index_tensor))
                    else:
                        parts.append(value)
                sliced.append(tuple(parts))
            else:
                sliced.append(layer_cache.index_select(0, index_tensor))
        return tuple(sliced)

    @staticmethod
    def _normalize_past_key_values(past_key_values):
        return past_key_values

    def _predict_mc(
        self,
        last_logits,
        choices: list[str],
        answer_index: Optional[int],
    ) -> tuple[str, Optional[int], Optional[int], float, float, float, float]:
        if torch is None:
            raise RuntimeError("Torch unavailable in non-dry run.")
        option_letters = [chr(65 + i) for i in range(len(choices))]
        option_ids = [self._option_token_id(letter) for letter in option_letters]
        option_logits = last_logits[option_ids]
        option_probs = torch.softmax(option_logits, dim=0)
        pred_idx = int(torch.argmax(option_probs).item())
        confidence = float(option_probs[pred_idx].item())
        entropy = float(-(option_probs * torch.log(option_probs + 1e-12)).sum().item())
        if option_logits.numel() > 1:
            topk_logits = torch.topk(option_logits, k=min(2, option_logits.numel())).values
            logit_margin = float(topk_logits[0] - topk_logits[1])
        else:
            logit_margin = 0.0
        if option_logits.numel() >= 2:
            b_minus_a = float(option_logits[1] - option_logits[0])
        else:
            b_minus_a = float("nan")
        is_correct = None
        if answer_index is not None:
            is_correct = int(pred_idx == int(answer_index))
        return option_letters[pred_idx], pred_idx, is_correct, confidence, entropy, logit_margin, b_minus_a

    def _predict_open(self, last_logits) -> tuple[str, Optional[int], float, float, float]:
        if torch is None:
            raise RuntimeError("Torch unavailable in non-dry run.")
        probs = torch.softmax(last_logits, dim=0)
        top_values, top_indices = torch.topk(probs, k=min(64, probs.shape[0]))
        pred_idx = int(top_indices[0].item())
        confidence = float(top_values[0].item())
        entropy = float(-(top_values * torch.log(top_values + 1e-12)).sum().item())
        margin = float(top_values[0] - top_values[1]) if top_values.numel() > 1 else 0.0
        prediction_text = self.tokenizer.decode([pred_idx]).strip()
        return prediction_text, None, confidence, entropy, margin

    @staticmethod
    def _extract_last_token_hidden(hidden_states, attention_mask):
        last_indices = (attention_mask.sum(dim=1) - 1).clamp(min=0)
        batch_indices = torch.arange(attention_mask.shape[0], device=attention_mask.device)
        pooled_layers = []
        for layer_hidden in hidden_states:
            pooled = layer_hidden[batch_indices, last_indices]
            pooled_layers.append(pooled)
        return torch.stack(pooled_layers, dim=1)

    def _encode_prompt_batch(self, batch_samples: list[PromptSample]):
        prompts = [sample.prompt for sample in batch_samples]
        enc = self.tokenizer(
            prompts,
            return_tensors="pt",
            padding="longest",
            truncation=True,
            max_length=self.config.model.max_input_tokens,
        )
        enc = {key: value.to(self.device) for key, value in enc.items()}
        with torch.inference_mode():
            outputs = self.model(
                **enc,
                output_hidden_states=True,
                use_cache=True,
            )
        return enc, outputs

    def _run_generation_batch(
        self,
        batch_samples: list[PromptSample],
        enc,
        outputs,
        collect_final_hidden_steps: bool = False,
    ) -> dict[str, Any]:
        if torch is None:
            raise RuntimeError("Torch unavailable in non-dry run.")

        logits = outputs.logits
        prompt_hidden = self._extract_last_token_hidden(outputs.hidden_states, enc["attention_mask"])
        prompt_hidden_np = prompt_hidden.detach().cpu().numpy().astype(np.float32)
        past_key_values = self._normalize_past_key_values(outputs.past_key_values)

        batch_size = len(batch_samples)
        layers_plus_embed = self.num_layers + 1
        generated_hidden_sum = torch.zeros(
            (batch_size, layers_plus_embed, self.hidden_size),
            dtype=torch.float32,
            device=self.device,
        )
        generated_hidden_count = torch.zeros(batch_size, dtype=torch.int32, device=self.device)
        token_budgets = [self._resolve_generation_budget(sample.source_split) for sample in batch_samples]
        hallu_sampling_enabled = bool(self.config.model.hallucinatory_sampling)
        hallu_sampling_mask = torch.tensor(
            [str(sample.source_split) == "hallucinatory" for sample in batch_samples],
            dtype=torch.bool,
            device=self.device,
        )
        hallu_temp = float(self.config.model.hallucinatory_temperature)
        hallu_top_p = float(self.config.model.hallucinatory_top_p)

        eos_ids = self._eos_token_ids()
        eos_token_for_padding = int(next(iter(eos_ids))) if eos_ids else int(self.tokenizer.eos_token_id or 0)
        generated_token_ids: list[list[int]] = [[] for _ in range(batch_size)]
        generated_token_logprobs: list[list[float]] = [[] for _ in range(batch_size)]
        final_hidden_steps: Optional[list[list[np.ndarray]]] = None
        if collect_final_hidden_steps:
            final_hidden_steps = [[] for _ in range(batch_size)]

        if past_key_values is None:
            raise RuntimeError("Model did not return past_key_values with use_cache enabled.")

        budget_min = torch.tensor([x[0] for x in token_budgets], dtype=torch.int32, device=self.device)
        budget_max = torch.tensor([x[1] for x in token_budgets], dtype=torch.int32, device=self.device)
        max_steps = int(budget_max.max().item()) if budget_max.numel() else 0

        last_token_positions = (enc["attention_mask"].sum(dim=1) - 1).clamp(min=0)
        batch_indices = torch.arange(batch_size, dtype=torch.long, device=self.device)
        first_step_logits = logits[batch_indices, last_token_positions, :]
        next_token_ids = torch.argmax(first_step_logits, dim=-1).to(torch.long).unsqueeze(1)
        if hallu_sampling_enabled and bool(hallu_sampling_mask.any()):
            hallu_indices = torch.nonzero(hallu_sampling_mask, as_tuple=False).squeeze(1).tolist()
            sampled = self._sample_token_ids(
                first_step_logits[hallu_sampling_mask],
                temperature=hallu_temp,
                top_p=hallu_top_p,
                sample_keys=[str(batch_samples[idx].sample_id) for idx in hallu_indices],
                step_index=0,
            )
            next_token_ids[hallu_sampling_mask] = sampled.unsqueeze(1)
        current_step_logits = first_step_logits
        active_attention_mask = enc["attention_mask"]
        finished = torch.zeros(batch_size, dtype=torch.bool, device=self.device)
        gen_count = torch.zeros(batch_size, dtype=torch.int32, device=self.device)

        for step_idx in range(max_steps):
            active_by_budget = gen_count < budget_max
            active_mask = (~finished) & active_by_budget
            if not bool(active_mask.any()):
                break
            current_token_ids = next_token_ids.squeeze(1)
            active_indices = torch.nonzero(active_mask, as_tuple=False).squeeze(1)
            current_logprobs = torch.log_softmax(current_step_logits, dim=-1)
            for sample_idx in active_indices.tolist():
                generated_token_ids[sample_idx].append(int(current_token_ids[sample_idx].item()))
                generated_token_logprobs[sample_idx].append(
                    float(current_logprobs[sample_idx, current_token_ids[sample_idx]].item())
                )

            with torch.inference_mode():
                step_outputs = self.model(
                    input_ids=next_token_ids,
                    attention_mask=active_attention_mask,
                    past_key_values=past_key_values,
                    output_hidden_states=True,
                    use_cache=True,
                )

            past_key_values = self._normalize_past_key_values(step_outputs.past_key_values)
            active_attention_mask = torch.cat(
                [
                    active_attention_mask,
                    torch.ones(
                        (active_attention_mask.shape[0], 1),
                        dtype=active_attention_mask.dtype,
                        device=active_attention_mask.device,
                    ),
                ],
                dim=1,
            )

            step_hidden = torch.stack([layer[:, -1, :] for layer in step_outputs.hidden_states], dim=1).to(torch.float32)
            active_scale = active_mask[:, None, None].to(torch.float32)
            generated_hidden_sum.add_(step_hidden * active_scale)
            generated_hidden_count.add_(active_mask.to(torch.int32))

            if final_hidden_steps is not None:
                step_final_hidden = step_hidden[:, -1, :].detach().cpu().numpy().astype(np.float32)
                for sample_idx in active_indices.tolist():
                    final_hidden_steps[sample_idx].append(step_final_hidden[sample_idx].copy())

            gen_count = gen_count + active_mask.to(torch.int32)
            eos_mask = torch.zeros(batch_size, dtype=torch.bool, device=self.device)
            if eos_ids:
                for eos_id in eos_ids:
                    eos_mask = eos_mask | (current_token_ids == int(eos_id))
            reached_max = gen_count >= budget_max
            can_end = gen_count >= budget_min
            finished = finished | (active_mask & ((eos_mask & can_end) | reached_max))

            next_ids = torch.argmax(step_outputs.logits[:, -1, :], dim=-1).to(torch.long)
            if hallu_sampling_enabled and bool(hallu_sampling_mask.any()):
                sampling_mask = hallu_sampling_mask & (~finished) & (gen_count < budget_max)
                if bool(sampling_mask.any()):
                    sampling_indices = torch.nonzero(sampling_mask, as_tuple=False).squeeze(1).tolist()
                    sampled_next = self._sample_token_ids(
                        step_outputs.logits[sampling_mask, -1, :],
                        temperature=hallu_temp,
                        top_p=hallu_top_p,
                        sample_keys=[str(batch_samples[idx].sample_id) for idx in sampling_indices],
                        step_index=step_idx + 1,
                    )
                    next_ids[sampling_mask] = sampled_next
            current_step_logits = step_outputs.logits[:, -1, :]
            next_token_ids = next_ids.unsqueeze(1)
            next_active = (~finished) & (gen_count < budget_max)
            eos_fill = torch.full_like(next_token_ids, eos_token_for_padding)
            next_token_ids = torch.where(next_active.unsqueeze(1), next_token_ids, eos_fill)

        generated_hidden_sum_np = generated_hidden_sum.detach().cpu().numpy().astype(np.float32)
        generated_hidden_count_np = generated_hidden_count.detach().cpu().numpy().astype(np.int32)
        trace_arrays = []
        if final_hidden_steps is not None:
            for entries in final_hidden_steps:
                if entries:
                    trace_arrays.append(np.stack(entries, axis=0).astype(np.float32))
                else:
                    trace_arrays.append(np.zeros((0, self.hidden_size), dtype=np.float32))

        return {
            "logits": logits,
            "prompt_hidden_np": prompt_hidden_np,
            "generated_hidden_sum_np": generated_hidden_sum_np,
            "generated_hidden_count_np": generated_hidden_count_np,
            "generated_token_ids": generated_token_ids,
            "generated_token_logprobs": generated_token_logprobs,
            "final_hidden_traces": trace_arrays,
        }

    def forward_base_model(
        self,
        prompts: list[str],
        max_input_tokens: Optional[int] = None,
        output_hidden_states: bool = True,
    ):
        if self.dry_run:
            raise RuntimeError("forward_base_model is unavailable in dry-run mode.")
        if torch is None:
            raise RuntimeError("Torch unavailable in non-dry run.")
        max_len = int(max_input_tokens or self.config.model.max_input_tokens)
        enc = self.tokenizer(
            prompts,
            return_tensors="pt",
            padding="longest",
            truncation=True,
            max_length=max_len,
        )
        enc = {key: value.to(self.device) for key, value in enc.items()}
        with torch.inference_mode():
            outputs = self.model(
                **enc,
                output_hidden_states=output_hidden_states,
                use_cache=False,
            )
        return enc, outputs

    def _head_diff_direction_for_choices(
        self,
        positive_choice_letter: str = "B",
        negative_choice_letter: str = "A",
    ) -> tuple[torch.Tensor, float, int, int]:
        if self.dry_run:
            raise RuntimeError("_head_diff_direction_for_choices is unavailable in dry-run mode.")
        if torch is None:
            raise RuntimeError("Torch unavailable in non-dry run.")
        pos_id = int(self._option_token_id(positive_choice_letter))
        neg_id = int(self._option_token_id(negative_choice_letter))
        lm_head = self.model.lm_head
        diff = (lm_head.weight[pos_id] - lm_head.weight[neg_id]).detach().to(torch.float32)
        bias = 0.0
        if getattr(lm_head, "bias", None) is not None:
            bias = float((lm_head.bias[pos_id] - lm_head.bias[neg_id]).detach().item())
        return diff, bias, pos_id, neg_id

    def _decoder_layers(self):
        if self.dry_run:
            raise RuntimeError("_decoder_layers is unavailable in dry-run mode.")
        base_model = getattr(self.model, "model", None)
        if base_model is None or not hasattr(base_model, "layers"):
            raise RuntimeError("Unsupported model architecture: expected .model.layers on the loaded decoder.")
        return base_model.layers

    def _resolve_component_module(self, layer_index: int, site_name: str):
        layers = self._decoder_layers()
        layer = layers[int(layer_index)]
        site = str(site_name)
        if site == "resid_pre":
            return layer, "pre"
        if site == "attn_out":
            return layer.self_attn, "forward"
        if site == "attn_pre_o_proj":
            return layer.self_attn.o_proj, "pre"
        if site == "mlp_out":
            return layer.mlp, "forward"
        if site == "resid_post":
            return layer, "forward"
        raise ValueError(f"Unsupported component site: {site_name}")

    @staticmethod
    def _primary_tensor_from_output(output):
        if torch is None:
            raise RuntimeError("Torch unavailable in non-dry run.")
        if isinstance(output, torch.Tensor):
            return output
        if isinstance(output, (list, tuple)) and output:
            first = output[0]
            if isinstance(first, torch.Tensor):
                return first
        raise RuntimeError("Hook output did not expose a primary tensor.")

    @staticmethod
    def _replace_primary_tensor(output, new_tensor):
        if torch is None:
            raise RuntimeError("Torch unavailable in non-dry run.")
        if isinstance(output, torch.Tensor):
            return new_tensor
        if isinstance(output, tuple):
            return (new_tensor,) + tuple(output[1:])
        if isinstance(output, list):
            updated = list(output)
            updated[0] = new_tensor
            return updated
        raise RuntimeError("Unsupported hook output type for replacement.")

    def forward_with_component_cache(
        self,
        prompts: list[str],
        capture_sites: list[tuple[int, str]],
        max_input_tokens: Optional[int] = None,
    ) -> dict[str, Any]:
        if self.dry_run:
            raise RuntimeError("forward_with_component_cache is unavailable in dry-run mode.")
        if torch is None:
            raise RuntimeError("Torch unavailable in non-dry run.")
        if not prompts:
            return {"captures": {}, "readout_margin": np.zeros((0,), dtype=np.float32), "option_logits": np.zeros((0, 2), dtype=np.float32)}

        max_len = int(max_input_tokens or self.config.model.max_input_tokens)
        enc = self.tokenizer(
            prompts,
            return_tensors="pt",
            padding="longest",
            truncation=True,
            max_length=max_len,
        )
        enc = {key: value.to(self.device) for key, value in enc.items()}
        last_positions = (enc["attention_mask"].sum(dim=1) - 1).clamp(min=0)
        batch_indices = torch.arange(last_positions.shape[0], dtype=torch.long, device=last_positions.device)
        captures: dict[str, list[np.ndarray]] = {f"{int(layer_idx)}.{str(site)}": [] for layer_idx, site in capture_sites}
        hooks = []

        for layer_idx, site_name in capture_sites:
            module, hook_kind = self._resolve_component_module(int(layer_idx), str(site_name))
            capture_key = f"{int(layer_idx)}.{str(site_name)}"

            if hook_kind == "pre":
                def _pre_hook(_module, args, _capture_key=capture_key):
                    tensor = args[0]
                    snap = tensor[batch_indices, last_positions].detach().to(torch.float32).cpu().numpy().astype(np.float32)
                    captures[_capture_key].append(snap)
                    return None

                hooks.append(module.register_forward_pre_hook(_pre_hook))
            else:
                def _fwd_hook(_module, _args, output, _capture_key=capture_key):
                    tensor = self._primary_tensor_from_output(output)
                    snap = tensor[batch_indices, last_positions].detach().to(torch.float32).cpu().numpy().astype(np.float32)
                    captures[_capture_key].append(snap)
                    return None

                hooks.append(module.register_forward_hook(_fwd_hook))

        try:
            with torch.inference_mode():
                outputs = self.model(
                    **enc,
                    output_hidden_states=True,
                    use_cache=False,
                )
        finally:
            for hook in hooks:
                hook.remove()

        _, _, pos_id, neg_id = self._head_diff_direction_for_choices(
            positive_choice_letter="B",
            negative_choice_letter="A",
        )
        logits = outputs.logits.detach()
        option_logits = torch.stack(
            [
                logits[batch_indices, last_positions, neg_id],
                logits[batch_indices, last_positions, pos_id],
            ],
            dim=1,
        ).detach().cpu().numpy().astype(np.float32)
        readout_margin = (option_logits[:, 1] - option_logits[:, 0]).astype(np.float32)
        final_hidden = outputs.hidden_states[-1][batch_indices, last_positions].detach().to(torch.float32).cpu().numpy().astype(np.float32)

        capture_arrays: dict[str, np.ndarray] = {}
        for key, rows in captures.items():
            if not rows:
                capture_arrays[key] = np.zeros((len(prompts), self.hidden_size), dtype=np.float32)
            else:
                capture_arrays[key] = rows[-1]
        return {
            "captures": capture_arrays,
            "readout_margin": readout_margin,
            "option_logits": option_logits,
            "final_hidden": final_hidden,
        }

    def predict_mc_batch_with_activation_patch(
        self,
        prompts: list[str],
        layer_index: int,
        site_name: str,
        patch_tensors: np.ndarray,
        patch_mode: str = "replace",
        scales: Optional[np.ndarray | float] = None,
        positive_choice_letter: str = "B",
        negative_choice_letter: str = "A",
    ) -> dict[str, np.ndarray]:
        if self.dry_run:
            raise RuntimeError("predict_mc_batch_with_activation_patch is unavailable in dry-run mode.")
        if torch is None:
            raise RuntimeError("Torch unavailable in non-dry run.")
        if not prompts:
            return {
                "prediction_index": np.zeros((0,), dtype=np.int32),
                "margin_after": np.zeros((0,), dtype=np.float32),
                "readout_margin_after": np.zeros((0,), dtype=np.float32),
                "logit_negative": np.zeros((0,), dtype=np.float32),
                "logit_positive": np.zeros((0,), dtype=np.float32),
            }

        max_len = int(self.config.model.max_input_tokens)
        enc = self.tokenizer(
            prompts,
            return_tensors="pt",
            padding="longest",
            truncation=True,
            max_length=max_len,
        )
        enc = {key: value.to(self.device) for key, value in enc.items()}
        last_positions = (enc["attention_mask"].sum(dim=1) - 1).clamp(min=0)
        batch_indices = torch.arange(last_positions.shape[0], dtype=torch.long, device=last_positions.device)
        module, hook_kind = self._resolve_component_module(int(layer_index), str(site_name))
        patch_mat = torch.as_tensor(np.asarray(patch_tensors, dtype=np.float32), dtype=torch.float32, device=self.device)
        patch_mode = str(patch_mode).lower()

        if patch_mat.ndim != 2 or int(patch_mat.shape[0]) != len(prompts) or int(patch_mat.shape[1]) != int(self.hidden_size):
            raise ValueError(
                f"patch_tensors must have shape ({len(prompts)}, {self.hidden_size}), got {tuple(int(x) for x in patch_mat.shape)}"
            )

        if scales is None:
            scale_vec = torch.ones((len(prompts),), dtype=torch.float32, device=self.device)
        else:
            scales_np = np.asarray(scales, dtype=np.float32)
            if scales_np.ndim == 0:
                scales_np = np.full((len(prompts),), float(scales_np), dtype=np.float32)
            if scales_np.shape[0] != len(prompts):
                raise ValueError(f"scales must be scalar or length {len(prompts)}")
            scale_vec = torch.as_tensor(scales_np, dtype=torch.float32, device=self.device)

        def _apply_patch(target_tensor: "torch.Tensor") -> "torch.Tensor":
            updated = target_tensor.clone()
            original = updated[batch_indices, last_positions]
            scale_cast = scale_vec[:, None].to(dtype=original.dtype)
            patch_cast = patch_mat.to(dtype=original.dtype)
            if patch_mode == "replace":
                updated[batch_indices, last_positions] = ((1.0 - scale_cast) * original) + (scale_cast * patch_cast)
            elif patch_mode == "add":
                updated[batch_indices, last_positions] = original + (scale_cast * patch_cast)
            elif patch_mode == "subtract":
                updated[batch_indices, last_positions] = original - (scale_cast * patch_cast)
            elif patch_mode == "zero":
                updated[batch_indices, last_positions] = torch.zeros_like(original)
            else:
                raise ValueError(f"Unsupported patch_mode: {patch_mode}")
            return updated

        if hook_kind == "pre":
            def _pre_hook(_module, args):
                hidden_states = _apply_patch(args[0])
                return (hidden_states,) + tuple(args[1:])

            hook = module.register_forward_pre_hook(_pre_hook)
        else:
            def _fwd_hook(_module, _args, output):
                tensor = self._primary_tensor_from_output(output)
                patched = _apply_patch(tensor)
                return self._replace_primary_tensor(output, patched)

            hook = module.register_forward_hook(_fwd_hook)

        try:
            with torch.inference_mode():
                outputs = self.model(
                    **enc,
                    output_hidden_states=True,
                    use_cache=False,
                )
        finally:
            hook.remove()

        diff, bias_diff, pos_id, neg_id = self._head_diff_direction_for_choices(
            positive_choice_letter=positive_choice_letter,
            negative_choice_letter=negative_choice_letter,
        )
        logits = outputs.logits.detach()
        logit_neg = logits[batch_indices, last_positions, neg_id].detach().cpu().numpy().astype(np.float32)
        logit_pos = logits[batch_indices, last_positions, pos_id].detach().cpu().numpy().astype(np.float32)
        margin_after = (logit_pos - logit_neg).astype(np.float32)
        pred_idx = (logit_pos > logit_neg).astype(np.int32)
        final_hidden = outputs.hidden_states[-1][batch_indices, last_positions].detach().to(torch.float32)
        readout_margin = (torch.matmul(final_hidden, diff.to(final_hidden.device)) + float(bias_diff)).detach().cpu().numpy().astype(np.float32)
        return {
            "prediction_index": pred_idx,
            "margin_after": margin_after,
            "readout_margin_after": readout_margin,
            "logit_negative": logit_neg,
            "logit_positive": logit_pos,
        }

    def predict_mc_with_activation_patch(
        self,
        prompt: str,
        layer_index: int,
        site_name: str,
        patch_tensor: np.ndarray,
        patch_mode: str = "replace",
        scale: float = 1.0,
        positive_choice_letter: str = "B",
        negative_choice_letter: str = "A",
    ) -> dict[str, Any]:
        if self.dry_run:
            raise RuntimeError("predict_mc_with_activation_patch is unavailable in dry-run mode.")
        if torch is None:
            raise RuntimeError("Torch unavailable in non-dry run.")

        max_len = int(self.config.model.max_input_tokens)
        enc = self.tokenizer(
            [prompt],
            return_tensors="pt",
            padding="longest",
            truncation=True,
            max_length=max_len,
        )
        enc = {key: value.to(self.device) for key, value in enc.items()}
        last_pos = int((enc["attention_mask"][0].sum() - 1).clamp(min=0).item())
        module, hook_kind = self._resolve_component_module(int(layer_index), str(site_name))
        patch_vec = torch.as_tensor(np.asarray(patch_tensor, dtype=np.float32), dtype=torch.float32, device=self.device)
        patch_mode = str(patch_mode).lower()
        scale = float(scale)

        if patch_vec.ndim != 1 or int(patch_vec.shape[0]) != int(self.hidden_size):
            raise ValueError(
                f"patch_tensor must have shape ({self.hidden_size},), got {tuple(int(x) for x in patch_vec.shape)}"
            )

        def _apply_patch(target_tensor: "torch.Tensor") -> "torch.Tensor":
            updated = target_tensor.clone()
            original = updated[0, last_pos, :]
            patch_cast = patch_vec.to(dtype=original.dtype)
            scale_cast = torch.tensor(float(scale), dtype=original.dtype, device=original.device)
            if patch_mode == "replace":
                updated[0, last_pos, :] = ((1.0 - scale_cast) * original) + (scale_cast * patch_cast)
            elif patch_mode == "add":
                updated[0, last_pos, :] = original + (scale_cast * patch_cast)
            elif patch_mode == "subtract":
                updated[0, last_pos, :] = original - (scale_cast * patch_cast)
            elif patch_mode == "zero":
                updated[0, last_pos, :] = torch.zeros_like(original)
            else:
                raise ValueError(f"Unsupported patch_mode: {patch_mode}")
            return updated

        if hook_kind == "pre":
            def _pre_hook(_module, args):
                hidden_states = _apply_patch(args[0])
                return (hidden_states,) + tuple(args[1:])

            hook = module.register_forward_pre_hook(_pre_hook)
        else:
            def _fwd_hook(_module, _args, output):
                tensor = self._primary_tensor_from_output(output)
                patched = _apply_patch(tensor)
                return self._replace_primary_tensor(output, patched)

            hook = module.register_forward_hook(_fwd_hook)

        try:
            with torch.inference_mode():
                outputs = self.model(
                    **enc,
                    output_hidden_states=True,
                    use_cache=False,
                )
        finally:
            hook.remove()

        diff, bias_diff, pos_id, neg_id = self._head_diff_direction_for_choices(
            positive_choice_letter=positive_choice_letter,
            negative_choice_letter=negative_choice_letter,
        )
        logits = outputs.logits.detach()
        logit_neg = float(logits[0, last_pos, neg_id].item())
        logit_pos = float(logits[0, last_pos, pos_id].item())
        margin_after = float(logit_pos - logit_neg)
        pred_idx = int(1 if logit_pos > logit_neg else 0)
        final_hidden = outputs.hidden_states[-1][0, last_pos].detach().to(torch.float32)
        readout_margin = float(torch.dot(final_hidden, diff.to(final_hidden.device)).item() + bias_diff)
        return {
            "prediction_index": pred_idx,
            "margin_after": margin_after,
            "readout_margin_after": readout_margin,
            "logit_negative": logit_neg,
            "logit_positive": logit_pos,
            "layer_index": int(layer_index),
            "site_name": str(site_name),
            "patch_mode": patch_mode,
            "scale": scale,
        }

    def predict_halubench_with_activation_patch(
        self,
        prompt: str,
        layer_index: int,
        site_name: str,
        patch_tensor: np.ndarray,
        patch_mode: str = "replace",
        scale: float = 1.0,
    ) -> dict[str, Any]:
        return self.predict_mc_with_activation_patch(
            prompt=prompt,
            layer_index=layer_index,
            site_name=site_name,
            patch_tensor=patch_tensor,
            patch_mode=patch_mode,
            scale=scale,
            positive_choice_letter="B",
            negative_choice_letter="A",
        )

    def _attention_head_layout(self, layer_index: int) -> tuple[Any, int, int]:
        if self.dry_run:
            raise RuntimeError("_attention_head_layout is unavailable in dry-run mode.")
        layers = self._decoder_layers()
        layer = layers[int(layer_index)]
        attn = layer.self_attn
        num_heads = int(getattr(attn, "num_heads", getattr(self.model.config, "num_attention_heads", 0)))
        head_dim = int(getattr(attn, "head_dim", 0))
        if num_heads <= 0:
            raise RuntimeError(f"Unable to determine attention head count for layer {layer_index}.")
        if head_dim <= 0:
            head_dim = int(self.hidden_size // max(1, num_heads))
        return attn, num_heads, head_dim

    def predict_mc_batch_with_attention_head_ablation(
        self,
        prompts: list[str],
        layer_index: int,
        head_index: int,
        scale: float = 1.0,
        mode: str = "zero",
        positive_choice_letter: str = "B",
        negative_choice_letter: str = "A",
    ) -> dict[str, np.ndarray]:
        if self.dry_run:
            raise RuntimeError("predict_mc_batch_with_attention_head_ablation is unavailable in dry-run mode.")
        if torch is None:
            raise RuntimeError("Torch unavailable in non-dry run.")
        if not prompts:
            return {
                "prediction_index": np.zeros((0,), dtype=np.int32),
                "margin_after": np.zeros((0,), dtype=np.float32),
                "readout_margin_after": np.zeros((0,), dtype=np.float32),
                "logit_negative": np.zeros((0,), dtype=np.float32),
                "logit_positive": np.zeros((0,), dtype=np.float32),
            }

        attn_module, num_heads, head_dim = self._attention_head_layout(int(layer_index))
        if int(head_index) < 0 or int(head_index) >= int(num_heads):
            raise ValueError(f"head_index must be in [0, {num_heads}), got {head_index}")
        start = int(head_index) * int(head_dim)
        end = start + int(head_dim)
        o_proj = attn_module.o_proj

        max_len = int(self.config.model.max_input_tokens)
        enc = self.tokenizer(
            prompts,
            return_tensors="pt",
            padding="longest",
            truncation=True,
            max_length=max_len,
        )
        enc = {key: value.to(self.device) for key, value in enc.items()}
        last_positions = (enc["attention_mask"].sum(dim=1) - 1).clamp(min=0)
        batch_indices = torch.arange(last_positions.shape[0], dtype=torch.long, device=last_positions.device)
        scale = float(scale)
        mode = str(mode).lower()

        def _pre_hook(_module, args):
            hidden = args[0].clone()
            original = hidden[batch_indices, last_positions, start:end]
            if mode == "zero":
                hidden[batch_indices, last_positions, start:end] = (1.0 - scale) * original
            elif mode == "scale":
                hidden[batch_indices, last_positions, start:end] = float(scale) * original
            else:
                raise ValueError(f"Unsupported attention head ablation mode: {mode}")
            return (hidden,) + tuple(args[1:])

        hook = o_proj.register_forward_pre_hook(_pre_hook)
        try:
            with torch.inference_mode():
                outputs = self.model(
                    **enc,
                    output_hidden_states=True,
                    use_cache=False,
                )
        finally:
            hook.remove()

        diff, bias_diff, pos_id, neg_id = self._head_diff_direction_for_choices(
            positive_choice_letter=positive_choice_letter,
            negative_choice_letter=negative_choice_letter,
        )
        logits = outputs.logits.detach()
        logit_neg = logits[batch_indices, last_positions, neg_id].detach().cpu().numpy().astype(np.float32)
        logit_pos = logits[batch_indices, last_positions, pos_id].detach().cpu().numpy().astype(np.float32)
        margin_after = (logit_pos - logit_neg).astype(np.float32)
        pred_idx = (logit_pos > logit_neg).astype(np.int32)
        final_hidden = outputs.hidden_states[-1][batch_indices, last_positions].detach().to(torch.float32)
        readout_margin = (torch.matmul(final_hidden, diff.to(final_hidden.device)) + float(bias_diff)).detach().cpu().numpy().astype(np.float32)
        return {
            "prediction_index": pred_idx,
            "margin_after": margin_after,
            "readout_margin_after": readout_margin,
            "logit_negative": logit_neg,
            "logit_positive": logit_pos,
        }

    def predict_halubench_with_attention_head_ablation(
        self,
        prompt: str,
        layer_index: int,
        head_index: int,
        scale: float = 1.0,
        mode: str = "zero",
    ) -> dict[str, Any]:
        batch = self.predict_mc_batch_with_attention_head_ablation(
            prompts=[prompt],
            layer_index=int(layer_index),
            head_index=int(head_index),
            scale=float(scale),
            mode=str(mode),
            positive_choice_letter="B",
            negative_choice_letter="A",
        )
        return {
            "prediction_index": int(batch["prediction_index"][0]),
            "margin_after": float(batch["margin_after"][0]),
            "readout_margin_after": float(batch["readout_margin_after"][0]),
            "logit_negative": float(batch["logit_negative"][0]),
            "logit_positive": float(batch["logit_positive"][0]),
            "layer_index": int(layer_index),
            "head_index": int(head_index),
            "mode": str(mode),
            "scale": float(scale),
        }

    def forward_with_attention_head_cache(
        self,
        prompts: list[str],
        layer_indices: list[int],
        max_input_tokens: Optional[int] = None,
    ) -> dict[str, Any]:
        if self.dry_run:
            raise RuntimeError("forward_with_attention_head_cache is unavailable in dry-run mode.")
        if torch is None:
            raise RuntimeError("Torch unavailable in non-dry run.")
        if not prompts:
            return {
                "head_outputs": {},
                "readout_margin": np.zeros((0,), dtype=np.float32),
                "option_logits": np.zeros((0, 2), dtype=np.float32),
            }

        unique_layers = sorted({int(layer_idx) for layer_idx in layer_indices})
        if not unique_layers:
            return {
                "head_outputs": {},
                "readout_margin": np.zeros((len(prompts),), dtype=np.float32),
                "option_logits": np.zeros((len(prompts), 2), dtype=np.float32),
            }

        max_len = int(max_input_tokens or self.config.model.max_input_tokens)
        enc = self.tokenizer(
            prompts,
            return_tensors="pt",
            padding="longest",
            truncation=True,
            max_length=max_len,
        )
        enc = {key: value.to(self.device) for key, value in enc.items()}
        last_positions = (enc["attention_mask"].sum(dim=1) - 1).clamp(min=0)
        batch_indices = torch.arange(last_positions.shape[0], dtype=torch.long, device=last_positions.device)
        captures: dict[int, list[np.ndarray]] = {int(layer_idx): [] for layer_idx in unique_layers}
        hooks = []

        for layer_idx in unique_layers:
            attn_module, num_heads, head_dim = self._attention_head_layout(int(layer_idx))
            o_proj = attn_module.o_proj

            def _make_pre_hook(_layer_idx=int(layer_idx), _num_heads=int(num_heads), _head_dim=int(head_dim)):
                def _pre_hook(_module, args):
                    hidden = args[0]
                    selected = hidden[batch_indices, last_positions]
                    reshaped = selected.reshape(selected.shape[0], _num_heads, _head_dim)
                    captures[_layer_idx].append(
                        reshaped.detach().to(torch.float32).cpu().numpy().astype(np.float32)
                    )
                    return None
                return _pre_hook

            hooks.append(o_proj.register_forward_pre_hook(_make_pre_hook()))

        try:
            with torch.inference_mode():
                outputs = self.model(
                    **enc,
                    output_hidden_states=True,
                    use_cache=False,
                )
        finally:
            for hook in hooks:
                hook.remove()

        diff, bias_diff, pos_id, neg_id = self._head_diff_direction_for_choices(
            positive_choice_letter="B",
            negative_choice_letter="A",
        )
        logits = outputs.logits.detach()
        option_logits = torch.stack(
            [
                logits[batch_indices, last_positions, neg_id],
                logits[batch_indices, last_positions, pos_id],
            ],
            dim=1,
        ).detach().cpu().numpy().astype(np.float32)
        readout_margin = (option_logits[:, 1] - option_logits[:, 0]).astype(np.float32)
        head_outputs = {}
        for layer_idx in unique_layers:
            if captures[layer_idx]:
                head_outputs[int(layer_idx)] = captures[layer_idx][-1]
            else:
                _, num_heads, head_dim = self._attention_head_layout(int(layer_idx))
                head_outputs[int(layer_idx)] = np.zeros((len(prompts), int(num_heads), int(head_dim)), dtype=np.float32)
        return {
            "head_outputs": head_outputs,
            "readout_margin": readout_margin,
            "option_logits": option_logits,
            "token_count": enc["input_ids"].shape[1],
        }

    def forward_mc_logits_with_attention_subspace_correction(
        self,
        prompts: list[str],
        correction_specs: list[dict[str, Any]],
        positive_choice_letter: str = "B",
        negative_choice_letter: str = "A",
        output_hidden_states: bool = False,
    ) -> dict[str, Any]:
        if self.dry_run:
            raise RuntimeError("forward_mc_logits_with_attention_subspace_correction is unavailable in dry-run mode.")
        if torch is None:
            raise RuntimeError("Torch unavailable in non-dry run.")
        if not prompts:
            empty_float = torch.zeros((0,), dtype=torch.float32)
            empty_logits = torch.zeros((0, 2), dtype=torch.float32)
            return {
                "prediction_index": torch.zeros((0,), dtype=torch.int64),
                "margin_after": empty_float,
                "option_logits": empty_logits,
                "option_probs": empty_logits,
                "entropy": empty_float,
                "readout_margin_after": empty_float,
            }

        max_len = int(self.config.model.max_input_tokens)
        enc = self.tokenizer(
            prompts,
            return_tensors="pt",
            padding="longest",
            truncation=True,
            max_length=max_len,
        )
        enc = {key: value.to(self.device) for key, value in enc.items()}
        last_positions = (enc["attention_mask"].sum(dim=1) - 1).clamp(min=0)
        batch_indices = torch.arange(last_positions.shape[0], dtype=torch.long, device=last_positions.device)
        hooks = []

        def _coerce_basis(value):
            if isinstance(value, torch.Tensor):
                return value.to(device=self.device)
            return torch.as_tensor(np.asarray(value, dtype=np.float32), dtype=torch.float32, device=self.device)

        for spec in correction_specs:
            layer_index = int(spec["layer_index"])
            basis = _coerce_basis(spec["basis"])
            if basis.ndim != 2:
                raise ValueError("attn subspace basis must have shape [dim, rank].")
            alpha = spec.get("alpha", 1.0)
            if isinstance(alpha, torch.Tensor):
                alpha_t = alpha.to(device=self.device)
            else:
                alpha_t = torch.tensor(float(alpha), dtype=torch.float32, device=self.device)
            head_indices = spec.get("head_indices")
            attn_module, num_heads, head_dim = self._attention_head_layout(layer_index)
            o_proj = attn_module.o_proj
            if head_indices is None:
                index_tensor = None
                expected_dim = int(self.hidden_size)
            else:
                flat_indices: list[int] = []
                for head_idx in list(head_indices):
                    head_idx = int(head_idx)
                    if head_idx < 0 or head_idx >= int(num_heads):
                        raise ValueError(f"head_index must be in [0, {num_heads}), got {head_idx}")
                    start = int(head_idx) * int(head_dim)
                    end = start + int(head_dim)
                    flat_indices.extend(range(start, end))
                index_tensor = torch.as_tensor(flat_indices, dtype=torch.long, device=self.device)
                expected_dim = int(index_tensor.numel())
            if int(basis.shape[0]) != expected_dim:
                raise ValueError(f"attn subspace basis first dimension must be {expected_dim}, got {int(basis.shape[0])}")

            def _subspace_pre_hook(_module, args, _basis=basis, _alpha=alpha_t, _index_tensor=index_tensor):
                hidden = args[0].clone()
                target = hidden[batch_indices, last_positions]
                if _index_tensor is None:
                    selected = target
                else:
                    selected = target.index_select(1, _index_tensor)
                basis_cast = _basis.to(dtype=selected.dtype)
                alpha_cast = _alpha.to(dtype=selected.dtype)
                if alpha_cast.ndim == 0:
                    alpha_cast = alpha_cast.view(1)
                proj = torch.matmul(torch.matmul(selected, basis_cast), basis_cast.transpose(0, 1))
                if int(alpha_cast.numel()) == 1:
                    corrected = selected - (alpha_cast.reshape(1, 1) * proj)
                elif int(alpha_cast.shape[0]) == int(selected.shape[0]):
                    corrected = selected - (alpha_cast.reshape(-1, 1) * proj)
                else:
                    raise ValueError("alpha must be scalar or batch-aligned.")
                patched_target = target.clone()
                if _index_tensor is None:
                    patched_target = corrected
                else:
                    patched_target[:, _index_tensor] = corrected
                hidden[batch_indices, last_positions] = patched_target
                return (hidden,) + tuple(args[1:])

            hooks.append(o_proj.register_forward_pre_hook(_subspace_pre_hook))

        try:
            outputs = self.model(
                **enc,
                output_hidden_states=bool(output_hidden_states),
                use_cache=False,
            )
        finally:
            for hook in hooks:
                hook.remove()

        diff, bias_diff, pos_id, neg_id = self._head_diff_direction_for_choices(
            positive_choice_letter=positive_choice_letter,
            negative_choice_letter=negative_choice_letter,
        )
        logits = outputs.logits
        logit_neg = logits[batch_indices, last_positions, neg_id]
        logit_pos = logits[batch_indices, last_positions, pos_id]
        option_logits = torch.stack([logit_neg, logit_pos], dim=1)
        option_probs = torch.softmax(option_logits, dim=1)
        entropy = -(option_probs * option_probs.clamp_min(1e-8).log()).sum(dim=1)
        margin_after = logit_pos - logit_neg
        result = {
            "prediction_index": (logit_pos > logit_neg).to(torch.int64),
            "margin_after": margin_after,
            "option_logits": option_logits,
            "option_probs": option_probs,
            "entropy": entropy,
        }
        if bool(output_hidden_states):
            final_hidden = outputs.hidden_states[-1][batch_indices, last_positions].to(torch.float32)
            result["readout_margin_after"] = torch.matmul(final_hidden, diff.to(final_hidden.device)) + float(bias_diff)
        else:
            result["readout_margin_after"] = margin_after.to(torch.float32)
        return result

    def predict_mc_batch_with_attention_subspace_correction(
        self,
        prompts: list[str],
        correction_specs: list[dict[str, Any]],
        positive_choice_letter: str = "B",
        negative_choice_letter: str = "A",
    ) -> dict[str, np.ndarray]:
        outputs = self.forward_mc_logits_with_attention_subspace_correction(
            prompts=prompts,
            correction_specs=correction_specs,
            positive_choice_letter=positive_choice_letter,
            negative_choice_letter=negative_choice_letter,
            output_hidden_states=True,
        )
        return {
            "prediction_index": outputs["prediction_index"].detach().cpu().numpy().astype(np.int32),
            "margin_after": outputs["margin_after"].detach().to(torch.float32).cpu().numpy().astype(np.float32),
            "readout_margin_after": outputs["readout_margin_after"].detach().to(torch.float32).cpu().numpy().astype(np.float32),
            "logit_negative": outputs["option_logits"][:, 0].detach().to(torch.float32).cpu().numpy().astype(np.float32),
            "logit_positive": outputs["option_logits"][:, 1].detach().to(torch.float32).cpu().numpy().astype(np.float32),
            "entropy_after": outputs["entropy"].detach().to(torch.float32).cpu().numpy().astype(np.float32),
        }
    def forward_mc_logits_with_residual_addition(
        self,
        prompts: list[str],
        addition_specs: list[dict[str, Any]],
        positive_choice_letter: str = "B",
        negative_choice_letter: str = "A",
        output_hidden_states: bool = False,
    ) -> dict[str, Any]:
        if self.dry_run:
            raise RuntimeError("forward_mc_logits_with_residual_addition is unavailable in dry-run mode.")
        if torch is None:
            raise RuntimeError("Torch unavailable in non-dry run.")
        if not prompts:
            empty_float = torch.zeros((0,), dtype=torch.float32)
            empty_logits = torch.zeros((0, 2), dtype=torch.float32)
            return {
                "prediction_index": torch.zeros((0,), dtype=torch.int64),
                "margin_after": empty_float,
                "option_logits": empty_logits,
                "option_probs": empty_logits,
                "entropy": empty_float,
                "readout_margin_after": empty_float,
            }

        max_len = int(self.config.model.max_input_tokens)
        enc = self.tokenizer(
            prompts,
            return_tensors="pt",
            padding="longest",
            truncation=True,
            max_length=max_len,
        )
        enc = {key: value.to(self.device) for key, value in enc.items()}
        last_positions = (enc["attention_mask"].sum(dim=1) - 1).clamp(min=0)
        batch_indices = torch.arange(last_positions.shape[0], dtype=torch.long, device=last_positions.device)
        hooks = []

        def _coerce_additions(value):
            if isinstance(value, torch.Tensor):
                return value.to(device=self.device)
            return torch.as_tensor(np.asarray(value, dtype=np.float32), dtype=torch.float32, device=self.device)

        for spec in addition_specs:
            layer_index = int(spec["layer_index"])
            site_name = str(spec.get("site_name", "resid_pre"))
            additions = _coerce_additions(spec["additions"])
            if additions.ndim != 2 or int(additions.shape[0]) != len(prompts) or int(additions.shape[1]) != int(self.hidden_size):
                raise ValueError(f"additions must have shape ({len(prompts)}, {self.hidden_size}), got {tuple(int(x) for x in additions.shape)}")
            module, hook_kind = self._resolve_component_module(layer_index, site_name)

            def _apply_addition(target_tensor, _additions=additions):
                updated = target_tensor.clone()
                original = updated[batch_indices, last_positions]
                patch_cast = _additions.to(dtype=original.dtype)
                updated[batch_indices, last_positions] = original + patch_cast
                return updated

            if hook_kind == "pre":
                def _pre_hook(_module, args, _apply_addition=_apply_addition):
                    hidden_states = _apply_addition(args[0])
                    return (hidden_states,) + tuple(args[1:])
                hooks.append(module.register_forward_pre_hook(_pre_hook))
            else:
                def _fwd_hook(_module, _args, output, _apply_addition=_apply_addition):
                    tensor = self._primary_tensor_from_output(output)
                    patched = _apply_addition(tensor)
                    return self._replace_primary_tensor(output, patched)
                hooks.append(module.register_forward_hook(_fwd_hook))

        try:
            outputs = self.model(
                **enc,
                output_hidden_states=bool(output_hidden_states),
                use_cache=False,
            )
        finally:
            for hook in hooks:
                hook.remove()

        diff, bias_diff, pos_id, neg_id = self._head_diff_direction_for_choices(
            positive_choice_letter=positive_choice_letter,
            negative_choice_letter=negative_choice_letter,
        )
        logits = outputs.logits
        logit_neg = logits[batch_indices, last_positions, neg_id]
        logit_pos = logits[batch_indices, last_positions, pos_id]
        option_logits = torch.stack([logit_neg, logit_pos], dim=1)
        option_probs = torch.softmax(option_logits, dim=1)
        entropy = -(option_probs * option_probs.clamp_min(1e-8).log()).sum(dim=1)
        margin_after = logit_pos - logit_neg
        result = {
            "prediction_index": (logit_pos > logit_neg).to(torch.int64),
            "margin_after": margin_after,
            "option_logits": option_logits,
            "option_probs": option_probs,
            "entropy": entropy,
        }
        if bool(output_hidden_states):
            final_hidden = outputs.hidden_states[-1][batch_indices, last_positions].to(torch.float32)
            result["readout_margin_after"] = torch.matmul(final_hidden, diff.to(final_hidden.device)) + float(bias_diff)
        else:
            result["readout_margin_after"] = margin_after.to(torch.float32)
        return result

    def predict_mc_batch_with_residual_addition(
        self,
        prompts: list[str],
        addition_specs: list[dict[str, Any]],
        positive_choice_letter: str = "B",
        negative_choice_letter: str = "A",
    ) -> dict[str, np.ndarray]:
        outputs = self.forward_mc_logits_with_residual_addition(
            prompts=prompts,
            addition_specs=addition_specs,
            positive_choice_letter=positive_choice_letter,
            negative_choice_letter=negative_choice_letter,
            output_hidden_states=True,
        )
        return {
            "prediction_index": outputs["prediction_index"].detach().cpu().numpy().astype(np.int32),
            "margin_after": outputs["margin_after"].detach().to(torch.float32).cpu().numpy().astype(np.float32),
            "readout_margin_after": outputs["readout_margin_after"].detach().to(torch.float32).cpu().numpy().astype(np.float32),
            "logit_negative": outputs["option_logits"][:, 0].detach().to(torch.float32).cpu().numpy().astype(np.float32),
            "logit_positive": outputs["option_logits"][:, 1].detach().to(torch.float32).cpu().numpy().astype(np.float32),
            "entropy_after": outputs["entropy"].detach().to(torch.float32).cpu().numpy().astype(np.float32),
        }

    def forward_with_mlp_internal_cache(
        self,
        prompts: list[str],
        layer_index: int,
        max_input_tokens: Optional[int] = None,
    ) -> dict[str, np.ndarray]:
        if self.dry_run:
            raise RuntimeError("forward_with_mlp_internal_cache is unavailable in dry-run mode.")
        if torch is None:
            raise RuntimeError("Torch unavailable in non-dry run.")
        if not prompts:
            return {
                "gate_proj": np.zeros((0, 0), dtype=np.float32),
                "up_proj": np.zeros((0, 0), dtype=np.float32),
                "down_proj_input": np.zeros((0, 0), dtype=np.float32),
                "mlp_out": np.zeros((0, self.hidden_size), dtype=np.float32),
                "readout_margin": np.zeros((0,), dtype=np.float32),
                "option_logits": np.zeros((0, 2), dtype=np.float32),
            }

        layers = self._decoder_layers()
        layer = layers[int(layer_index)]
        mlp = layer.mlp
        max_len = int(max_input_tokens or self.config.model.max_input_tokens)
        enc = self.tokenizer(
            prompts,
            return_tensors="pt",
            padding="longest",
            truncation=True,
            max_length=max_len,
        )
        enc = {key: value.to(self.device) for key, value in enc.items()}
        last_positions = (enc["attention_mask"].sum(dim=1) - 1).clamp(min=0)
        batch_indices = torch.arange(last_positions.shape[0], dtype=torch.long, device=last_positions.device)
        captures: dict[str, list[np.ndarray]] = {"gate_proj": [], "up_proj": [], "down_proj_input": [], "mlp_out": []}
        hooks = []

        def _snap(tensor, key):
            snap = tensor[batch_indices, last_positions].detach().to(torch.float32).cpu().numpy().astype(np.float32)
            captures[key].append(snap)

        hooks.append(mlp.gate_proj.register_forward_hook(lambda _m, _a, out: (_snap(out, "gate_proj"), None)[1]))
        hooks.append(mlp.up_proj.register_forward_hook(lambda _m, _a, out: (_snap(out, "up_proj"), None)[1]))

        def _down_pre_hook(_module, args):
            _snap(args[0], "down_proj_input")
            return None
        hooks.append(mlp.down_proj.register_forward_pre_hook(_down_pre_hook))
        hooks.append(mlp.register_forward_hook(lambda _m, _a, out: (_snap(self._primary_tensor_from_output(out), "mlp_out"), None)[1]))

        try:
            with torch.inference_mode():
                outputs = self.model(
                    **enc,
                    output_hidden_states=True,
                    use_cache=False,
                )
        finally:
            for hook in hooks:
                hook.remove()

        _, _, pos_id, neg_id = self._head_diff_direction_for_choices(
            positive_choice_letter="B",
            negative_choice_letter="A",
        )
        logits = outputs.logits.detach()
        option_logits = torch.stack(
            [
                logits[batch_indices, last_positions, neg_id],
                logits[batch_indices, last_positions, pos_id],
            ],
            dim=1,
        ).detach().cpu().numpy().astype(np.float32)
        readout_margin = (option_logits[:, 1] - option_logits[:, 0]).astype(np.float32)
        result = {
            "readout_margin": readout_margin,
            "option_logits": option_logits,
        }
        for key, rows in captures.items():
            result[key] = rows[-1] if rows else np.zeros((len(prompts), 0 if key != 'mlp_out' else self.hidden_size), dtype=np.float32)
        return result

    def predict_mc_batch_with_multi_patch(
        self,
        prompts: list[str],
        patch_specs: list[dict[str, Any]],
        positive_choice_letter: str = "B",
        negative_choice_letter: str = "A",
    ) -> dict[str, np.ndarray]:
        if self.dry_run:
            raise RuntimeError("predict_mc_batch_with_multi_patch is unavailable in dry-run mode.")
        if torch is None:
            raise RuntimeError("Torch unavailable in non-dry run.")
        if not prompts:
            return {
                "prediction_index": np.zeros((0,), dtype=np.int32),
                "margin_after": np.zeros((0,), dtype=np.float32),
                "readout_margin_after": np.zeros((0,), dtype=np.float32),
                "logit_negative": np.zeros((0,), dtype=np.float32),
                "logit_positive": np.zeros((0,), dtype=np.float32),
            }

        max_len = int(self.config.model.max_input_tokens)
        enc = self.tokenizer(
            prompts,
            return_tensors="pt",
            padding="longest",
            truncation=True,
            max_length=max_len,
        )
        enc = {key: value.to(self.device) for key, value in enc.items()}
        last_positions = (enc["attention_mask"].sum(dim=1) - 1).clamp(min=0)
        batch_indices = torch.arange(last_positions.shape[0], dtype=torch.long, device=last_positions.device)
        hooks = []

        for spec in patch_specs:
            patch_type = str(spec.get("type", "site")).lower()
            if patch_type == "site":
                layer_index = int(spec["layer_index"])
                site_name = str(spec["site_name"])
                patch_mode = str(spec.get("patch_mode", "replace")).lower()
                patch_mat = torch.as_tensor(np.asarray(spec["patch_tensors"], dtype=np.float32), dtype=torch.float32, device=self.device)
                if patch_mat.ndim != 2 or int(patch_mat.shape[0]) != len(prompts) or int(patch_mat.shape[1]) != int(self.hidden_size):
                    raise ValueError(f"site patch_tensors must have shape ({len(prompts)}, {self.hidden_size}), got {tuple(int(x) for x in patch_mat.shape)}")
                scales = spec.get("scales", 1.0)
                scales_np = np.asarray(scales, dtype=np.float32)
                if scales_np.ndim == 0:
                    scales_np = np.full((len(prompts),), float(scales_np), dtype=np.float32)
                if scales_np.shape[0] != len(prompts):
                    raise ValueError(f"site scales must be scalar or length {len(prompts)}")
                scale_vec = torch.as_tensor(scales_np, dtype=torch.float32, device=self.device)
                module, hook_kind = self._resolve_component_module(layer_index, site_name)

                def _apply_site_patch(target_tensor, _patch_mat=patch_mat, _scale_vec=scale_vec, _patch_mode=patch_mode):
                    updated = target_tensor.clone()
                    original = updated[batch_indices, last_positions]
                    scale_cast = _scale_vec[:, None].to(dtype=original.dtype)
                    patch_cast = _patch_mat.to(dtype=original.dtype)
                    if _patch_mode == "replace":
                        updated[batch_indices, last_positions] = ((1.0 - scale_cast) * original) + (scale_cast * patch_cast)
                    elif _patch_mode == "add":
                        updated[batch_indices, last_positions] = original + (scale_cast * patch_cast)
                    elif _patch_mode == "subtract":
                        updated[batch_indices, last_positions] = original - (scale_cast * patch_cast)
                    elif _patch_mode == "zero":
                        updated[batch_indices, last_positions] = torch.zeros_like(original)
                    else:
                        raise ValueError(f"Unsupported patch_mode: {_patch_mode}")
                    return updated

                if hook_kind == "pre":
                    def _pre_hook(_module, args, _apply_site_patch=_apply_site_patch):
                        hidden_states = _apply_site_patch(args[0])
                        return (hidden_states,) + tuple(args[1:])
                    hooks.append(module.register_forward_pre_hook(_pre_hook))
                else:
                    def _fwd_hook(_module, _args, output, _apply_site_patch=_apply_site_patch):
                        tensor = self._primary_tensor_from_output(output)
                        patched = _apply_site_patch(tensor)
                        return self._replace_primary_tensor(output, patched)
                    hooks.append(module.register_forward_hook(_fwd_hook))
            elif patch_type == "head_ablation":
                layer_index = int(spec["layer_index"])
                head_index = int(spec["head_index"])
                scale = float(spec.get("scale", 1.0))
                mode = str(spec.get("mode", "zero")).lower()
                attn_module, num_heads, head_dim = self._attention_head_layout(layer_index)
                if head_index < 0 or head_index >= num_heads:
                    raise ValueError(f"head_index must be in [0, {num_heads}), got {head_index}")
                start = int(head_index) * int(head_dim)
                end = start + int(head_dim)
                o_proj = attn_module.o_proj

                def _head_pre_hook(_module, args, _start=start, _end=end, _scale=scale, _mode=mode):
                    hidden = args[0].clone()
                    original = hidden[batch_indices, last_positions, _start:_end]
                    if _mode == "zero":
                        hidden[batch_indices, last_positions, _start:_end] = (1.0 - _scale) * original
                    elif _mode == "scale":
                        hidden[batch_indices, last_positions, _start:_end] = float(_scale) * original
                    else:
                        raise ValueError(f"Unsupported attention head ablation mode: {_mode}")
                    return (hidden,) + tuple(args[1:])

                hooks.append(o_proj.register_forward_pre_hook(_head_pre_hook))
            else:
                raise ValueError(f"Unsupported patch spec type: {patch_type}")

        try:
            with torch.inference_mode():
                outputs = self.model(
                    **enc,
                    output_hidden_states=True,
                    use_cache=False,
                )
        finally:
            for hook in hooks:
                hook.remove()

        diff, bias_diff, pos_id, neg_id = self._head_diff_direction_for_choices(
            positive_choice_letter=positive_choice_letter,
            negative_choice_letter=negative_choice_letter,
        )
        logits = outputs.logits.detach()
        logit_neg = logits[batch_indices, last_positions, neg_id].detach().cpu().numpy().astype(np.float32)
        logit_pos = logits[batch_indices, last_positions, pos_id].detach().cpu().numpy().astype(np.float32)
        margin_after = (logit_pos - logit_neg).astype(np.float32)
        pred_idx = (logit_pos > logit_neg).astype(np.int32)
        final_hidden = outputs.hidden_states[-1][batch_indices, last_positions].detach().to(torch.float32)
        readout_margin = (torch.matmul(final_hidden, diff.to(final_hidden.device)) + float(bias_diff)).detach().cpu().numpy().astype(np.float32)
        return {
            "prediction_index": pred_idx,
            "margin_after": margin_after,
            "readout_margin_after": readout_margin,
            "logit_negative": logit_neg,
            "logit_positive": logit_pos,
        }

    def _prompt_anchor_positions(self, prompts: list[str], anchors: list[str]) -> list[dict[str, int]]:
        if self.dry_run:
            return [{anchor: 0 for anchor in anchors} for _ in prompts]
        if not prompts:
            return []

        max_len = int(self.config.model.max_input_tokens)
        anchor_rows: list[dict[str, int]] = []

        use_offsets = False
        enc_offsets = None
        try:
            enc_offsets = self.tokenizer(
                prompts,
                truncation=True,
                max_length=max_len,
                return_offsets_mapping=True,
                padding=False,
            )
            use_offsets = "offset_mapping" in enc_offsets
        except Exception:
            use_offsets = False

        for idx, prompt in enumerate(prompts):
            prompt_ids = self.tokenizer(
                prompt,
                truncation=True,
                max_length=max_len,
                padding=False,
            )["input_ids"]
            decision_end = max(0, len(prompt_ids) - 1)
            row = {"decision_end": decision_end, "answer_end": decision_end}

            answer_marker = "Candidate Answer:"
            question_marker = "Is the candidate answer fully supported"
            answer_pos = prompt.find(answer_marker)
            question_pos = prompt.find(question_marker)

            if answer_pos >= 0:
                answer_block_start = prompt.find("\n", answer_pos)
                answer_block_start = answer_block_start + 1 if answer_block_start >= 0 else answer_pos + len(answer_marker)
            else:
                answer_block_start = -1
            if answer_block_start >= 0:
                answer_block_end = question_pos if question_pos > answer_block_start else len(prompt)
                target_char = max(answer_block_start, answer_block_end - 1)
                if use_offsets and enc_offsets is not None:
                    offsets = enc_offsets["offset_mapping"][idx]
                    anchor_idx = 0
                    found = False
                    for tok_idx, (start, end) in enumerate(offsets):
                        if int(end) <= 0:
                            continue
                        if int(end) <= int(target_char):
                            anchor_idx = tok_idx
                            continue
                        if int(start) <= int(target_char) <= int(end):
                            anchor_idx = tok_idx
                            found = True
                            break
                        if int(start) > int(target_char):
                            found = True
                            break
                    if not found:
                        anchor_idx = min(anchor_idx, decision_end)
                    row["answer_end"] = int(max(0, min(decision_end, anchor_idx)))
                else:
                    prefix = prompt[:target_char]
                    prefix_ids = self.tokenizer(
                        prefix,
                        truncation=True,
                        max_length=max_len,
                        padding=False,
                    )["input_ids"]
                    row["answer_end"] = int(max(0, min(decision_end, len(prefix_ids) - 1)))

            anchor_rows.append({anchor: int(row.get(anchor, decision_end)) for anchor in anchors})
        return anchor_rows

    def predict_mc_with_hidden_intervention(
        self,
        prompt: str,
        positive_choice_letter: str = "B",
        negative_choice_letter: str = "A",
        condition: str = "control",
        delta: float = 0.2,
        alpha_max: float = 1.5,
        random_seed: int = 0,
    ) -> dict[str, Any]:
        if self.dry_run:
            rng = np.random.default_rng(int(random_seed))
            pred_idx = int(rng.integers(0, 2))
            margin_before = float(rng.normal(0.0, 0.5))
            margin_after = float(margin_before + (0.25 if condition in {"steer_fail", "steer_escape"} else -0.05))
            return {
                "prediction_index": pred_idx,
                "margin_before": margin_before,
                "margin_after": margin_after,
                "alpha": 0.0,
                "condition": condition,
            }

        if torch is None:
            raise RuntimeError("Torch unavailable in non-dry run.")

        enc, outputs = self.forward_base_model([prompt], output_hidden_states=True)
        attn = enc["attention_mask"][0]
        last_pos = int((attn.sum() - 1).clamp(min=0).item())
        hidden = outputs.hidden_states[-1][0, last_pos].detach().to(torch.float32)

        diff, bias_diff, pos_id, neg_id = self._head_diff_direction_for_choices(
            positive_choice_letter=positive_choice_letter,
            negative_choice_letter=negative_choice_letter,
        )
        diff = diff.to(hidden.device)
        margin_before = float(torch.dot(hidden, diff).item() + bias_diff)
        direction = diff / (torch.norm(diff) + 1e-9)

        if condition == "steer_pass":
            direction = -direction
            target_margin = -abs(float(delta))
        elif condition in {"steer_fail", "steer_escape"}:
            target_margin = abs(float(delta))
        elif condition == "random":
            rng = np.random.default_rng(int(random_seed))
            random_vec = torch.tensor(rng.normal(size=(hidden.shape[0],)), dtype=torch.float32, device=hidden.device)
            direction = random_vec / (torch.norm(random_vec) + 1e-9)
            target_margin = abs(float(delta))
        else:
            target_margin = margin_before

        alpha = 0.0
        if condition != "control":
            denom = float(torch.dot(diff, direction).item())
            if abs(denom) > 1e-9:
                alpha = (float(target_margin) - margin_before) / denom
            alpha = float(np.clip(alpha, -abs(float(alpha_max)), abs(float(alpha_max))))

        hidden_after = hidden + float(alpha) * direction

        lm_head = self.model.lm_head
        w_pos = lm_head.weight[pos_id].detach().to(torch.float32)
        w_neg = lm_head.weight[neg_id].detach().to(torch.float32)
        b_pos = 0.0
        b_neg = 0.0
        if getattr(lm_head, "bias", None) is not None:
            b_pos = float(lm_head.bias[pos_id].detach().item())
            b_neg = float(lm_head.bias[neg_id].detach().item())

        logit_neg = float(torch.dot(hidden_after, w_neg).item() + b_neg)  # PASS / A
        logit_pos = float(torch.dot(hidden_after, w_pos).item() + b_pos)  # FAIL / B
        margin_after = float(logit_pos - logit_neg)
        pred_idx = int(1 if logit_pos > logit_neg else 0)

        return {
            "prediction_index": pred_idx,
            "margin_before": margin_before,
            "margin_after": margin_after,
            "alpha": float(alpha),
            "condition": condition,
            "logit_negative": logit_neg,
            "logit_positive": logit_pos,
        }

    def predict_halubench_with_hidden_intervention(
        self,
        prompt: str,
        condition: str = "control",
        delta: float = 0.2,
        alpha_max: float = 1.5,
        random_seed: int = 0,
    ) -> dict[str, Any]:
        return self.predict_mc_with_hidden_intervention(
            prompt=prompt,
            positive_choice_letter="B",
            negative_choice_letter="A",
            condition=condition,
            delta=delta,
            alpha_max=alpha_max,
            random_seed=random_seed,
        )

    def trace_generated_token_states(
        self,
        samples: list[PromptSample],
        batch_size: Optional[int] = None,
    ) -> list[dict[str, Any]]:
        if self.dry_run:
            return []
        if torch is None:
            raise RuntimeError("Torch unavailable in non-dry run.")
        if not samples:
            return []

        traces: list[dict[str, Any]] = []
        batch_size = max(1, int(batch_size or self.config.model.batch_size))
        for batch_start in range(0, len(samples), batch_size):
            batch_samples = samples[batch_start : batch_start + batch_size]
            enc, outputs = self._encode_prompt_batch(batch_samples)
            gen = self._run_generation_batch(
                batch_samples=batch_samples,
                enc=enc,
                outputs=outputs,
                collect_final_hidden_steps=True,
            )
            generated_counts = gen["generated_hidden_count_np"]
            generated_token_ids = gen["generated_token_ids"]
            final_hidden_traces = gen.get("final_hidden_traces", [])

            for idx, sample in enumerate(batch_samples):
                trace = final_hidden_traces[idx] if idx < len(final_hidden_traces) else np.zeros((0, self.hidden_size), dtype=np.float32)
                trace_len = int(trace.shape[0])
                token_ids = generated_token_ids[idx][:trace_len]
                decoded = self.tokenizer.decode(token_ids, skip_special_tokens=True).strip() if token_ids else ""
                traces.append(
                    {
                        "sample_id": str(sample.sample_id),
                        "source_split": str(sample.source_split),
                        "generated_tokens_actual": int(generated_counts[idx]) if idx < len(generated_counts) else trace_len,
                        "generated_token_ids": [int(token_id) for token_id in token_ids],
                        "generated_text": decoded,
                        "final_hidden_trace": trace.astype(np.float32),
                    }
                )
        return traces

    def _probe_batch_model(self, batch_samples: list[PromptSample]) -> tuple[np.ndarray, list[ProbeRecord]]:
        enc, outputs = self._encode_prompt_batch(batch_samples)
        gen = self._run_generation_batch(
            batch_samples=batch_samples,
            enc=enc,
            outputs=outputs,
            collect_final_hidden_steps=False,
        )

        logits = gen["logits"]
        prompt_hidden_np = gen["prompt_hidden_np"]
        generated_hidden_sum_np = gen["generated_hidden_sum_np"]
        generated_hidden_count_np = gen["generated_hidden_count_np"]
        generated_token_ids = gen["generated_token_ids"]
        generated_token_logprobs = gen.get("generated_token_logprobs", [[] for _ in batch_samples])

        batch_size = len(batch_samples)
        token_budgets = [self._resolve_generation_budget(sample.source_split) for sample in batch_samples]
        records: list[ProbeRecord] = []
        last_token_positions = (enc["attention_mask"].sum(dim=1) - 1).clamp(min=0)
        for idx, sample in enumerate(batch_samples):
            last_pos = int(last_token_positions[idx].item())
            last_logits = logits[idx, last_pos]
            _, target_max = token_budgets[idx]

            if sample.choices:
                (
                    prompt_pred_text,
                    prompt_pred_idx,
                    _prompt_is_correct,
                    confidence,
                    entropy,
                    prompt_margin,
                    b_minus_a_margin,
                ) = self._predict_mc(
                    last_logits,
                    sample.choices,
                    sample.answer_index,
                )
            else:
                prompt_pred_text, prompt_pred_idx, confidence, entropy, prompt_margin = self._predict_open(last_logits)
                b_minus_a_margin = float("nan")

            records.append(
                ProbeRecord(
                    sample_id=sample.sample_id,
                    source_split=sample.source_split,
                    dataset_name=sample.dataset_name,
                    prediction_text=prompt_pred_text,
                    prediction_index=prompt_pred_idx,
                    prediction_parse_success=0,
                    prediction_from_generation=0,
                    prompt_prediction_text=prompt_pred_text,
                    prompt_prediction_index=prompt_pred_idx,
                    answer_index=sample.answer_index,
                    is_correct=None,
                    confidence=confidence,
                    entropy=entropy,
                    prompt_logit_margin=prompt_margin,
                    prompt_b_minus_a_margin=b_minus_a_margin,
                    prompt_tokens=int(enc["attention_mask"][idx].sum().item()),
                    generated_tokens_target=target_max,
                )
            )

        pooled_np = np.zeros_like(prompt_hidden_np, dtype=np.float32)
        has_generated = generated_hidden_count_np > 0
        if np.any(has_generated):
            pooled_np[has_generated] = (
                generated_hidden_sum_np[has_generated]
                / generated_hidden_count_np[has_generated][:, None, None].astype(np.float32)
            )
        if np.any(~has_generated):
            pooled_np[~has_generated] = prompt_hidden_np[~has_generated]
        pooled_np = pooled_np.astype(np.float16)

        for idx, record in enumerate(records):
            sample = batch_samples[idx]
            trace_len = int(generated_hidden_count_np[idx])
            record.generated_tokens_actual = trace_len
            gen_ids = generated_token_ids[idx][:trace_len]
            gen_logprobs = generated_token_logprobs[idx][:trace_len] if idx < len(generated_token_logprobs) else []
            decoded = self.tokenizer.decode(gen_ids, skip_special_tokens=True).strip() if gen_ids else ""
            record.generated_text = decoded
            if gen_logprobs:
                record.generated_token_logprob_sum = float(np.sum(np.asarray(gen_logprobs, dtype=np.float64)))
                record.generated_token_logprob_mean = float(np.mean(np.asarray(gen_logprobs, dtype=np.float64)))

            if sample.choices:
                parsed_idx, parsed_letter, parse_success = self._parse_mc_prediction(decoded, len(sample.choices))
                if parsed_idx is None:
                    pred_idx = record.prompt_prediction_index
                    pred_text = record.prompt_prediction_text
                    from_generation = 0
                    parse_success = 0
                else:
                    pred_idx = int(parsed_idx)
                    pred_text = parsed_letter
                    from_generation = 1
                record.prediction_index = pred_idx
                record.prediction_text = pred_text
                record.prediction_parse_success = int(parse_success)
                record.prediction_from_generation = int(from_generation)
                if sample.answer_index is not None and pred_idx is not None:
                    record.is_correct = int(int(pred_idx) == int(sample.answer_index))
                else:
                    record.is_correct = None
            else:
                if decoded:
                    record.prediction_text = decoded
                    record.prediction_parse_success = 1
                    record.prediction_from_generation = 1
                else:
                    record.prediction_parse_success = 0
                    record.prediction_from_generation = 0
                record.prediction_index = None
                record.is_correct = None
        return pooled_np, records

    def _probe_batch_dry(self, batch_samples: list[PromptSample], seed_offset: int) -> tuple[np.ndarray, list[ProbeRecord]]:
        rng = np.random.default_rng(seed_offset)
        batch_size = len(batch_samples)
        pooled = rng.normal(
            loc=0.0,
            scale=1.0,
            size=(batch_size, self.num_layers + 1, self.hidden_size),
        ).astype(np.float16)
        records: list[ProbeRecord] = []
        for sample_idx, sample in enumerate(batch_samples):
            split_bias = {"easy": 0.75, "hard": 0.45, "reasoning_hard": 0.4, "hallucinatory": 0.35}.get(
                sample.source_split, 0.5
            )
            target_min, target_max = self._resolve_generation_budget(sample.source_split)
            conf = float(np.clip(rng.normal(split_bias, 0.12), 0.01, 0.99))
            entropy = float(np.clip(1.0 - conf + rng.uniform(0.0, 0.3), 0.0, 4.0))
            pred_idx = 0 if sample.choices else None
            is_correct = None
            if sample.answer_index is not None:
                is_correct = int(rng.random() < split_bias)
                if sample.choices:
                    pred_idx = sample.answer_index if is_correct else (sample.answer_index + 1) % len(sample.choices)
            records.append(
                ProbeRecord(
                    sample_id=sample.sample_id,
                    source_split=sample.source_split,
                    dataset_name=sample.dataset_name,
                    prediction_text="A" if sample.choices else "synthetic_token",
                    prediction_index=pred_idx,
                    prediction_parse_success=1 if sample.choices else 0,
                    prediction_from_generation=1 if sample.choices else 0,
                    prompt_prediction_text="A" if sample.choices else "synthetic_token",
                    prompt_prediction_index=pred_idx,
                    answer_index=sample.answer_index,
                    is_correct=is_correct,
                    confidence=conf,
                    entropy=entropy,
                    prompt_logit_margin=float(np.clip(rng.normal(0.4, 0.15), -2.0, 2.0)),
                    prompt_b_minus_a_margin=float(np.clip(rng.normal(0.0, 0.5), -3.0, 3.0)),
                    prompt_tokens=int(min(self.config.model.max_input_tokens, max(16, len(sample.prompt) // 4))),
                    generated_tokens_target=target_max,
                    generated_tokens_actual=int(rng.integers(low=max(1, target_min), high=target_max + 1)),
                    generated_text="synthetic generation trace",
                    generated_token_logprob_mean=float(np.clip(rng.normal(-1.2, 0.25), -5.0, -0.02)),
                    generated_token_logprob_sum=float(np.clip(rng.normal(-4.0, 1.0), -20.0, -0.05)),
                )
            )
            for layer_idx in range(self.num_layers + 1):
                layer_scale = 1.0 + 0.01 * layer_idx
                pooled[sample_idx, layer_idx] *= layer_scale
                if sample.source_split == "easy":
                    pooled[sample_idx, layer_idx, :32] += 0.5
                elif sample.source_split == "hallucinatory":
                    pooled[sample_idx, layer_idx, :32] -= 0.5
        return pooled, records

    def probe_batches(
        self,
        samples: list[PromptSample],
        checkpoint_manager,
        save_every_batches: int,
        resume_state: Optional[dict] = None,
    ) -> dict:
        resume_state = resume_state or {}
        start_batch = int(resume_state.get("last_completed_batch", -1)) + 1
        batch_size = self.config.model.batch_size
        ordered_samples = list(samples)
        if ordered_samples:
            ordered_samples.sort(
                key=lambda sample: (
                    int(self._resolve_generation_budget(sample.source_split)[1]),
                    str(sample.source_split),
                    str(sample.sample_id),
                )
            )
        total_batches = math.ceil(len(ordered_samples) / batch_size)
        records_count = int(resume_state.get("num_records_written", 0)) if start_batch > 0 else 0
        start_time = time.time()
        progress_interval = max(1, min(save_every_batches, 5))

        if start_batch == 0 and ordered_samples:
            budget_counts: dict[int, int] = {}
            for sample in ordered_samples:
                _, target_max = self._resolve_generation_budget(sample.source_split)
                budget_counts[target_max] = budget_counts.get(target_max, 0) + 1
            budget_info = ", ".join([f"{k}t:{v}" for k, v in sorted(budget_counts.items())])
            self.logger.info("Batching by generation budget for speed (%s)", budget_info)

        for batch_idx in range(start_batch, total_batches):
            batch_start = batch_idx * batch_size
            batch_end = min(len(ordered_samples), batch_start + batch_size)
            batch_samples = ordered_samples[batch_start:batch_end]

            if self.dry_run:
                hidden_batch, records = self._probe_batch_dry(batch_samples, seed_offset=self.config.seed + batch_idx)
            else:
                hidden_batch, records = self._probe_batch_model(batch_samples)

            checkpoint_manager.save_hidden_batch(batch_idx, hidden_batch)
            checkpoint_manager.append_probe_records(asdict(record) for record in records)
            records_count += len(records)

            if (batch_idx + 1) % progress_interval == 0 or batch_idx == total_batches - 1:
                elapsed = max(1e-6, time.time() - start_time)
                processed = batch_end
                rate = float(processed / elapsed)
                remaining = max(0, len(ordered_samples) - processed)
                eta_minutes = float(remaining / max(rate, 1e-6) / 60.0)
                self.logger.info(
                    "Probe progress: batch %d/%d (%.1f%%), samples %d/%d, %.2f samples/s, eta %.1f min",
                    batch_idx + 1,
                    total_batches,
                    100.0 * (batch_idx + 1) / max(1, total_batches),
                    processed,
                    len(ordered_samples),
                    rate,
                    eta_minutes,
                )

            if (batch_idx + 1) % save_every_batches == 0 or batch_idx == total_batches - 1:
                state = {
                    "last_completed_batch": batch_idx,
                    "num_batches_total": total_batches,
                    "num_samples_total": len(ordered_samples),
                    "num_records_written": records_count,
                    "num_layers_plus_embedding": self.num_layers + 1,
                    "hidden_size": self.hidden_size,
                    "dry_run": self.dry_run,
                }
                checkpoint_manager.save_state(state)
                self.logger.info("Checkpoint saved at batch %d/%d", batch_idx + 1, total_batches)

        final_state = {
            "last_completed_batch": total_batches - 1,
            "num_batches_total": total_batches,
            "num_samples_total": len(ordered_samples),
            "num_records_written": records_count,
            "num_layers_plus_embedding": self.num_layers + 1,
            "hidden_size": self.hidden_size,
            "dry_run": self.dry_run,
        }
        checkpoint_manager.save_state(final_state)
        return final_state
