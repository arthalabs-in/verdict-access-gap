from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .config import DomainSourceConfig


@dataclass
class ConversationExample:
    example_id: str
    domain: str
    split: str
    messages: list[dict[str, str]]


@dataclass
class TokenizedConversation:
    example_id: str
    domain: str
    split: str
    input_ids: list[int]
    assistant_target_mask: list[bool]


def _as_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, (list, tuple)):
        return "\n".join(_as_text(item) for item in value if _as_text(item))
    if isinstance(value, dict):
        if "content" in value:
            return _as_text(value.get("content"))
        if "text" in value:
            return _as_text(value.get("text"))
    return str(value).strip()


def _load_local_dataset(source_path: str | Path, source_format: str):
    from datasets import load_dataset

    root = Path(source_path)
    data_dir = root / "data"
    fmt = str(source_format).strip().lower()
    if fmt == "ultrachat_200k":
        return load_dataset(
            "parquet",
            data_files={
                "train_sft": str(data_dir / "train_sft-*.parquet"),
                "test_sft": str(data_dir / "test_sft-*.parquet"),
            },
        )
    if fmt == "sciq":
        return load_dataset(
            "parquet",
            data_files={
                "train": str(data_dir / "train-*.parquet"),
                "validation": str(data_dir / "validation-*.parquet"),
                "test": str(data_dir / "test-*.parquet"),
            },
        )
    if fmt == "magicoder_oss":
        return load_dataset(
            "json",
            data_files={
                "train": str(root / "data-*.jsonl"),
            },
        )
    raise ValueError(f"Unsupported local source_format: {source_format}")


def _normalize_row(domain_name: str, source_format: str, split_name: str, row: dict[str, Any], row_index: int) -> ConversationExample:
    fmt = str(source_format).strip().lower()
    if fmt == "ultrachat_200k":
        messages = [
            {"role": str(item.get("role", "user")).strip().lower(), "content": _as_text(item.get("content"))}
            for item in list(row.get("messages", []))
            if _as_text(item.get("content"))
        ]
        return ConversationExample(
            example_id=str(row.get("prompt_id") or f"{domain_name}_{split_name}_{row_index:08d}"),
            domain=str(domain_name),
            split=str(split_name),
            messages=messages,
        )
    if fmt == "sciq":
        question = _as_text(row.get("question"))
        support = _as_text(row.get("support"))
        distractors = [
            _as_text(row.get("distractor1")),
            _as_text(row.get("distractor2")),
            _as_text(row.get("distractor3")),
        ]
        correct = _as_text(row.get("correct_answer"))
        options = [item for item in distractors + [correct] if item]
        option_lines = [f"{chr(ord('A') + idx)}. {text}" for idx, text in enumerate(options)]
        user_parts = [f"Question:\n{question}"]
        if option_lines:
            user_parts.append("Options:\n" + "\n".join(option_lines))
        if support:
            user_parts.append("Reference:\n" + support)
        assistant = correct if not support else f"{correct}\n\nReasoning:\n{support}"
        return ConversationExample(
            example_id=f"{domain_name}_{split_name}_{row_index:08d}",
            domain=str(domain_name),
            split=str(split_name),
            messages=[
                {"role": "user", "content": "\n\n".join(part for part in user_parts if part)},
                {"role": "assistant", "content": assistant},
            ],
        )
    if fmt == "magicoder_oss":
        problem = _as_text(row.get("problem"))
        solution = _as_text(row.get("solution"))
        return ConversationExample(
            example_id=str(row.get("index") or f"{domain_name}_{split_name}_{row_index:08d}"),
            domain=str(domain_name),
            split=str(split_name),
            messages=[
                {"role": "user", "content": problem},
                {"role": "assistant", "content": solution},
            ],
        )
    raise ValueError(f"Unsupported source_format: {source_format}")


def _truncate_examples(examples: list[ConversationExample], max_examples: int, seed: int) -> list[ConversationExample]:
    if int(max_examples) <= 0 or len(examples) <= int(max_examples):
        return examples
    rng = np.random.default_rng(int(seed))
    indices = rng.permutation(len(examples))[: int(max_examples)]
    selected = [examples[int(idx)] for idx in np.sort(indices)]
    return selected


def load_domain_examples(source: DomainSourceConfig, seed: int) -> tuple[list[ConversationExample], list[ConversationExample]]:
    ds = _load_local_dataset(source.source_path, source.source_format)
    if source.source_format == "magicoder_oss" and str(source.eval_split).strip().lower() == "heldout":
        full = ds[str(source.train_split)]
        rows = [_normalize_row(source.name, source.source_format, source.train_split, dict(row), idx) for idx, row in enumerate(full)]
        rng = np.random.default_rng(int(seed))
        perm = rng.permutation(len(rows))
        cut = max(1, int(round(0.9 * len(rows))))
        train_rows = [rows[int(idx)] for idx in perm[:cut]]
        eval_rows = [rows[int(idx)] for idx in perm[cut:]]
    else:
        train_rows = [
            _normalize_row(source.name, source.source_format, source.train_split, dict(row), idx)
            for idx, row in enumerate(ds[str(source.train_split)])
        ]
        eval_rows = [
            _normalize_row(source.name, source.source_format, source.eval_split, dict(row), idx)
            for idx, row in enumerate(ds[str(source.eval_split)])
        ]

    train_rows = _truncate_examples(train_rows, int(source.max_train_examples), int(seed))
    eval_rows = _truncate_examples(eval_rows, int(source.max_eval_examples), int(seed) + 1)
    return train_rows, eval_rows


def _tokenize_messages(tokenizer, messages: list[dict[str, str]]) -> list[int]:
    if not messages:
        return []
    if hasattr(tokenizer, "apply_chat_template"):
        rendered = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=False)
        if isinstance(rendered, dict):
            rendered = rendered.get("input_ids", [])
        elif hasattr(rendered, "input_ids"):
            rendered = getattr(rendered, "input_ids")
        if rendered and isinstance(rendered[0], list):
            rendered = rendered[0]
        return [int(x) for x in rendered]
    lines: list[str] = []
    for message in messages:
        role = str(message.get("role", "user")).strip().lower()
        content = str(message.get("content", ""))
        prefix = "Assistant" if role == "assistant" else "User"
        lines.append(f"{prefix}: {content}")
    text = "\n".join(lines)
    return [int(x) for x in tokenizer(text, add_special_tokens=True)["input_ids"]]


def build_assistant_target_mask(tokenizer, messages: list[dict[str, str]], max_input_tokens: int) -> tuple[list[int], np.ndarray]:
    full_ids = _tokenize_messages(tokenizer, messages)
    assistant_token_indices: list[int] = []
    for idx, message in enumerate(messages):
        prev_ids = _tokenize_messages(tokenizer, messages[:idx])
        curr_ids = _tokenize_messages(tokenizer, messages[: idx + 1])
        if str(message.get("role", "user")).strip().lower() == "assistant":
            assistant_token_indices.extend(list(range(len(prev_ids), len(curr_ids))))

    keep_start = max(0, len(full_ids) - int(max_input_tokens))
    kept_ids = full_ids[keep_start:]
    seq_len = len(kept_ids)
    target_mask = np.zeros(max(0, seq_len - 1), dtype=bool)
    for absolute_idx in assistant_token_indices:
        if absolute_idx < keep_start:
            continue
        local_idx = absolute_idx - keep_start
        if 1 <= local_idx < seq_len:
            target_mask[local_idx - 1] = True
    return kept_ids, target_mask


def tokenize_examples(tokenizer, examples: list[ConversationExample], max_input_tokens: int) -> list[TokenizedConversation]:
    prepared: list[TokenizedConversation] = []
    for example in examples:
        input_ids, assistant_target_mask = build_assistant_target_mask(
            tokenizer=tokenizer,
            messages=example.messages,
            max_input_tokens=int(max_input_tokens),
        )
        if len(input_ids) < 2 or not bool(np.any(assistant_target_mask)):
            continue
        prepared.append(
            TokenizedConversation(
                example_id=str(example.example_id),
                domain=str(example.domain),
                split=str(example.split),
                input_ids=[int(x) for x in input_ids],
                assistant_target_mask=assistant_target_mask.astype(bool).tolist(),
            )
        )
    return prepared
