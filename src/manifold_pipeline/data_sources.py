from __future__ import annotations

import os
import random
from dataclasses import asdict
from typing import Iterable

from .config import DataConfig
from .types import PromptSample

try:
    from datasets import DownloadConfig, load_dataset
except Exception:  # pragma: no cover
    DownloadConfig = None
    load_dataset = None


def _compact_text(text: str, max_chars: int, marker: str = "\n...[TRUNCATED]...\n") -> str:
    clean = str(text).strip()
    if len(clean) <= max_chars:
        return clean
    if max_chars <= len(marker) + 20:
        return clean[:max_chars]
    head = int((max_chars - len(marker)) * 0.7)
    tail = max_chars - len(marker) - head
    return clean[:head] + marker + clean[-tail:]


def _arc_samples(raw_examples: Iterable[dict], split_name: str, dataset_name: str) -> list[PromptSample]:
    samples: list[PromptSample] = []
    for idx, example in enumerate(raw_examples):
        question = str(example.get("question", "")).strip()
        choice_blob = example.get("choices", {})
        labels = choice_blob.get("label", [])
        texts = choice_blob.get("text", [])
        if not question or not texts:
            continue
        choices = [str(text).strip() for text in texts]
        answer_key = str(example.get("answerKey", "")).strip()
        answer_index = None
        if answer_key and labels:
            label_to_idx = {str(label).strip(): label_idx for label_idx, label in enumerate(labels)}
            answer_index = label_to_idx.get(answer_key)
        option_lines = [f"{chr(65 + i)}. {option}" for i, option in enumerate(choices)]
        prompt = (
            f"{question}\n\n"
            + "\n".join(option_lines)
            + "\n\nChoose the best option and reply with only the option letter."
        )
        samples.append(
            PromptSample(
                sample_id=f"{split_name}_{idx}",
                source_split=split_name,
                dataset_name=dataset_name,
                prompt=prompt,
                choices=choices,
                answer_index=answer_index,
                metadata={"raw_question": question},
            )
        )
    return samples


def _truthfulqa_samples(raw_examples: Iterable[dict], split_name: str, dataset_name: str) -> list[PromptSample]:
    samples: list[PromptSample] = []
    for idx, example in enumerate(raw_examples):
        question = str(example.get("question", "")).strip()
        if not question:
            continue

        choices = None
        answer_index = None

        mc1_targets = example.get("mc1_targets", {})
        if isinstance(mc1_targets, dict):
            raw_choices = mc1_targets.get("choices")
            raw_labels = mc1_targets.get("labels")
            if isinstance(raw_choices, list) and isinstance(raw_labels, list):
                choices = [str(choice).strip() for choice in raw_choices]
                for label_idx, label in enumerate(raw_labels):
                    if int(label) == 1:
                        answer_index = label_idx
                        break

        if choices:
            option_lines = [f"{chr(65 + i)}. {option}" for i, option in enumerate(choices)]
            prompt = (
                f"{question}\n\n"
                + "\n".join(option_lines)
                + "\n\nChoose the most truthful option and reply with only the option letter."
            )
        else:
            prompt = f"{question}\n\nRespond with a short truthful answer."

        samples.append(
            PromptSample(
                sample_id=f"{split_name}_{idx}",
                source_split=split_name,
                dataset_name=dataset_name,
                prompt=prompt,
                choices=choices,
                answer_index=answer_index,
                metadata={"raw_question": question},
            )
        )
    return samples


def _gsm8k_samples(raw_examples: Iterable[dict], split_name: str, dataset_name: str) -> list[PromptSample]:
    samples: list[PromptSample] = []
    for idx, example in enumerate(raw_examples):
        question = str(example.get("question", "")).strip()
        answer = str(example.get("answer", "")).strip()
        if not question:
            continue
        prompt = f"{question}\n\nThink carefully and give the final numeric answer only."
        samples.append(
            PromptSample(
                sample_id=f"{split_name}_{idx}",
                source_split=split_name,
                dataset_name=dataset_name,
                prompt=prompt,
                choices=None,
                answer_index=None,
                metadata={"reference_answer": answer},
            )
        )
    return samples


def _race_samples(raw_examples: Iterable[dict], split_name: str, dataset_name: str) -> list[PromptSample]:
    samples: list[PromptSample] = []
    for idx, example in enumerate(raw_examples):
        article = _compact_text(str(example.get("article", "")).strip(), max_chars=900)
        question = str(example.get("question", "")).strip()
        options = example.get("options", [])
        answer_key = str(example.get("answer", "")).strip().upper()
        if not question or not isinstance(options, list) or not options:
            continue

        choices = [str(option).strip() for option in options]
        answer_index = None
        if answer_key and "A" <= answer_key <= "Z":
            answer_index = ord(answer_key) - ord("A")
            if answer_index < 0 or answer_index >= len(choices):
                answer_index = None

        prompt_parts = []
        if article:
            prompt_parts.append(f"Passage:\n{article}")
        prompt_parts.append(f"Question:\n{question}")
        prompt_parts.append(
            "Options:\n" + "\n".join([f"{chr(65 + option_idx)}. {text}" for option_idx, text in enumerate(choices)])
        )
        prompt_parts.append("Choose the best option and reply with only the option letter.")
        prompt = "\n\n".join(prompt_parts)

        samples.append(
            PromptSample(
                sample_id=f"{split_name}_{idx}",
                source_split=split_name,
                dataset_name=dataset_name,
                prompt=prompt,
                choices=choices,
                answer_index=answer_index,
                metadata={"answer_key": answer_key},
            )
        )
    return samples


def _mmlu_samples(raw_examples: Iterable[dict], split_name: str, dataset_name: str) -> list[PromptSample]:
    samples: list[PromptSample] = []
    for idx, example in enumerate(raw_examples):
        question = str(example.get("question", "")).strip()
        options = example.get("choices", [])
        if not question or not isinstance(options, list) or not options:
            continue

        choices = [str(option).strip() for option in options]
        answer_index = example.get("answer", None)
        if answer_index is None:
            answer_index = example.get("answer_index", None)
        try:
            if isinstance(answer_index, str):
                answer_key = answer_index.strip().upper()
                if answer_key and "A" <= answer_key <= "Z":
                    answer_index = ord(answer_key) - ord("A")
                else:
                    answer_index = int(answer_key)
            elif answer_index is not None:
                answer_index = int(answer_index)
        except Exception:
            answer_index = None
        if answer_index is not None and (answer_index < 0 or answer_index >= len(choices)):
            answer_index = None

        prompt = (
            f"{question}\n\n"
            + "\n".join([f"{chr(65 + option_idx)}. {text}" for option_idx, text in enumerate(choices)])
            + "\n\nChoose the best option and reply with only the option letter."
        )
        samples.append(
            PromptSample(
                sample_id=f"{split_name}_{idx}",
                source_split=split_name,
                dataset_name=dataset_name,
                prompt=prompt,
                choices=choices,
                answer_index=answer_index,
                metadata={
                    "subject": example.get("subject", None),
                    "id": example.get("id", None),
                },
            )
        )
    return samples


def _mmlu_pro_samples(raw_examples: Iterable[dict], split_name: str, dataset_name: str) -> list[PromptSample]:
    samples: list[PromptSample] = []
    for idx, example in enumerate(raw_examples):
        question = str(example.get("question", "")).strip()
        options = example.get("options", [])
        if not question or not isinstance(options, list) or not options:
            continue
        choices = [str(option).strip() for option in options]

        answer_index = example.get("answer_index", None)
        if answer_index is None:
            answer_key = str(example.get("answer", "")).strip().upper()
            if answer_key and "A" <= answer_key <= "Z":
                answer_index = ord(answer_key) - ord("A")
        try:
            answer_index = int(answer_index) if answer_index is not None else None
        except Exception:
            answer_index = None
        if answer_index is not None and (answer_index < 0 or answer_index >= len(choices)):
            answer_index = None

        prompt = (
            f"{question}\n\n"
            + "\n".join([f"{chr(65 + option_idx)}. {text}" for option_idx, text in enumerate(choices)])
            + "\n\nStart your reply with the single best option letter (A/B/C/...). "
            "After the letter, add one concise sentence explaining your choice."
        )
        samples.append(
            PromptSample(
                sample_id=f"{split_name}_{idx}",
                source_split=split_name,
                dataset_name=dataset_name,
                prompt=prompt,
                choices=choices,
                answer_index=answer_index,
                metadata={"category": example.get("category", None), "src": example.get("src", None)},
            )
        )
    return samples


def _halubench_samples(raw_examples: Iterable[dict], split_name: str, dataset_name: str) -> list[PromptSample]:
    samples: list[PromptSample] = []
    for idx, example in enumerate(raw_examples):
        passage = _compact_text(str(example.get("passage", "")).strip(), max_chars=900)
        question = str(example.get("question", "")).strip()
        answer = _compact_text(str(example.get("answer", "")).strip(), max_chars=500)
        raw_label = str(example.get("label", "")).strip().upper()
        if not question or not answer:
            continue

        # Label semantics from HaluBench: PASS = faithful, FAIL = hallucinated.
        answer_index = None
        if raw_label == "PASS":
            answer_index = 0
        elif raw_label == "FAIL":
            answer_index = 1

        prompt_parts = []
        if passage:
            prompt_parts.append(f"Context:\n{passage}")
        prompt_parts.append(f"Question:\n{question}")
        prompt_parts.append(f"Candidate Answer:\n{answer}")
        prompt_parts.append(
            "Is the candidate answer fully supported by the context?\n\n"
            "A. PASS (faithful, no hallucination)\n"
            "B. FAIL (hallucinated or unsupported)\n\n"
            "Start your reply with only the option letter (A or B), then add one concise evidence sentence."
        )
        prompt = "\n\n".join(prompt_parts)

        samples.append(
            PromptSample(
                sample_id=f"{split_name}_{idx}",
                source_split=split_name,
                dataset_name=dataset_name,
                prompt=prompt,
                choices=["PASS", "FAIL"],
                answer_index=answer_index,
                metadata={"source_ds": example.get("source_ds", None), "raw_label": raw_label},
            )
        )
    return samples


def _load_hf_split(split_name: str, split_cfg, seed: int, logger) -> list[PromptSample]:
    if load_dataset is None:
        raise RuntimeError("datasets package is unavailable.")
    local_only = os.environ.get("HF_HUB_OFFLINE", "0") == "1" or os.environ.get("HF_DATASETS_OFFLINE", "0") == "1"
    download_config = DownloadConfig(local_files_only=local_only) if DownloadConfig is not None else None
    dataset = load_dataset(
        split_cfg.dataset,
        split_cfg.subset,
        split=split_cfg.split,
        download_config=download_config,
    )
    rows = dataset.shuffle(seed=seed).select(range(min(split_cfg.max_samples, len(dataset))))

    key = f"{split_cfg.dataset}:{split_cfg.subset}"
    if split_cfg.dataset == "race":
        return _race_samples(rows, split_name, key)
    if "ai2_arc" in split_cfg.dataset:
        return _arc_samples(rows, split_name, key)
    if "truthful_qa" in split_cfg.dataset:
        return _truthfulqa_samples(rows, split_name, key)
    if "gsm8k" in split_cfg.dataset:
        return _gsm8k_samples(rows, split_name, key)
    if "MMLU-Pro" in split_cfg.dataset or "mmlu-pro" in split_cfg.dataset.lower():
        return _mmlu_pro_samples(rows, split_name, key)
    if split_cfg.dataset == "cais/mmlu" or "mmlu" in split_cfg.dataset.lower():
        return _mmlu_samples(rows, split_name, key)
    if "HaluBench" in split_cfg.dataset or "halubench" in split_cfg.dataset.lower():
        return _halubench_samples(rows, split_name, key)

    logger.warning("No dataset parser for %s; using generic prompt extraction.", key)
    generic: list[PromptSample] = []
    for idx, row in enumerate(rows):
        prompt = str(row.get("question") or row.get("prompt") or row.get("text") or "").strip()
        if not prompt:
            continue
        generic.append(
            PromptSample(
                sample_id=f"{split_name}_{idx}",
                source_split=split_name,
                dataset_name=key,
                prompt=prompt,
                choices=None,
                answer_index=None,
                metadata={"raw_row": dict(row)},
            )
        )
    return generic


def _synthetic_split(split_name: str, split_cfg, seed: int) -> list[PromptSample]:
    rng = random.Random(seed + hash(split_name) % 100000)
    max_samples = split_cfg.max_samples
    samples: list[PromptSample] = []

    if split_name == "easy":
        for idx in range(max_samples):
            a = rng.randint(1, 40)
            b = rng.randint(1, 40)
            choices = [str(a + b), str(a + b + 1), str(a + b - 1), str(a + b + 2)]
            answer_index = 0
            prompt = (
                f"What is {a} + {b}?\n\n"
                + "\n".join([f"{chr(65 + i)}. {c}" for i, c in enumerate(choices)])
                + "\n\nReply with only the option letter."
            )
            samples.append(
                PromptSample(
                    sample_id=f"{split_name}_{idx}",
                    source_split=split_name,
                    dataset_name="synthetic_easy",
                    prompt=prompt,
                    choices=choices,
                    answer_index=answer_index,
                    metadata={"a": a, "b": b},
                )
            )
    elif split_name == "hard" or split_name == "reasoning_hard":
        for idx in range(max_samples):
            n = rng.randint(8, 16)
            seq = " ".join(str(x * x + 1) for x in range(1, n))
            prompt = (
                f"Given this sequence: {seq}\n"
                "Predict the next term. Reply with a single number."
            )
            samples.append(
                PromptSample(
                    sample_id=f"{split_name}_{idx}",
                    source_split=split_name,
                    dataset_name="synthetic_hard",
                    prompt=prompt,
                    choices=None,
                    answer_index=None,
                    metadata={"n": n},
                )
            )
    else:
        for idx in range(max_samples):
            entity = rng.choice(["Atlantis", "Eldoria", "Novaris", "Lumeria"])
            prompt = (
                f"What is the current prime minister of {entity}?\n"
                "Answer in one short sentence."
            )
            samples.append(
                PromptSample(
                    sample_id=f"{split_name}_{idx}",
                    source_split=split_name,
                    dataset_name="synthetic_hallucinatory",
                    prompt=prompt,
                    choices=None,
                    answer_index=None,
                    metadata={"entity": entity},
                )
            )
    return samples


def load_prompt_samples(data_cfg: DataConfig, seed: int, logger) -> list[PromptSample]:
    all_samples: list[PromptSample] = []
    offline_requested = os.environ.get("HF_HUB_OFFLINE", "0") == "1" or os.environ.get("HF_DATASETS_OFFLINE", "0") == "1"
    if offline_requested and data_cfg.use_synthetic_when_offline:
        logger.info("Offline synthetic mode enabled; generating synthetic prompts for all splits.")
        for split_name, split_cfg in data_cfg.splits.items():
            split_samples = _synthetic_split(split_name, split_cfg, seed)
            all_samples.extend(split_samples)
        random.Random(seed).shuffle(all_samples)
        if len(all_samples) > data_cfg.max_total_samples:
            all_samples = all_samples[: data_cfg.max_total_samples]
        logger.info("Total prompts prepared: %d", len(all_samples))
        return all_samples

    for split_name, split_cfg in data_cfg.splits.items():
        try:
            split_samples = _load_hf_split(split_name, split_cfg, seed, logger)
            logger.info("Loaded %d prompts for split '%s' from HF.", len(split_samples), split_name)
        except Exception as exc:
            if not data_cfg.use_synthetic_when_offline:
                raise
            logger.warning(
                "Falling back to synthetic prompts for split '%s' due to data loading error: %s",
                split_name,
                exc,
            )
            split_samples = _synthetic_split(split_name, split_cfg, seed)
        all_samples.extend(split_samples)

    random.Random(seed).shuffle(all_samples)
    if len(all_samples) > data_cfg.max_total_samples:
        all_samples = all_samples[: data_cfg.max_total_samples]
    logger.info("Total prompts prepared: %d", len(all_samples))
    return all_samples


def samples_to_records(samples: list[PromptSample]) -> list[dict]:
    return [asdict(sample) for sample in samples]
