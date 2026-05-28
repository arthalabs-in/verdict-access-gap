from __future__ import annotations

import json
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass
class DomainDatasetSpec:
    name: str
    repo_id: str
    domain: str
    preferred_splits: list[str]
    max_examples_per_split: int = 0


@dataclass
class DomainDatasetDownloadConfig:
    output_root: str
    datasets: list[DomainDatasetSpec]
    hf_cache_dir: str = "data/domain_adaptation/.hf_cache"


def load_domain_dataset_download_config(path: str | Path) -> DomainDatasetDownloadConfig:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    datasets = [
        DomainDatasetSpec(
            name=str(item["name"]),
            repo_id=str(item["repo_id"]),
            domain=str(item["domain"]),
            preferred_splits=[str(x) for x in item.get("preferred_splits", [])],
            max_examples_per_split=int(item.get("max_examples_per_split", 0)),
        )
        for item in raw.get("datasets", [])
    ]
    return DomainDatasetDownloadConfig(
        output_root=str(raw["output_root"]),
        datasets=datasets,
        hf_cache_dir=str(raw.get("hf_cache_dir", "data/domain_adaptation/.hf_cache")),
    )


def _as_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, (list, tuple)):
        return "\n".join(_as_text(item) for item in value if _as_text(item))
    if isinstance(value, dict):
        if "text" in value:
            return _as_text(value.get("text"))
        if "content" in value:
            return _as_text(value.get("content"))
        return json.dumps(value, ensure_ascii=True, sort_keys=True)
    return str(value).strip()


def _normalize_messages(example: dict[str, Any]) -> list[dict[str, str]] | None:
    messages = example.get("messages")
    if isinstance(messages, list) and messages:
        normalized: list[dict[str, str]] = []
        for item in messages:
            if not isinstance(item, dict):
                continue
            role = str(item.get("role", "user")).strip().lower()
            content = _as_text(item.get("content"))
            if content:
                normalized.append({"role": role, "content": content})
        if normalized:
            return normalized

    prompt = _as_text(example.get("prompt"))
    completion = _as_text(example.get("completion"))
    if prompt and completion:
        return [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": completion},
        ]

    instruction = _as_text(example.get("instruction"))
    response = _as_text(example.get("response")) or _as_text(example.get("output")) or _as_text(example.get("solution"))
    context = _as_text(example.get("input"))
    if instruction and response:
        user_text = instruction if not context else f"{instruction}\n\nContext:\n{context}"
        return [
            {"role": "user", "content": user_text},
            {"role": "assistant", "content": response},
        ]
    return None


def _normalize_sciq(example: dict[str, Any]) -> list[dict[str, str]]:
    question = _as_text(example.get("question"))
    support = _as_text(example.get("support"))
    distractors = [
        _as_text(example.get("distractor1")),
        _as_text(example.get("distractor2")),
        _as_text(example.get("distractor3")),
    ]
    correct = _as_text(example.get("correct_answer"))
    options = [item for item in distractors + [correct] if item]
    option_lines = [f"{chr(ord('A') + idx)}. {text}" for idx, text in enumerate(options)]
    user_parts = [f"Question:\n{question}"]
    if option_lines:
        user_parts.append("Options:\n" + "\n".join(option_lines))
    if support:
        user_parts.append("Reference:\n" + support)
    assistant = correct
    if support:
        assistant = f"{correct}\n\nReasoning:\n{support}"
    return [
        {"role": "user", "content": "\n\n".join(part for part in user_parts if part)},
        {"role": "assistant", "content": assistant},
    ]


def _normalize_magicoder(example: dict[str, Any]) -> list[dict[str, str]]:
    problem = _as_text(example.get("problem"))
    instruction = _as_text(example.get("instruction"))
    solution = _as_text(example.get("solution")) or _as_text(example.get("response"))
    user_text = instruction or problem
    if problem and instruction and instruction != problem:
        user_text = f"{instruction}\n\nProblem:\n{problem}"
    if not user_text or not solution:
        raise ValueError("Magicoder example is missing required instruction/problem or solution text.")
    return [
        {"role": "user", "content": user_text},
        {"role": "assistant", "content": solution},
    ]


def normalize_example(spec: DomainDatasetSpec, split_name: str, example: dict[str, Any], row_index: int) -> dict[str, Any]:
    record_id = (
        _as_text(example.get("id"))
        or _as_text(example.get("task_id"))
        or _as_text(example.get("problem_id"))
        or f"{spec.name}_{split_name}_{row_index:08d}"
    )
    messages = _normalize_messages(example)
    if spec.repo_id == "allenai/sciq":
        messages = _normalize_sciq(example)
    elif spec.repo_id == "ise-uiuc/Magicoder-OSS-Instruct-75K":
        messages = _normalize_magicoder(example)
    if not messages:
        raise ValueError(f"Could not normalize example from {spec.repo_id}.")

    return {
        "example_id": str(record_id),
        "dataset_name": str(spec.name),
        "source_repo": str(spec.repo_id),
        "source_split": str(split_name),
        "domain": str(spec.domain),
        "messages": messages,
        "metadata": {
            "raw_keys": sorted(str(key) for key in example.keys()),
        },
    }


def _cleanup_incomplete_cache(cache_dir: Path) -> None:
    if not cache_dir.exists():
        return
    for path in cache_dir.rglob("*.incomplete"):
        if path.is_dir():
            shutil.rmtree(path, ignore_errors=True)


def _load_split(repo_id: str, split_name: str, cache_dir: Path):
    from datasets import DownloadMode, load_dataset

    try:
        return load_dataset(repo_id, split=split_name, cache_dir=str(cache_dir))
    except FileNotFoundError:
        _cleanup_incomplete_cache(cache_dir)
        return load_dataset(
            repo_id,
            split=split_name,
            cache_dir=str(cache_dir),
            download_mode=DownloadMode.FORCE_REDOWNLOAD,
        )


def run_domain_dataset_download(config: DomainDatasetDownloadConfig) -> dict[str, Any]:
    from datasets import get_dataset_split_names

    output_root = Path(config.output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(config.hf_cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    manifest: dict[str, Any] = {
        "output_root": str(output_root),
        "hf_cache_dir": str(cache_dir),
        "datasets": [],
    }

    for spec in config.datasets:
        print(f"[dataset] {spec.name} <- {spec.repo_id}")
        split_names = spec.preferred_splits or list(get_dataset_split_names(spec.repo_id))
        dataset_root = output_root / spec.name
        dataset_root.mkdir(parents=True, exist_ok=True)
        dataset_manifest = {
            "name": spec.name,
            "repo_id": spec.repo_id,
            "domain": spec.domain,
            "splits": [],
        }

        for split_name in split_names:
            print(f"  [split] {split_name}: loading")
            dataset = _load_split(spec.repo_id, split_name, cache_dir=cache_dir)
            out_path = dataset_root / f"{split_name}.jsonl"
            count = 0
            with out_path.open("w", encoding="utf-8") as handle:
                for row_index, example in enumerate(dataset):
                    if int(spec.max_examples_per_split) > 0 and count >= int(spec.max_examples_per_split):
                        break
                    normalized = normalize_example(spec, split_name, dict(example), row_index=row_index)
                    handle.write(json.dumps(normalized, ensure_ascii=True) + "\n")
                    count += 1
                    if count == 1 or count % 10000 == 0:
                        print(f"    wrote {count} examples")
            dataset_manifest["splits"].append(
                {
                    "split": str(split_name),
                    "output_path": str(out_path),
                    "n_examples": int(count),
                }
            )
            print(f"  [split] {split_name}: done ({count} examples)")

        manifest["datasets"].append(dataset_manifest)

    manifest_path = output_root / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=True), encoding="utf-8")
    config_path = output_root / "download_config.snapshot.json"
    config_path.write_text(json.dumps(asdict(config), indent=2, ensure_ascii=True), encoding="utf-8")
    return manifest
