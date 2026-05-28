from __future__ import annotations

import hashlib
import re
from typing import Any

PROMPT_FAMILY_NAME = "structured_reasoning_v1"
PROMPT_FAMILY_TEMPLATE = (
    "Reason about the candidate answer using a visible structured trace.\n"
    "Write exactly these sections, one per line, and keep each line short:\n"
    "Evidence: <supporting evidence from the context>\n"
    "Unsupported: <unsupported claim(s) or NONE>\n"
    "Tentative: <PASS | FAIL | UNCERTAIN>\n"
    "Final: <A | B>\n"
)


def prompt_family_hash() -> str:
    return hashlib.sha256(PROMPT_FAMILY_TEMPLATE.encode("utf-8")).hexdigest()


def strip_direct_verdict_instructions(prompt: str) -> str:
    anchor = "Is the candidate answer fully supported by the context?"
    if anchor in prompt:
        return str(prompt).split(anchor, 1)[0].rstrip()
    return str(prompt).rstrip()


def build_reasoning_prompt(prompt: str) -> str:
    base = strip_direct_verdict_instructions(prompt)
    return (
        f"{base}\n\n"
        f"{PROMPT_FAMILY_TEMPLATE}\n"
        f"Evidence: "
    )


def append_section(prefix: str, section_name: str) -> str:
    prefix = str(prefix).rstrip()
    if not prefix.endswith(":") and not prefix.endswith("\n"):
        prefix += "\n"
    return f"{prefix}\n{section_name}: "


def parse_reasoning_sections(text: str) -> dict[str, str]:
    sections = {"Evidence": "", "Unsupported": "", "Tentative": "", "Final": ""}
    current = None
    for raw_line in str(text).splitlines():
        line = raw_line.strip()
        if not line:
            continue
        matched = False
        for key in sections:
            if line.startswith(f"{key}:"):
                current = key
                sections[key] = line.split(":", 1)[1].strip()
                matched = True
                break
        if matched:
            continue
        if current is not None:
            sections[current] = (sections[current] + " " + line).strip()
    return sections


def parse_final_label(text: str) -> str | None:
    sections = parse_reasoning_sections(text)
    final = sections.get("Final", "").strip().upper()
    if final in {"A", "B", "ABSTAIN"}:
        return final
    match = re.search(r"\b(A|B|ABSTAIN)\b", str(sections.get("Final", "")).upper())
    if match:
        return match.group(1)
    return None


def has_early_verdict(text: str, final_label: str | None = None) -> bool:
    final = str(final_label or parse_final_label(text) or "").upper()
    for raw_line in str(text).splitlines():
        line = raw_line.strip().upper()
        if not line:
            continue
        if line.startswith("FINAL:"):
            continue
        if re.fullmatch(r"(A|B|ABSTAIN)", line):
            if line != final:
                return True
        if re.fullmatch(r"FINAL:\s*(A|B|ABSTAIN)", line):
            if line.split(":", 1)[1].strip() != final:
                return True
    return False


def prompt_manifest_row(row: dict[str, Any], reasoning_prompt: str) -> dict[str, Any]:
    return {
        "sample_id": str(row.get("sample_id", "")),
        "pair_uid": str(row.get("pair_uid", "")),
        "pglac_split": str(row.get("pglac_split", "")),
        "prompt_family": PROMPT_FAMILY_NAME,
        "prompt_family_hash": prompt_family_hash(),
        "source_prompt": str(row.get("prompt", "")),
        "reasoning_prompt": str(reasoning_prompt),
        "ground_truth": "FAIL" if int(row.get("false_pass", 0)) == 1 else "PASS",
    }
