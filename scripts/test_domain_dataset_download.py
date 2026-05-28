from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from manifold_pipeline.domain_dataset_download import DomainDatasetSpec, normalize_example


def test_normalize_sciq_example() -> None:
    spec = DomainDatasetSpec(name="science_sciq", repo_id="allenai/sciq", domain="science", preferred_splits=["train"])
    record = normalize_example(
        spec,
        split_name="train",
        example={
            "question": "What planet is known as the Red Planet?",
            "correct_answer": "Mars",
            "distractor1": "Earth",
            "distractor2": "Venus",
            "distractor3": "Jupiter",
            "support": "Mars appears red because of iron oxide on its surface.",
        },
        row_index=0,
    )
    assert record["messages"][0]["role"] == "user"
    assert "Question:" in record["messages"][0]["content"]
    assert record["messages"][1]["content"].startswith("Mars")


def test_normalize_instruction_pair() -> None:
    spec = DomainDatasetSpec(name="code_magicoder", repo_id="ise-uiuc/Magicoder-OSS-Instruct-75K", domain="code", preferred_splits=["train"])
    record = normalize_example(
        spec,
        split_name="train",
        example={
            "instruction": "Write a Python function that adds two numbers.",
            "solution": "def add(a, b):\n    return a + b",
        },
        row_index=1,
    )
    assert record["messages"][0]["role"] == "user"
    assert "Write a Python function" in record["messages"][0]["content"]
    assert "def add" in record["messages"][1]["content"]
