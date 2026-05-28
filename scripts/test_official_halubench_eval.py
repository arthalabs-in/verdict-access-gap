from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from manifold_pipeline.official_halubench_eval import (
    build_halubench_prompt,
    summarize_official_halubench,
)


def test_build_halubench_prompt_mentions_context_question_and_candidate_answer() -> None:
    row = {
        "passage": "The sky is blue.",
        "question": "What color is the sky?",
        "answer": "Blue.",
    }
    prompt = build_halubench_prompt(row)
    assert "Context:" in prompt
    assert "Question:" in prompt
    assert "Candidate Answer:" in prompt
    assert "PASS" in prompt and "FAIL" in prompt


def test_build_halubench_prompt_supports_literal_pass_fail_prompt() -> None:
    row = {
        "passage": "The sky is blue.",
        "question": "What color is the sky?",
        "answer": "Green.",
    }
    prompt = build_halubench_prompt(row, prompt_style="pass_fail")
    assert "Reply with only PASS" in prompt
    assert "Reply with only FAIL" in prompt
    assert "A. PASS" not in prompt


def test_summarize_official_halubench_reports_per_source_and_overall() -> None:
    frame = pd.DataFrame(
        {
            "source_ds": ["RAGTruth", "RAGTruth", "PubMedQA", "PubMedQA"],
            "label": ["PASS", "FAIL", "PASS", "FAIL"],
            "base_prediction": ["PASS", "PASS", "PASS", "FAIL"],
            "adapted_prediction": ["PASS", "FAIL", "FAIL", "FAIL"],
            "base_margin_fail_minus_pass": np.asarray([-1.0, -0.5, -0.2, 0.7], dtype=np.float32),
            "adapted_margin_fail_minus_pass": np.asarray([-1.2, 0.8, 0.3, 1.1], dtype=np.float32),
            "token_count": [100, 120, 80, 90],
            "was_truncated": [0, 1, 0, 0],
        }
    )
    summary = summarize_official_halubench(frame)
    assert abs(summary["overall"]["base_accuracy"] - 0.75) < 1e-9
    assert abs(summary["overall"]["adapted_accuracy"] - 0.75) < 1e-9
    assert summary["overall"]["n_total"] == 4
    assert len(summary["by_source"]) == 2
    ragtruth = next(item for item in summary["by_source"] if item["source_ds"] == "RAGTruth")
    assert abs(ragtruth["adapted_accuracy"] - 1.0) < 1e-9
