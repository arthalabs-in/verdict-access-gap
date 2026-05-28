from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from manifold_pipeline.correctness_access import _score_metrics, _score_option_logits
from manifold_pipeline.data_sources import _mmlu_samples


def test_mmlu_samples_parses_prompt_and_answer_index() -> None:
    rows = [
        {
            "question": "What is 2 + 2?",
            "choices": ["1", "2", "3", "4"],
            "answer": "D",
            "subject": "elementary_math",
        }
    ]

    samples = _mmlu_samples(rows, split_name="test", dataset_name="cais/mmlu:all")

    assert len(samples) == 1
    sample = samples[0]
    assert sample.answer_index == 3
    assert sample.choices == ["1", "2", "3", "4"]
    assert "A. 1" in sample.prompt
    assert "D. 4" in sample.prompt
    assert "reply with only the option letter" in sample.prompt
    assert sample.metadata["subject"] == "elementary_math"


def test_score_option_logits_returns_native_correctness_baselines() -> None:
    logits = np.asarray(
        [
            [1.0, 3.0, 0.5, -1.0],
            [2.5, 1.5, 1.0, 0.0],
        ],
        dtype=np.float32,
    )
    answer_index = np.asarray([1, 2], dtype=np.int32)

    scored = _score_option_logits(logits=logits, answer_index=answer_index)

    assert scored["prediction_index"].tolist() == [1, 0]
    assert scored["is_correct"].tolist() == [1, 0]
    assert scored["top1_prob"][0] > scored["top1_prob"][1]
    assert scored["top1_margin"][0] > 0.0
    assert scored["neg_entropy"][0] > scored["neg_entropy"][1]


def test_score_metrics_reports_probe_advantage_over_confidence() -> None:
    y = np.asarray([1, 1, 0, 0], dtype=np.int32)
    probe_scores = np.asarray([0.95, 0.85, 0.2, 0.1], dtype=np.float32)
    baseline_scores = np.asarray([0.60, 0.35, 0.50, 0.45], dtype=np.float32)

    metrics = _score_metrics(
        y_true=y,
        score_map={
            "probe": probe_scores,
            "top1_prob": baseline_scores,
        },
    )

    assert metrics["probe"]["auprc"] > metrics["top1_prob"]["auprc"]
    assert metrics["probe"]["auroc"] > metrics["top1_prob"]["auroc"]
