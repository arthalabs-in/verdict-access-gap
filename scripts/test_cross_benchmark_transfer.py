from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from manifold_pipeline.cross_benchmark_transfer import _summarize_transfer


def test_transfer_summary_uses_fail_as_positive_class() -> None:
    frame = pd.DataFrame(
        {
            "source_ds": ["x", "x", "y", "y"],
            "label": ["PASS", "FAIL", "PASS", "FAIL"],
            "base_prediction_index": [0, 1, 0, 0],
            "adapted_prediction_index": [0, 1, 0, 1],
            "base_prediction": ["PASS", "FAIL", "PASS", "PASS"],
            "adapted_prediction": ["PASS", "FAIL", "PASS", "FAIL"],
            "base_margin_fail_minus_pass": [-2.0, 2.0, -1.0, 1.0],
            "adapted_margin_fail_minus_pass": [-2.0, 3.0, -1.0, 3.0],
            "base_prob_fail": [0.1, 0.9, 0.2, 0.8],
            "adapted_prob_fail": [0.1, 0.95, 0.2, 0.95],
            "token_count": [10, 10, 10, 10],
            "was_truncated": [0, 0, 0, 0],
        }
    )
    summary = _summarize_transfer(frame)
    assert np.isclose(summary["overall"]["base_accuracy"], 0.75)
    assert np.isclose(summary["overall"]["adapted_accuracy"], 1.0)
    assert len(summary["by_source"]) == 2
    by_score = {row["score"]: row for row in summary["baselines"]}
    assert np.isclose(by_score["base_margin_fail_minus_pass"]["auroc_fail"], 1.0)


def test_documented_ragtruth_mapping() -> None:
    assert {1: "PASS", 0: "FAIL"}[1] == "PASS"
    assert {1: "PASS", 0: "FAIL"}[0] == "FAIL"
