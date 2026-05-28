from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from manifold_pipeline.official_halubench_train import _split_rows, _summarize_splits


def test_split_rows_is_stratified_and_deterministic() -> None:
    rows = []
    for source in ["a", "b"]:
        for label in ["PASS", "FAIL"]:
            for idx in range(10):
                rows.append({"id": f"{source}-{label}-{idx}", "source_ds": source, "label": label})
    first = _split_rows(rows, seed=7, train_fraction=0.6, calibration_fraction=0.2)
    second = _split_rows(rows, seed=7, train_fraction=0.6, calibration_fraction=0.2)
    assert first["split"].tolist() == second["split"].tolist()
    counts = first.groupby(["source_ds", "label", "split"]).size().unstack(fill_value=0)
    assert set(counts.columns) == {"calibration", "heldout_test", "train"}
    assert (counts["train"] == 6).all()
    assert (counts["calibration"] == 2).all()
    assert (counts["heldout_test"] == 2).all()


def test_summarize_splits_reports_heldout() -> None:
    frame = pd.DataFrame(
        {
            "split": ["train", "calibration", "heldout_test", "heldout_test"],
            "source_ds": ["a", "a", "a", "b"],
            "label": ["PASS", "FAIL", "PASS", "FAIL"],
            "base_prediction_index": [0, 0, 0, 0],
            "adapted_prediction_index": [0, 1, 0, 1],
            "base_margin_fail_minus_pass": [-1.0, -0.2, -1.2, -0.1],
            "adapted_margin_fail_minus_pass": [-1.1, 0.5, -1.3, 0.7],
            "token_count": [20, 30, 40, 50],
            "was_truncated": [0, 0, 0, 1],
        }
    )
    summary = _summarize_splits(frame)
    heldout = next(row for row in summary["by_split"] if row["split"] == "heldout_test")
    assert heldout["base_accuracy"] == 0.5
    assert heldout["adapted_accuracy"] == 1.0
    assert len(summary["heldout_by_source"]) == 2
