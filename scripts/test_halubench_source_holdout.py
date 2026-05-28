from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from manifold_pipeline.halubench_source_holdout import build_source_holdout_split, _baseline_rows, _coverage_rows, _stratified_limit_rows


def test_source_holdout_split_never_trains_on_heldout_source() -> None:
    rows = []
    for source in ["halueval", "RAGTruth", "DROP"]:
        for label in ["PASS", "FAIL"]:
            for idx in range(8):
                rows.append({"id": f"{source}-{label}-{idx}", "source_ds": source, "label": label})
    split = build_source_holdout_split(rows, heldout_source="RAGTruth", seed=11, calibration_fraction=0.25)
    heldout = split[split["source_ds"].astype(str) == "RAGTruth"]
    non_heldout = split[split["source_ds"].astype(str) != "RAGTruth"]
    assert set(heldout["split"].tolist()) == {"heldout_test"}
    assert "heldout_test" not in set(non_heldout["split"].tolist())
    assert {"train", "calibration"} == set(non_heldout["split"].tolist())


def test_source_holdout_split_is_deterministic() -> None:
    rows = [{"id": str(idx), "source_ds": "a" if idx < 20 else "b", "label": "PASS" if idx % 2 else "FAIL"} for idx in range(40)]
    first = build_source_holdout_split(rows, heldout_source="b", seed=5, calibration_fraction=0.2)
    second = build_source_holdout_split(rows, heldout_source="b", seed=5, calibration_fraction=0.2)
    assert first["split"].tolist() == second["split"].tolist()


def test_stratified_limit_keeps_multiple_sources() -> None:
    rows = []
    for source in ["a", "b", "c"]:
        for label in ["PASS", "FAIL"]:
            for idx in range(20):
                rows.append({"id": f"{source}-{label}-{idx}", "source_ds": source, "label": label})
    limited = _stratified_limit_rows(rows, max_samples=30, seed=3)
    sources = {row["source_ds"] for row in limited}
    labels = {row["label"] for row in limited}
    assert sources == {"a", "b", "c"}
    assert labels == {"PASS", "FAIL"}


def test_baseline_and_coverage_rows_use_fail_risk_direction() -> None:
    frame = pd.DataFrame(
        {
            "label": ["PASS", "FAIL", "PASS", "FAIL"],
            "base_prediction_index": [0, 1, 0, 0],
            "adapted_prediction_index": [0, 1, 0, 1],
            "base_margin_fail_minus_pass": [-2.0, 2.0, -1.0, 1.0],
            "base_uncertainty": [-2.0, -2.0, -1.0, -1.0],
            "base_entropy": [0.1, 0.1, 0.5, 0.5],
            "linear_probe_score": [-3.0, 3.0, -2.0, 2.0],
            "adapted_uncertainty": [-3.0, -3.0, -2.0, -2.0],
        }
    )
    metrics = _baseline_rows(frame, ["base_margin_fail_minus_pass", "linear_probe_score"])
    assert np.isclose(metrics[0]["auroc_fail"], 1.0)
    assert np.isclose(metrics[1]["auroc_fail"], 1.0)
    coverage = _coverage_rows(frame, ["base_uncertainty", "adapted_uncertainty"])
    assert {row["coverage"] for row in coverage} == {0.2, 0.4, 0.6, 0.8, 1.0}
