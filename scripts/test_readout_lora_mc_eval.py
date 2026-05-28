from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from manifold_pipeline.readout_lora_mc_eval import _summarize_predictions


def test_summarize_predictions_reports_accuracy_and_drift() -> None:
    answer_index = np.asarray([0, 1, 2, 1], dtype=np.int32)
    base_prediction_index = np.asarray([0, 0, 2, 3], dtype=np.int32)
    adapted_prediction_index = np.asarray([1, 1, 2, 1], dtype=np.int32)

    summary = _summarize_predictions(
        answer_index=answer_index,
        base_prediction_index=base_prediction_index,
        adapted_prediction_index=adapted_prediction_index,
    )

    assert summary["overall"]["base_accuracy"] == 0.5
    assert summary["overall"]["adapted_accuracy"] == 0.75
    assert summary["overall"]["changed_predictions"] == 3
    assert summary["gold_ab_subset"]["n"] == 3
    assert summary["gold_ab_subset"]["base_accuracy"] == (1.0 / 3.0)
    assert summary["gold_ab_subset"]["adapted_accuracy"] == (2.0 / 3.0)
    assert summary["choice_drift"]["changed_to_ab"] == 1
    assert summary["choice_drift"]["changed_from_ab"] == 0
