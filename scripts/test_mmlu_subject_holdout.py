from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from manifold_pipeline.mmlu_subject_holdout import (
    _accuracy_summary,
    build_subject_holdout_indices,
    mmlu_subject_group,
)


def test_mmlu_subject_group_maps_known_subjects() -> None:
    assert mmlu_subject_group("abstract_algebra") == "stem"
    assert mmlu_subject_group("high_school_world_history") == "humanities"
    assert mmlu_subject_group("professional_law") == "law_business"
    assert mmlu_subject_group("clinical_knowledge") == "medicine"
    assert mmlu_subject_group("unknown_subject") == "other"


def test_build_subject_holdout_indices_excludes_heldout_group_from_train_and_selection() -> None:
    frame = pd.DataFrame(
        {
            "subject": [
                "abstract_algebra",
                "college_physics",
                "professional_law",
                "clinical_knowledge",
                "high_school_world_history",
            ],
            "answer_index": [0, 1, 2, 3, 0],
        }
    )
    split = build_subject_holdout_indices(frame, heldout_group="stem")
    heldout_subjects = set(frame.iloc[split.heldout_idx]["subject"].tolist())
    train_subjects = set(frame.iloc[split.train_idx]["subject"].tolist())
    selection_subjects = set(frame.iloc[split.selection_idx]["subject"].tolist())
    assert heldout_subjects == {"abstract_algebra", "college_physics"}
    assert not heldout_subjects & train_subjects
    assert not heldout_subjects & selection_subjects
    assert len(split.train_idx) + len(split.selection_idx) + len(split.heldout_idx) == len(frame)


def test_accuracy_summary_reports_delta_and_changed_predictions() -> None:
    y = np.asarray([0, 1, 2, 3])
    base = np.asarray([0, 0, 2, 0])
    adapted = np.asarray([0, 1, 2, 0])
    summary = _accuracy_summary(y, base, adapted)
    assert summary["base_accuracy"] == 0.5
    assert summary["adapted_accuracy"] == 0.75
    assert summary["accuracy_delta"] == 0.25
    assert summary["changed_predictions"] == 1
