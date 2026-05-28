from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from manifold_pipeline.mmlu_projection import _split_train_selection_indices


def test_split_train_selection_indices_is_disjoint_and_complete() -> None:
    labels = np.asarray([0, 1, 2, 3] * 10, dtype=np.int32)
    train_idx, selection_idx = _split_train_selection_indices(labels, train_fraction=0.75, seed=7)

    assert len(train_idx) + len(selection_idx) == len(labels)
    assert set(train_idx.tolist()).isdisjoint(set(selection_idx.tolist()))
    assert sorted(np.concatenate([train_idx, selection_idx]).tolist()) == list(range(len(labels)))
    assert len(train_idx) > len(selection_idx)
