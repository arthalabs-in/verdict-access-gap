from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from .pglac import _build_halubench_matched_pool as _private_build_halubench_matched_pool


def build_halubench_matched_pool(source_output: str | Path, evidence_output_dir: str | Path, seed: int) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Public wrapper around the HaluBench matched-pool builder.

    The shared helper keeps workspace code from depending on a private
    intervention module symbol directly.
    """

    return _private_build_halubench_matched_pool(source_output, evidence_output_dir, seed)
