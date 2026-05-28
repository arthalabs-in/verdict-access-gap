from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from manifold_pipeline.official_halubench_eval import summarize_official_halubench


def _block(frame: pd.DataFrame) -> dict[str, Any]:
    if frame.empty:
        return {"n_total": 0}
    return summarize_official_halubench(frame)["overall"]


def _flip_summary(frame: pd.DataFrame) -> dict[str, Any]:
    label = frame["label"].astype(str).str.upper()
    base_correct = frame["base_prediction"].astype(str).str.upper() == label
    adapted_correct = frame["adapted_prediction"].astype(str).str.upper() == label
    changed = frame["base_prediction"].astype(str) != frame["adapted_prediction"].astype(str)
    corrected = (~base_correct) & adapted_correct
    harmed = base_correct & (~adapted_correct)
    return {
        "n_changed_prediction": int(changed.sum()),
        "changed_prediction_rate": float(changed.mean()),
        "n_corrected_by_adapter": int(corrected.sum()),
        "n_harmed_by_adapter": int(harmed.sum()),
        "net_corrected": int(corrected.sum() - harmed.sum()),
    }


def analyze_result(per_input_csv: str | Path) -> dict[str, Any]:
    frame = pd.read_csv(per_input_csv)
    out: dict[str, Any] = {
        "overall": _block(frame),
        "flip_summary": _flip_summary(frame),
        "by_truncation": {
            "not_truncated": _block(frame[frame["was_truncated"].astype(int) == 0]),
            "truncated": _block(frame[frame["was_truncated"].astype(int) == 1]),
        },
        "by_source_and_truncation": [],
        "by_token_count_bin": [],
    }
    for source in sorted(frame["source_ds"].astype(str).unique()):
        source_frame = frame[frame["source_ds"].astype(str) == source]
        for was_truncated in [0, 1]:
            sub = source_frame[source_frame["was_truncated"].astype(int) == was_truncated]
            if sub.empty:
                continue
            out["by_source_and_truncation"].append(
                {
                    "source_ds": source,
                    "was_truncated": int(was_truncated),
                    **_block(sub),
                    **_flip_summary(sub),
                }
            )

    bins = [0, 128, 256, 512, 768, 1024, 1536, 2048, 4096, 8192]
    token_counts = frame["token_count"].astype(float).to_numpy()
    bin_ids = np.digitize(token_counts, bins, right=True)
    for idx in sorted(set(bin_ids.tolist())):
        lower = bins[idx - 1] if idx > 0 and idx - 1 < len(bins) else 0
        upper = bins[idx] if idx < len(bins) else float("inf")
        sub = frame[bin_ids == idx]
        out["by_token_count_bin"].append(
            {
                "token_count_bin": f"({lower}, {upper}]",
                **_block(sub),
                **_flip_summary(sub),
            }
        )
    return out


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze official-style HaluBench readout eval outputs.")
    parser.add_argument("--per-input-csv", type=str, required=True)
    parser.add_argument("--output-json", type=str, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = analyze_result(args.per_input_csv)
    out = Path(args.output_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, ensure_ascii=True), encoding="utf-8")
    print(json.dumps(result["overall"], indent=2))
    print(json.dumps(result["flip_summary"], indent=2))


if __name__ == "__main__":
    main()
