from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build deterministic HaluBench ID samples for prompt/truncation diagnostics.")
    parser.add_argument("--per-input-csv", type=str, required=True)
    parser.add_argument("--output-path", type=str, required=True)
    parser.add_argument("--per-source", type=int, default=40)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--mode", type=str, default="mixed", choices=["mixed", "truncated", "not_truncated"])
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    frame = pd.read_csv(args.per_input_csv)
    parts = []
    for _, source_frame in frame.groupby("source_ds", sort=True):
        if args.mode == "truncated":
            source_frame = source_frame[source_frame["was_truncated"].astype(int) == 1]
        elif args.mode == "not_truncated":
            source_frame = source_frame[source_frame["was_truncated"].astype(int) == 0]
        if source_frame.empty:
            continue
        n = min(int(args.per_source), len(source_frame))
        parts.append(source_frame.sample(n=n, random_state=int(args.seed)))
    sampled = pd.concat(parts, ignore_index=True) if parts else frame.iloc[0:0]
    out = Path(args.output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(sampled["id"].astype(str).tolist()) + "\n", encoding="utf-8")
    print(f"wrote {len(sampled)} ids to {out}")


if __name__ == "__main__":
    main()
