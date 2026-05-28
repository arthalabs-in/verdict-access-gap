from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from manifold_pipeline.correctness_access import load_correctness_access_config, run_correctness_access_benchmark


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the MMLU -> MMLU-Pro correctness-access benchmark.")
    parser.add_argument("--config", type=str, default="configs/benchmarks/correctness_access_qwen35_0p8b_base.yaml")
    parser.add_argument("--max-mmlu-train", type=int, default=-1, help="Override train cap when >= 0.")
    parser.add_argument("--max-mmlu-validation", type=int, default=-1, help="Override validation cap when >= 0.")
    parser.add_argument("--max-mmlu-test", type=int, default=-1, help="Override MMLU test cap when >= 0.")
    parser.add_argument("--max-mmlu-pro-test", type=int, default=-1, help="Override MMLU-Pro test cap when >= 0.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_correctness_access_config(args.config)
    if int(args.max_mmlu_train) >= 0:
        cfg.max_mmlu_train = int(args.max_mmlu_train)
    if int(args.max_mmlu_validation) >= 0:
        cfg.max_mmlu_validation = int(args.max_mmlu_validation)
    if int(args.max_mmlu_test) >= 0:
        cfg.max_mmlu_test = int(args.max_mmlu_test)
    if int(args.max_mmlu_pro_test) >= 0:
        cfg.max_mmlu_pro_test = int(args.max_mmlu_pro_test)
    run_correctness_access_benchmark(cfg)


if __name__ == "__main__":
    main()
