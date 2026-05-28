from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from manifold_pipeline.mmlu_subject_holdout import MMLUSubjectHoldoutConfig, run_mmlu_subject_holdout_suite


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run MMLU subject-group holdout readout-adapter suite.")
    parser.add_argument("--model-config", type=str, default="configs/law_panel/qwen35_0p8b_base.yaml")
    parser.add_argument("--model-path", type=str, default="")
    parser.add_argument("--output-dir", type=str, default="outputs/mmlu_subject_holdout_qwen35_0p8b_base")
    parser.add_argument("--max-mmlu-train", type=int, default=12000)
    parser.add_argument("--max-mmlu-validation", type=int, default=1531)
    parser.add_argument("--max-mmlu-test", type=int, default=4000)
    parser.add_argument("--candidate-layer", type=int, default=-1)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--train-steps", type=int, default=800)
    parser.add_argument("--train-batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=0.01)
    parser.add_argument("--stability-weight", type=float, default=0.001)
    parser.add_argument("--eval-every", type=int, default=25)
    parser.add_argument("--log-level", type=str, default="INFO")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = MMLUSubjectHoldoutConfig(
        model_config_path=str(args.model_config),
        model_name_or_path=str(args.model_path),
        output_dir=str(args.output_dir),
        max_mmlu_train=int(args.max_mmlu_train),
        max_mmlu_validation=int(args.max_mmlu_validation),
        max_mmlu_test=int(args.max_mmlu_test),
        candidate_layer=int(args.candidate_layer),
        rank=int(args.rank),
        train_steps=int(args.train_steps),
        train_batch_size=int(args.train_batch_size),
        learning_rate=float(args.learning_rate),
        stability_weight=float(args.stability_weight),
        eval_every=int(args.eval_every),
        log_level=str(args.log_level),
    )
    run_mmlu_subject_holdout_suite(cfg)


if __name__ == "__main__":
    main()
