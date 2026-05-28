from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from manifold_pipeline.official_halubench_train import OfficialHaluBenchTrainConfig, run_official_halubench_train


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a fresh readout LoRA on actual PatronusAI/HaluBench rows.")
    parser.add_argument("--model-config", type=str, default="configs/law_panel/qwen35_0p8b_base.yaml")
    parser.add_argument("--model-path", type=str, default="")
    parser.add_argument("--output-dir", type=str, default="outputs/official_halubench_fresh_readout_lora_qwen35_0p8b_base")
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--max-input-tokens", type=int, default=1024)
    parser.add_argument("--capture-batch-size", type=int, default=1)
    parser.add_argument("--prompt-style", type=str, default="pass_fail", choices=["ab", "pass_fail"])
    parser.add_argument("--verdict-token-style", type=str, default="pass_fail", choices=["ab", "pass_fail"])
    parser.add_argument("--layer-index", type=int, default=-1)
    parser.add_argument("--seed", type=int, default=20260428)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--train-steps", type=int, default=600)
    parser.add_argument("--train-batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=0.01)
    parser.add_argument("--stability-weight", type=float, default=0.001)
    parser.add_argument("--hidden-dropout", type=float, default=0.0)
    parser.add_argument("--eval-every", type=int, default=25)
    parser.add_argument("--allow-download", action="store_true")
    parser.add_argument("--log-level", type=str, default="INFO")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = OfficialHaluBenchTrainConfig(
        model_config_path=str(args.model_config),
        model_name_or_path=str(args.model_path),
        output_dir=str(args.output_dir),
        max_samples=int(args.max_samples),
        max_input_tokens=int(args.max_input_tokens),
        capture_batch_size=int(args.capture_batch_size),
        prompt_style=str(args.prompt_style),
        verdict_token_style=str(args.verdict_token_style),
        layer_index=int(args.layer_index),
        seed=int(args.seed),
        rank=int(args.rank),
        train_steps=int(args.train_steps),
        train_batch_size=int(args.train_batch_size),
        learning_rate=float(args.learning_rate),
        stability_weight=float(args.stability_weight),
        hidden_dropout=float(args.hidden_dropout),
        eval_every=int(args.eval_every),
        local_files_only=not bool(args.allow_download),
        log_level=str(args.log_level),
    )
    run_official_halubench_train(cfg)


if __name__ == "__main__":
    main()
