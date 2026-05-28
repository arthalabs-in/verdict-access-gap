from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from manifold_pipeline.readout_lora_mc_eval import run_readout_lora_mc_evaluation


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run base-vs-adapted readout-LoRA evaluation on MMLU and MMLU-Pro.")
    parser.add_argument("--model-config", type=str, default="configs/law_panel/qwen35_0p8b_base.yaml")
    parser.add_argument("--adapter-summary", type=str, default="outputs/readout_lora_qwen35_0p8b_base/summary.json")
    parser.add_argument("--adapter-state", type=str, default="outputs/readout_lora_qwen35_0p8b_base/adapter_state.pt")
    parser.add_argument("--output-dir", type=str, default="outputs/readout_lora_mc_eval_qwen35_0p8b_base")
    parser.add_argument("--max-mmlu-test", type=int, default=0, help="Optional cap on regular MMLU test examples. 0 means full split.")
    parser.add_argument("--max-mmlu-pro-test", type=int, default=0, help="Optional cap on MMLU-Pro test examples. 0 means full split.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_readout_lora_mc_evaluation(
        model_config_path=args.model_config,
        adapter_summary_path=args.adapter_summary,
        adapter_state_path=args.adapter_state,
        output_dir=args.output_dir,
        max_mmlu_test=int(args.max_mmlu_test),
        max_mmlu_pro_test=int(args.max_mmlu_pro_test),
    )


if __name__ == "__main__":
    main()
