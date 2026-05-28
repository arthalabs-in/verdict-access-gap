from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from manifold_pipeline.readout_lora import load_readout_lora_config, run_readout_lora_experiment


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the verdict readout LoRA experiment.")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/benchmarks/readout_lora_qwen25_1p5b.yaml",
        help="YAML config for the readout LoRA experiment.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_readout_lora_config(args.config)
    run_readout_lora_experiment(config)


if __name__ == "__main__":
    main()
