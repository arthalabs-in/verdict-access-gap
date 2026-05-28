from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from manifold_pipeline.cross_benchmark_transfer import CrossBenchmarkTransferConfig, run_cross_benchmark_transfer_suite


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a HaluBench readout adapter on external hallucination/correctness datasets.")
    parser.add_argument("--model-config", type=str, default="configs/law_panel/qwen35_0p8b_base.yaml")
    parser.add_argument("--model-path", type=str, default="")
    parser.add_argument("--adapter-state", type=str, required=True)
    parser.add_argument("--adapter-summary", type=str, required=True)
    parser.add_argument("--output-dir", type=str, default="outputs/cross_benchmark_transfer_qwen35_0p8b_base")
    parser.add_argument("--max-samples-per-dataset", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-input-tokens", type=int, default=8192)
    parser.add_argument("--allow-download", action="store_true")
    parser.add_argument("--log-level", type=str, default="INFO")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = CrossBenchmarkTransferConfig(
        model_config_path=str(args.model_config),
        model_name_or_path=str(args.model_path),
        adapter_state_path=str(args.adapter_state),
        adapter_summary_path=str(args.adapter_summary),
        output_dir=str(args.output_dir),
        max_samples_per_dataset=int(args.max_samples_per_dataset),
        batch_size=int(args.batch_size),
        max_input_tokens=int(args.max_input_tokens),
        local_files_only=not bool(args.allow_download),
        log_level=str(args.log_level),
    )
    run_cross_benchmark_transfer_suite(cfg)


if __name__ == "__main__":
    main()
