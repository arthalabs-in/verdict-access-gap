from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from manifold_pipeline.official_halubench_eval import OfficialHaluBenchEvalConfig, run_official_halubench_eval


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run full-dataset official-style HaluBench evaluation for a base model and readout-LoRA adapter.")
    parser.add_argument("--model-config", type=str, default="configs/law_panel/qwen25_1p5b.yaml")
    parser.add_argument("--model-path", type=str, default="")
    parser.add_argument("--adapter-state", type=str, default="outputs/readout_lora_qwen25_1p5b/adapter_state.pt")
    parser.add_argument("--adapter-summary", type=str, default="outputs/readout_lora_qwen25_1p5b/summary.json")
    parser.add_argument("--output-dir", type=str, default="outputs/official_halubench_readout_qwen25_1p5b")
    parser.add_argument("--sample-ids-path", type=str, default="")
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-input-tokens", type=int, default=8192)
    parser.add_argument("--prompt-style", type=str, default="ab", choices=["ab", "pass_fail"])
    parser.add_argument("--verdict-token-style", type=str, default="ab", choices=["ab", "pass_fail"])
    parser.add_argument("--allow-download", action="store_true", help="Allow Hugging Face model downloads instead of requiring a local snapshot.")
    parser.add_argument("--log-level", type=str, default="INFO")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = OfficialHaluBenchEvalConfig(
        model_config_path=str(args.model_config),
        model_name_or_path=str(args.model_path),
        adapter_state_path=str(args.adapter_state),
        adapter_summary_path=str(args.adapter_summary),
        output_dir=str(args.output_dir),
        sample_ids_path=str(args.sample_ids_path),
        max_samples=int(args.max_samples),
        batch_size=int(args.batch_size),
        max_input_tokens=int(args.max_input_tokens),
        prompt_style=str(args.prompt_style),
        verdict_token_style=str(args.verdict_token_style),
        local_files_only=not bool(args.allow_download),
        log_level=str(args.log_level),
    )
    run_official_halubench_eval(cfg)


if __name__ == "__main__":
    main()
