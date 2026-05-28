from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from manifold_pipeline.workspaces.domain_readout.eval_mmlu import run_domain_readout_mmlu_eval


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a domain-readout adapter on MMLU and optionally MMLU-Pro.")
    parser.add_argument("--workspace-config", type=str, default="configs/workspaces/domain_readout_qwen35_0p8b_base.yaml")
    parser.add_argument("--adapter-name", type=str, default="unified")
    parser.add_argument("--output-dir", type=str, default="")
    parser.add_argument("--max-mmlu-test", type=int, default=0, help="Optional cap on MMLU test examples. 0 means full split.")
    parser.add_argument("--max-mmlu-pro-test", type=int, default=-1, help="Optional cap on MMLU-Pro test examples. Negative skips MMLU-Pro.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir or f"outputs/workspaces/domain_readout_qwen35_0p8b_base/mmlu_eval_{args.adapter_name}"
    run_domain_readout_mmlu_eval(
        workspace_config_path=args.workspace_config,
        adapter_name=args.adapter_name,
        output_dir=output_dir,
        max_mmlu_test=int(args.max_mmlu_test),
        max_mmlu_pro_test=int(args.max_mmlu_pro_test),
    )


if __name__ == "__main__":
    main()
