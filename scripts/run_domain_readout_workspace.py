from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from manifold_pipeline.workspaces.domain_readout import load_domain_readout_config, run_domain_readout_workspace


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train signal-gated conversational readout LoRAs by domain and unified.")
    parser.add_argument("--config", type=str, default="configs/workspaces/domain_readout_qwen35_0p8b_base.yaml")
    parser.add_argument("--train-steps", type=int, default=-1, help="Override training steps when >= 0.")
    parser.add_argument("--max-train-examples", type=int, default=-1, help="Override per-domain train cap when >= 0.")
    parser.add_argument("--max-eval-examples", type=int, default=-1, help="Override per-domain eval cap when >= 0.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_domain_readout_config(args.config)
    if int(args.train_steps) >= 0:
        config.train_steps = int(args.train_steps)
    if int(args.max_train_examples) >= 0:
        for domain in config.domains or []:
            domain.max_train_examples = int(args.max_train_examples)
    if int(args.max_eval_examples) >= 0:
        for domain in config.domains or []:
            domain.max_eval_examples = int(args.max_eval_examples)
    run_domain_readout_workspace(config)


if __name__ == "__main__":
    main()
