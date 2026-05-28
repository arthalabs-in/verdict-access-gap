from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from manifold_pipeline.readout_lora_chat import SideBySideVerdictChat, load_side_by_side_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Interactive side-by-side base vs readout-adapted verdict tester.")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/benchmarks/readout_side_by_side_qwen35_0p8b_base.yaml",
        help="YAML config selecting the base model and adapter to compare.",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default="",
        help="Optional single prompt. If omitted, run interactive mode.",
    )
    return parser.parse_args()


def _print_result(result: dict) -> None:
    base = result["base"]
    adapted = result["adapted"]
    print()
    print("Base")
    print(f"  choice: {base['choice']}")
    print(f"  p(A)={base['prob_a']:.4f}  p(B)={base['prob_b']:.4f}")
    print(f"  completion: {base['completion']}")
    print()
    print("Adapted")
    print(f"  choice: {adapted['choice']}")
    print(f"  p(A)={adapted['prob_a']:.4f}  p(B)={adapted['prob_b']:.4f}")
    print(f"  delta_margin: {adapted['delta_margin']:.4f}")
    print(f"  completion: {adapted['completion']}")
    print()


def main() -> None:
    args = parse_args()
    cfg = load_side_by_side_config(args.config)
    chat = SideBySideVerdictChat(cfg)
    print(f"Loaded {cfg.name}")
    print("This tester now uses an instruct/chat prompt format with rolling conversation history.")
    print("It is still designed for binary A/B groundedness-style questions, but you can talk to it turn by turn.")
    print("Type 'reset' to clear history. Type 'exit' or 'quit' to stop.")

    base_history: list[dict[str, str]] = []
    adapted_history: list[dict[str, str]] = []
    if args.prompt.strip():
        _print_result(chat.compare(args.prompt, base_history=base_history, adapted_history=adapted_history))
        return

    while True:
        try:
            prompt = input("\nYou> ")
        except EOFError:
            break
        if not prompt:
            continue
        command = prompt.strip().lower()
        if command in {"exit", "quit"}:
            break
        if command == "reset":
            base_history.clear()
            adapted_history.clear()
            print("Conversation history cleared.")
            continue
        result = chat.compare(prompt, base_history=base_history, adapted_history=adapted_history)
        _print_result(result)
        base_history.append({"role": "user", "content": prompt})
        base_history.append({"role": "assistant", "content": result["base"]["completion"]})
        adapted_history.append({"role": "user", "content": prompt})
        adapted_history.append({"role": "assistant", "content": result["adapted"]["completion"]})


if __name__ == "__main__":
    main()
