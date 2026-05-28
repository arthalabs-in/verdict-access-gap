from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from manifold_pipeline.workspaces.domain_readout.chat import SideBySideDomainReadoutChat


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Interactive side-by-side chat for base vs domain-readout-adapted model.")
    parser.add_argument("--workspace-config", type=str, default="configs/workspaces/domain_readout_qwen35_0p8b_base.yaml")
    parser.add_argument("--adapter-name", type=str, default="unified")
    parser.add_argument("--system-prompt", type=str, default="You are a helpful assistant.")
    parser.add_argument("--max-history-turns", type=int, default=6)
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--prompt", type=str, default="", help="Optional one-shot prompt. If empty, run interactive mode.")
    return parser.parse_args()


def _print_result(result: dict) -> None:
    print()
    print("Base")
    print(f"  completion: {result['base']['completion']}")
    print(f"  tokens: {result['base']['token_count']}  finish: {result['base']['finish_reason']}")
    print()
    print("Adapted")
    print(f"  completion: {result['adapted']['completion']}")
    print(f"  tokens: {result['adapted']['token_count']}  finish: {result['adapted']['finish_reason']}")
    print(f"  mean_gate: {result['adapted']['mean_gate']:.4f}  mean_risk: {result['adapted']['mean_risk']:.4f}  mean_delta_norm: {result['adapted']['mean_delta_norm']:.6f}")
    print()


def main() -> None:
    args = parse_args()
    chat = SideBySideDomainReadoutChat(
        workspace_config_path=args.workspace_config,
        adapter_name=args.adapter_name,
        system_prompt=args.system_prompt,
        max_history_turns=args.max_history_turns,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
    )
    print(f"Loaded adapter '{args.adapter_name}' from {args.workspace_config}")
    print("This is a real conversational side-by-side runner for the domain-readout adapter.")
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
        if not prompt.strip():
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
