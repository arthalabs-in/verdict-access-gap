from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from manifold_pipeline.domain_dataset_download import (
    load_domain_dataset_download_config,
    run_domain_dataset_download,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download and normalize domain adaptation datasets.")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/datasets/domain_adaptation_sources.yaml",
        help="YAML config listing dataset repos, splits, and output root.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_domain_dataset_download_config(args.config)
    manifest = run_domain_dataset_download(config)
    print(f"Downloaded {len(manifest['datasets'])} datasets into {manifest['output_root']}")


if __name__ == "__main__":
    main()
