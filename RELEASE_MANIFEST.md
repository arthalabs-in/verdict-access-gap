# GitHub Release Manifest

This repo should publish the research core: code, configs, docs, and small result summaries. It should not publish heavyweight activation caches, downloaded datasets, model artifacts, nested checkouts, or local scratch files.

## Include

- `README.md`, `FINDINGS.md`, `QWEN35_VERDICT_ACCESS_REPLICATION.md`, `IMPACT_AND_NEXT_DIRECTION.md`, and other top-level research notes that explain the verdict-access result and negative intervention results.
- `src/manifold_pipeline/` for the implementation.
- `scripts/` for runnable experiments, tests, and cached-result recomputation utilities.
- `configs/` for experiment configuration.
- `requirements.txt` for dependency setup.
- `artifacts/detectors/halubench_layer17_logistic_v1.*` because the files are tiny and are referenced by public selective-suite configs.
- `results/` for curated small JSON/CSV evidence copied out of generated outputs.

## Exclude

- `outputs/` - generated run directories, activation caches, checkpoint state, and large `.npz` artifacts.
- Other generated model artifacts or checkpoints. Keep only the tiny frozen detector currently referenced by configs.
- `data/domain_adaptation/` - downloaded benchmark/domain data.
- `external/` - nested third-party checkout, including its `.git` directory.
- `tmp/`, `.pytest_cache/`, `tmp_*.txt`, `test.java`, and local Windows shortcuts.

## Current Public Claim

The publishable claim is narrow: hidden states contain a stronger unsupportedness/correctness signal than the model's native final verdict readout expresses. Detector + abstain is the strongest operational policy in this repo. The intervention/editor lines are included as meaningful negative results, not as solved selective editing.

## Private Or Large Evidence

The full `outputs/` folder is about 7 GB and should stay local. If a reviewer asks for deeper evidence, share selected run directories or activation caches privately instead of committing them to GitHub.
