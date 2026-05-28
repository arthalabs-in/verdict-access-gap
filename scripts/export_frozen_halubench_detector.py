from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from manifold_pipeline.pglac import _build_halubench_matched_pool, _fit_logistic_bundle, _predict_logistic_bundle


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export the frozen HaluBench layer-17 detector artifact.")
    parser.add_argument("--source-output", type=str, default="outputs/clean_run_bs4")
    parser.add_argument("--evidence-output", type=str, default="outputs/evidence_readout_bs4")
    parser.add_argument("--cache-dir", type=str, default="outputs/selective_prediction_live/live_captures")
    parser.add_argument("--output", type=str, default="artifacts/detectors/halubench_layer17_logistic_v1.npz")
    parser.add_argument("--metadata-output", type=str, default="artifacts/detectors/halubench_layer17_logistic_v1.json")
    parser.add_argument("--seed", type=int, default=20260311)
    parser.add_argument("--tau", type=float, default=0.2191637183224948)
    parser.add_argument("--gate-layer", type=int, default=17)
    return parser.parse_args()


def _hidden_in_frame_order(cache_path: Path, frame) -> np.ndarray:
    with np.load(cache_path, allow_pickle=False) as data:
        sample_ids = [str(x) for x in data["sample_ids"].tolist()]
        hidden = data["gate_hidden"].astype(np.float32)
    hidden_by_id = {sample_id: hidden[idx] for idx, sample_id in enumerate(sample_ids)}
    ordered = []
    missing = []
    for sample_id in frame["sample_id"].astype(str).tolist():
        row = hidden_by_id.get(sample_id)
        if row is None:
            missing.append(sample_id)
            continue
        ordered.append(row)
    if missing:
        raise RuntimeError(f"Missing cached detector activations for sample_ids: {missing[:5]}")
    return np.stack(ordered, axis=0).astype(np.float32)


def _safe_metric(fn, y_true, y_score):
    if len(set(int(v) for v in y_true.tolist())) < 2:
        return None
    return float(fn(y_true, y_score))


def main() -> None:
    args = parse_args()
    out_path = Path(args.output)
    meta_path = Path(args.metadata_output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.parent.mkdir(parents=True, exist_ok=True)

    matched, diagnostics = _build_halubench_matched_pool(args.source_output, args.evidence_output, seed=int(args.seed))
    discovery = matched[matched["pglac_split"] == "discovery_dev"].copy().reset_index(drop=True)
    calibration = matched[matched["pglac_split"] == "calibration"].copy().reset_index(drop=True)

    discovery_hidden = _hidden_in_frame_order(Path(args.cache_dir) / "halubench_discovery_captures.npz", discovery)
    calibration_hidden = _hidden_in_frame_order(Path(args.cache_dir) / "halubench_calibration_captures.npz", calibration)

    y_discovery = discovery["false_pass"].astype(int).to_numpy()
    y_calibration = calibration["false_pass"].astype(int).to_numpy()
    bundle = _fit_logistic_bundle(discovery_hidden, y_discovery)
    cal_probs, cal_logits = _predict_logistic_bundle(bundle, calibration_hidden)

    np.savez(
        out_path,
        mean=bundle["mean"].astype(np.float32),
        scale=bundle["scale"].astype(np.float32),
        coef=bundle["clf"].coef_.reshape(-1).astype(np.float32),
        intercept=bundle["clf"].intercept_.reshape(-1).astype(np.float32),
        threshold=np.asarray([float(args.tau)], dtype=np.float32),
        gate_layer=np.asarray([int(args.gate_layer)], dtype=np.int32),
    )

    metadata = {
        "type": "halubench_layer17_logistic",
        "source_output": str(args.source_output),
        "evidence_output": str(args.evidence_output),
        "cache_dir": str(args.cache_dir),
        "seed": int(args.seed),
        "threshold": float(args.tau),
        "gate_layer": int(args.gate_layer),
        "discovery_rows": int(len(discovery)),
        "calibration_rows": int(len(calibration)),
        "calibration_auroc": _safe_metric(roc_auc_score, y_calibration, cal_probs),
        "calibration_auprc": _safe_metric(average_precision_score, y_calibration, cal_probs),
        "diagnostics": diagnostics,
        "calibration_logit_mean": float(np.mean(cal_logits)),
    }
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps({"artifact": str(out_path), "metadata": str(meta_path), **metadata}, indent=2))


if __name__ == "__main__":
    main()
