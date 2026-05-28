from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from manifold_pipeline.config import load_config
from manifold_pipeline.icas import SteeringMLP, _build_gate_bundle_with_fallback, _build_gate_bundle_with_fallback as _build_gate, _entropy_from_logits, _margin_and_probs_from_frame, _predict_icas_batched
from manifold_pipeline.logging_utils import setup_logging
from manifold_pipeline.model_probe import ModelProbe
from manifold_pipeline.pglac import _build_halubench_matched_pool, _capture_bundle, _policy_metrics, _prepare_gate_scores
from manifold_pipeline.evidence_readout import _write_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate ICAS V1 residual steering after removing top-1 PC.")
    parser.add_argument("--config", type=str, default="configs/experiment_qwen25_1p5b_clean_bs4.yaml")
    parser.add_argument("--source-output", type=str, default="outputs/clean_run_bs4")
    parser.add_argument("--evidence-output", type=str, default="outputs/evidence_readout_bs4")
    parser.add_argument("--icas-output", type=str, default="outputs/icas_full_3layers")
    parser.add_argument("--output-dir", type=str, default="outputs/icas_v1_residual_test")
    parser.add_argument("--seed", type=int, default=20260311)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_root = Path(args.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    config = load_config(args.config)
    config = replace(
        config,
        runtime=replace(
            config.runtime,
            output_dir=str(out_root),
            checkpoint_dir=str(out_root / "checkpoints"),
            figures_dir=str(out_root / "figures"),
            reports_dir=str(out_root),
            resume=False,
        ),
        model=replace(config.model, local_files_only=True),
    )
    logger = setup_logging(config.runtime.log_level, str(out_root))
    logger.info("Starting ICAS residual test. icas_output=%s output_dir=%s", args.icas_output, args.output_dir)

    model_probe = ModelProbe(config=config, logger=logger, dry_run=False)

    halu_matched, halu_diag = _build_halubench_matched_pool(args.source_output, args.evidence_output, seed=int(args.seed))
    halu_discovery = halu_matched[halu_matched["pglac_split"] == "discovery_dev"].copy().reset_index(drop=True)
    halu_calibration = halu_matched[halu_matched["pglac_split"] == "calibration"].copy().reset_index(drop=True)
    halu_confirmatory = halu_matched[halu_matched["pglac_split"] == "confirmatory_test"].copy().reset_index(drop=True)

    cache_dir = Path(args.icas_output) / "cache"
    discovery_bundle = _capture_bundle(model_probe, halu_discovery, cache_dir, "halubench_discovery", logger)
    calibration_bundle = _capture_bundle(model_probe, halu_calibration, cache_dir, "halubench_calibration", logger)
    confirmatory_bundle = _capture_bundle(model_probe, halu_confirmatory, cache_dir, "halubench_confirmatory", logger)

    gate_bundle, threshold, _ = _build_gate(discovery_bundle, calibration_bundle)
    confirmatory = _prepare_gate_scores(halu_confirmatory, confirmatory_bundle, gate_bundle, threshold)
    confirmatory["gate_hidden_vec"] = list(confirmatory_bundle.gate_hidden.astype(np.float32))
    _, base_probs = _margin_and_probs_from_frame(confirmatory)
    confirmatory["baseline_probs"] = list(base_probs)

    alpha_data = __import__('json').loads((Path(args.icas_output) / 'alpha.json').read_text())
    alpha = float(alpha_data['alpha'])
    injection_layer = int(alpha_data['injection_layer'])

    d_model = int(model_probe.hidden_size)
    steering_model = SteeringMLP(d_model=d_model).to(model_probe.device)
    steering_model.load_state_dict(torch.load(Path(args.icas_output) / 'steering_mlp.pt', map_location=model_probe.device))
    steering_model.eval()

    y = confirmatory['false_pass'].astype(int).to_numpy()
    base_pred = confirmatory['prediction_index'].astype(int).to_numpy()
    base_entropy = confirmatory['baseline_entropy'].astype(np.float32).to_numpy()
    gated_mask = confirmatory['gate_decision'].astype(int).to_numpy() == 1
    rows = [
        {"condition": "control", **_policy_metrics(y, base_pred, None, base_entropy)},
        {"condition": "detector_only_abstain", **_policy_metrics(y, base_pred, gated_mask, base_entropy)},
    ]

    per_input = confirmatory[["sample_id", "false_pass", "gate_decision", "detector_score", "detector_logit", "prediction_index", "baseline_margin", "baseline_entropy"]].copy()
    if np.any(gated_mask):
        flagged = confirmatory[gated_mask].copy().reset_index(drop=True)
        generic_rows = [
            model_probe.predict_halubench_with_hidden_intervention(prompt=str(prompt), condition="steer_escape", delta=0.2, alpha_max=1.5, random_seed=17 + idx)
            for idx, prompt in enumerate(flagged['prompt'].astype(str).tolist())
        ]
        generic_pred = base_pred.copy()
        generic_entropy = base_entropy.copy()
        generic_pred[gated_mask] = np.asarray([int(row['prediction_index']) for row in generic_rows], dtype=np.int32)
        generic_logits = np.asarray([[float(row.get('logit_negative', 0.0)), float(row.get('logit_positive', 0.0))] for row in generic_rows], dtype=np.float32)
        generic_entropy[gated_mask] = _entropy_from_logits(generic_logits)
        rows.append({"condition": "generic_head_diff_steer", **_policy_metrics(y, generic_pred, None, generic_entropy)})

        h17 = torch.tensor(np.stack(flagged['gate_hidden_vec'].to_list(), axis=0), dtype=torch.float32, device=model_probe.device)
        with torch.no_grad():
            v = steering_model(h17)
        vecs = v.detach().cpu().numpy().astype(np.float64)
        vecs_centered = vecs - np.mean(vecs, axis=0, keepdims=True)
        _, _, vh = np.linalg.svd(vecs_centered, full_matrices=False)
        pc1 = vh[0].astype(np.float32)
        proj = (vecs @ pc1).reshape(-1, 1) * pc1.reshape(1, -1)
        residual = vecs - proj
        residual_t = torch.tensor(residual.astype(np.float32), dtype=torch.float32, device=model_probe.device)
        icas = _predict_icas_batched(
            model_probe=model_probe,
            prompts=flagged['prompt'].astype(str).tolist(),
            additions=(alpha * residual_t),
            injection_layer=injection_layer,
            batch_size=16,
        )
        res_pred = base_pred.copy()
        res_entropy = base_entropy.copy()
        res_margin = confirmatory['baseline_margin'].astype(np.float32).to_numpy().copy()
        res_pred[gated_mask] = icas['prediction_index']
        res_entropy[gated_mask] = icas['entropy_after']
        res_margin[gated_mask] = icas['margin_after']
        rows.append({"condition": "icas_v1_residual", **_policy_metrics(y, res_pred, None, res_entropy)})

        full_additions = np.zeros((len(confirmatory), d_model), dtype=np.float32)
        full_additions[gated_mask] = (alpha * residual.astype(np.float32))
        per_input['generic_pred_after'] = generic_pred
        per_input['generic_entropy_after'] = generic_entropy
        per_input['residual_pred_after'] = res_pred
        per_input['residual_entropy_after'] = res_entropy
        per_input['residual_margin_after'] = res_margin
        per_input['residual_norm'] = np.linalg.norm(full_additions, axis=1).astype(np.float32)
        per_input['steering_gate_layer'] = np.where(gated_mask, injection_layer, np.nan)

        top1_ratio = float((np.linalg.svd(vecs_centered, full_matrices=False, compute_uv=False)[0] ** 2) / max(float(np.sum(np.linalg.svd(vecs_centered, full_matrices=False, compute_uv=False) ** 2)), 1e-9)) if vecs_centered.shape[0] >= 2 else float('nan')
        residual_ratio = {}
        if residual.shape[0] >= 2:
            _, s2, _ = np.linalg.svd(residual - np.mean(residual, axis=0, keepdims=True), full_matrices=False)
            var2 = s2 ** 2
            residual_ratio = {"explained_variance_ratio_top4": [float(x) for x in (var2 / max(float(var2.sum()), 1e-9))[:4]]}
        else:
            residual_ratio = {"explained_variance_ratio_top4": []}

        icas_row = rows[-1]
        control_fp = rows[0]['false_pass_rate']
        if abs(float(icas_row['false_pass_rate']) - float(control_fp)) < 1e-6:
            residual_verdict = 'no_effect_noise'
        elif float(icas_row['false_fail_rate']) < 0.1111111111111111 and float(icas_row['false_pass_rate']) < 0.2:
            residual_verdict = 'signal_with_lower_ff'
        else:
            residual_verdict = 'mixed'

        _write_json(out_root / 'phase1_residual_eval.json', {
            'status': 'completed',
            'source_icas_output': str(Path(args.icas_output)),
            'injection_layer': injection_layer,
            'alpha': alpha,
            'top1_pc_variance_ratio_original': top1_ratio,
            'residual_pca_top4': residual_ratio,
            'residual_verdict': residual_verdict,
            'comparison_rows': rows,
        })
    else:
        _write_json(out_root / 'phase1_residual_eval.json', {'status': 'no_gated_examples'})

    comparison = pd.DataFrame(rows)
    comparison.to_csv(out_root / 'confirmatory_comparison.csv', index=False)
    per_input.to_csv(out_root / 'per_input_margins.csv', index=False)
    _write_json(out_root / 'summary.json', {
        'status': 'completed',
        'source_icas_output': str(Path(args.icas_output)),
        'matching_diagnostics': halu_diag,
        'gate_threshold': float(threshold),
        'gate_calibration_auroc': float(gate_bundle.get('calibration_auroc', float('nan'))),
        'gate_calibration_auprc': float(gate_bundle.get('calibration_auprc', float('nan'))),
        'n_confirmatory': int(len(confirmatory)),
        'n_gated': int(gated_mask.sum()),
    })
    logger.info('ICAS residual test complete.')


if __name__ == '__main__':
    main()
