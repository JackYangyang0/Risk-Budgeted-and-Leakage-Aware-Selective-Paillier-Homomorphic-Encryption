#!/usr/bin/env python3
"""Attack the actual Proposed mask and fixed-point output.

Threat model: an adversary observes the selected field identities, all public
fields, and the released decision score; knows the fitted model and quantization
parameters; and owns labelled auxiliary records.  This is an output-observing
worst-case analysis, not a claim that the server alone receives decrypted scores.
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
VENDOR = HERE / "vendor"
if VENDOR.is_dir():
    sys.path.insert(0, str(VENDOR))

import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--project-root", type=Path,
                    default=HERE.parents[1] / "ppcredit_experiment_v3_1")
    ap.add_argument("--dataset", choices=["german", "default", "both"], default="both")
    ap.add_argument("--mode", choices=["direct", "select-k"], default="select-k")
    ap.add_argument("--output-dir", type=Path, default=HERE / "results")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--budget-ratio", type=float, default=0.50)
    ap.add_argument("--high-coverage-eta", type=float, default=0.50)
    ap.add_argument("--k-min", type=int, default=8,
                    help="Use only in direct mode; matches the manuscript default.")
    ap.add_argument("--candidate-k", type=str, default="1,2,3,4,5,6,7,8,9,10,11,12")
    ap.add_argument("--max-leakage-gain", type=float, default=0.05,
                    help="Maximum per-field validation ASR gain upper CI, not a safety guarantee.")
    ap.add_argument("--dev-fraction", type=float, default=0.25)
    ap.add_argument("--x-scale", type=int, default=1000)
    ap.add_argument("--w-scale", type=int, default=1000)
    ap.add_argument("--bootstrap", type=int, default=400)
    ap.add_argument("--nonlinear", action="store_true",
                    help="Also run a nonlinear diagnostic; Ridge is used for k selection.")
    ap.add_argument("--paillier-check", action="store_true",
                    help="Verify a tiny stratified sample with the original Paillier scorer.")
    return ap.parse_args()


def setup_source(project_root: Path) -> None:
    if not (project_root / "ppcredit" / "data.py").is_file():
        raise FileNotFoundError(f"Original experiment package missing: {project_root}")
    sys.path.insert(0, str(project_root.resolve()))


def mask_for(bundle, risk, costs, k: int, args):
    from ppcredit.mask import optimize_budget_mask

    # Match the published optimizer call exactly.  The quantized effective k is
    # separately checked and reported; the published code uses real-valued w != 0.
    return optimize_budget_mask(
        R=risk.R, costs=costs, budget_ratio=args.budget_ratio,
        high_mask=risk.high_mask,
        nonzero_weight_mask=np.abs(bundle.weights) > 1e-12,
        k_min=k, high_coverage_eta=args.high_coverage_eta,
    )


def visible_view(X: np.ndarray, w: np.ndarray, b: float,
                 mask: np.ndarray, sx: int, sw: int):
    from ppcredit.score import quantize

    Xq, wq = quantize(X, w, sx, sw)
    public = ~mask
    # Xq and wq are bounded for these data, but object arithmetic avoids hidden
    # int64 overflow if this script is reused with a larger fixed-point scale.
    total_q = np.asarray(Xq, dtype=object) @ np.asarray(wq, dtype=object)
    low_q = (np.asarray(Xq[:, public], dtype=object)
             @ np.asarray(wq[public], dtype=object))
    released_score = np.asarray(total_q, dtype=float) / float(sx * sw) + b
    if np.max(np.abs(np.asarray(total_q, dtype=float)), initial=0) >= 2**52:
        raise ValueError("Fixed-point sum too large for exact float score recovery")
    # This is what the output-observing adversary can reconstruct from the
    # published score and the public contributions, not a hidden test label.
    recovered_total_q = np.rint((released_score - b) * float(sx * sw)).astype(np.int64)
    high_q = recovered_total_q - np.asarray(low_q, dtype=np.int64)
    direct_high_q = (np.asarray(Xq[:, mask], dtype=object)
                     @ np.asarray(wq[mask], dtype=object))
    if not np.array_equal(high_q, np.asarray(direct_high_q, dtype=np.int64)):
        raise AssertionError("Residual is not the quantized encrypted aggregate")
    return Xq, wq, released_score, high_q


def fit_predict(X_fit: np.ndarray, y_fit: np.ndarray,
                X_eval: np.ndarray, kind: str, seed: int) -> np.ndarray:
    if kind == "ridge":
        model = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    elif kind == "hgb":
        model = HistGradientBoostingRegressor(
            max_iter=90, max_leaf_nodes=15, min_samples_leaf=20,
            l2_regularization=1.0, random_state=seed,
        )
    else:
        raise ValueError(kind)
    model.fit(X_fit, y_fit)
    return model.predict(X_eval)


def attack(bundle, mask: np.ndarray, fit_idx: np.ndarray, eval_idx: np.ndarray,
           args, phase: str, kind: str):
    all_X = np.concatenate([bundle.X_train, bundle.X_test], axis=0)
    Xq, wq, score, high_q = visible_view(
        all_X, bundle.weights, bundle.intercept, mask, args.x_scale, args.w_scale)
    if len(high_q) != len(all_X):
        raise AssertionError("View length mismatch")
    public = Xq[:, ~mask].astype(float)
    augmented = np.column_stack([public, high_q.astype(float)])
    attack_targets = np.flatnonzero(mask & (wq != 0))
    rows, success_pub, success_agg = [], [], []
    for j in attack_targets:
        y_fit = Xq[fit_idx, j].astype(float)
        y_eval = Xq[eval_idx, j].astype(float)
        scale = float(np.std(y_fit))
        if scale == 0:
            continue
        center = float(np.mean(y_fit))
        target_fit = (y_fit - center) / scale
        target_eval = (y_eval - center) / scale
        p_pub = fit_predict(public[fit_idx], target_fit, public[eval_idx], kind, args.seed)
        p_agg = fit_predict(augmented[fit_idx], target_fit, augmented[eval_idx], kind, args.seed)
        ep = np.abs(target_eval - p_pub)
        ea = np.abs(target_eval - p_agg)
        sp, sa = ep <= 0.1, ea <= 0.1
        success_pub.append(sp)
        success_agg.append(sa)
        n_unique = int(np.unique(y_fit).size)
        name = bundle.feature_names[j]
        row = {
            "dataset": bundle.name, "phase": phase, "attack": kind,
            "feature_index": int(j), "feature": name,
            "categorical": name in bundle.preprocessor.categorical_cols,
            "aux_unique_values": n_unique, "quantized_weight": int(wq[j]),
            "n_aux": len(fit_idx), "n_eval": len(eval_idx),
            "public_asr_0p1sd": float(sp.mean()),
            "aggregate_asr_0p1sd": float(sa.mean()),
            "delta_asr": float(sa.mean() - sp.mean()),
            "public_mae_sd": float(ep.mean()),
            "aggregate_mae_sd": float(ea.mean()),
            "delta_mae_sd": float(ea.mean() - ep.mean()),
        }
        if n_unique <= 20:
            levels = np.unique(y_fit)
            # Snap regression guesses to observed levels; unseen test levels
            # remain errors.  These are descriptive, not calibrated classifiers.
            snap_p = levels[np.argmin(np.abs((center + scale * p_pub)[:, None] - levels), axis=1)]
            snap_a = levels[np.argmin(np.abs((center + scale * p_agg)[:, None] - levels), axis=1)]
            row["public_exact"] = float(np.mean(snap_p == y_eval))
            row["aggregate_exact"] = float(np.mean(snap_a == y_eval))
        rows.append(row)
    if not rows:
        raise ValueError(f"No varying encrypted targets for {bundle.name}")
    spm = np.column_stack(success_pub)
    sam = np.column_stack(success_agg)
    gain_by_row = np.mean(sam.astype(float) - spm.astype(float), axis=1)
    rng = np.random.default_rng(args.seed + 991)
    boot_idx = rng.integers(len(eval_idx), size=(args.bootstrap, len(eval_idx)))
    boots = np.mean(gain_by_row[boot_idx], axis=1)
    for j, row in enumerate(rows):
        feature_gain = sam[:, j].astype(float) - spm[:, j].astype(float)
        feature_boots = np.mean(feature_gain[boot_idx], axis=1)
        row["delta_asr_ci_low"] = float(np.quantile(feature_boots, 0.025))
        row["delta_asr_ci_high"] = float(np.quantile(feature_boots, 0.975))
    detail = pd.DataFrame(rows)
    summary = {
        "dataset": bundle.name, "phase": phase, "attack": kind,
        "n_aux": len(fit_idx), "n_eval": len(eval_idx),
        "n_targets": len(rows), "mask_count": int(mask.sum()),
        "effective_k": int(np.sum(mask & (wq != 0))),
        "public_asr_0p1sd": float(spm.mean()),
        "aggregate_asr_0p1sd": float(sam.mean()),
        "delta_asr": float(gain_by_row.mean()),
        "delta_asr_ci_low": float(np.quantile(boots, 0.025)),
        "delta_asr_ci_high": float(np.quantile(boots, 0.975)),
        "public_mae_sd": float(detail.public_mae_sd.mean()),
        "aggregate_mae_sd": float(detail.aggregate_mae_sd.mean()),
        "worst_feature_delta_asr": float(detail.delta_asr.max()),
        "worst_feature_delta_ci_high": float(detail.delta_asr_ci_high.max()),
        "score_auc": float(roc_auc_score(
            np.concatenate([bundle.y_train, bundle.y_test])[eval_idx], score[eval_idx])),
    }
    return summary, detail


def verify_paillier(bundle, mask, args):
    from ppcredit.paillier import PaillierKeypair
    from ppcredit.score import score_mixed_paillier

    y = bundle.y_test
    picks = np.concatenate([np.flatnonzero(y == c)[:2] for c in np.unique(y)])
    X = bundle.X_test[picks]
    _, _, expected, _ = visible_view(
        X, bundle.weights, bundle.intercept, mask, args.x_scale, args.w_scale)
    keypair = PaillierKeypair.generate(bits=1024)
    metrics, actual = score_mixed_paillier(
        X, y[picks], bundle.weights, bundle.intercept, mask, keypair,
        "proposed_check", 1024, args.x_scale, args.w_scale, use_pool=False)
    error = float(np.max(np.abs(actual - expected)))
    if error > 1e-10:
        raise AssertionError(f"Paillier scorer disagrees with reconstructed output: {error}")
    return {"checked_records": len(picks), "max_score_difference": error,
            "auc_on_tiny_check_set": metrics.auc}


def main():
    args = parse_args()
    if args.bootstrap < 2 or not 0 < args.dev_fraction < 1:
        raise ValueError("Need bootstrap >= 2 and dev-fraction strictly between 0 and 1")
    setup_source(args.project_root)
    from ppcredit.data import load_and_train
    from ppcredit.risk import build_risk_profile
    from ppcredit.mask import estimate_feature_costs, cost_usage_ratio
    from ppcredit.score import quantize

    args.output_dir.mkdir(parents=True, exist_ok=True)
    datasets = ["german", "default"] if args.dataset == "both" else [args.dataset]
    all_summary, all_detail, all_candidates, metadata = [], [], [], {}
    candidates = sorted(set(int(v) for v in args.candidate_k.split(",") if v.strip()))
    if not candidates or min(candidates) < 1:
        raise ValueError("candidate-k must contain positive integers")
    for dataset in datasets:
        print(f"Loading and fitting {dataset}...", flush=True)
        bundle = load_and_train(dataset, seed=args.seed)
        risk = build_risk_profile(dataset, bundle.weights)
        costs = estimate_feature_costs(bundle.weights, w_scale=args.w_scale)
        _, wq = quantize(bundle.X_train[:1], bundle.weights, args.x_scale, args.w_scale)
        fit_full = np.arange(len(bundle.X_train))
        final_idx = np.arange(len(bundle.X_train), len(bundle.X_train) + len(bundle.X_test))
        choice_info = {}
        if args.mode == "select-k":
            fit_dev, val = train_test_split(
                fit_full, test_size=args.dev_fraction, random_state=args.seed + 1009,
                stratify=bundle.y_train)
            by_mask = {}
            for k in candidates:
                try:
                    mask = mask_for(bundle, risk, costs, k, args)
                except RuntimeError as exc:
                    all_candidates.append({"dataset": dataset, "k_min": k,
                                           "status": "infeasible", "reason": str(exc)})
                    continue
                key = tuple(np.flatnonzero(mask).tolist())
                if key not in by_mask:
                    by_mask[key] = attack(bundle, mask, fit_dev, val, args, "validation", "ridge")[0]
                s = by_mask[key]
                all_candidates.append({
                    "dataset": dataset, "k_min": k, "status": "feasible",
                    "mask_indices_0based": ",".join(map(str, key)),
                    "mask_count": int(mask.sum()),
                    "effective_k": int(np.sum(mask & (wq != 0))),
                    "cost_ratio": cost_usage_ratio(mask, costs),
                    "validation_delta_asr": s["delta_asr"],
                    "validation_delta_ci_high": s["delta_asr_ci_high"],
                    "validation_worst_feature_delta": s["worst_feature_delta_asr"],
                    "validation_worst_feature_ci_high": s["worst_feature_delta_ci_high"],
                    "validation_aggregate_asr": s["aggregate_asr_0p1sd"],
                    "meets_gain_limit": bool(s["worst_feature_delta_ci_high"] <= args.max_leakage_gain),
                })
            feasible = [r for r in all_candidates if r.get("dataset") == dataset
                        and r.get("status") == "feasible"]
            if not feasible:
                raise RuntimeError(f"No feasible k on {dataset}")
            passing = [r for r in feasible if r["meets_gain_limit"]]
            if passing:
                # Minimize spend; break ties using worst-field gain and then k.
                chosen = min(passing, key=lambda r: (r["cost_ratio"],
                    r["validation_worst_feature_delta"], r["k_min"]))
                selection_status = "criterion_met"
            else:
                # Still execute the held-out diagnosis, but flag criterion failure.
                chosen = min(feasible, key=lambda r: (r["validation_worst_feature_delta"],
                    r["cost_ratio"], r["k_min"]))
                selection_status = "no_candidate_met_gain_limit"
            k = int(chosen["k_min"])
            choice_info = {"chosen_k_min": k, "selection_status": selection_status,
                           "distinct_feasible_masks": len(by_mask),
                           "validation_gain_limit": args.max_leakage_gain}
            print(f"{dataset}: selected k_min={k}; {selection_status}; "
                  f"{len(by_mask)} distinct masks", flush=True)
        else:
            k = args.k_min
        mask = mask_for(bundle, risk, costs, k, args)
        actual_k = int(np.sum(mask & (wq != 0)))
        if actual_k < min(k, int(np.sum(wq != 0))):
            print(f"WARNING {dataset}: published real-weight k constraint permits "
                  f"effective quantized k={actual_k} < requested {k}", flush=True)
        metadata[dataset] = {
            "feature_names": bundle.feature_names,
            "mask_bits": mask.astype(int).tolist(),
            "encrypted_fields": [bundle.feature_names[j] for j in np.flatnonzero(mask)],
            "quantized_nonzero_encrypted_fields": [bundle.feature_names[j] for j in np.flatnonzero(mask & (wq != 0))],
            "cost_ratio": cost_usage_ratio(mask, costs),
            "budget_ratio": args.budget_ratio,
            "actual_quantized_k": actual_k,
            "baseline_auc": bundle.baseline_auc,
            "selection": choice_info,
            "paillier_check": verify_paillier(bundle, mask, args) if args.paillier_check else None,
        }
        for kind in (["ridge", "hgb"] if args.nonlinear else ["ridge"]):
            summary, detail = attack(bundle, mask, fit_full, final_idx, args, "held_out_test", kind)
            summary.update({"k_min": k, "cost_ratio": cost_usage_ratio(mask, costs),
                            "selection_status": choice_info.get("selection_status", "fixed_k")})
            all_summary.append(summary)
            all_detail.append(detail)
            print(f"{dataset} {kind}: public ASR={summary['public_asr_0p1sd']:.3f}, "
                  f"+aggregate ASR={summary['aggregate_asr_0p1sd']:.3f}, "
                  f"gain={summary['delta_asr']:.3f} "
                  f"[{summary['delta_asr_ci_low']:.3f}, {summary['delta_asr_ci_high']:.3f}]", flush=True)
    pd.DataFrame(all_summary).to_csv(args.output_dir / "attack_summary.csv", index=False)
    pd.concat(all_detail, ignore_index=True).to_csv(args.output_dir / "attack_by_feature.csv", index=False)
    if all_candidates:
        pd.DataFrame(all_candidates).to_csv(args.output_dir / "k_validation.csv", index=False)
    with (args.output_dir / "run_metadata.json").open("w", encoding="utf-8") as f:
        json.dump({"parameters": vars(args) | {"project_root": str(args.project_root),
                    "output_dir": str(args.output_dir)},
                   "runtime": {"python": platform.python_version(), "numpy": np.__version__,
                               "pandas": pd.__version__, "scipy": scipy.__version__,
                               "scikit_learn": sklearn.__version__},
                   "datasets": metadata},
                  f, ensure_ascii=False, indent=2)
    print(f"Saved results to {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
