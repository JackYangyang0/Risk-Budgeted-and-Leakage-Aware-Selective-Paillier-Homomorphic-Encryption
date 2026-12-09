from __future__ import annotations

import argparse
from pathlib import Path
import platform
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from ppcredit.data import load_and_train
from ppcredit.risk import build_risk_profile, risk_coverage
from ppcredit.mask import (
    threshold_mask,
    threshold_budget_mask,
    optimize_budget_mask,
    InfeasiblePolicyError,
    optimize_risk_budget_mask,
    topk_mask,
    estimate_feature_costs,
    cost_usage_ratio,
    greedy_budget_mask,
)
from ppcredit.paillier import PaillierKeypair
from ppcredit.score import score_mixed_paillier, quantize
from ppcredit.attacks import (
    aggregate_inversion_attack,
    sensitivity_level_inference,
    zero_inference_attack,
    density_inference_attack,
)


TIMING_COLS = [
    "pool_precompute_s", "online_encrypt_s", "homomorphic_eval_s",
    "decrypt_s", "online_total_s", "end_to_end_s",
]


def save_rows(rows, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8-sig")
    print(f"[saved] {path}")


def get_perf_slice(bundle, n_samples: int):
    """Deterministic stratified performance subset.

    Avoid taking the first N rows, which can create an unrepresentative AUC subset
    if the source dataset has residual ordering.  All methods still receive exactly
    the same rows, preserving a fair wall-clock comparison.
    """
    n = min(int(n_samples), len(bundle.X_test))
    if n >= len(bundle.X_test):
        return bundle.X_test, bundle.y_test
    _, X_sub, _, y_sub = train_test_split(
        bundle.X_test, bundle.y_test, test_size=n,
        random_state=42, stratify=bundle.y_test,
    )
    return X_sub, y_sub


def high_feature_coverage(mask: np.ndarray, high_mask: np.ndarray) -> float:
    mask = np.asarray(mask, dtype=bool)
    high_mask = np.asarray(high_mask, dtype=bool)
    denom = int(high_mask.sum())
    return float((mask & high_mask).sum() / denom) if denom else 1.0


def build_masks(bundle, risk, budget_ratio, k_min, eta, w_scale):
    d = len(bundle.weights)
    costs = estimate_feature_costs(bundle.weights, w_scale=w_scale, eval_weight=1.0)
    nz = np.rint(bundle.weights * w_scale) != 0
    fixed_ratio = threshold_mask(risk.R, budget_ratio)
    threshold = threshold_budget_mask(risk.R, costs, budget_ratio)
    greedy = greedy_budget_mask(risk.R, costs, budget_ratio)
    optimal = optimize_risk_budget_mask(risk.R, costs, budget_ratio)
    proposed = optimize_budget_mask(
        R=risk.R, costs=costs, budget_ratio=budget_ratio,
        high_mask=risk.high_mask, nonzero_weight_mask=nz,
        k_min=k_min, high_coverage_eta=eta,
    )
    return {
        "plaintext": np.zeros(d, dtype=bool),
        "full_paillier": np.ones(d, dtype=bool),
        # Kept only as a diagnostic legacy baseline; it is NOT cost-budget fair.
        "fixed_ratio_topk": fixed_ratio,
        "threshold_budget": threshold,
        "greedy_budget": greedy,
        "optimal_budget": optimal,
        "proposed": proposed,
    }, costs


def plain_row(bundle, X, y, risk, costs):
    t0 = time.perf_counter()
    s = X @ bundle.weights + bundle.intercept
    dt = time.perf_counter() - t0
    return {
        "method": "plaintext",
        "n_samples": len(X), "n_features": X.shape[1],
        "encrypted_features": 0, "encrypted_ratio": 0.0,
        "key_bits": 0, "x_scale": 0, "w_scale": 0,
        "pool_precompute_s": 0.0, "online_encrypt_s": 0.0,
        "homomorphic_eval_s": float(dt), "decrypt_s": 0.0,
        "online_total_s": float(dt), "end_to_end_s": float(dt),
        "auc": float(roc_auc_score(y, s)),
        "full_test_auc": float(bundle.baseline_auc),
        "max_abs_score_error": 0.0, "mean_abs_score_error": 0.0,
        "risk_coverage": 0.0,
        "high_feature_coverage": 0.0,
        "cost_usage_ratio": 0.0,
        "repeats": 1,
    }


def repeated_score_row(
    *, X, y, bundle, mask, keypair, method_name, args,
    risk, costs, use_pool=True, use_crt=True, secure_zero=True,
):
    reps = max(1, int(args.repeats))
    records = []
    for r in range(reps):
        m, _ = score_mixed_paillier(
            X, y, bundle.weights, bundle.intercept, mask, keypair,
            method_name=method_name, key_bits=args.key_bits,
            x_scale=args.x_scale, w_scale=args.w_scale,
            use_pool=use_pool, use_crt=use_crt, secure_zero=secure_zero,
        )
        records.append(m.to_dict())
    df = pd.DataFrame(records)
    row = {}
    for c in df.columns:
        if c == "method":
            row[c] = method_name
        elif pd.api.types.is_numeric_dtype(df[c]):
            row[c] = float(df[c].mean())
        else:
            row[c] = df[c].iloc[0]
    # Preserve integer-ish metadata for readability.
    for c in ["n_samples", "n_features", "encrypted_features", "key_bits", "x_scale", "w_scale"]:
        if c in row:
            row[c] = int(round(row[c]))
    for c in TIMING_COLS:
        row[f"{c}_std"] = float(df[c].std(ddof=1)) if reps > 1 else 0.0
    row["repeats"] = reps
    row["risk_coverage"] = risk_coverage(mask, risk.R)
    row["high_feature_coverage"] = high_feature_coverage(mask, risk.high_mask)
    row["cost_usage_ratio"] = cost_usage_ratio(mask, costs)
    row["full_test_auc"] = float(bundle.baseline_auc)
    return row


def run_rq1(bundle, risk, costs, args, keypair, masks):
    X, y = get_perf_slice(bundle, args.perf_samples)
    rows = [plain_row(bundle, X, y, risk, costs)]
    configs = [
        ("full_paillier", masks["full_paillier"]),
        ("threshold_budget", masks["threshold_budget"]),
        ("greedy_budget", masks["greedy_budget"]),
        ("optimal_budget", masks["optimal_budget"]),
        ("proposed", masks["proposed"]),
    ]
    for name, mask in configs:
        row = repeated_score_row(
            X=X, y=y, bundle=bundle, mask=mask, keypair=keypair,
            method_name=name, args=args, risk=risk, costs=costs,
        )
        row["budget_ratio"] = 1.0 if name == "full_paillier" else float(args.budget_ratio)
        row["budget_feasible"] = bool(row["cost_usage_ratio"] <= row["budget_ratio"] + 1e-9)
        row["budget_slack_ratio"] = float(row["budget_ratio"] - row["cost_usage_ratio"])
        rows.append(row)
        print(
            f"RQ1 {name}: online={row['online_total_s']:.3f}s ± {row['online_total_s_std']:.3f}, "
            f"cost={row['cost_usage_ratio']:.1%}/{row['budget_ratio']:.1%}, "
            f"risk={row['risk_coverage']:.1%}, AUC={row['auc']:.4f}"
        )
    full_online = next(r["online_total_s"] for r in rows if r["method"] == "full_paillier")
    for r in rows:
        if r["method"] in {"plaintext", "full_paillier"}:
            r["saving_vs_full_online"] = 0.0 if r["method"] == "full_paillier" else np.nan
        else:
            r["saving_vs_full_online"] = 1.0 - r["online_total_s"] / full_online
    save_rows(rows, Path(args.outdir) / f"rq1_{bundle.name}.csv")


def run_rq2(bundle, risk, costs, args, keypair, proposed_mask):
    X, y = get_perf_slice(bundle, args.perf_samples)
    variants = [
        ("proposed_full", True, True, True),
        ("w_o_random_pool", False, True, True),
        ("w_o_crt", True, False, True),
        ("w_o_secure_zero", True, True, False),
    ]
    rows = []
    for name, pool, crt, sz in variants:
        row = repeated_score_row(
            X=X, y=y, bundle=bundle, mask=proposed_mask, keypair=keypair,
            method_name=name, args=args, risk=risk, costs=costs,
            use_pool=pool, use_crt=crt, secure_zero=sz,
        )
        rows.append(row)
        print(
            f"RQ2 {name}: online={row['online_total_s']:.3f}s ± {row['online_total_s_std']:.3f}, "
            f"e2e={row['end_to_end_s']:.3f}s"
        )
    save_rows(rows, Path(args.outdir) / f"rq2_{bundle.name}.csv")


def run_rq3(bundle, risk, args):
    rows = []
    d = len(bundle.weights)
    sizes = sorted(set(k for k in [1, 2, 3, 5, 8, 10, int(np.ceil(args.budget_ratio*d))] if k <= d))
    for k in sizes:
        mask = topk_mask(risk.R, k)
        res = aggregate_inversion_attack(
            bundle.X_train, bundle.X_test, bundle.weights, mask, epsilon=args.attack_epsilon
        )
        res.update({
            "dataset": bundle.name,
            "selected_features": int(mask.sum()),
            "encrypted_ratio": float(mask.mean()),
            "risk_coverage": risk_coverage(mask, risk.R),
            "epsilon": args.attack_epsilon,
            "selected_feature_names": "|".join(
                str(bundle.feature_names[j]) for j in np.flatnonzero(mask)
            ),
        })
        rows.append(res)
        print(
            f"RQ3 k={k}: aggregate+public ASR={res['ridge_asr']:.3f}, "
            f"public-only ASR={res['public_only_asr']:.3f}, "
            f"ASR gain={res['aggregate_asr_gain']:+.3f}, "
            f"NMAE={res['ridge_mae']:.3f}"
        )
    save_rows(rows, Path(args.outdir) / f"rq3_{bundle.name}.csv")


def run_rq4(bundle, risk, args, keypair, proposed_mask):
    level = sensitivity_level_inference(risk.high_mask, proposed_mask, seed=args.seed)

    X, _ = get_perf_slice(bundle, min(args.perf_samples, 500))
    Xq, _ = quantize(X, bundle.weights, args.x_scale, args.w_scale)
    selected_vals = Xq[:, np.flatnonzero(proposed_mask)].reshape(-1)
    zero = zero_inference_attack(selected_vals, keypair, seed=args.seed)
    density = density_inference_attack(risk.R, seed=args.seed)

    row = {"dataset": bundle.name, **level, **zero, **density}
    row["raw_mask_advantage_over_chance"] = row["raw_mask_bacc"] - 0.5
    row["protected_route_advantage_over_chance"] = row["protected_route_bacc"] - 0.5
    row["raw_zero_advantage_over_chance"] = row["raw_zero_bacc"] - 0.5
    row["secure_zero_advantage_over_chance"] = row["secure_zero_bacc"] - 0.5
    save_rows([row], Path(args.outdir) / f"rq4_{bundle.name}.csv")
    print("RQ4:", row)


def parse_grid(text: str) -> list[float]:
    vals = []
    for part in text.split(","):
        part = part.strip()
        if part:
            vals.append(float(part))
    return vals


def run_sweep(bundle, risk, costs, args, keypair):
    """Privacy-cost frontier under one common cost budget.

    threshold_budget: simple risk-ranked prefix, stops when the next field exceeds B
    greedy_budget: descending-risk heuristic that may skip an unaffordable field
    optimal_budget: exact MILP maximizing risk under cost budget only
    proposed: exact MILP under the same cost budget + high-level coverage + k constraints
    """
    X, y = get_perf_slice(bundle, args.sweep_samples)
    rows = []
    nz = np.rint(bundle.weights * args.w_scale) != 0
    for ratio in parse_grid(args.budget_grid):
        candidates = {
            "threshold_budget": threshold_budget_mask(risk.R, costs, ratio),
            "greedy_budget": greedy_budget_mask(risk.R, costs, ratio),
            "optimal_budget": optimize_risk_budget_mask(risk.R, costs, ratio),
        }
        try:
            candidates["proposed"] = optimize_budget_mask(
                R=risk.R, costs=costs, budget_ratio=ratio,
                high_mask=risk.high_mask, nonzero_weight_mask=nz,
                k_min=args.k_min, high_coverage_eta=args.high_coverage_eta,
            )
        except InfeasiblePolicyError as exc:
            print(f"SWEEP ratio={ratio:.2f}: proposed infeasible ({exc})")
            candidates["proposed"] = None

        for name, mask in candidates.items():
            if mask is None:
                rows.append({
                    "dataset": bundle.name, "method": name, "budget_ratio": ratio,
                    "budget_feasible": False, "feasible": False,
                })
                continue
            row = repeated_score_row(
                X=X, y=y, bundle=bundle, mask=mask, keypair=keypair,
                method_name=name, args=args, risk=risk, costs=costs,
            )
            row.update({
                "dataset": bundle.name,
                "budget_ratio": float(ratio),
                "budget_feasible": bool(row["cost_usage_ratio"] <= float(ratio) + 1e-9),
                "budget_slack_ratio": float(ratio) - float(row["cost_usage_ratio"]),
                "feasible": True,
            })
            rows.append(row)
            print(
                f"SWEEP {ratio:.0%} {name}: selected={int(mask.sum())}, "
                f"actual_cost={row['cost_usage_ratio']:.1%}, risk={row['risk_coverage']:.1%}, "
                f"online={row['online_total_s']:.3f}s"
            )
    save_rows(rows, Path(args.outdir) / f"sweep_{bundle.name}.csv")


def run_smoke(args):
    rng = np.random.default_rng(args.seed)
    bits = min(args.key_bits, 256)
    kp = PaillierKeypair.generate(bits)
    for _ in range(20):
        a = int(rng.integers(-1000, 1001))
        b = int(rng.integers(-1000, 1001))
        k = int(rng.integers(-10, 11))
        ca = kp.public.encrypt(a)
        cb = kp.public.encrypt(b)
        csum = kp.public.add(ca, cb)
        assert kp.private.decrypt(csum, True) == a + b
        assert kp.private.decrypt(csum, False) == a + b
        ck = kp.public.scalar_mul(ca, k)
        assert kp.private.decrypt(ck, True) == a * k
        assert kp.private.decrypt(ck, False) == a * k
    print("SMOKE PASS: Paillier add/scalar-mul/signed decode/CRT == standard decrypt")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=["german", "default"], default="german")
    p.add_argument("--stage", choices=["smoke", "rq1", "rq2", "rq3", "rq4", "sweep", "all"], default="smoke")
    p.add_argument("--key-bits", type=int, default=1024)
    p.add_argument("--perf-samples", type=int, default=300)
    p.add_argument("--sweep-samples", type=int, default=100)
    p.add_argument("--budget-ratio", type=float, default=0.45)
    p.add_argument("--budget-grid", default="0.20,0.30,0.40,0.50,0.60,0.70,0.80")
    p.add_argument("--k-min", type=int, default=3)
    p.add_argument("--high-coverage-eta", type=float, default=0.50)
    p.add_argument("--x-scale", type=int, default=1000)
    p.add_argument("--w-scale", type=int, default=1000)
    p.add_argument("--attack-epsilon", type=float, default=0.10)
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--outdir", default="results")
    args = p.parse_args()

    print("Python:", sys.version.split()[0], "Platform:", platform.platform())
    print("Args:", vars(args))
    if args.stage == "smoke":
        run_smoke(args)
        return

    bundle = load_and_train(args.dataset, seed=args.seed)
    print(f"Loaded {bundle.name}: train={len(bundle.X_train)}, test={len(bundle.X_test)}, d={len(bundle.feature_names)}")
    print(f"Plain logistic AUC={bundle.baseline_auc:.4f}")
    risk = build_risk_profile(bundle.name, bundle.weights)
    masks, costs = build_masks(
        bundle, risk, args.budget_ratio, args.k_min, args.high_coverage_eta, args.w_scale
    )
    for name, mask in masks.items():
        print(
            f"mask {name}: {mask.sum()}/{len(mask)} ({mask.mean():.1%}), "
            f"cost={cost_usage_ratio(mask,costs):.1%}, risk={risk_coverage(mask,risk.R):.1%}, "
            f"high={high_feature_coverage(mask,risk.high_mask):.1%}"
        )

    if args.stage == "rq3":
        run_rq3(bundle, risk, args)
        return

    print(f"Generating Paillier key ({args.key_bits} bits)...")
    keypair = PaillierKeypair.generate(args.key_bits)

    if args.stage in {"rq1", "all"}:
        run_rq1(bundle, risk, costs, args, keypair, masks)
    if args.stage in {"rq2", "all"}:
        run_rq2(bundle, risk, costs, args, keypair, masks["proposed"])
    if args.stage in {"rq3", "all"}:
        run_rq3(bundle, risk, args)
    if args.stage in {"rq4", "all"}:
        run_rq4(bundle, risk, args, keypair, masks["proposed"])
    if args.stage in {"sweep", "all"}:
        run_sweep(bundle, risk, costs, args, keypair)


if __name__ == "__main__":
    main()
