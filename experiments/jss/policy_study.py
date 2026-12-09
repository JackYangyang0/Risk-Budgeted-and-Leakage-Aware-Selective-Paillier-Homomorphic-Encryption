"""Refit both published UCI tables and evaluate allocation and score stability."""
import argparse
import csv
import json
import math
import sys
from decimal import Decimal, ROUND_HALF_EVEN
from pathlib import Path

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'ppcredit_experiment_v3_1'))
from ppcredit.data import fit_split, read_uci_csv
from ppcredit.mask import estimate_feature_costs, optimize_budget_mask, optimize_risk_budget_mask, threshold_budget_mask
from ppcredit.risk import build_risk_profile, risk_coverage

SEEDS = [42, *range(101, 110)]
POLICIES = {
    'reference': (0.45, 0.35, 0.20, 0.50),
    'sensitivity_weight': (0.65, 0.15, 0.20, 0.50),
    'equal_weights': (1/3, 1/3, 1/3, 0.50),
    'coverage_75': (0.45, 0.35, 0.20, 0.75),
}
BUDGETS = [0.4, 0.5, 0.6, 0.8]


def read_uci(dataset):
    return read_uci_csv(dataset, HERE / 'data')


def minimum_budget(costs, high, active, eta):
    rules = LinearConstraint(np.vstack((high, active)).astype(float),
                             [math.ceil(eta * sum(high)), 8], [np.inf, np.inf])
    sol = milp(c=costs, integrality=np.ones(len(costs)),
               bounds=Bounds(0, 1), constraints=rules, options={'mip_rel_gap': 0})
    if not sol.success:
        raise RuntimeError(sol.message)
    return costs[sol.x > .5].sum() / costs.sum()


def make_fixture(bundle, mask, model):
    names = [n for n, selected in zip(bundle.feature_names, mask) if selected]
    wq = np.rint(bundle.weights * 1000).astype(int).tolist()
    if (wq != list(map(int, model['weights_q'])) or names != model['encrypted_features']
            or bundle.feature_names != model['feature_names']
            or abs(bundle.intercept - model['intercept']) > 1e-8):
        raise ValueError('Refitted model differs from the service model')
    positions, _ = train_test_split(np.arange(len(bundle.y_test)), train_size=25,
                                    random_state=173, stratify=bundle.y_test)
    rows = bundle.X_test[positions].tolist()
    totals = []
    for row in rows:
        q = [int((Decimal(str(x)) * 1000).to_integral_value(rounding=ROUND_HALF_EVEN)) for x in row]
        totals.append(sum(w*x for w, x in zip(wq, q)))
    return {'held_out_positions': positions.tolist(), 'rows': rows, 'expected_q': totals}


def study(dataset, fixtures):
    frame, labels = read_uci(dataset)
    result = []
    for seed in SEEDS:
        bundle = fit_split(dataset, frame, labels, seed=seed)
        costs = estimate_feature_costs(bundle.weights)
        wq = np.rint(1000 * bundle.weights).astype(np.int64)
        active = wq != 0
        z = bundle.X_test @ bundle.weights + bundle.intercept
        zq = np.rint(1000 * bundle.X_test).astype(np.int64) @ wq / 1e6 + bundle.intercept
        for policy, (a, b, c, eta) in POLICIES.items():
            risk = build_risk_profile(dataset, bundle.weights, a, b, c)
            floor = minimum_budget(costs, risk.high_mask, active, eta)
            for budget in BUDGETS:
                row = dict(dataset=dataset, seed=seed, policy=policy, budget=budget,
                           min_budget=floor, feasible=budget + 1e-10 >= floor,
                           auc_real=bundle.baseline_auc, auc_fixed=roc_auc_score(bundle.y_test, zq),
                           max_fixed_error=np.max(np.abs(z - zq)))
                if row['feasible']:
                    mask = optimize_budget_mask(risk.R, costs, budget, risk.high_mask, active, 8, eta)
                    optimal = optimize_risk_budget_mask(risk.R, costs, budget)
                    prefix = threshold_budget_mask(risk.R, costs, budget)
                    if (costs[mask].sum() > budget*costs.sum()+1e-8
                            or np.sum(mask & active) < 8
                            or np.sum(mask & risk.high_mask) < math.ceil(eta * sum(risk.high_mask))):
                        raise AssertionError('Invalid returned policy')
                    row.update(selected=int(mask.sum()), fields='|'.join(np.array(bundle.feature_names)[mask]),
                               utility=risk_coverage(mask, risk.R), cost=costs[mask].sum()/costs.sum(),
                               high_coverage=np.sum(mask & risk.high_mask)/sum(risk.high_mask),
                               same_optimal=np.array_equal(mask, optimal), same_prefix=np.array_equal(mask, prefix),
                               utility_gap=risk_coverage(optimal, risk.R)-risk_coverage(mask, risk.R))
                    if (seed, policy, budget) == (42, 'reference', .5):
                        model = json.loads((ROOT/'services/scoring_api/models'/f'{dataset}_research.json').read_text())
                        fixtures[dataset] = make_fixture(bundle, mask, model)
                result.append(row)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=HERE/'results')
    dest = parser.parse_args().output
    dest.mkdir(parents=True, exist_ok=True)
    fixtures = {}
    with threadpool_limits(limits=1):
        rows = study('german', fixtures) + study('default', fixtures)
    cols = list(dict.fromkeys(key for row in rows for key in row))
    with (dest/'policy.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, cols)
        writer.writeheader()
        writer.writerows(rows)
    (dest/'fixtures.json').write_text(json.dumps(fixtures, indent=1)+'\n', encoding='utf-8')
    print(f'{len(rows)} policy configurations, {sum(len(f["rows"]) for f in fixtures.values())} fixture records')


if __name__ == '__main__':
    main()
