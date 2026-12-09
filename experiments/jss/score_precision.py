"""Audit fixed-point accuracy on both held-out splits and the public model-bank dimension."""
import argparse
import json
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy.special import expit
from threadpoolctl import threadpool_limits

from reuse_benchmark import HERE, ROOT, fit_split, model_bank, read_uci

sys.path.insert(0, str(ROOT))
from services.scoring_api.client import quantize_row


def public_column_rank(weights):
    """The exact rank of the public Gram matrix requires no records or released scores."""
    columns = list(zip(*weights))
    gram = [[Fraction(sum(x*y for x, y in zip(a, b))) for b in columns] for a in columns]
    rank = 0
    for j in range(len(columns)):
        pivot = gram[j][j]
        if not pivot:
            continue  # A zero diagonal in a positive semidefinite Gram matrix gives a zero row.
        rank += 1
        for i in range(j+1, len(columns)):
            factor = gram[i][j] / pivot
            for k in range(j+1, len(columns)):
                gram[i][k] -= factor * gram[j][k]
    return rank


def study(dataset):
    manifest = json.loads((ROOT/'services/scoring_api/models'/f'{dataset}_research.json').read_text())
    frame, labels = read_uci(dataset)
    bundle = fit_split(dataset, frame, labels, seed=42)
    sx, sw = manifest['x_scale'], manifest['w_scale']
    w = bundle.weights
    encoded = np.asarray(manifest['weights_q'], dtype=np.int64)
    if (not np.array_equal(np.rint(w*sw), encoded) or bundle.feature_names != manifest['feature_names']
            or abs(bundle.intercept-manifest['intercept']) > 1e-8):
        raise ValueError('Refit and published coefficient contract differ')
    x = bundle.X_test
    u = np.array([quantize_row(manifest, row.tolist()) for row in x], dtype=np.int64)
    z = x @ w + manifest['intercept']
    zq = (u @ encoded) / (sx*sw) + manifest['intercept']
    error = np.abs(zq-z)
    bound = (np.abs(x)/(2*sw) + np.abs(w)/(2*sx) + 1/(4*sx*sw)).sum(axis=1)
    if np.any(error > bound):
        raise AssertionError('Quantization error exceeds the per-record bound')
    probability_error = np.abs(expit(zq)-expit(z))
    hidden = [j for j, n in enumerate(bundle.feature_names) if n in manifest['encrypted_features']]
    bank = model_bank(dataset, 96)
    return dict(test_records=len(z), mean_absolute_logit_error=float(error.mean()),
                max_absolute_logit_error=float(error.max()), max_per_record_bound=float(bound.max()),
                violations=int(np.count_nonzero(error > bound)), max_sigmoid_error=float(probability_error.max()),
                threshold_half_disagreements=int(np.count_nonzero((zq >= 0) != (z >= 0))),
                public_design=dict(versions=len(bank), protected_dimensions=len(hidden),
                                   rank=public_column_rank([[row[j] for j in hidden] for row in bank])))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=HERE/'results/score_precision.json')
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        results = {name: study(name) for name in ('german', 'default')}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2)+'\n', encoding='utf-8')


if __name__ == '__main__':
    main()
