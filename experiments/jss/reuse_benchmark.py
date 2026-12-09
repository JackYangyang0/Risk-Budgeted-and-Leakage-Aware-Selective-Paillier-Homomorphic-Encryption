"""Compare reuse of field ciphertexts with fresh subtotals for approved model versions."""
import argparse
import csv
import json
import time
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.utils import resample
from threadpoolctl import threadpool_limits

from policy_study import HERE, ROOT, fit_split, read_uci
from ppcredit.paillier import PaillierKeypair
from ppcredit import paillier

COUNTS = (1, 4, 8, 12, 16, 24)


def model_bank(data, versions):
    features, labels = read_uci(data)
    bundle = fit_split(data, features, labels, seed=42)
    models = [bundle.weights]
    indices = np.arange(len(bundle.y_train))
    for version in range(1, versions):
        draw = resample(indices, replace=True, stratify=bundle.y_train, random_state=9800+version)
        estimator = LogisticRegression(max_iter=3000, random_state=9800+version)
        estimator.fit(bundle.X_train[draw], bundle.y_train[draw])
        models.append(estimator.coef_[0])
    weights = np.rint(1000*np.array(models)).astype(np.int64).tolist()
    if len({tuple(row) for row in weights}) != versions:
        raise ValueError('The model bank contains repeated encoded coefficient vectors')
    return weights


def measure(keys, values, models, protected, representation, counts):
    pub = keys.public
    priv = keys.private
    hidden = [j for j in range(len(values)) if j in protected]
    visible = [j for j in range(len(values)) if j not in protected]
    golden = [sum(x*w for x,w in zip(values, weights)) for weights in models]
    start = time.perf_counter_ns()
    field_ciphertexts = [pub.encrypt(values[j]) for j in hidden] if representation == 'fields' else []
    prep_ns = time.perf_counter_ns() - start
    elapsed_ns = prep_ns
    records = []
    for version, weights in enumerate(models, 1):
        start = time.perf_counter_ns()
        low = sum(values[j]*weights[j] for j in visible)
        if representation == 'fields':
            high = 1
            for j, cipher in zip(hidden, field_ciphertexts):
                high = pub.add(high, pub.scalar_mul(cipher, weights[j]))
        else:
            high = pub.encrypt(sum(values[j]*weights[j] for j in hidden))
        q = priv.decrypt(high, use_crt=True) + low
        elapsed_ns += time.perf_counter_ns() - start
        if q != golden[version-1]:
            raise AssertionError('Incorrect multi-model sum')
        if version in counts:
            records.append(dict(versions=version, elapsed_ms=elapsed_ns/1e6, prepare_ms=prep_ns/1e6,
                                max_integer_error=0))
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=HERE/'results')
    parser.add_argument('--fixtures', type=Path, default=HERE/'results/fixtures.json')
    parser.add_argument('--blocks', type=int, default=8)
    parser.add_argument('--arithmetic', choices=['python', 'native'], default='python')
    parser.add_argument('--extended', action='store_true', help='Also measure 32, 48, 64 and 96 versions')
    args = parser.parse_args()
    if not 1 <= args.blocks <= 24:
        parser.error('blocks must be between 1 and 24')
    args.output.mkdir(parents=True, exist_ok=True)
    fixtures = json.loads(args.fixtures.read_text())
    counts = COUNTS + ((32, 48, 64, 96) if args.extended else ())
    with threadpool_limits(limits=1):
        weights = {d:model_bank(d, max(counts)) for d in ('german','default')}
    native = args.arithmetic == 'native'
    stem = 'reuse_native' if native else 'reuse'
    csv_path = args.output / (stem + ('_extended.csv' if args.extended else '.csv'))
    arithmetic = nullcontext()
    if native:
        from Crypto.Math import Numbers
        def native_power(base, exponent, modulus):
            return int(pow(Numbers.Integer(base), exponent, Numbers.Integer(modulus)))
        # Scope the alternative to this benchmark process. Every Paillier formula,
        # record, weight and timing boundary is shared with the standard run.
        arithmetic = patch.object(paillier, 'pow', native_power, create=True)
        (args.output/'native_backend.json').write_text(json.dumps({
            'integer_class': Numbers.Integer.__module__, 'implementation': Numbers._implementation,
            'scope': 'modular exponentiation in the separate model-reuse benchmark'
        }, indent=2)+'\n', encoding='utf-8')
    with csv_path.open('x', encoding='utf-8', newline='') as f, arithmetic:
        writer = None
        for block in range(args.blocks):
            for data in (('german','default') if block % 2 == 0 else ('default','german')):
                keys = PaillierKeypair.generate(2048)
                model = json.loads((ROOT/'services/scoring_api/models'/f'{data}_research.json').read_text())
                protected = {j for j,n in enumerate(model['feature_names']) if n in model['encrypted_features']}
                values = np.rint(1000*np.array(fixtures[data]['rows'][block])).astype(np.int64).tolist()
                if sum(x*w for x,w in zip(values, weights[data][0])) != fixtures[data]['expected_q'][block]:
                    raise AssertionError('Model-bank anchor differs from the HTTP fixture')
                # Warm the common Paillier implementation with a separate value.
                if keys.private.decrypt(keys.public.encrypt(1)) != 1:
                    raise AssertionError('Warm-up mismatch')
                order = ('fields','subtotal') if block % 2 == 0 else ('subtotal','fields')
                for index, mode in enumerate(order):
                    for item in measure(keys, values, weights[data], protected, mode, counts):
                        row = dict(dataset=data, block=block+1, order=index+1, mode=mode, **item)
                        if writer is None:
                            writer = csv.DictWriter(f, list(row))
                            writer.writeheader()
                        writer.writerow(row)
                f.flush()
            print(f'Finished multi-model block {block+1}/{args.blocks}', flush=True)


if __name__ == '__main__':
    main()
