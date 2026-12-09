"""Paired cost of rescoring one retained record under successive compatible models."""
import argparse
import csv
import itertools
import json
import math
import platform
import random
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import numpy as np
from Crypto.Math import Numbers
from threadpoolctl import threadpool_limits

from reuse_benchmark import HERE, ROOT, PaillierKeypair, model_bank, paillier

PREFIXES = (1, 4, 8, 12, 16, 24, 32, 48, 64, 96)
MODES = ('fields', 'cached', 'subtotal')


def native_power(base, exponent, modulus):
    return int(pow(Numbers.Integer(base), exponent, Numbers.Integer(modulus)))


def protected_directions(models, hidden):
    """Count distinct protected vectors up to a nonzero rational scalar."""
    directions = set()
    for weights in models:
        vector = tuple(weights[j] for j in hidden)
        divisor = math.gcd(*vector)
        first = next((w for w in vector if w), 0)
        if divisor:
            signed_divisor = divisor if first > 0 else -divisor
            vector = tuple(w // signed_divisor for w in vector)
        directions.add(vector)
    return len(directions)


def measure(keys, values, models, hidden, mode):
    pub = keys.public
    visible = [j for j in range(len(values)) if j not in hidden]
    protected_vectors = [tuple(w[j] for j in hidden) for w in models]
    repeated_vectors = len(set(protected_vectors)) < len(models)
    expected = [sum(x * w for x, w in zip(values, weights)) for weights in models]
    negative_uses = 0
    negative_versions = 0
    start = time.perf_counter_ns()
    inverse_cache = {} if mode == 'cached' else None
    prior_subtotals = {} if mode == 'subtotal' and repeated_vectors else None
    ciphers = [pub.encrypt(values[j]) for j in hidden] if mode != 'subtotal' else []
    prepare_ns = time.perf_counter_ns() - start
    cumulative_ns = prepare_ns
    for version, (weights, vector) in enumerate(zip(models, protected_vectors), 1):
        start = time.perf_counter_ns()
        low = sum(values[j] * weights[j] for j in visible)
        if mode == 'subtotal':
            high = prior_subtotals.get(vector) if prior_subtotals is not None else None
            if high is None:
                high = pub.encrypt(sum(values[j] * w for j, w in zip(hidden, vector)))
                if prior_subtotals is not None:
                    prior_subtotals[vector] = high
        elif mode == 'grouped':
            high = pub.grouped_sum(zip(ciphers, vector))
        else:
            high = 1
            for c, w in zip(ciphers, vector):
                high = pub.add(high, pub.scalar_mul(c, w, inverse_cache))
        answer = keys.private.decrypt(high, use_crt=True) + low
        cumulative_ns += time.perf_counter_ns() - start
        if answer != expected[version - 1]:
            raise AssertionError(f'Incorrect integer score in {mode}, version {version}')
        negative_uses += sum(w < 0 for w in vector)
        negative_versions += any(w < 0 for w in vector)
        if version in PREFIXES:
            inverses = len(inverse_cache) if inverse_cache is not None else 0
            heap_bytes = (sys.getsizeof(inverse_cache) + sum(map(sys.getsizeof, inverse_cache.values()))
                          if inverse_cache is not None else 0)
            yield dict(versions=version, elapsed_ms=cumulative_ns / 1e6, prepare_ms=prepare_ns / 1e6,
                       negative_terms=negative_uses, cached_inverses=inverses,
                       inverse_calls={'fields':negative_uses, 'grouped':negative_versions}.get(mode,inverses),
                       fixed_width_bytes=inverses * ((pub.n2.bit_length() + 7) // 8),
                       incremental_heap_bytes=heap_bytes, max_integer_error=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=HERE / 'results')
    parser.add_argument('--fixtures', type=Path, default=HERE / 'results/fixtures.json')
    parser.add_argument('--blocks', type=int, default=12, choices=(6, 12, 18, 24))
    parser.add_argument('--four-arms', action='store_true', help='Include grouped inversion (balanced four-arm blocks)')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    stem = 'signed_reuse' if args.four_arms else 'compatible_reuse'
    if args.four_arms and args.blocks % 4:
        parser.error('The four-arm experiment requires complete cycles of four blocks')
    csv_path = args.output / (stem + '.csv')
    if csv_path.exists():
        parser.error(f'{csv_path} exists. Choose a new output directory for a new run.')
    fixtures = json.loads(args.fixtures.read_text(encoding='utf-8'))
    data = ('german', 'default')
    with threadpool_limits(limits=1):
        banks = {name: model_bank(name, max(PREFIXES)) for name in data}
    hidden = {}
    unique_vectors = {}
    for name in data:
        manifest = json.loads((ROOT / 'services/scoring_api/models' / f'{name}_research.json').read_text())
        hidden[name] = [j for j, field in enumerate(manifest['feature_names'])
                        if field in manifest['encrypted_features']]
        unique_vectors[name] = len({tuple(w[j] for j in hidden[name]) for w in banks[name]})
    modes = ('fields','grouped','cached','subtotal') if args.four_arms else MODES
    if args.four_arms:
        # Each treatment occupies each position and precedes every other once per cycle.
        schedule = [tuple(modes[(i + shift) % 4] for i in (0,1,3,2)) for shift in range(4)]
    else:
        schedule = list(itertools.permutations(modes))
        random.Random(617).shuffle(schedule)
    metadata = dict(blocks=args.blocks, prefixes=PREFIXES, modes=modes, python=platform.python_version(),
                    system=platform.platform(), native_class=Numbers.Integer.__module__,
                    native_implementation=Numbers._implementation, modulus_bits=2048,
                    protected_fields={name: len(h) for name, h in hidden.items()},
                    distinct_protected_vectors=unique_vectors,
                    distinct_protected_directions={name: protected_directions(banks[name], hidden[name])
                                                   for name in data})
    print(f'Distinct protected vectors: {unique_vectors}', flush=True)
    with csv_path.open('x', encoding='utf-8', newline='') as f:
        writer = None
        for block in range(args.blocks):
            for name in (data if block % 2 == 0 else data[::-1]):
                fixture = fixtures[name]
                values = np.rint(1000 * np.asarray(fixture['rows'][block])).astype(np.int64).tolist()
                if sum(x * w for x, w in zip(values, banks[name][0])) != fixture['expected_q'][block]:
                    raise AssertionError('First model differs from the HTTP reference')
                keys = PaillierKeypair.generate(2048)
                backends = ('python', 'native') if (block + data.index(name)) % 2 == 0 else ('native', 'python')
                for backend in backends:
                    arithmetic = (patch.object(paillier, 'pow', native_power, create=True)
                                  if backend == 'native' else nullcontext())
                    order = schedule[(block + 2 * data.index(name) + 3 * (backend == 'native')) % len(schedule)]
                    with arithmetic:
                        if keys.private.decrypt(keys.public.encrypt(1)) != 1:
                            raise AssertionError('Warm-up mismatch')
                        for pos, mode in enumerate(order, 1):
                            for item in measure(keys, values, banks[name], hidden[name], mode):
                                row = dict(dataset=name, backend=backend, block=block + 1,
                                           held_out_position=fixture['held_out_positions'][block],
                                           order=pos, mode=mode, **item)
                                if writer is None:
                                    writer = csv.DictWriter(f, list(row))
                                    writer.writeheader()
                                writer.writerow(row)
                    f.flush()
            print(f'Completed block {block + 1}/{args.blocks}', flush=True)
    (args.output / (stem + '_meta.json')).write_text(json.dumps(metadata, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
