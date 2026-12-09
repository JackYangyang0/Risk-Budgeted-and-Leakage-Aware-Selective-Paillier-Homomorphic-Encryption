"""Attribute 24-record loopback job time using the normal client and disposable timed services."""
import argparse
import csv
import json
import random
import secrets
import sys
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns
from unittest.mock import patch

from placement_benchmark import HERE, ROOT, ORDERS, ObservedClient, measure_exchange, running_services
from ppcredit import paillier
from ppcredit.native import modular_power
from services.scoring_api import api
from services.scoring_api.sealed_subtotal import SubtotalSealer

ARMS = ('fields_python', 'subtotal_python', 'subtotal_native', 'gcm')


def timed_service():
    original = api.ScoringApplication.process

    def timed_process(application, body):
        start = perf_counter_ns()
        response = original(application, body)
        response['_diagnostic_ns'] = perf_counter_ns() - start
        return response

    # This response field exists only in this diagnostic subprocess.
    with patch.object(api.ScoringApplication, 'process', timed_process):
        api.main()


class TimedClient(ObservedClient):
    def reset(self):
        self.provider_ns = 0
        self.service_ns = {'evaluate': 0, 'decrypt': 0}
        self.exchanges = []

    def quantize(self, row):
        start = perf_counter_ns()
        result = super().quantize(row)
        self.provider_ns += perf_counter_ns() - start
        return result

    def _encrypted_records(self, rows, request_id=None, **options):
        records = super()._encrypted_records(rows, request_id, **options)
        for _ in rows:
            start = perf_counter_ns()
            record = next(records)
            self.provider_ns += perf_counter_ns() - start
            yield record

    def request(self, url, token, body=None):
        response = super().request(url, token, body)
        if body is not None:
            self.service_ns[url.rsplit('/', 1)[-1]] += response.pop('_diagnostic_ns')
        return response


def measure(dataset, arm, block, fixture, temp):
    fields = arm == 'fields_python'
    sealed = arm == 'gcm'
    native = arm == 'subtotal_native'
    model = json.loads((ROOT/'services/scoring_api/models'/f'{dataset}_research.json').read_text())
    model['protected_input'] = 'fields' if fields else 'sealed_subtotal' if sealed else 'weighted_subtotal'
    file = temp/'model.json'
    file.write_text(json.dumps(model), encoding='utf-8')
    key = secrets.token_bytes(32) if sealed else None
    arithmetic = patch.object(paillier, 'pow', modular_power, create=True) if native else nullcontext()
    with running_services(file, arithmetic='native' if native else 'python', relay_key=key,
                          measurement_driver=Path(__file__).resolve()) as (urls, tokens), arithmetic:
        client = TimedClient(urls['evaluator'], urls['decryptor'], tokens['evaluator'], tokens['decryptor'],
                             timeout=90, sealer=SubtotalSealer(key) if sealed else None)
        client.reset()
        warm = client.score_many([fixture['rows'][-1]], 'warm')
        assert int(warm['records'][0]['total_q']) == fixture['expected_q'][-1]
        indices = list(range(24))
        random.Random(1100 + block).shuffle(indices)
        rows = [fixture['rows'][i] for i in indices]
        client.reset()
        start = perf_counter_ns()
        answer = client.score_many(rows, 'phase-job')
        elapsed = perf_counter_ns() - start
        assert [int(r['total_q']) for r in answer['records']] == [fixture['expected_q'][i] for i in indices]
        active = {n for n, w in zip(model['feature_names'], model['weights_q']) if int(w)}
        protected = active.intersection(model['encrypted_features'])
        _, evaluate, decrypt = measure_exchange(client.exchanges, 'selective' if fields else 'subtotal',
                                                protected if fields else {'$subtotal'}, active - protected)
        assert (evaluate, decrypt) == ((2, 2) if fields else (1, 1))
        ev, dec = client.service_ns['evaluate'], client.service_ns['decrypt']
        other = elapsed - client.provider_ns - ev - dec
        assert other >= 0
        return dict(job_ms=elapsed/1e6, provider_ms=client.provider_ns/1e6, evaluator_ms=ev/1e6,
                    decryptor_ms=dec/1e6, remaining_ms=other/1e6, posts=evaluate+decrypt,
                    verified_records=len(rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fixtures', type=Path, default=HERE/'results/fixtures.json')
    parser.add_argument('--output', type=Path, default=HERE/'results')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    fixtures = json.loads(args.fixtures.read_text())
    with (args.output/'phase_fixed.csv').open('x', newline='', encoding='utf-8') as out, TemporaryDirectory() as temp:
        writer = None
        for block in range(4):
            for dataset in (('german', 'default') if block % 2 == 0 else ('default', 'german')):
                for pos, idx in enumerate(ORDERS[(block + 2*(dataset == 'default')) % 4], 1):
                    arm = ARMS[idx]
                    result = dict(dataset=dataset, block=block+1, order=pos, arm=arm,
                                  **measure(dataset, arm, block, fixtures[dataset], Path(temp)))
                    if writer is None:
                        writer = csv.DictWriter(out, list(result))
                        writer.writeheader()
                    writer.writerow(result)
                    out.flush()
            print(f'Completed phase block {block+1}/4', flush=True)


if __name__ == '__main__':
    if '--timed-service' in sys.argv:
        sys.argv.remove('--timed-service')
        timed_service()
    else:
        main()
