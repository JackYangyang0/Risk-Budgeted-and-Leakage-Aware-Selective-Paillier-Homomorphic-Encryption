"""Repeatable two-process HTTP integration check, using synthetic fixtures only."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from copy import deepcopy
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
from queue import Queue, Empty
import secrets
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Thread
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from .api import ApiError, ROOT
from .client import ScoringClient

FIXTURES = [
    ([1.25, -2, 99, 0.5], 3275000),
    ([0, 0, 0, 0], 0),
    ([-1, 2, 4, -0.5], -2975000),
    ([100, -100, 0, 100], 235000000),
    ([-100, 100, 0, -100], -235000000),
    ([0.001, -0.001, 0, 0.001], 2350),
    ([0.0005, 0.0015, 0, 0.0025], -900),
    ([1, 1, 100, 1], 750000),
    ([2, 3, -100, 4], 1400000),
    ([0.25, 0.5, 0, 0.75], 162500),
]


@contextmanager
def running_services(model=None, registry=None, reuse_tokens=None, *, arithmetic='python', relay_key=None,
                     measurement_driver=None):
    processes = []
    with TemporaryDirectory(prefix='njzq-scoring-') as temp:
        context = Path(temp) / 'public_context.json'
        try:
            endpoints = {}
            tokens = {role: secrets.token_urlsafe(32) for role in ('decryptor', 'evaluator')}
            for role in ('decryptor', 'evaluator'):
                env = os.environ.copy()
                env.pop('NJZQ_SUBTOTAL_KEY', None)
                if role == 'decryptor' and relay_key is not None:
                    env['NJZQ_SUBTOTAL_KEY'] = relay_key.hex()
                env['NJZQ_API_TOKEN'] = tokens[role]
                module = 'services.scoring_api.retained' if registry is not None else 'services.scoring_api.api'
                entry = ['-m', module] if measurement_driver is None else [str(measurement_driver), '--timed-service']
                command = [sys.executable, *entry, '--role', role, '--port', '0',
                           '--context', str(context), '--arithmetic', arithmetic]
                if registry is not None:
                    command += ['--registry', str(registry)]
                    env['NJZQ_REUSE_CALLER'] = reuse_tokens[role]
                    env['NJZQ_REUSE_RECEIPT'] = reuse_tokens['receipt']
                    if role == 'evaluator':
                        env['NJZQ_REUSE_PROVIDER'] = reuse_tokens['provider']
                if model is not None:
                    command += ['--model', str(model)]
                process = subprocess.Popen(command,
                    cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                    creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
                processes.append(process)
                ready = Queue()
                Thread(target=lambda p=process, q=ready: q.put(p.stdout.readline()), daemon=True).start()
                try:
                    line = ready.get(timeout=45)
                except Empty:
                    raise RuntimeError(f'{role} did not start within 45 seconds')
                if not line:
                    raise RuntimeError(f'{role} startup failed: {process.stderr.read()[:2000]}')
                event = json.loads(line)
                endpoints[role] = f'http://127.0.0.1:{event["port"]}'
            yield endpoints, tokens
        finally:
            for process in reversed(processes):
                if process.poll() is None:
                    process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)
                process.stdout.close()
                process.stderr.close()


def verify():
    with running_services() as (endpoints, tokens):
        client = ScoringClient(endpoints['evaluator'], endpoints['decryptor'],
                               tokens['evaluator'], tokens['decryptor'])
        rows = [row for row, _ in FIXTURES]
        t0 = time.perf_counter()
        result = client.score_many(rows, 'integration-batch')
        elapsed_ms = 1000 * (time.perf_counter() - t0)
        for returned, (_, expected) in zip(result['records'], FIXTURES):
            assert int(returned['total_q']) == expected, returned
            assert math.isclose(returned['linear_score'], expected / 1000000 - 0.25,
                                rel_tol=0, abs_tol=1e-12), returned
        single = client.score(FIXTURES[0][0], 'integration-single')
        assert int(single['total_q']) == FIXTURES[0][1]
        prepared = client.prepare([[0, 0, 0, 0]], 'fresh-zero-a')
        other = client.prepare([[0, 0, 0, 0]], 'fresh-zero-b')
        assert prepared['records'][0]['encrypted'] != other['records'][0]['encrypted']
        assert 'unused_feature' not in prepared['records'][0]['encrypted']
        assert 'unused_feature' not in prepared['records'][0]['plaintext']
        evaluated = client.request(endpoints['evaluator'] + '/v1/evaluate', tokens['evaluator'], prepared)
        assert 'linear_score' not in evaluated['records'][0]
        assert set(client.context['public_key']) == {'n', 'g'}

        negatives = {}

        def rejected(name, role, path, expected_status, body=None, token=None,
                     raw=None, content_type='application/json', extra_headers=None):
            data = raw if raw is not None else (None if body is None else json.dumps(body).encode())
            headers = {'Content-Type': content_type}
            if token is not None:
                headers['Authorization'] = 'Bearer ' + token
            if extra_headers:
                headers.update(extra_headers)
            req = Request(endpoints[role] + path, data=data, headers=headers,
                          method='POST' if data is not None else 'GET')
            try:
                with urlopen(req, timeout=15) as response:
                    raise AssertionError(f'{name}: unexpectedly accepted with {response.status}')
            except HTTPError as exc:
                assert exc.code == expected_status, (name, exc.code, exc.read())
                assert 'error' in json.load(exc)
                negatives[name] = exc.code

        ev = tokens['evaluator']
        rejected('missing_auth', 'evaluator', '/v1/context', 401)
        rejected('wrong_auth', 'evaluator', '/v1/context', 401, token='wrong')
        mutations = [
            ('stale_key', 'key_id', 'stale', 409),
            ('wrong_model', 'model_id', 'unknown', 409),
            ('empty_batch', 'records', [], 422),
            ('oversized_batch', 'records', prepared['records'] * 33, 422),
        ]
        for name, key, value, status in mutations:
            body = deepcopy(prepared)
            body[key] = value
            rejected(name, 'evaluator', '/v1/evaluate', status, body, ev)
        for name, c in [('zero_ciphertext', '0'), ('nonunit_ciphertext', str(client.public.n)),
                        ('numeric_ciphertext', 1), ('noncanonical_ciphertext', '01')]:
            body = deepcopy(prepared)
            body['records'][0]['encrypted']['feature_0'] = c
            rejected(name, 'evaluator', '/v1/evaluate', 422, body, ev)
        body = deepcopy(prepared)
        del body['records'][0]['encrypted']['feature_0']
        rejected('missing_protected_field', 'evaluator', '/v1/evaluate', 422, body, ev)
        body = deepcopy(prepared)
        body['records'][0]['plaintext']['feature_0'] = '1'
        rejected('protected_field_as_plaintext', 'evaluator', '/v1/evaluate', 422, body, ev)
        body = deepcopy(prepared)
        body['records'][0]['plaintext']['feature_3'] = '100001'
        rejected('public_feature_out_of_range', 'evaluator', '/v1/evaluate', 422, body, ev)
        body = deepcopy(prepared)
        body['records'].append(deepcopy(body['records'][0]))
        rejected('duplicate_record_id', 'evaluator', '/v1/evaluate', 422, body, ev)
        rejected('invalid_json', 'evaluator', '/v1/evaluate', 400, token=ev, raw=b'{')
        rejected('wrong_content_type', 'evaluator', '/v1/evaluate', 415,
                 token=ev, raw=b'{}', content_type='text/plain')
        rejected('oversized_body', 'evaluator', '/v1/evaluate', 413, token=ev,
                 raw=b'{}', extra_headers={'Content-Length': '262145'})
        rejected('decrypt_on_evaluator', 'evaluator', '/v1/decrypt', 404, evaluated, ev)
        rejected('evaluate_on_decryptor', 'decryptor', '/v1/evaluate', 404,
                 prepared, tokens['decryptor'])
        body = deepcopy(evaluated)
        body['records'][0]['plaintext_sum'] = '35000001'
        rejected('decrypt_sum_out_of_range', 'decryptor', '/v1/decrypt', 422,
                 body, tokens['decryptor'])
        client_checks = 0
        for row in ([float('nan'), 0, 0, 0], [101, 0, 0, 0], [True, 0, 0, 0], [1, 2]):
            try:
                client.prepare([row])
                raise AssertionError('invalid SDK input accepted')
            except ApiError:
                client_checks += 1
        schema = client.request(endpoints['evaluator'] + '/openapi.json', ev)
        assert schema['openapi'] == '3.0.3'
        assert set(schema['paths']) >= {'/healthz', '/v1/context', '/v1/evaluate', '/v1/decrypt'}
        for role in endpoints:
            with urlopen(endpoints[role] + '/healthz', timeout=10) as response:
                assert json.load(response)['role'] == role
        return {'verified_at_utc': datetime.now(timezone.utc).isoformat(),
                'status': 'passed', 'transport': 'two separate loopback HTTP processes',
                'crypto': 'existing ppcredit.paillier, 2048-bit configured modulus, CRT decryption',
                'actual_modulus_bits': client.public.n.bit_length(),
                'fixture': client.model['model_id'], 'fixture_source': 'synthetic, no credit dataset/model training',
                'exact_score_records': len(FIXTURES) + 1, 'max_quantized_score_error': 0,
                'negative_http_checks': negatives, 'sdk_input_rejections': client_checks,
                'fresh_zero_ciphertexts': True, 'zero_weight_fields_omitted': True,
                'evaluator_receives_decoded_score': False,
                'batch_records': len(FIXTURES), 'observed_batch_elapsed_ms': round(elapsed_ms, 3),
                'timing_scope': 'one local integration batch including provider encryption and both HTTP calls; not a benchmark'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    report = verify()
    text = json.dumps(report, indent=2, ensure_ascii=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + '\n', encoding='utf-8')
    print(text)


if __name__ == '__main__':
    main()
