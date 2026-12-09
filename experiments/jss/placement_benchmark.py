"""Measure four placements of the same public linear score on two loopback services."""
import argparse
import csv
import gc
import json
import os
import platform
import random
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from services.scoring_api.client import ScoringClient, encode_json
from services.scoring_api.verify_integration import running_services

ARMS = ('full', 'selective', 'subtotal', 'total')
SIZES = (1, 8, 24)
ORDERS = ((0, 1, 3, 2), (1, 2, 0, 3), (2, 3, 1, 0), (3, 0, 2, 1))


class ObservedClient(ScoringClient):
    def request(self, url, token, body=None):
        result = super().request(url, token, body)
        if body is not None:
            self.exchanges.append((url.rsplit('/', 1)[-1], body, result))
        return result


def measure_exchange(exchanges, arm, expected_slots, public_fields):
    body_bytes = 0
    eval_posts = 0
    decrypt_posts = 0
    for path, sent, received in exchanges:
        body_bytes += len(encode_json(sent)) + len(encode_json(received))
        if path == 'evaluate':
            eval_posts += 1
            for record in sent['records']:
                if set(record['encrypted']) != expected_slots or set(record['plaintext']) != public_fields:
                    raise AssertionError('Unexpected evaluator-visible input fields')
            if any(set(r) != {'record_id', 'encrypted_sum', 'plaintext_sum'} for r in received['records']):
                raise AssertionError('Unexpected evaluator response fields')
        elif path == 'decrypt':
            decrypt_posts += 1
        else:
            raise AssertionError(path)
    if not decrypt_posts or (eval_posts == 0) != (arm == 'total'):
        raise AssertionError('Unexpected computation placement')
    return body_bytes, eval_posts, decrypt_posts


def provider_total(client, rows, request_id):
    # The benchmark sizes fit one decryptor request. The full-field model makes
    # its encrypted-branch bound equal the sum of all absolute term bounds.
    weights = list(map(int, client.model['weights_q']))
    records = []
    for i, row in enumerate(rows):
        q = sum(w*x for w, x in zip(weights, client.quantize(row)))
        records.append(dict(record_id=str(i), encrypted_sum=str(client.public.encrypt(q)), plaintext_sum='0'))
    envelope = dict(request_id=request_id, key_id=client.context['key_id'],
                    model_id=client.model['model_id'], records=records)
    result = client.request(client.decryptor + '/v1/decrypt', client.decryptor_token, envelope)
    if any(result[k] != envelope[k] for k in ('request_id', 'key_id', 'model_id')):
        raise AssertionError('Unexpected release context')
    return result


def schedule(dataset_index, blocks):
    rng = random.Random(9137 + dataset_index)
    sequence = []
    while len(sequence) < blocks:
        names = list(ARMS)
        rng.shuffle(names)
        order_rows = list(ORDERS)
        rng.shuffle(order_rows)
        sequence.extend([[names[i] for i in row] for row in order_rows])
    return sequence[:blocks]


def measure_arm(dataset, block, position, arm, fixture, model, temp):
    model = dict(model, model_id=f'{dataset}-{arm}')
    if arm in ('total', 'full'):
        model['encrypted_features'] = model['feature_names']
    if arm == 'subtotal':
        model['protected_input'] = 'weighted_subtotal'
    path = temp / 'model.json'
    path.write_text(json.dumps(model), encoding='utf-8')
    active = {n for n,w in zip(model['feature_names'], model['weights_q']) if int(w)}
    protected = active & set(model['encrypted_features'])
    expected_slots = {'$subtotal'} if arm == 'subtotal' else protected
    public_fields = active - protected
    with running_services(path) as (endpoints, tokens):
        client = ObservedClient(endpoints['evaluator'], endpoints['decryptor'],
                                tokens['evaluator'], tokens['decryptor'], timeout=90)
        score = provider_total if arm == 'total' else ScoringClient.score_many
        client.exchanges = []
        warm = score(client, [fixture['rows'][-1]], 'warm-up')
        if int(warm['records'][0]['total_q']) != fixture['expected_q'][-1]:
            raise AssertionError('Warm-up integer mismatch')
        jobs = []
        sizes = list(SIZES)
        random.Random(449 + block).shuffle(sizes)  # Same within every paired block.
        pool = list(range(24))
        random.Random(1100 + block).shuffle(pool)
        for size in sizes:
            ids = pool[:size]
            rows = [fixture['rows'][i] for i in ids]
            client.exchanges = []
            started = time.perf_counter_ns()
            result = score(client, rows, 'measured-job')
            wall_ms = (time.perf_counter_ns()-started)/1e6
            body_bytes, ev, dec = measure_exchange(client.exchanges, arm, expected_slots, public_fields)
            if [r['record_id'] for r in result['records']] != list(map(str,range(size))):
                raise AssertionError('Ordering mismatch')
            errors = [abs(int(r['total_q']) - fixture['expected_q'][i])
                      for r,i in zip(result['records'], ids)]
            if max(errors) != 0:
                raise AssertionError('Integer score mismatch')
            jobs.append(dict(dataset=dataset, block=block+1, order=position+1, arm=arm, size=size,
                             elapsed_ms=wall_ms, json_bytes=body_bytes, evaluator_posts=ev,
                             decryptor_posts=dec, max_integer_error=max(errors),
                             modulus_bits=client.public.n.bit_length()))
        return jobs


def machine():
    cpu = platform.processor()
    memory_bytes = None
    if os.name == 'nt':
        import ctypes
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r'HARDWARE\DESCRIPTION\System\CentralProcessor\0') as key:
            cpu = winreg.QueryValueEx(key, 'ProcessorNameString')[0].strip()
        installed = ctypes.c_ulonglong()
        if ctypes.windll.kernel32.GetPhysicallyInstalledSystemMemory(ctypes.byref(installed)):
            memory_bytes = installed.value*1024
    import Crypto
    return dict(os=platform.platform(), cpu=cpu, logical_cpus=os.cpu_count(), installed_memory_bytes=memory_bytes,
                python=platform.python_version(), pycryptodome=Crypto.__version__, timer='perf_counter_ns',
                service_transport='loopback HTTP/1.0 via urllib, fresh connection per request; no TLS or pool',
                gc_enabled=gc.isenabled())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=HERE/'results')
    parser.add_argument('--fixtures', type=Path, default=HERE/'results/fixtures.json')
    parser.add_argument('--blocks', type=int, default=8)
    args = parser.parse_args()
    if args.blocks < 1:
        parser.error('blocks must be positive')
    fixtures = json.loads(args.fixtures.read_text())
    args.output.mkdir(parents=True, exist_ok=True)
    name = args.output/'placement.csv'
    if name.exists():
        parser.error(f'{name} already exists; choose another output directory')
    data = ['german','default']
    schedules = {d: schedule(i, args.blocks) for i,d in enumerate(data)}
    info = dict(machine=machine(), blocks=args.blocks, sizes=SIZES, schedule=schedules)
    (args.output/'machine.json').write_text(json.dumps(info, indent=2)+'\n', encoding='utf-8')
    with name.open('x', newline='', encoding='utf-8') as handle, TemporaryDirectory() as temp:
        writer = None
        for block in range(args.blocks):
            for dataset in (data if block % 2 == 0 else data[::-1]):
                model = json.loads((ROOT/'services/scoring_api/models'/f'{dataset}_research.json').read_text())
                for pos, arm in enumerate(schedules[dataset][block]):
                    jobs = measure_arm(dataset, block, pos, arm, fixtures[dataset], model, Path(temp))
                    if writer is None:
                        writer = csv.DictWriter(handle, list(jobs[0]))
                        writer.writeheader()
                    writer.writerows(jobs)
                    handle.flush()
                print(f'Finished block {block+1}/{args.blocks}, {dataset}', flush=True)


if __name__ == '__main__':
    main()
