"""Pair ordinary sealed subtotals with both Paillier backends on the same HTTP route."""
import argparse
import csv
import itertools
import json
import random
import secrets
import time
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from placement_benchmark import HERE, ROOT, ObservedClient, SIZES, machine, measure_exchange, running_services
from ppcredit import paillier
from ppcredit.native import modular_power
from services.scoring_api.sealed_subtotal import SubtotalSealer

ARMS = ('python', 'native', 'gcm')


def run_arm(name, block, order, arm, fixtures, path):
    model = json.loads((ROOT/'services/scoring_api/models'/f'{name}_research.json').read_text())
    model.update(model_id=f'{name}-subtotal', protected_input='sealed_subtotal' if arm=='gcm' else 'weighted_subtotal')
    path.write_text(json.dumps(model), encoding='utf-8')
    public = {n for n,w in zip(model['feature_names'],model['weights_q']) if int(w) and n not in model['encrypted_features']}
    key = secrets.token_bytes(32) if arm=='gcm' else None
    backend = 'native' if arm=='native' else 'python'
    arithmetic = patch.object(paillier,'pow',modular_power,create=True) if arm=='native' else nullcontext()
    with running_services(path, arithmetic=backend, relay_key=key) as (urls,tokens), arithmetic:
        client = ObservedClient(urls['evaluator'], urls['decryptor'], tokens['evaluator'], tokens['decryptor'],
                                sealer=SubtotalSealer(key) if key is not None else None)
        client.exchanges = []
        warm = client.score_many([fixtures['rows'][-1]],'warm')
        if int(warm['records'][0]['total_q']) != fixtures['expected_q'][-1]:
            raise AssertionError('Warm-up reference mismatch')
        sizes, ids = list(SIZES), list(range(24))
        random.Random(449+block).shuffle(sizes)
        random.Random(1100+block).shuffle(ids)
        for size in sizes:
            rows = [fixtures['rows'][i] for i in ids[:size]]
            client.exchanges = []
            tick = time.perf_counter_ns()
            answer = client.score_many(rows,f'job-{size}')
            elapsed = (time.perf_counter_ns()-tick)/1e6
            expected = [fixtures['expected_q'][i] for i in ids[:size]]
            if [int(r['total_q']) for r in answer['records']] != expected:
                raise AssertionError('Score mismatch')
            size_bytes,ev,dec = measure_exchange(client.exchanges, 'subtotal', {'$subtotal'}, public)
            if (ev,dec) != (1,1):
                raise AssertionError('Relay comparison requires identical two-request routes')
            for sent, reply in zip(client.exchanges[0][1]['records'],client.exchanges[0][2]['records']):
                if sent['encrypted']['$subtotal'] != reply['encrypted_sum']:
                    raise AssertionError('Evaluator did not forward the protected subtotal')
            yield dict(dataset=name,block=block+1,order=order,arm=arm,size=size,elapsed_ms=elapsed,
                       json_bytes=size_bytes,evaluator_posts=ev,decryptor_posts=dec,max_integer_error=0)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--fixtures',type=Path,default=HERE/'results/fixtures.json')
    ap.add_argument('--output',type=Path,default=HERE/'results')
    args=ap.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    fixtures=json.loads(args.fixtures.read_text())
    orders=list(itertools.permutations(ARMS))
    random.Random(719).shuffle(orders)
    with (args.output/'relay_fixed.csv').open('x',newline='',encoding='utf-8') as f, TemporaryDirectory() as tmp:
        writer=None
        for block in range(6):
            for name in (('german','default') if block%2==0 else ('default','german')):
                for order,arm in enumerate(orders[(block+3*(name=='default'))%6],1):
                    for row in run_arm(name,block,order,arm,fixtures[name],Path(tmp)/'model.json'):
                        if writer is None:
                            writer=csv.DictWriter(f,list(row))
                            writer.writeheader()
                        writer.writerow(row)
            f.flush()
            print(f'Fixed relay block {block+1}/6',flush=True)
    (args.output/'relay_fixed_meta.json').write_text(json.dumps(dict(host=machine(),blocks=6,
            arms=ARMS,sizes=SIZES,key_setup_timed=False,nonce_bits=96,tag_bits=128),indent=2)+'\n',encoding='utf-8')


if __name__=='__main__':
    main()
