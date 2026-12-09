"""Exercise approved model changes over HTTP after the provider process exits."""
import argparse
import json
import math
import os
from pathlib import Path
import secrets
import subprocess
import sys
from tempfile import TemporaryDirectory
from urllib.error import HTTPError
from urllib.request import Request, urlopen

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from services.scoring_api.client import RecordEncoder, encode_json
from services.scoring_api.verify_integration import running_services

PURPOSE = 'credit-reassessment'


def exchange(actor, url, token, body, trace):
    payload = None if body is None else encode_json(body)
    req = Request(url, data=payload, headers={'Authorization': 'Bearer ' + token,
                                             'Content-Type': 'application/json'})
    try:
        response = urlopen(req, timeout=30)
    except HTTPError as exc:
        response = exc
    with response:
        raw = response.read()
        status = response.status
    trace.append(dict(actor=actor, endpoint=url.split('/v2/')[-1], status=status,
                      request_bytes=len(payload or b''), response_bytes=len(raw)))
    return status, json.loads(raw)


def worker(role, args):
    trace = []
    if role == 'provider':
        status, context = exchange(role, args['url'] + '/v2/context', args['token'], None, trace)
        if status != 200:
            raise RuntimeError(context)
        body = RecordEncoder(context).prepare([args['row']], request_id=args.get('handle', 'case-001'),
                                              full_protected=args.get('full_protected', False))
        body['purpose'] = PURPOSE
        status, receipt = exchange(role, args['url'] + '/v2/retain', args['token'], body, trace)
        if status != 200:
            raise RuntimeError(receipt)
        return dict(receipt=receipt, trace=trace, disclosed_fields=sorted(body['records'][0]['plaintext']),
                    ciphertext_slots=len(body['records'][0]['encrypted']))
    results = []
    for query in args['queries']:
        steps = []
        status, reply = exchange(role, args['evaluator'] + '/v2/rescore', args['eval_token'], query, steps)
        if status == 200:
            evaluation = reply['evaluation']
            if (len(evaluation['records']) != 1 or evaluation.get('purpose') != query['purpose']
                    or any(evaluation.get(k) != query[k] for k in ('request_id', 'key_id', 'model_id'))
                    or evaluation['records'][0]['record_id'] != query['handle']
                    or set(evaluation['records'][0]) != {'record_id', 'encrypted_sum', 'plaintext_sum'}):
                raise AssertionError('Unexpected evaluator output')
            status, reply = exchange(role, args['decryptor'] + '/v2/release', args['dec_token'], reply, steps)
        if status == 200 and (any(reply.get(k) != query[k] for k in ('request_id', 'key_id', 'model_id'))
                              or reply['records'][0]['record_id'] != query['handle']):
            raise AssertionError('Release context mismatch')
        results.append(dict(status=status, result=reply.get('records', [None])[0],
                            code=reply.get('error', {}).get('code', 'released'), trace=steps))
    return results


def separate_process(role, payload):
    env = {k: v for k, v in os.environ.items() if not k.startswith('NJZQ_')}
    run = subprocess.run([sys.executable, str(Path(__file__).resolve()), '--worker', role],
                         input=json.dumps(payload), capture_output=True, check=False, text=True,
                         env=env, timeout=90)
    if run.returncode:
        raise RuntimeError(f'{role} process failed: {run.stderr}')
    return json.loads(run.stdout)


def publish(path, models, key_id):
    entries = {m['model_id']: dict(model=m, key_id=key_id) for m in models}
    pending = path.with_suffix('.new')
    pending.write_text(json.dumps(entries), encoding='utf-8')
    pending.replace(path)


def changed_weight(model, field, delta):
    weights = list(model['weights_q'])
    pos = model['feature_names'].index(field)
    weights[pos] = str(int(weights[pos]) + delta)
    return weights


def run_session(representation, model, row, expected_v1, path, old_key=None):
    origin = dict(model, model_id='score-v1', encoding_id='default-seed42-preprocessing-v1',
                  reuse_purpose=PURPOSE, protected_input=representation)
    if old_key is not None:
        origin['weights_q'] = changed_weight(origin, 'X3', -int(origin['weights_q'][2]))
    model_path, registry = path / 'origin.json', path / 'approved.json'
    model_path.write_text(json.dumps(origin), encoding='utf-8')
    publish(registry, [], '')
    tokens = {name: secrets.token_urlsafe(32) for name in ('evaluator', 'decryptor', 'provider', 'receipt')}
    with running_services(model_path, registry=registry, reuse_tokens=tokens) as (endpoints, _):
        upload = separate_process('provider', dict(url=endpoints['evaluator'], token=tokens['provider'], row=row))
        key_id = upload['receipt']['key_id']
        caller = dict(**endpoints, eval_token=tokens['evaluator'], dec_token=tokens['decryptor'])
        base = dict(origin, model_id='rescored-protected', weights_q=changed_weight(origin, 'X6', 237))
        visible = dict(origin, model_id='rescored-public', weights_q=changed_weight(origin, 'X1', 419))
        policy = dict(origin, model_id='new-field-policy', encrypted_features=[*origin['encrypted_features'], 'X2'])
        encoding = dict(origin, model_id='refit-preprocessor', encoding_id='default-refit-preprocessing-v2')
        active = dict(origin, model_id='activate-X3', weights_q=changed_weight(origin, 'X3', 73))
        models = [origin, base, visible, policy, encoding, active]
        def query(m, key=key_id, purpose=PURPOSE):
            return dict(handle=upload['receipt']['handle'], model_id=m['model_id'], key_id=key,
                        purpose=purpose, request_id='run-' + m['model_id'])
        before = separate_process('caller', dict(**caller, queries=[query(base)]))[0]
        if before['status'] != 403 or before['code'] != 'version_not_approved':
            raise AssertionError('Version was usable before publication')
        publish(registry, models, key_id)
        cases = [('original', origin, query(origin), 'released')]
        if old_key is None:
            cases += [('protected_weights', base, query(base),
                       'released' if representation == 'fields' else 'new_subtotal_required'),
                      ('public_weights', visible, query(visible), 'released'),
                      ('tightened_policy', policy, query(policy), 'policy_changed'),
                      ('changed_encoding', encoding, query(encoding), 'encoding_changed'),
                      ('other_purpose', base, query(base, purpose='other-use'), 'purpose_mismatch')]
        else:
            if old_key == key_id:
                raise AssertionError('New service did not rotate the key')
            cases += [('activated_missing_field', active, query(active), 'missing_input'),
                      ('previous_key', origin, query(origin, key=old_key), 'key_mismatch')]
        observed = separate_process('caller', dict(**caller, queries=[q for _, _, q, _ in cases]))
    # The coordinator checks truth only after the independent caller has exited.
    from decimal import Decimal, ROUND_HALF_EVEN
    x = [int((Decimal(str(v)) * origin['x_scale']).to_integral_value(rounding=ROUND_HALF_EVEN)) for v in row]
    results = [dict(scenario='before_approval', **before)]
    for (name, target, _, code), item in zip(cases, observed, strict=True):
        expected_status = 200 if code == 'released' else 403 if code == 'purpose_mismatch' else 409
        if (item['status'], item['code']) != (expected_status, code):
            raise AssertionError(f'{name}: {item}')
        if code == 'released':
            truth = sum(int(w) * v for w, v in zip(target['weights_q'], x))
            if name == 'original' and old_key is None and truth != expected_v1:
                raise AssertionError('Original model differs from the archived fixture')
            real = target['intercept'] + truth / (target['x_scale'] * target['w_scale'])
            if int(item['result']['total_q']) != truth or not math.isclose(item['result']['linear_score'], real,
                                                                           rel_tol=0, abs_tol=1e-12):
                raise AssertionError('Updated score differs from the integer reference')
            item['expected_q'] = truth
        results.append(dict(scenario=name, **item))
    return dict(representation=representation, source_key=key_id, provider_exit_code=0,
                submission=upload, cases=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker', choices=('provider', 'caller'))
    parser.add_argument('--fixtures', type=Path, default=HERE / 'results/fixtures.json')
    parser.add_argument('--output', type=Path, default=HERE / 'results/model_update.json')
    args = parser.parse_args()
    if args.worker:
        print(json.dumps(worker(args.worker, json.load(sys.stdin))))
        return
    if args.output.exists():
        parser.error('Choose a fresh output path for a new service session.')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    model = json.loads((ROOT / 'services/scoring_api/models/default_research.json').read_text())
    fixture = json.loads(args.fixtures.read_text())['default']
    inputs = (model, fixture['rows'][0], fixture['expected_q'][0])
    with TemporaryDirectory(prefix='jss-update-') as temp:
        path = Path(temp)
        fields = run_session('fields', *inputs, path)
        subtotal = run_session('weighted_subtotal', *inputs, path)
        changed = run_session('fields', *inputs, path, old_key=fields['source_key'])
    data = dict(dataset='default', held_out_position=fixture['held_out_positions'][0], purpose=PURPOSE,
                sessions=dict(fields=fields, subtotal=subtotal, rotated_sparse=changed))
    args.output.write_text(json.dumps(data, indent=2) + '\n', encoding='utf-8')
    print('Verified separate provider and caller processes, approved updates and resubmission cases.')


if __name__ == '__main__':
    main()
