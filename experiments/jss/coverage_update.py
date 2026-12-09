"""Compare active-only and full protected coverage in one offline HTTP session."""
import argparse
import json
import secrets
from pathlib import Path
from tempfile import TemporaryDirectory

from model_update import HERE, ROOT, PURPOSE, publish, running_services, separate_process
from services.scoring_api.client import quantize_row


def run(fixture, temp):
    base = json.loads((ROOT/'services/scoring_api/models/default_research.json').read_text())
    names = base['feature_names']
    assert 'X6' in base['encrypted_features'] and 'X3' not in base['encrypted_features']
    dormant = list(base['weights_q'])
    for field in ('X3', 'X6'):
        dormant[names.index(field)] = '0'
    origin = dict(base, model_id='dormant', weights_q=dormant, protected_input='fields',
                  reuse_purpose=PURPOSE, encoding_id='default-seed42-preprocessing-v1')
    models = [origin]
    for field in ('X6', 'X3'):
        weights = list(dormant)
        weights[names.index(field)] = base['weights_q'][names.index(field)]
        models.append(dict(origin, model_id='activate-'+field, weights_q=weights))
    source, registry = temp/'origin.json', temp/'registry.json'
    source.write_text(json.dumps(origin), encoding='utf-8')
    publish(registry, [], '')
    tokens = {role: secrets.token_urlsafe(32) for role in ('provider','evaluator','decryptor','receipt')}
    row = fixture['rows'][0]
    inputs = quantize_row(base, row)
    results = {}
    with running_services(source, registry, tokens) as (urls, _):
        for contract, handle in [('active','row-a'), ('policy','row-p')]:
            # Each provider process terminates on return, before the new versions are approved.
            results[contract] = separate_process('provider', dict(url=urls['evaluator'], token=tokens['provider'],
                        row=row, handle=handle, full_protected=contract=='policy'))
        sparse, complete = results['active'], results['policy']
        assert sparse['receipt']['key_id'] == complete['receipt']['key_id']
        assert sparse['disclosed_fields'] == complete['disclosed_fields'] and 'X3' not in sparse['disclosed_fields']
        assert complete['ciphertext_slots'] == sparse['ciphertext_slots'] + 1 == len(base['encrypted_features'])
        key = sparse['receipt']['key_id']
        publish(registry, models, key)
        for contract, result in results.items():
            queries = [dict(purpose=PURPOSE, handle=result['receipt']['handle'], model_id=m['model_id'],
                            key_id=key, request_id='use-'+m['model_id']) for m in models]
            outcomes = separate_process('caller', dict(**urls, eval_token=tokens['evaluator'],
                                        dec_token=tokens['decryptor'], queries=queries))
            cases = {}
            for model, item in zip(models, outcomes, strict=True):
                name = model['model_id']
                allowed = name=='dormant' or (name=='activate-X6' and contract=='policy')
                if allowed:
                    expected = sum(int(w)*v for w,v in zip(model['weights_q'], inputs))
                    assert item['status']==200 and int(item['result']['total_q'])==expected
                else:
                    assert (item['status'], item['code']) == (409, 'missing_input')
                cases[name] = dict(status=item['status'], outcome=item['code'],
                                   total_q=int(item['result']['total_q']) if allowed else None,
                                   provider_bytes=sum(t['request_bytes'] for t in item['trace'] if t['actor']=='provider'))
            result['cases'] = cases
    return dict(dataset='default', held_out_position=fixture['held_out_positions'][0], contracts=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fixtures', type=Path, default=HERE/'results/fixtures.json')
    parser.add_argument('--output', type=Path, default=HERE/'results/coverage_update.json')
    args = parser.parse_args()
    with TemporaryDirectory() as temp:
        result = run(json.loads(args.fixtures.read_text())['default'], Path(temp))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2)+'\n', encoding='utf-8')


if __name__ == '__main__':
    main()
