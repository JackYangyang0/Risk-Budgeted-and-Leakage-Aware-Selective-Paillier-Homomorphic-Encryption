"""Focused regression cases for inactive coefficients and the weighted-subtotal wire format."""
import json
import secrets
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'ppcredit_experiment_v3_1')]
from ppcredit.mask import InfeasiblePolicyError
from ppcredit import paillier
from run_experiments import build_masks
from services.scoring_api.client import ScoringClient
from services.scoring_api.verify_integration import running_services
from services.scoring_api.sealed_subtotal import SubtotalSealer, associated_data, open_subtotal


def main():
    # Boundary vectors distinguish no inverse from the exactly-one-inverse case.
    pair=paillier.PaillierKeypair.generate(256)
    values=[-3,0,7]
    ciphers=[pair.public.encrypt(x) for x in values]
    for weights in ([],[0,0,0],[5,1,2],[-1,-2,-3],[2,0,-7]):
        with patch.object(paillier,'invmod',wraps=paillier.invmod) as counted:
            result=pair.public.grouped_sum(zip(ciphers,weights))
            assert counted.call_count==int(any(w<0 for w in weights))
        assert pair.private.decrypt(result)==sum(x*w for x,w in zip(values,weights))
    key=secrets.token_bytes(32)
    sealer=SubtotalSealer(key)
    context=('key','purpose','model','submission','record')
    aad=associated_data(*context)
    wire=sealer.seal(-12,aad)
    assert open_subtotal(key,wire,aad)==-12 and sealer.seal(-12,aad)[:24]!=wire[:24]
    for i in range(len(context)):
        other=list(context)
        other[i]+='-other'
        try:
            open_subtotal(key,wire,associated_data(*other))
        except ValueError:
            continue
        raise AssertionError('Unexpected acceptance under a different record or context')
    # The second float is nonzero but rounds to zero at scale 1000.
    bundle = SimpleNamespace(weights=np.array([1., .0001]))
    risk = SimpleNamespace(R=np.array([.8, .7]), high_mask=np.array([True, True]))
    try:
        build_masks(bundle, risk, 1., 2, .5, 1000)
    except InfeasiblePolicyError:
        pass
    else:
        raise AssertionError('Encoded field count was silently reduced')
    masks, _ = build_masks(bundle, risk, 1., 1, .5, 1000)
    if not masks['proposed'][0]:
        raise AssertionError('Active field missing from a feasible selection')
    model = json.loads((ROOT/'services/scoring_api/models/demo_linear.json').read_text())
    model['protected_input'] = 'weighted_subtotal'
    cases = ([0,0,0,0], [1.25,-2,99,.5], [-1,2,4,-.5])
    expected = [0,3275000,-2975000]
    with TemporaryDirectory() as temp:
        for index, hidden in enumerate((model['encrypted_features'],[],model['feature_names'])):
            model['encrypted_features'] = hidden
            model['model_id'] = f'contract-case-{index}'
            path = Path(temp)/'model.json'
            path.write_text(json.dumps(model), encoding='utf-8')
            with running_services(path) as (urls,tokens):
                client = ScoringClient(urls['evaluator'],urls['decryptor'],tokens['evaluator'],tokens['decryptor'])
                zero = client.prepare([list(cases[0])])['records'][0]['encrypted']
                other = client.prepare([list(cases[0])])['records'][0]['encrypted']
                if zero.keys() != {'$subtotal'} or zero == other:
                    raise AssertionError('Subtotal zero was not freshly encoded')
                result = client.score_many([list(r) for r in cases])
                if [int(r['total_q']) for r in result['records']] != expected:
                    raise AssertionError('Signed or empty-subset sum mismatch')
    print('Passed grouped signed sums, GCM context and nonce checks, encoded counts and HTTP subtotals.')


if __name__ == '__main__':
    main()
