"""Verify automatic SDK batching against both real loopback services."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

from .api import ApiError, HERE
from .client import ScoringClient, encode_json
from .verify_integration import running_services


class RecordingClient(ScoringClient):
    def __init__(self, *args):
        self.calls = []
        super().__init__(*args)

    def request(self, url, token, body=None):
        if body is not None:
            self.calls.append({'endpoint': url.rsplit('/', 1)[-1],
                               'bytes': len(encode_json(body)),
                               'record_ids': [r['record_id'] for r in body['records']],
                               'empty_envelope_bytes': len(encode_json({**body, 'records': []}))})
        return super().request(url, token, body)


def verify_case(name, model, count, split_by):
    with running_services(model) as (endpoints, tokens):
        client = RecordingClient(endpoints['evaluator'], endpoints['decryptor'],
                                 tokens['evaluator'], tokens['decryptor'])
        dimension = len(client.model['feature_names'])
        rows_q = [[(i - 10) * (j + 1) for j in range(dimension)] for i in range(count)]
        rows = [[value / 1000 for value in row] for row in rows_q]
        weights = [int(value) for value in client.model['weights_q']]
        expected = [sum(x * w for x, w in zip(row, weights)) for row in rows_q]
        result = client.score_many(rows, 'batch-verification')
        ids = [str(i) for i in range(count)]
        assert result['request_id'] == 'batch-verification'
        assert [record['record_id'] for record in result['records']] == ids
        assert [int(record['total_q']) for record in result['records']] == expected
        limits = client.context['limits']
        evaluate = [call for call in client.calls if call['endpoint'] == 'evaluate']
        decrypt = [call for call in client.calls if call['endpoint'] == 'decrypt']
        for calls in (evaluate, decrypt):
            assert len(calls) == 2
            assert [rid for call in calls for rid in call['record_ids']] == ids
            assert all(call['bytes'] <= limits['max_body_bytes'] and
                       len(call['record_ids']) <= limits['max_batch_records'] for call in calls)
        # Collapse the measured serialized batches into a hypothetical single request.
        unsplit = sum(call['bytes'] for call in evaluate) - evaluate[1]['empty_envelope_bytes'] + 1
        if split_by == 'rows':
            assert [len(call['record_ids']) for call in evaluate] == [limits['max_batch_records'], 1]
            assert unsplit <= limits['max_body_bytes']
        else:
            assert count <= limits['max_batch_records'] and unsplit > limits['max_body_bytes']
        before = len(client.calls)
        try:
            client.score_many(rows + [[0] * (dimension - 1)])
        except ApiError as exc:
            assert exc.code == 'invalid_request'
        else:
            raise AssertionError('invalid final row was accepted')
        assert len(client.calls) == before, 'partial scoring was sent before input validation'
        return {'case': name, 'model_id': client.model['model_id'], 'split_by': split_by,
                'synthetic_records': count, 'max_quantized_score_error': 0,
                'evaluate_batch_sizes': [len(call['record_ids']) for call in evaluate],
                'evaluate_body_bytes': [call['bytes'] for call in evaluate],
                'decrypt_body_bytes': [call['bytes'] for call in decrypt],
                'unsplit_evaluate_body_bytes': unsplit, 'limits': limits,
                'invalid_final_row_sent_no_scoring_requests': True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    report = {'verified_at_utc': datetime.now(timezone.utc).isoformat(), 'status': 'passed',
              'scope': 'real 2048-bit Paillier and two separate loopback HTTP processes',
              'cases': [verify_case('record_count_limit', None, 33, 'rows'),
                        verify_case('request_byte_limit', HERE / 'models/default_research.json', 24, 'bytes')]}
    content = json.dumps(report, indent=2) + '\n'
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(content, encoding='utf-8')
    print(content, end='')


if __name__ == '__main__':
    main()
