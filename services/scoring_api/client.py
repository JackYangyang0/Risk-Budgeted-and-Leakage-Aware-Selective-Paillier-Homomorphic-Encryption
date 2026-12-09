"""Provider/platform SDK: encrypt locally, evaluate remotely, release to caller."""
from __future__ import annotations

from decimal import Decimal, InvalidOperation, ROUND_HALF_EVEN
import json
import math
import uuid
from urllib.request import Request, urlopen

from .api import PaillierPublicKey, SUBTOTAL_SLOT, require


def encode_json(body):
    return json.dumps(body, allow_nan=False, separators=(',', ':')).encode('utf-8')


def quantize_row(model, row):
    require(isinstance(row, (list, tuple)) and len(row) == len(model['feature_names']),
            'feature vector must match the published feature order')
    result = []
    for value, bound in zip(row, model['max_abs_features_q']):
        require(type(value) in (int, float) and math.isfinite(value), 'features must be finite numbers')
        require(abs(value) <= int(bound) / model['x_scale'], 'feature exceeds configured bound')
        try:
            q = int((Decimal(str(value)) * model['x_scale']).to_integral_value(rounding=ROUND_HALF_EVEN))
        except (InvalidOperation, ValueError):
            raise ValueError('feature cannot be quantized')
        require(abs(q) <= int(bound), 'quantized feature exceeds configured bound')
        result.append(q)
    return result


class RecordEncoder:
    """Prepare provider inputs using the model context and its optional GCM sealer."""

    def __init__(self, context, sealer=None):
        self.context, self.model = context, context['model']
        self.sealer = sealer
        self.sealed = self.model.get('protected_input') == 'sealed_subtotal'
        if self.sealed:
            require(sealer is not None, 'provider subtotal sealer is required')
            self.public = None
        else:
            self.public = PaillierPublicKey(n=int(context['public_key']['n']), g=int(context['public_key']['g']))

    def quantize(self, row):
        return quantize_row(self.model, row)

    def _envelope(self, request_id):
        return {'request_id': request_id or uuid.uuid4().hex, 'key_id': self.context['key_id'],
                'model_id': self.model['model_id'], 'records': []}

    def _encrypted_records(self, rows, request_id=None, *, full_protected=False):
        encrypted = set(self.model['encrypted_features'])
        subtotal_input = self.sealed or self.model.get('protected_input') == 'weighted_subtotal'
        for i, row in enumerate(rows):
            enc, plain = {}, {}
            subtotal = 0
            for name, weight, value in zip(self.model['feature_names'], self.model['weights_q'], row):
                if int(weight) == 0 and not (full_protected and name in encrypted):
                    continue
                if name in encrypted:
                    if subtotal_input:
                        subtotal += int(weight) * value
                    else:
                        enc[name] = str(self.public.encrypt(value))  # Includes fresh encryption of zero.
                else:
                    plain[name] = str(value)
            if self.sealed:
                from .sealed_subtotal import associated_data
                aad = associated_data(self.context['key_id'], self.model.get('reuse_purpose','scoring'),
                                      self.model['model_id'], request_id, str(i))
                enc[SUBTOTAL_SLOT] = self.sealer.seal(subtotal, aad)
            elif subtotal_input:
                enc[SUBTOTAL_SLOT] = str(self.public.encrypt(subtotal))
            yield {'record_id': str(i), 'encrypted': enc, 'plaintext': plain}

    def prepare(self, rows, request_id=None, *, full_protected=False):
        """Build one submission. Full protected coverage is available on v2 field retention."""
        max_records = self.context['limits']['max_batch_records']
        require(isinstance(rows, list) and 1 <= len(rows) <= max_records,
                f'single request requires 1..{max_records} rows')
        envelope = self._envelope(request_id)
        if full_protected:
            require(self.model.get('protected_input', 'fields') == 'fields', 'full coverage requires field ciphertexts')
            envelope['protected_coverage'] = 'policy'
        envelope['records'] = list(self._encrypted_records([self.quantize(row) for row in rows],
                                   envelope['request_id'], full_protected=full_protected))
        return envelope

class ScoringClient(RecordEncoder):
    def __init__(self, evaluator_url, decryptor_url, evaluator_token, decryptor_token, timeout=30, sealer=None):
        self.evaluator = evaluator_url.rstrip('/')
        self.decryptor = decryptor_url.rstrip('/')
        self.evaluator_token, self.decryptor_token = evaluator_token, decryptor_token
        self.timeout = timeout
        context = self.request(self.evaluator + '/v1/context', evaluator_token)
        other = self.request(self.decryptor + '/v1/context', decryptor_token)
        require(context == other, 'evaluator and decryptor must serve the same key and model')
        super().__init__(context, sealer)

    def request(self, url, token, body=None):
        payload = None if body is None else encode_json(body)
        if payload is not None:
            require(len(payload) <= self.context['limits']['max_body_bytes'],
                    'request body exceeds the published byte limit', 413, 'body_too_large')
        request = Request(url, data=payload, headers={'Authorization': 'Bearer ' + token,
                          'Content-Type': 'application/json'}, method='GET' if body is None else 'POST')
        with urlopen(request, timeout=self.timeout) as response:
            return json.load(response)

    def _batches(self, envelope, records):
        limits = self.context['limits']
        max_records, max_bytes = limits['max_batch_records'], limits['max_body_bytes']
        base_bytes = len(encode_json(envelope))
        weights = dict(zip(self.model['feature_names'], map(int, self.model['weights_q'])))
        # The evaluator returns one aggregate ciphertext even for an all-plaintext policy.
        if self.sealed:
            from .sealed_subtotal import WIRE_CHARS
            max_aggregate = 'f' * WIRE_CHARS
        else:
            max_aggregate = str(self.public.n2 - 1)
        batch, evaluate_bytes, decrypt_bytes = [], base_bytes, base_bytes
        for record in records:
            evaluate_size = len(encode_json(record))
            public_sum = sum(int(value) * weights[name] for name, value in record['plaintext'].items())
            decrypt_size = len(encode_json({'record_id': record['record_id'],
                                            'encrypted_sum': max_aggregate,
                                            'plaintext_sum': str(public_sum)}))
            require(base_bytes + max(evaluate_size, decrypt_size) <= max_bytes,
                    f"record {record['record_id']} alone exceeds the request body limit", 413, 'body_too_large')
            if batch and (len(batch) == max_records or evaluate_bytes + 1 + evaluate_size > max_bytes
                          or decrypt_bytes + 1 + decrypt_size > max_bytes):
                yield {**envelope, 'records': batch}
                batch, evaluate_bytes, decrypt_bytes = [], base_bytes, base_bytes
            separator = int(bool(batch))
            evaluate_bytes += separator + evaluate_size
            decrypt_bytes += separator + decrypt_size
            batch.append(record)
        if batch:
            yield {**envelope, 'records': batch}

    def _score_batch(self, payload):
        evaluated = self.request(self.evaluator + '/v1/evaluate', self.evaluator_token, payload)
        require(evaluated['request_id'] == payload['request_id'] and
                evaluated['key_id'] == payload['key_id'] and evaluated['model_id'] == payload['model_id'] and
                [r['record_id'] for r in evaluated['records']] == [r['record_id'] for r in payload['records']],
                'evaluator response does not match request')
        result = self.request(self.decryptor + '/v1/decrypt', self.decryptor_token, evaluated)
        require(result['request_id'] == payload['request_id'] and
                result['key_id'] == payload['key_id'] and result['model_id'] == payload['model_id'] and
                [r['record_id'] for r in result['records']] == [r['record_id'] for r in payload['records']],
                'decryptor response does not match request')
        return result

    def score_many(self, rows, request_id=None):
        """Score a list in bounded HTTP batches and preserve original record order."""
        require(isinstance(rows, list) and rows, 'at least one row is required')
        envelope = self._envelope(request_id)
        # Validate every input before sending the first scoring request.
        quantized = [self.quantize(row) for row in rows]
        scored = []
        for batch in self._batches(envelope, self._encrypted_records(quantized, envelope['request_id'])):
            scored.extend(self._score_batch(batch)['records'])
        return {**envelope, 'records': scored}

    def score(self, row, request_id=None):
        return self.score_many([row], request_id)['records'][0]
