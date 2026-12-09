"""HTTP adapters over the existing Paillier implementation; no ML runtime needed."""
from __future__ import annotations

import argparse
import hmac
import json
import math
import os
import re
import sys
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'ppcredit_experiment_v3_1'))
from ppcredit.paillier import PaillierKeypair, PaillierPublicKey

HERE = Path(__file__).resolve().parent
MAX_BODY = 262144
MAX_BATCH = 32
SUBTOTAL_SLOT = '$subtotal'  # Reserved outside the feature-name alphabet.


class ApiError(Exception):
    def __init__(self, status, code, message):
        super().__init__(message)
        self.status, self.code, self.message = status, code, message


def require(condition, message, status=422, code='invalid_request'):
    if not condition:
        raise ApiError(status, code, message)


def integer(value, name, digits=40):
    require(isinstance(value, str) and len(value) <= digits and
            re.fullmatch(r'0|-?[1-9][0-9]*', value) is not None,
            f'{name} must be a canonical decimal string')
    return int(value)


def identifier(value, name):
    require(isinstance(value, str) and re.fullmatch(r'[A-Za-z0-9_.:-]{1,80}', value),
            f'{name} must contain 1..80 identifier characters')
    return value


def validate_model(model):
    require(isinstance(model, dict), 'model must be an object')
    identifier(model.get('model_id'), 'model_id')
    names = model.get('feature_names')
    require(isinstance(names, list) and 1 <= len(names) <= 128, '1..128 features required')
    for name in names:
        identifier(name, 'feature name')
    require(len(set(names)) == len(names), 'feature names must be unique')
    for field in ('weights_q', 'max_abs_features_q'):
        require(isinstance(model.get(field), list) and len(model[field]) == len(names),
                f'{field} must match feature_names')
    weights = [integer(v, 'weight') for v in model['weights_q']]
    bounds = [integer(v, 'feature bound') for v in model['max_abs_features_q']]
    require(all(abs(w) <= 10**9 for w in weights), 'weights exceed supported range')
    require(all(0 < b <= 10**9 for b in bounds), 'feature bounds must be in 1..10^9')
    encrypted = model.get('encrypted_features')
    require(isinstance(encrypted, list) and all(isinstance(n, str) for n in encrypted),
            'encrypted_features must be a list of names')
    require(len(set(encrypted)) == len(encrypted) and set(encrypted) <= set(names),
            'encrypted features must be unique known names')
    require(model.get('protected_input', 'fields') in ('fields', 'weighted_subtotal', 'sealed_subtotal'),
            'unknown protected input representation')
    require(model.get('field_arithmetic', 'per_field') in ('per_field', 'grouped'), 'unknown field arithmetic')
    for field in ('x_scale', 'w_scale'):
        value = model.get(field)
        require(type(value) is int and 1 <= value <= 10**9, f'invalid {field}')
    intercept = model.get('intercept')
    require(type(intercept) in (int, float) and math.isfinite(intercept)
            and abs(intercept) <= 10**9, 'invalid intercept')
    return model


def load_model(path):
    return validate_model(json.loads(Path(path).read_text(encoding='utf-8')))


class ScoringApplication:
    def __init__(self, role, context, token, keypair=None, relay_key=None):
        require(role in ('evaluator', 'decryptor'), 'unknown role')
        require(isinstance(token, str) and len(token) >= 24, 'API token needs at least 24 characters')
        self.role, self.context, self.token = role, context, token
        self.keypair, self.relay_key = keypair, relay_key
        self.model = validate_model(context['model'])
        self.sealed = self.model.get('protected_input') == 'sealed_subtotal'
        self.public = None
        if self.sealed:
            require(keypair is None and ((role == 'decryptor' and isinstance(relay_key,bytes) and len(relay_key)==32)
                    or (role == 'evaluator' and relay_key is None)), 'unexpected relay key configuration')
        else:
            require((role == 'decryptor') == (keypair is not None) and relay_key is None,
                    'Paillier private key belongs only to decryptor')
            self.public = PaillierPublicKey(n=integer(context['public_key']['n'], 'n', 1300),
                                            g=integer(context['public_key']['g'], 'g', 1300))
            require(self.public.n.bit_length() >= 2047 and self.public.g == self.public.n + 1,
                    'a 2048-bit or larger generated modulus with g=n+1 is required')
        self.weights = dict(zip(self.model['feature_names'], map(int, self.model['weights_q'])))
        self.bounds = dict(zip(self.model['feature_names'], map(int, self.model['max_abs_features_q'])))
        self.encrypted = {n for n in self.model['encrypted_features'] if self.weights[n]}
        self.subtotal_input = self.sealed or self.model.get('protected_input') == 'weighted_subtotal'
        self.cipher_slots = {SUBTOTAL_SLOT} if self.subtotal_input else self.encrypted
        self.plain = {n for n, w in self.weights.items() if w and n not in self.encrypted}
        self.total_bound = sum(abs(w) * self.bounds[n] for n, w in self.weights.items())
        self.encrypted_bound = sum(abs(self.weights[n]) * self.bounds[n] for n in self.encrypted)
        self.plain_bound = self.total_bound - self.encrypted_bound
        require(self.total_bound < (2**127 if self.sealed else self.public.n // 3), 'model exceeds signed encoding range')
        self.cipher_digits = 0 if self.sealed else len(str(self.public.n2))

    def cipher(self, value):
        if self.sealed:
            from services.scoring_api.sealed_subtotal import WIRE_CHARS
            require(isinstance(value, str) and re.fullmatch('[0-9a-f]{%d}' % WIRE_CHARS, value),
                    'invalid sealed subtotal')
            return value
        c = integer(value, 'ciphertext', self.cipher_digits)
        require(0 < c < self.public.n2 and math.gcd(c, self.public.n) == 1,
                'ciphertext is outside the Paillier group')
        return c

    def prepare(self, body, *, full_protected=False):
        require(isinstance(body, dict), 'JSON object required')
        request_id = identifier(body.get('request_id'), 'request_id')
        require(body.get('key_id') == self.context['key_id'], 'key_id mismatch', 409, 'key_mismatch')
        require(body.get('model_id') == self.model['model_id'], 'model_id mismatch', 409, 'model_mismatch')
        records = body.get('records')
        require(isinstance(records, list) and 1 <= len(records) <= MAX_BATCH, 'batch requires 1..32 records')
        seen, prepared = set(), []
        # Validate the whole batch before doing expensive modular arithmetic.
        for record in records:
            require(isinstance(record, dict), 'record must be an object')
            rid = identifier(record.get('record_id'), 'record_id')
            require(rid not in seen, 'duplicate record_id')
            seen.add(rid)
            if self.role == 'evaluator':
                enc, plain = record.get('encrypted'), record.get('plaintext')
                slots = set(self.model['encrypted_features']) if full_protected else self.cipher_slots
                require(isinstance(enc, dict) and set(enc) == slots,
                        'encrypted fields must exactly match the model policy')
                require(isinstance(plain, dict) and set(plain) == self.plain,
                        'plaintext fields must exactly match active public features')
                enc = {n: self.cipher(v) for n, v in enc.items()}
                plain = {n: integer(v, n) for n, v in plain.items()}
                require(all(abs(v) <= self.bounds[n] for n, v in plain.items()), 'feature exceeds configured bound')
                prepared.append((rid, enc, plain))
            else:
                c = self.cipher(record.get('encrypted_sum'))
                low = integer(record.get('plaintext_sum'), 'plaintext_sum')
                require(abs(low) <= self.plain_bound, 'plaintext sum exceeds configured bound')
                prepared.append((rid, c, low))
        return request_id, prepared

    def compute(self, request_id, prepared, inverse_cache=None, source=None):
        output = []
        for rid, first, second in prepared:
            if self.role == 'evaluator':
                if self.subtotal_input:
                    acc = first[SUBTOTAL_SLOT]
                elif self.model.get('field_arithmetic') == 'grouped' and first:
                    acc = self.public.grouped_sum((c, self.weights[n]) for n,c in first.items())
                else:
                    acc = 1
                    for name, c in first.items():
                        acc = self.public.add(acc, self.public.scalar_mul(c, self.weights[name], inverse_cache))
                    if not first:
                        acc = self.public.encrypt(0)
                low = sum(v * self.weights[n] for n, v in second.items())
                output.append({'record_id': rid, 'encrypted_sum': str(acc), 'plaintext_sum': str(low)})
            else:
                if self.sealed:
                    from services.scoring_api.sealed_subtotal import associated_data, open_subtotal
                    binding = source or (self.model['model_id'], request_id, rid)
                    aad = associated_data(self.context['key_id'], self.model.get('reuse_purpose','scoring'), *binding)
                    try:
                        high = open_subtotal(self.relay_key, first, aad)
                    except ValueError:
                        raise ApiError(422, 'invalid_seal', 'subtotal authentication failed')
                else:
                    high = self.keypair.private.decrypt(first, use_crt=True)
                require(abs(high) <= self.encrypted_bound, 'decrypted sum exceeds configured bound')
                total = high + second
                require(abs(total) <= self.total_bound, 'score exceeds configured bound')
                score = total / (self.model['x_scale'] * self.model['w_scale']) + self.model['intercept']
                output.append({'record_id': rid, 'total_q': str(total), 'linear_score': score})
        return {'request_id': request_id, 'key_id': self.context['key_id'],
                'model_id': self.model['model_id'], 'records': output}

    def process(self, body):
        return self.compute(*self.prepare(body))


def make_server(app, host='127.0.0.1', port=0, retained=None):
    class Handler(BaseHTTPRequestHandler):
        server_version = 'NJZQ-Scoring/1.0'

        def setup(self):
            super().setup()
            self.connection.settimeout(15)

        def reply(self, status, obj):
            data = json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(',', ':')).encode('utf-8')
            self.send_response(status)
            self.send_header('Content-Type', 'application/json; charset=utf-8')
            self.send_header('Content-Length', str(len(data)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(data)

        def authenticated(self, token):
            value = self.headers.get('Authorization', '')
            require(hmac.compare_digest(value.encode('utf-8'), ('Bearer ' + token).encode('utf-8')),
                    'valid bearer token required', 401, 'unauthorized')

        def do_GET(self):
            try:
                if self.path == '/healthz':
                    return self.reply(200, {'status': 'ok', 'role': app.role})
                if self.path == '/v2/context' and retained is not None:
                    self.authenticated(retained.credential(self.path))
                    return self.reply(200, app.context)
                self.authenticated(app.token)
                if self.path == '/v1/context':
                    return self.reply(200, app.context)
                if self.path == '/openapi.json':
                    return self.reply(200, json.loads((HERE / 'openapi.json').read_text(encoding='utf-8')))
                raise ApiError(404, 'not_found', 'endpoint not available for this role')
            except ApiError as exc:
                self.reply(exc.status, {'error': {'code': exc.code, 'message': exc.message}})

        def do_POST(self):
            try:
                versioned = retained is not None and self.path.startswith('/v2/')
                if versioned:
                    self.authenticated(retained.credential(self.path))
                    require(self.path != '/v2/context', 'GET required', 405, 'method_not_allowed')
                else:
                    self.authenticated(app.token)
                    expected = '/v1/evaluate' if app.role == 'evaluator' else '/v1/decrypt'
                    require(self.path == expected, 'endpoint not available for this role', 404, 'not_found')
                require(self.headers.get('Content-Type', '').split(';')[0].strip() == 'application/json',
                        'Content-Type must be application/json', 415, 'unsupported_media_type')
                size = self.headers.get('Content-Length', '')
                require(size.isdecimal(), 'Content-Length required', 411, 'length_required')
                require(len(size) <= 9, 'request body exceeds 256 KiB', 413, 'body_too_large')
                size = int(size)
                require(0 < size <= MAX_BODY, 'request body exceeds 256 KiB', 413, 'body_too_large')
                raw = self.rfile.read(size)
                require(len(raw) == size, 'incomplete request body', 400, 'invalid_json')
                try:
                    body = json.loads(raw)
                except (ValueError, UnicodeError, RecursionError):
                    raise ApiError(400, 'invalid_json', 'invalid JSON body')
                self.reply(200, retained.process(self.path, body) if versioned else app.process(body))
            except ApiError as exc:
                self.reply(exc.status, {'error': {'code': exc.code, 'message': exc.message}})
            except (TimeoutError, ConnectionError):
                self.close_connection = True
            except Exception:
                self.reply(500, {'error': {'code': 'internal_error', 'message': 'scoring operation failed'}})

        def log_message(self, fmt, *args):
            # Suppress default access logging, which can expose caller identifiers.
            pass

    return ThreadingHTTPServer((host, port), Handler)


def main(retained_factory=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--role', choices=['evaluator', 'decryptor'], required=True)
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, required=True)
    parser.add_argument('--model', type=Path, default=HERE / 'models/demo_linear.json')
    parser.add_argument('--context', type=Path, required=True, help='Shared PUBLIC context JSON; never contains a private key')
    parser.add_argument('--key-bits', type=int, choices=[2048, 3072, 4096], default=2048)
    parser.add_argument('--arithmetic', choices=['python','native'], default='python')
    if retained_factory is not None:
        parser.add_argument('--registry', type=Path, required=True, help='Operator-published version registry')
    args = parser.parse_args()
    token = os.environ.get('NJZQ_API_TOKEN', '')
    require(len(token) >= 24, 'set NJZQ_API_TOKEN to at least 24 characters')
    if args.arithmetic == 'native':
        from ppcredit import paillier
        from ppcredit.native import modular_power
        paillier.pow = modular_power
    keypair = relay_key = None
    if args.role == 'decryptor':
        model = load_model(args.model)
        context = {'api_version': '1.0', 'key_id': uuid.uuid4().hex,
                   'model': model, 'limits': {'max_batch_records': MAX_BATCH, 'max_body_bytes': MAX_BODY}}
        if model.get('protected_input') == 'sealed_subtotal':
            relay_key = bytes.fromhex(os.environ['NJZQ_SUBTOTAL_KEY'])
            context['cipher_suite'] = 'AES-256-GCM'
        else:
            keypair = PaillierKeypair.generate(args.key_bits)
            context['public_key'] = {'n': str(keypair.public.n), 'g': str(keypair.public.g)}
    else:
        context = json.loads(args.context.read_text(encoding='utf-8'))
    app = ScoringApplication(args.role, context, token, keypair, relay_key)
    retained = retained_factory(app, args.registry) if retained_factory is not None else None
    server = make_server(app, args.host, args.port, retained)
    if args.role == 'decryptor':
        args.context.parent.mkdir(parents=True, exist_ok=True)
        args.context.write_text(json.dumps(context, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps({'event': 'ready', 'role': args.role, 'port': server.server_port}), flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == '__main__':
    main()
