"""Optional loopback service for an authorized, retained-record scoring session."""
from __future__ import annotations

import hmac
import json
import os
from dataclasses import dataclass, field
from threading import Lock

from .api import SUBTOTAL_SLOT, ScoringApplication, identifier, main, require


@dataclass
class RetainedRecord:
    source: ScoringApplication
    binding: tuple
    parent: str | None
    encrypted: dict
    plaintext: dict
    inverse_cache: dict | None = None
    lock: Lock = field(default_factory=Lock)


class RetainedScoring:
    def __init__(self, origin, registry):
        self.origin, self.registry = origin, registry
        self.purpose = identifier(origin.model.get('reuse_purpose'), 'reuse_purpose')
        identifier(origin.model.get('encoding_id'), 'encoding_id')
        self.tokens = {'/v2/release': os.environ['NJZQ_REUSE_CALLER']}
        if origin.role == 'evaluator':
            self.tokens = {'/v2/rescore': os.environ['NJZQ_REUSE_CALLER'],
                           '/v2/retain': os.environ['NJZQ_REUSE_PROVIDER'],
                           '/v2/refresh': os.environ['NJZQ_REUSE_PROVIDER'],
                           '/v2/context': os.environ['NJZQ_REUSE_PROVIDER']}
        receipt_secret = os.environ['NJZQ_REUSE_RECEIPT']
        credentials = [origin.token, os.environ['NJZQ_REUSE_CALLER'], receipt_secret]
        if origin.role == 'evaluator':
            credentials.append(os.environ['NJZQ_REUSE_PROVIDER'])
        require(all(len(v) >= 24 for v in credentials) and len(set(credentials)) == len(credentials),
                'supply separate credentials for the enabled roles and the receipt key')
        self.receipt_key = receipt_secret.encode()
        self.records = {}
        self.lock = Lock()
        self.registry_stamp = None
        self.entries = {}
        self.targets = {}

    def credential(self, path):
        require(path in self.tokens, 'endpoint not available for this role', 404, 'not_found')
        return self.tokens[path]

    def target(self, body):
        model_id = identifier(body.get('model_id'), 'model_id')
        require(body.get('key_id') == self.origin.context['key_id'],
                'submit input under the target key', 409, 'key_mismatch')
        with self.lock, self.registry.open(encoding='utf-8') as f:
            stat = os.fstat(f.fileno())
            stamp = (stat.st_ino, stat.st_mtime_ns, stat.st_size)
            if stamp != self.registry_stamp:
                self.entries = json.load(f)
                self.targets.clear()
                self.registry_stamp = stamp
            entry = self.entries.get(model_id)
            require(entry is not None, 'version has no current approval', 403, 'version_not_approved')
            require(entry['key_id'] == body['key_id'], 'submit input under the target key', 409, 'key_mismatch')
            model = entry['model']
            require(model['model_id'] == model_id and model.get('reuse_purpose') == self.purpose,
                    'version is outside the retained purpose', 403, 'purpose_mismatch')
            require((model.get('protected_input') == 'sealed_subtotal') == self.origin.sealed,
                    'different cipher suite requires another key',409,'representation_changed')
            if model_id not in self.targets:
                self.targets[model_id] = ScoringApplication(self.origin.role, dict(self.origin.context,model=model),
                                             self.origin.token,self.origin.keypair,self.origin.relay_key)
            return self.targets[model_id]

    def check_inputs(self, record, target, refresh=False):
        origin = record.source
        require(origin.subtotal_input == target.subtotal_input, 'new representation required',
                409, 'representation_changed')
        contract = ('encoding_id', 'feature_names', 'x_scale', 'w_scale', 'max_abs_features_q')
        require(all(origin.model[k] == target.model.get(k) for k in contract),
                'encode the record for this version', 409, 'encoding_changed')
        protected = set(origin.model['encrypted_features'])
        require(protected == set(target.model['encrypted_features']),
                'apply the new disclosure policy on resubmission', 409, 'policy_changed')
        supplied_protected = origin.encrypted if origin.subtotal_input else record.encrypted.keys()
        require(target.plain <= record.plaintext.keys() and target.encrypted <= supplied_protected,
                'an active input was absent at submission', 409, 'missing_input')
        if origin.subtotal_input and not refresh:
            require(all(origin.weights[n] == target.weights[n] for n in protected),
                    'provide the subtotal for the new protected weights', 409, 'new_subtotal_required')

    def retain(self, body, refresh=False):
        target = self.origin if body.get('model_id') == self.origin.model['model_id'] else self.target(body)
        coverage = body.get('protected_coverage', 'active')
        require(coverage in ('active', 'policy'), 'unsupported protected coverage')
        require(coverage == 'active' or (not refresh and not target.subtotal_input),
                'full coverage requires a retained field submission')
        handle = identifier(body.get('request_id'),'request_id')
        parent = body.get('supersedes')
        if refresh or parent is not None:
            identifier(parent,'supersedes')
            require(handle != parent, 'replacement requires a distinct submission ID')
        with self.lock:
            existing = self.records.get(handle)
            prior = self.records.get(parent)
            if parent is not None:
                require(prior is not None or (existing is not None and existing.parent == parent),
                        'superseded input is no longer current',409,'stale_input')
            if refresh:
                previous = prior if prior is not None else existing
                self.check_inputs(previous, target, refresh=True)
                require(target.subtotal_input, 'refresh requires a subtotal')
                rid = identifier(body.get('record_id'),'record_id')
                require(rid == previous.binding[2], 'record identity changed')
                public = {n:str(previous.plaintext[n]) for n in target.plain}
                body = dict(body, records=[dict(record_id=rid, encrypted={SUBTOTAL_SLOT:body.get('subtotal')},
                                                plaintext=public)])
            _, rows = target.prepare(body, full_protected=coverage == 'policy')
            require(len(rows) == 1, 'one record per retention handle')
            rid, enc, plain = rows[0]
            if prior is not None:
                require(rid == prior.binding[2], 'replacement must preserve the record identity')
            binding = (body['model_id'],handle,rid)
            if existing is not None:
                require((existing.binding,existing.parent,existing.encrypted,existing.plaintext)==(binding,parent,enc,plain),
                        'handle already binds another submission', 409, 'handle_in_use')
            else:
                self.records[handle] = RetainedRecord(target,binding,parent,enc,plain)
                if prior is not None:
                    del self.records[parent]
        return dict(handle=handle, key_id=body['key_id'], source_model_id=body['model_id'],
                    purpose=self.purpose)

    def receipt(self, model, evaluation):
        data = json.dumps([model, evaluation], sort_keys=True, separators=(',', ':'), allow_nan=False)
        return hmac.digest(self.receipt_key, data.encode(), 'sha256').hex()

    def rescore(self, body):
        handle = identifier(body.get('handle'), 'handle')
        request_id = identifier(body.get('request_id'), 'request_id')
        target = self.target(body)
        with self.lock:
            record = self.records.get(handle)
        require(record is not None, 'unknown retention handle', 404, 'unknown_handle')
        self.check_inputs(record,target)
        with record.lock:
            if not target.subtotal_input and target.model.get('field_arithmetic') != 'grouped' and record.inverse_cache is None:
                record.inverse_cache = {}
            enc = {k: record.encrypted[k] for k in target.cipher_slots}
            plain = {k: record.plaintext[k] for k in target.plain}
            evaluation = target.compute(request_id, [(handle, enc, plain)], record.inverse_cache)
        evaluation['purpose'] = self.purpose
        if target.sealed:
            evaluation['source_binding'] = record.binding
        return dict(evaluation=evaluation, receipt=self.receipt(target.model, evaluation))

    def process(self, path, body):
        require(isinstance(body, dict), 'JSON object required')
        if path == '/v2/release':
            evaluation = body.get('evaluation')
            require(isinstance(evaluation, dict) and evaluation.get('purpose') == self.purpose,
                    'evaluation outside the retained purpose', 403, 'purpose_mismatch')
            target = self.target(evaluation)
            proof = body.get('receipt')
            require(isinstance(proof, str) and hmac.compare_digest(proof.encode(),
                    self.receipt(target.model, evaluation).encode()), 'invalid evaluation receipt', 403, 'invalid_receipt')
            return target.compute(*target.prepare(evaluation),source=evaluation.get('source_binding'))
        require(body.get('purpose') == self.purpose, 'unapproved use', 403, 'purpose_mismatch')
        if path in ('/v2/retain','/v2/refresh'):
            return self.retain(body,refresh=path=='/v2/refresh')
        return self.rescore(body)


if __name__ == '__main__':
    main(retained_factory=RetainedScoring)
