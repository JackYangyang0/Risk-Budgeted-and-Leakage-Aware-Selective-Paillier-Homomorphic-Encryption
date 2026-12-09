"""Measure evaluator-owned objects immediately after retaining the reference records."""
import argparse
import json
import os
import platform
import secrets
import sys
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'ppcredit_experiment_v3_1'))
from ppcredit.paillier import PaillierKeypair
from services.scoring_api.api import ScoringApplication
from services.scoring_api.client import RecordEncoder, encode_json
from services.scoring_api.retained import RetainedRecord, RetainedScoring
from services.scoring_api.sealed_subtotal import SubtotalSealer, WIRE_CHARS


def retained_bytes(records):
    """Size of the shared handle index and its record-owned descendants on CPython."""
    seen = {id(None), *(id(i) for i in range(-5, 257))}
    seen.update(id(k) for k in RetainedRecord.__dataclass_fields__)

    def size(obj):
        if id(obj) in seen or isinstance(obj, ScoringApplication):
            return 0
        seen.add(id(obj))
        total = sys.getsizeof(obj)
        if isinstance(obj, RetainedRecord):
            total += size(vars(obj))
        elif isinstance(obj, dict):
            total += sum(size(k) + size(v) for k, v in obj.items())
        elif isinstance(obj, tuple):
            total += sum(size(v) for v in obj)
        return total

    return size(records) - sys.getsizeof({})


def retain_batch(model, rows, representation, public):
    model = dict(model, protected_input=representation, reuse_purpose='reference-storage',
                 encoding_id='seed42-v1', field_arithmetic='grouped')
    context = dict(model=model, key_id='storage-key', limits={'max_batch_records': 32})
    if representation == 'sealed_subtotal':
        sealer = SubtotalSealer(secrets.token_bytes(32))
    else:
        context['public_key'] = {'n': str(public.n), 'g': str(public.g)}
        sealer = None
    encoder = RecordEncoder(context, sealer)
    evaluator = ScoringApplication('evaluator', context, secrets.token_urlsafe(32))
    service = RetainedScoring(evaluator, None)
    for index, row in enumerate(rows):
        handle = f'input-{index:03d}'
        body = dict(encoder.prepare([row], handle), purpose=model['reuse_purpose'])
        # Each HTTP request would parse fresh JSON strings before the service retains it.
        service.process('/v2/retain', json.loads(encode_json(body)))
    return service.records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fixtures', type=Path, default=HERE / 'results/fixtures.json')
    parser.add_argument('--output', type=Path, default=HERE / 'results/retention_size.json')
    args = parser.parse_args()
    fixtures = json.loads(args.fixtures.read_text())
    public = PaillierKeypair.generate(2048).public
    credentials = {f'NJZQ_REUSE_{role}': secrets.token_urlsafe(32)
                   for role in ('CALLER', 'PROVIDER', 'RECEIPT')}
    stores = {}
    with patch.dict(os.environ, credentials):
        for dataset, fixture in fixtures.items():
            model = json.loads((ROOT / f'services/scoring_api/models/{dataset}_research.json').read_text())
            for arm in ('fields', 'weighted_subtotal', 'sealed_subtotal'):
                stores[dataset, arm] = retain_batch(model, fixture['rows'][:24], arm, public)

    results = {}
    for (dataset, arm), records in stores.items():
        layouts = {(len(r.encrypted), len(r.plaintext)) for r in records.values()}
        if len(records) != 24 or len(layouts) != 1 or any(r.inverse_cache is not None for r in records.values()):
            raise ValueError('Unexpected initial record layout')
        protected, plain = layouts.pop()
        binary = WIRE_CHARS // 2 if arm == 'sealed_subtotal' else protected * ((public.n2.bit_length()+7)//8)
        results.setdefault(dataset, {})[arm] = dict(records=len(records), encrypted_slots=protected,
            public_fields=plain, protected_binary_bytes=binary, store_bytes=retained_bytes(records))
    for arms in results.values():
        if len({v['public_fields'] for v in arms.values()}) != 1:
            raise ValueError('The three representations disagree on public fields')
    data = dict(runtime=f'{platform.python_implementation()} {platform.python_version()}',
                key_bits=public.n.bit_length(), datasets=results)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(data, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(data))


if __name__ == '__main__':
    main()
