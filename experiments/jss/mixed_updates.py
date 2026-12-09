"""Measure complete scoring lifetimes with public, protected and policy updates."""
import argparse
import csv
import json
import secrets
import time
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from model_update import HERE, ROOT, PURPOSE, exchange, publish
from placement_benchmark import ORDERS
from reuse_benchmark import model_bank
from threadpoolctl import threadpool_limits
from ppcredit import paillier
from ppcredit.native import modular_power
from services.scoring_api.api import SUBTOTAL_SLOT
from services.scoring_api.client import RecordEncoder
from services.scoring_api.sealed_subtotal import SubtotalSealer
from services.scoring_api.verify_integration import running_services

ARMS = ('grouped', 'cached', 'subtotal', 'gcm')
SCENARIOS = {'public_heavy':(60,2,1), 'protected_heavy':(4,59,0), 'short_lived':(4,52,7)}


def workload(source, bank, name):
    public_count,protected_count,resets = SCENARIOS[name]
    reset_at = set(range(64//(resets+1),64,64//(resets+1))) if resets else set()
    available = sorted(set(range(1,64))-reset_at)
    # Spread the less frequent updates across the trace rather than clustering them.
    minority = min(public_count,protected_count)
    rare = {available[(2*k+1)*len(available)//(2*minority)] for k in range(minority)}
    weights = list(map(int,source['weights_q']))
    hidden = set(source['encrypted_features'])
    result = []
    for i, fitted in enumerate(bank):
        if i==0:
            event='initial'
        elif i in reset_at:
            event='reset'
            hidden.symmetric_difference_update({'X2'})
        else:
            event = 'public' if (i in rare)==(public_count<protected_count) else 'protected'
        previous = weights[:]
        for j,field in enumerate(source['feature_names']):
            if event=='reset' or (event=='public' and field not in hidden) or (event=='protected' and field in hidden):
                weights[j] = fitted[j] or weights[j]  # Keep all source slots active in this controlled mix.
        if i and weights == previous:
            raise AssertionError('Expected a distinct update')
        manifest = dict(source,model_id=f'v{i:03d}',reuse_purpose=PURPOSE,encoding_id='default-seed42-v1',
                        weights_q=list(map(str,weights)),encrypted_features=sorted(hidden))
        result.append((event,manifest))
    if tuple(sum(e==k for e,_ in result) for k in ('public','protected','reset')) != SCENARIOS[name]:
        raise AssertionError('Incorrect workload composition')
    return result


def post(actor, url, token, body, trace):
    status,reply = exchange(actor,url,token,body,trace)
    if status != 200:
        raise RuntimeError(f'{url.rsplit("/",1)[-1]}: {status} {reply}')
    return reply


def score_version(urls,tokens,query,trace):
    reply = post('caller',urls['evaluator']+'/v2/rescore',tokens['evaluator'],query,trace)
    answer = post('caller',urls['decryptor']+'/v2/release',tokens['decryptor'],reply,trace)
    if (any(answer[k]!=query[k] for k in ('request_id','model_id','key_id')) or
            answer['records'][0]['record_id']!=query['handle']):
        raise AssertionError('Unexpected release context')
    return int(answer['records'][0]['total_q'])


def submit(url,token,encoder,row,handle,prior,refresh,trace):
    body = encoder.prepare([row],handle)
    body['purpose'] = PURPOSE
    if prior is not None:
        body['supersedes']=prior
    if refresh:
        record=body.pop('records')[0]
        body.update(record_id=record['record_id'],subtotal=record['encrypted'][SUBTOTAL_SLOT])
    endpoint = '/v2/refresh' if refresh else '/v2/retain'
    reply = post('provider',url+endpoint,token,body,trace)
    if reply['handle'] != handle:
        raise AssertionError('Unexpected retention handle')


def run_arm(tmp, timeline, arm, row, warm_row):
    representation = {'grouped':'fields','cached':'fields','subtotal':'weighted_subtotal','gcm':'sealed_subtotal'}[arm]
    models = [dict(m,protected_input=representation,field_arithmetic='grouped' if arm=='grouped' else 'per_field')
              for _,m in timeline]
    key = secrets.token_bytes(32) if arm=='gcm' else None
    sealer = SubtotalSealer(key) if key is not None else None
    source_path,registry=tmp/'source.json',tmp/'approved.json'
    source_path.write_text(json.dumps(models[0]),encoding='utf-8')
    publish(registry,[],'')
    tokens={k:secrets.token_urlsafe(32) for k in ('evaluator','decryptor','provider','receipt')}
    backend = 'python' if arm=='gcm' else 'native'
    arithmetic = patch.object(paillier,'pow',modular_power,create=True) if backend=='native' else nullcontext()
    with running_services(source_path,registry,tokens,arithmetic=backend,relay_key=key) as (urls,_), arithmetic:
        status,context = exchange('provider',urls['evaluator']+'/v2/context',tokens['provider'],None,[])
        if status!=200:
            raise RuntimeError('Cannot read provider context')
        key_id=context['key_id']
        publish(registry,models,key_id)
        encoders=[RecordEncoder(dict(context,model=m),sealer) for m in models]
        values=encoders[0].quantize(row)
        expected=[sum(int(w)*x for w,x in zip(m['weights_q'],values)) for m in models]
        submit(urls['evaluator'],tokens['provider'],encoders[0],warm_row,'warm',None,False,[])
        common=dict(purpose=PURPOSE,key_id=key_id)
        score_version(urls,tokens,dict(common,handle='warm',model_id=models[0]['model_id'],request_id='warm-score'),[])
        handle=None
        for i,((event,_),model,encoder) in enumerate(zip(timeline,models,encoders)):
            trace=[]
            refresh=event=='protected' and arm in ('subtotal','gcm')
            upload='refresh' if refresh else 'full' if event in ('initial','reset') else 'none'
            start=time.perf_counter_ns()
            if upload!='none':
                new_handle=f'input-{i:03d}'
                submit(urls['evaluator'],tokens['provider'],encoder,row,new_handle,handle,refresh,trace)
                handle=new_handle
            after_upload=time.perf_counter_ns()
            query=dict(common,handle=handle,model_id=model['model_id'],request_id=f'score-{i:03d}')
            q=score_version(urls,tokens,query,trace)
            end=time.perf_counter_ns()
            if q!=expected[i]:
                raise AssertionError(f'Integer mismatch in {arm}, version {i}')
            yield dict(version=i+1,event=event,upload=upload,elapsed_ms=(end-start)/1e6,
                       upload_ms=(after_upload-start)/1e6 if upload!='none' else 0,
                       score_ms=(end-after_upload)/1e6,provider_request_bytes=sum(t['request_bytes'] for t in trace
                       if t['actor']=='provider'),json_bytes=sum(t['request_bytes']+t['response_bytes'] for t in trace),
                       posts=len(trace),score_q=q,max_integer_error=0)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output',type=Path,default=HERE/'results')
    ap.add_argument('--fixtures',type=Path,default=HERE/'results/fixtures.json')
    ap.add_argument('--blocks',type=int,choices=(4,8),default=8)
    args=ap.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    dest=args.output/'mixed_updates.csv'
    if dest.exists():
        ap.error('Choose a fresh results directory')
    fixtures=json.loads(args.fixtures.read_text())['default']
    source=json.loads((ROOT/'services/scoring_api/models/default_research.json').read_text())
    with threadpool_limits(limits=1):
        bank=model_bank('default',64)
    workloads={name:workload(source,bank,name) for name in SCENARIOS}
    names=list(SCENARIOS)
    with dest.open('x',newline='',encoding='utf-8') as f, TemporaryDirectory() as tmp:
        writer=None
        for block in range(args.blocks):
            for offset in range(len(names)):
                name=names[(block+offset)%len(names)]
                for pos,idx in enumerate(ORDERS[(block+names.index(name))%4],1):
                    arm=ARMS[idx]
                    for item in run_arm(Path(tmp),workloads[name],arm,fixtures['rows'][block],fixtures['rows'][-1]):
                        row=dict(scenario=name,block=block+1,order=pos,arm=arm,
                                 held_out_position=fixtures['held_out_positions'][block],**item)
                        if writer is None:
                            writer=csv.DictWriter(f,list(row))
                            writer.writeheader()
                        writer.writerow(row)
                    f.flush()
            print(f'Mixed-update block {block+1}/{args.blocks}',flush=True)
    (args.output/'mixed_updates_meta.json').write_text(json.dumps(dict(blocks=args.blocks,scenarios=SCENARIOS,
            arms=ARMS,versions=64,backend='native Paillier; AES-256-GCM',control_plane_timed=False),indent=2)+'\n',
            encoding='utf-8')


if __name__=='__main__':
    main()
