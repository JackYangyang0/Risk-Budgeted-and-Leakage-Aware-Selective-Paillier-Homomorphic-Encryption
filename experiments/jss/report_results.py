"""Rebuild the manuscript's numeric tables and figure from the measurement files."""
import argparse
import csv
import itertools
import json
import math
import statistics as st
import sys
from collections import Counter
from fractions import Fraction
from pathlib import Path

from scipy.stats import t

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'ppcredit_experiment_v3_1'))
from ppcredit.risk import domain_sensitivity

DATA = {'german':'German', 'default':'Default'}
ARMS = {'full':'All fields', 'selective':'Selected fields', 'subtotal':'Protected subtotal', 'total':'Complete sum'}


def read(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def write_rows(path, rows):
    path.write_text(''.join(' & '.join(row) + r' \\' + '\n' for row in rows), encoding='utf-8')


def percentage_range(values):
    return f'{100*min(values):.1f}--{100*max(values):.1f}'


def feature_map(dataset, selected):
    months = ('Sep', 'Aug', 'Jul', 'Jun', 'May', 'Apr')
    names = {
        'german': ['Checking-account status', 'Credit duration (months)', 'Credit history', 'Credit purpose',
                   'Credit amount', 'Savings account or bonds', 'Length of employment',
                   'Instalment rate / disposable income', 'Personal status and sex', 'Other debtors or guarantors',
                   'Length of residence', 'Property', 'Age', 'Other instalment plans', 'Housing',
                   'Credits at this bank', 'Job', 'Number of dependants', 'Telephone', 'Foreign worker'],
        'default': ['Credit limit', 'Sex', 'Education level', 'Marital status', 'Age',
                    *(f'{label}, {month}' for label in ('Repayment status', 'Bill amount', 'Payment amount')
                      for month in months)]
    }[dataset]
    manifest = json.loads((ROOT / f'services/scoring_api/models/{dataset}_research.json').read_text())
    expected = [f'Attribute{i}' if dataset == 'german' else f'X{i}' for i in range(1, len(names)+1)]
    if manifest['feature_names'] != expected or set(manifest['encrypted_features']) != selected:
        raise ValueError(f'Reference mask or field order differs from the service manifest for {dataset}')
    levels, memberships = domain_sensitivity(dataset, len(names))
    return [[f'A{i}' if dataset == 'german' else field, name, str(int(level)),
             str(Fraction(float(membership)).limit_denominator()), r'$\bullet$' if field in selected else '--']
            for i, (field, name, level, membership) in
            enumerate(zip(expected, names, levels, memberships, strict=True), 1)]


def ratio_interval(pairs):
    logs = [math.log(a/b) for a,b in pairs]
    center = st.mean(logs)
    width = t.ppf(.975,len(logs)-1)*st.stdev(logs)/math.sqrt(len(logs))
    return tuple(math.exp(v) for v in (center, center-width, center+width))


def matched(records, left, right, arm_key):
    a = {int(r['block']):float(r['elapsed_ms']) for r in records if r[arm_key] == left}
    b = {int(r['block']):float(r['elapsed_ms']) for r in records if r[arm_key] == right}
    if set(a) != set(b) or len(a) < 2:
        raise ValueError('Incomplete paired timings')
    return ratio_interval([(a[k],b[k]) for k in sorted(a)])


def policy(results, dest):
    data = read(results/'policy.csv')
    if len({(r['dataset'],r['seed'],r['policy'],r['budget']) for r in data}) != 320 or len(data) != 320:
        raise ValueError('Unexpected policy design')
    summary, paper, maps = {}, [], {}
    for key, label in DATA.items():
        base = [r for r in data if r['dataset']==key and r['budget']=='0.5' and r['policy']=='reference']
        reference = {r['seed']:set(r['fields'].split('|')) for r in base}
        maps[key] = feature_map(key, reference['42'])
        overlap = [len(a & b)/len(a | b) for a,b in itertools.combinations(reference.values(), 2)]
        summary[key] = dict(median_jaccard=st.median(overlap),
                            changed_from_anchor=sum(mask != reference['42'] for mask in reference.values()),
                            max_auc_change=max(abs(float(r['auc_real'])-float(r['auc_fixed'])) for r in base),
                            max_error=max(float(r['max_fixed_error']) for r in base),
                            same_optimal=sum(r['same_optimal']=='True' for r in base),
                            same_prefix=sum(r['same_prefix']=='True' for r in base))
        for name, short in [('reference','Reference'),('sensitivity_weight','Sensitivity weight'),
                            ('equal_weights','Equal weights'),('coverage_75',r'75\% coverage')]:
            group = [r for r in data if r['dataset']==key and r['budget']=='0.5' and r['policy']==name]
            feasible = [r for r in group if r['feasible']=='True']
            masks = [set(r['fields'].split('|')) for r in feasible]
            jacc = [len(m & reference[r['seed']])/len(m | reference[r['seed']]) for r,m in zip(feasible,masks)]
            paper.append([label if name=='reference' else '',short,percentage_range([float(r['min_budget']) for r in group]),
                          f'{len(feasible)}/10',percentage_range([float(r['utility']) for r in feasible]) if feasible else '--',
                          f'{st.median(jacc):.2f}' if jacc else '--'])
    write_rows(dest/'policy.tex',paper)
    write_rows(dest/'field_map.tex', [left + right for left, right in
               itertools.zip_longest(maps['german'], maps['default'], fillvalue=['']*5)])
    return summary


def placement(results, dest):
    raw = read(results/'placement.csv')
    machine = json.loads((results/'machine.json').read_text())
    blocks = machine['blocks']
    design = set(itertools.product(DATA,range(1,blocks+1),ARMS,(1,8,24)))
    actual = {(r['dataset'],int(r['block']),r['arm'],int(r['size'])) for r in raw}
    if actual != design or len(raw) != len(design) or any(r['modulus_bits']!='2048' or r['max_integer_error']!='0' for r in raw):
        raise ValueError('Incomplete HTTP experiment or score mismatch')
    rows, effects, summary = [], [], {}
    for key, label in DATA.items():
        summary[key] = {}
        for arm, arm_label in ARMS.items():
            row = [label if arm=='full' else '', arm_label]
            for size in (1,8,24):
                group = [r for r in raw if r['dataset']==key and r['arm']==arm and int(r['size'])==size]
                row.append(f"{st.mean(float(r['elapsed_ms']) for r in group)/1000:.3f}")
            row.append(f"{st.mean(int(r['json_bytes']) for r in group)/1024:.1f}")
            post_counts = sorted({int(r['evaluator_posts'])+int(r['decryptor_posts']) for r in group})
            row.append('--'.join(map(str,post_counts)))
            rows.append(row)
        for size in (1,8,24):
            group = [r for r in raw if r['dataset']==key and int(r['size'])==size]
            effects_row = [label if size==1 else '', str(size)]
            summary[key][size] = {}
            for left,right in [('full','selective'),('selective','subtotal'),('subtotal','total')]:
                est = matched(group,left,right,'arm')
                summary[key][size][left+'/'+right] = est
                effects_row.append(f'{est[0]:.2f} [{est[1]:.2f}, {est[2]:.2f}]')
            effects.append(effects_row)
    write_rows(dest/'placement.tex',rows)
    write_rows(dest/'contrasts.tex',effects)
    return summary, sum(int(r['size']) for r in raw)


def compatible_reuse(results, dest):
    meta = json.loads((results/'signed_reuse_meta.json').read_text())
    raw = read(results/'signed_reuse.csv')
    blocks, counts = meta['blocks'], meta['prefixes']
    design = set(itertools.product(DATA, ('python','native'), range(1,blocks+1), meta['modes'], counts))
    actual = {(r['dataset'],r['backend'],int(r['block']),r['mode'],int(r['versions'])) for r in raw}
    if actual != design or len(raw) != len(design) or any(r['max_integer_error'] != '0' for r in raw):
        raise ValueError('Incomplete four-arm design or score mismatch')
    summary, table, storage = {}, [], {}
    for key, label in DATA.items():
        summary[key] = {}
        for backend in ('python','native'):
            subset = [r for r in raw if r['dataset']==key and r['backend']==backend]
            final = [r for r in subset if int(r['versions']) == counts[-1]]
            orders = Counter(tuple(r['mode'] for r in sorted((r for r in final if int(r['block']) == b),
                                                              key=lambda r: int(r['order'])))
                             for b in range(1, blocks+1))
            transitions = Counter()
            positions = Counter()
            for order,freq in orders.items():
                positions.update({(i,m):freq for i,m in enumerate(order)})
                transitions.update({(a,b):freq for a,b in zip(order,order[1:])})
            if (len(positions)!=16 or len(transitions)!=12 or set(positions.values())!={blocks//4}
                    or set(transitions.values())!={blocks//4}):
                raise ValueError('Unbalanced treatment order')
            curves = {mode:{} for mode in ('fields','grouped','cached')}
            direct = {}
            lines = ['versions fields fieldslo fieldshi grouped groupedlo groupedhi cached cachedlo cachedhi']
            for q in counts:
                pointrow = [str(q)]
                group = [r for r in subset if int(r['versions'])==q]
                direct[q] = matched(group,'cached','grouped','mode')
                for mode in curves:
                    est = matched(group,mode,'subtotal','mode')
                    curves[mode][q] = est
                    point, lo, hi = est
                    pointrow.extend(f'{v:.7f}' for v in (point,point-lo,hi-point))
                lines.append(' '.join(pointrow))
            (dest/f'compatible_{key}_{backend}.dat').write_text('\n'.join(lines)+'\n',encoding='utf-8')
            crossings = {mode: [next((q for q, v in series.items() if v[i] < 1),None) for i in (0,2)]
                         for mode, series in curves.items()}
            summary[key][backend] = dict(ratios=curves,crossings=crossings,cached_over_grouped=direct)
            cells = [' / '.join(str(n) if n else r'$>96$' for n in v) for v in crossings.values()]
            point,lo,hi = direct[96]
            table.append([label if backend=='python' else '',backend.capitalize(),*cells,
                          f'{point:.3f} [{lo:.3f}, {hi:.3f}]'])
        last = [r for r in raw if r['dataset']==key and r['mode']=='cached' and int(r['versions'])==96]
        stats = {}
        for field in ('negative_terms','cached_inverses','fixed_width_bytes'):
            nums = {int(r[field]) for r in last}
            if len(nums) != 1:
                raise ValueError(f'Unexpected model-determined count for {field}')
            stats[field] = nums.pop()
        heap = [int(r['incremental_heap_bytes']) for r in last]
        grouped_calls = {int(r['inverse_calls']) for r in raw if r['dataset']==key and r['mode']=='grouped'
                         and int(r['versions'])==96}
        if len(grouped_calls)!=1:
            raise ValueError('Inconsistent grouped inversion count')
        stats['grouped_calls']=grouped_calls.pop()
        storage[key] = dict(stats,heap_bytes_min=min(heap),heap_bytes_max=max(heap),
                            heap_bytes_mean=st.mean(heap))
    write_rows(dest/'crossings.tex',table)
    return dict(meta=meta,curves=summary,storage=storage,
                checked_evaluations=blocks*len(DATA)*2*len(meta['modes'])*max(counts))


def relay_trials(results,dest):
    raw=read(results/'relay_fixed.csv')
    meta=json.loads((results/'relay_fixed_meta.json').read_text())
    design=set(itertools.product(DATA,range(1,meta['blocks']+1),meta['arms'],meta['sizes']))
    observed={(r['dataset'],int(r['block']),r['arm'],int(r['size'])) for r in raw}
    if observed!=design or len(raw)!=len(design) or any((r['evaluator_posts'],r['decryptor_posts'],r['max_integer_error'])
                                                       !=('1','1','0') for r in raw):
        raise ValueError('Unmatched fixed-model relay')
    rows,summary=[],{}
    for key,label in DATA.items():
        summary[key]={}
        for size in meta['sizes']:
            group=[r for r in raw if r['dataset']==key and int(r['size'])==size]
            means={arm:st.mean(float(r['elapsed_ms']) for r in group if r['arm']==arm) for arm in meta['arms']}
            kib={arm:st.mean(int(r['json_bytes']) for r in group if r['arm']==arm)/1024 for arm in meta['arms']}
            est=matched(group,'native','gcm','arm')
            summary[key][size]=dict(mean_ms=means,kib=kib,native_over_gcm=est,python_over_gcm=matched(group,'python','gcm','arm'))
            rows.append([label if size==1 else '',str(size),*[f'{means[a]:,.1f}' for a in meta['arms']],
                         f'{kib["native"]:.1f} / {kib["gcm"]:.1f}',f'{est[0]:.1f} [{est[1]:.1f}, {est[2]:.1f}]'])
    write_rows(dest/'relay.tex',rows)
    return summary


def refresh_thresholds(observations, versions):
    """Use one measured trace to price a protected refresh and each compatibility period."""
    calibration = [row for row in observations if row['scenario'] == 'protected_heavy']
    costs = {}
    for arm in ('grouped', 'subtotal', 'gcm'):
        rows = [row for row in calibration if row['arm'] == arm]
        costs[arm] = {
            'initial_ms': st.mean(float(r['upload_ms']) for r in rows if r['event'] == 'initial'),
            'score_ms': st.mean(float(r['score_ms']) for r in rows),
        }
        if arm != 'grouped':
            costs[arm]['refresh_ms'] = st.mean(float(r['upload_ms']) for r in rows if r['upload'] == 'refresh')

    field = costs['grouped']
    thresholds = {}
    for arm in ('subtotal', 'gcm'):
        subtotal = costs[arm]
        per_period = field['initial_ms'] - subtotal['initial_ms']
        per_score = field['score_ms'] - subtotal['score_ms']
        thresholds[arm] = {
            periods: max(0, math.floor((periods * per_period + versions * per_score) / subtotal['refresh_ms']) + 1)
            for periods in (1, 2, 8)
        }
    return dict(calibration_trace='protected_heavy', versions=versions, costs_ms=costs,
                first_favorable_refresh_count=thresholds)


def mixed_trials(results,dest):
    raw=read(results/'mixed_updates.csv')
    meta=json.loads((results/'mixed_updates_meta.json').read_text())
    design=set(itertools.product(meta['scenarios'],range(1,meta['blocks']+1),meta['arms'],range(1,meta['versions']+1)))
    actual={(r['scenario'],int(r['block']),r['arm'],int(r['version'])) for r in raw}
    if design!=actual or len(raw)!=len(design) or any(r['max_integer_error']!='0' for r in raw):
        raise ValueError('Incomplete mixed workloads')
    paired_scores = {}
    for row in raw:
        key = (row['scenario'], row['block'], row['version'])
        expected = paired_scores.setdefault(key, row['score_q'])
        if row['score_q'] != expected:
            raise ValueError(f'Update implementations returned different scores for {key}')
    labels={'public_heavy':'Public-heavy','protected_heavy':'Protected-heavy','short_lived':'Short-lived'}
    summary,rows={},[]
    for name,counts in meta['scenarios'].items():
        durations=[]
        outcomes={}
        for arm in meta['arms']:
            blocks=[]
            for b in range(1,meta['blocks']+1):
                trace=[r for r in raw if r['scenario']==name and r['arm']==arm and int(r['block'])==b]
                start=next(r for r in trace if r['event']=='initial')
                if ([sum(r['event']==k for r in trace) for k in ('public','protected','reset')]!=counts
                    or any((r['upload']=='full')!=(r['event'] in ('initial','reset')) for r in trace)
                    or any((r['upload']=='refresh')!=(arm in ('gcm','subtotal') and r['event']=='protected') for r in trace)):
                    raise ValueError('Update type differs from intended workload')
                ms=sum(float(r['elapsed_ms']) for r in trace)
                durations.append(dict(arm=arm,block=b,elapsed_ms=ms))
                blocks.append(dict(ms=ms,initial_bytes=int(start['provider_request_bytes']),
                    retransmit_bytes=sum(int(r['provider_request_bytes']) for r in trace if r!=start),
                    calls=sum(int(r['posts']) for r in trace),wire_bytes=sum(int(r['json_bytes']) for r in trace),
                    upload_ms=sum(float(r['upload_ms']) for r in trace),score_ms=sum(float(r['score_ms']) for r in trace)))
            outcomes[arm]={k:st.mean(b[k] for b in blocks) for k in blocks[0]}
        ratio=matched(durations,'grouped','subtotal','arm')
        summary[name]=dict(arms=outcomes,grouped_over_subtotal=ratio,cached_over_subtotal=matched(durations,'cached','subtotal','arm'),
                           cached_over_grouped=matched(durations,'cached','grouped','arm'),
                           grouped_over_gcm=matched(durations,'grouped','gcm','arm'))
        cells=[f'{outcomes[a]["ms"]/1000:.2f} / {outcomes[a]["retransmit_bytes"]/1024:.1f}' for a in meta['arms']]
        rows.append([labels[name],*cells,f'{ratio[0]:.2f} [{ratio[1]:.2f}, {ratio[2]:.2f}]'])
    write_rows(dest/'mixed.tex',rows)
    return summary, refresh_thresholds(raw, meta['versions'])


def model_update(results, dest):
    raw = json.loads((results/'model_update.json').read_text())
    rows, summary = [], {}
    for mode, label in [('fields','Fields'), ('subtotal','Subtotal'), ('rotated_sparse','Rotated key')]:
        session = raw['sessions'][mode]
        summary[mode] = {}
        if session['provider_exit_code'] != 0:
            raise ValueError('Provider did not exit before the update')
        for case in session['cases']:
            steps = case['trace']
            entry = dict(code=case['code'],status=case['status'],posts=len(steps),
                         json_bytes=sum(t['request_bytes']+t['response_bytes'] for t in steps),
                         provider_bytes=sum(t['request_bytes'] for t in steps if t['actor']=='provider'))
            if case['code']=='released':
                entry['q'] = int(case['result']['total_q'])
                if entry['q'] != case['expected_q'] or [s['endpoint'] for s in steps] != ['rescore','release']:
                    raise ValueError('Invalid recorded release')
            summary[mode][case['scenario']] = entry
            if case['scenario'] in ('protected_weights','public_weights'):
                change = 'Protected' if case['scenario']=='protected_weights' else 'Public'
                outcome = f"{entry['q']:,}" if 'q' in entry else 'New subtotal'
                rows.append([label,change,outcome,str(entry['posts']),f"{entry['json_bytes']:,}",
                             str(entry['provider_bytes'])])
    write_rows(dest/'updates.tex', rows)
    return summary


def earlier(dest):
    rows = []
    for key,label in DATA.items():
        filename = ROOT/'ppcredit_experiment_v3_1'/f'results_{key}_2048'/f'rq1_{key}_2048.csv'
        rec = {r['method']:r for r in read(filename)}
        for method, name in [('full_paillier','All fields'),('proposed','Selected fields')]:
            r = rec[method]
            rows.append([label if method=='full_paillier' else '',name,f"{int(float(r['n_samples'])):,}",
                         *[f'{float(r[k]):,.2f}' for k in ['pool_precompute_s','online_total_s','end_to_end_s']]])
    write_rows(dest/'batch.tex', rows)
    directory = ROOT/'experiments/proposed_attack/results_published_k8'
    rows = []
    for r in read(directory/'attack_summary.csv'):
        rows.append([DATA[r['dataset']],{'hgb':'Boosted trees','ridge':'Ridge'}[r['attack']],f"{int(r['n_eval']):,}",r['n_targets'],
                     *[f'{float(r[k])*100:.2f}' for k in ('public_asr_0p1sd','aggregate_asr_0p1sd','delta_asr')],
                     f"[{float(r['delta_asr_ci_low'])*100:.2f}, {float(r['delta_asr_ci_high'])*100:.2f}]"])
    write_rows(dest/'release.tex',rows)
    features = [r for r in read(directory/'attack_by_feature.csv') if r['dataset']=='default' and r['attack']=='hgb'
                and r['phase']=='held_out_test']
    if len({r['feature'] for r in features})!=11 or len(features)!=11:
        raise ValueError('Expected eleven held-out field estimates')
    x6 = next(r for r in features if r['feature']=='X6')
    default_mean = next(r for r in read(directory/'attack_summary.csv') if r['dataset']=='default' and r['attack']=='hgb')
    default_mean['without_x6']=st.mean(float(r['delta_asr']) for r in features if r['feature']!='X6')
    return x6, default_mean


def service_diagnostics(results, dest, thresholds):
    phase = read(results/'phase_fixed.csv')
    arms = {'fields_python':'Python fields', 'subtotal_python':'Python subtotal',
            'subtotal_native':'Native subtotal', 'gcm':'AES-GCM subtotal'}
    metrics = ['provider_ms','evaluator_ms','decryptor_ms','remaining_ms','job_ms']
    phase_means, rows = {}, []
    if len(phase) != 32:
        raise ValueError('Expected 32 complete diagnostic jobs')
    for dataset, label in DATA.items():
        phase_means[dataset] = {}
        for arm, arm_label in arms.items():
            group = [r for r in phase if r['dataset']==dataset and r['arm']==arm]
            if (sorted(int(r['block']) for r in group)!=[1,2,3,4]
                    or sorted(int(r['order']) for r in group)!=[1,2,3,4]):
                raise ValueError('Incomplete counterbalance in phase diagnostics')
            for r in group:
                expected_posts = 4 if arm=='fields_python' else 2
                if (int(r['verified_records'])!=24 or int(r['posts'])!=expected_posts
                        or abs(sum(float(r[k]) for k in metrics[:-1])-float(r['job_ms']))>1e-5):
                    raise ValueError('Invalid diagnostic timing partition')
            means = {k:st.mean(float(r[k]) for r in group) for k in metrics}
            phase_means[dataset][arm] = means
            rows.append([label if arm=='fields_python' else '', arm_label, *[f'{v:,.1f}' for v in means.values()]])
    write_rows(dest/'phases.tex', rows)

    precision = json.loads((results/'score_precision.json').read_text())
    macros = {}
    sizes = json.loads((results / 'retention_size.json').read_text())
    for dataset, label in DATA.items():
        arms = sizes['datasets'][dataset]
        for arm, short in [('fields','Fields'), ('weighted_subtotal','Subtotal'), ('sealed_subtotal','Seal')]:
            measurement = arms[arm]
            macros[label + short + 'Resident'] = f"{measurement['store_bytes'] / measurement['records'] / 1024:.2f}"
    gcm = phase_means['default']['gcm']
    macros['DefaultResidualShare'] = f"{100 * gcm['remaining_ms'] / gcm['job_ms']:.1f}"
    for arm, label in [('subtotal_native','Native'), ('gcm','Gcm')]:
        for metric, suffix in [('provider_ms','Prepare'), ('decryptor_ms','Decrypt'), ('remaining_ms','Remaining')]:
            macros['Default'+label+suffix] = f'{phase_means["default"][arm][metric]:.1f}'
    for dataset, name in DATA.items():
        q = precision[dataset]
        design = q['public_design']
        if q['violations'] or design['versions'] != 96 or not 0 <= design['rank'] <= design['protected_dimensions']:
            raise ValueError('Invalid quantization bound or public design dimensions')
        for key, suffix in [('mean_absolute_logit_error','MeanError'),('max_absolute_logit_error','MaxError'),
                            ('max_sigmoid_error','ProbError')]:
            macros[name+suffix] = f'{q[key]:.6f}'
        macros[name+'Disagreements'] = str(q['threshold_half_disagreements'])
        macros[name+'BankRank'] = str(q['public_design']['rank'])

    network = {}
    for kind, filename, left, right in [('relay','relay_fixed.csv','native','gcm'),
                                        ('placement','placement.csv','selective','subtotal')]:
        raw = read(results/filename)
        network[kind] = {}
        for dataset in DATA:
            group = [r for r in raw if r['dataset']==dataset and int(r['size'])==24 and r['arm'] in (left,right)]
            network[kind][dataset] = {}
            for delay in (0,10,30):
                adjusted = [dict(r,elapsed_ms=float(r['elapsed_ms'])+delay*(int(r['evaluator_posts'])+
                                                                            int(r['decryptor_posts']))) for r in group]
                network[kind][dataset][delay] = matched(adjusted, left, right, 'arm')
    for d, suffix in [(10,'Ten'),(30,'Thirty')]:
        for dataset, name in DATA.items():
            macros[name+'Relay'+suffix] = f'{network["relay"][dataset][d][0]:.1f}'
        costs = thresholds['costs_ms']
        fields, sub = costs['grouped'], costs['subtotal']
        premium = fields['initial_ms']-sub['initial_ms'] + thresholds['versions']*(fields['score_ms']-sub['score_ms'])
        n = max(0, math.floor(premium/(sub['refresh_ms']+d))+1)
        network.setdefault('one_period_minimum_refreshes', {})[d] = n
        macros['Refresh'+suffix] = str(n)

    contracts = json.loads((results/'coverage_update.json').read_text())['contracts']
    active, full = contracts['active'], contracts['policy']
    if (active['disclosed_fields']!=full['disclosed_fields'] or 'X3' in full['disclosed_fields']
        or full['ciphertext_slots']!=active['ciphertext_slots']+1
        or active['cases']['dormant']['total_q']!=full['cases']['dormant']['total_q']
        or [c['cases']['activate-X6']['status'] for c in (active,full)]!=[409,200]
        or any(c['cases']['activate-X3']['status']!=409 for c in (active,full))):
        raise ValueError('Unexpected outcome of protected coverage comparison')
    sizes = {key:next(t['request_bytes'] for t in c['trace'] if t['endpoint']=='retain') for key,c in contracts.items()}
    macros['CoverageExtraBytes'] = f"{sizes['policy']-sizes['active']:,}"
    return dict(phase_ms=phase_means,retained_storage=sizes,per_request_sensitivity=network,precision=precision,
                coverage_upload_bytes=sizes), macros


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results',type=Path,default=HERE/'results')
    parser.add_argument('--output',type=Path,default=ROOT/'revisions/jss/generated')
    args = parser.parse_args()
    dest = args.output
    dest.mkdir(parents=True,exist_ok=True)
    policy_summary = policy(args.results,dest)
    x6, default_mean = earlier(dest)
    estimates, n = placement(args.results,dest)
    blocks = json.loads((args.results/'machine.json').read_text())['blocks']
    reuse_summary = compatible_reuse(args.results,dest)
    updates = model_update(args.results,dest)
    relay = relay_trials(args.results,dest)
    mixed, thresholds = mixed_trials(args.results,dest)
    diagnostics, diagnostic_macros = service_diagnostics(args.results, dest, thresholds)
    values = {'MeasuredRecords':f'{n:,}','Blocks':str(blocks)}
    for key,prefix in [('german','German'),('default','Default')]:
        values[prefix+'Speed'] = f"{estimates[key][24]['selective/subtotal'][0]:.1f}"
        values[prefix+'Overlap'] = f"{policy_summary[key]['median_jaccard']:.2f}"
        values[prefix+'Eight'] = f"{estimates[key][8]['selective/subtotal'][0]:.2f}"
        values[prefix+'Changed'] = str(policy_summary[key]['changed_from_anchor'])
        storage = reuse_summary['storage'][key]
        values[prefix+'Neg'] = str(storage['negative_terms'])
        values[prefix+'Inv'] = str(storage['cached_inverses'])
        values[prefix+'GroupInv'] = str(storage['grouped_calls'])
        values[prefix+'RelayGain'] = f"{relay[key][24]['native_over_gcm'][0]:.1f}"
        values[prefix+'KiB'] = f"{storage['fixed_width_bytes']/1024:.1f}"
        values[prefix+'Heap'] = f"{storage['heap_bytes_mean']/1024:.2f}"
        for backend in ('python','native'):
            for mode, arm in [('fields','Raw'),('grouped','Grouped'),('cached','Cached')]:
                first, clear = reuse_summary['curves'][key][backend]['crossings'][mode]
                stem = prefix + backend.capitalize() + arm
                values[stem+'First'] = str(first) if first else 'above 96'
                values[stem+'Clear'] = str(clear) if clear else 'above 96'
        direct=reuse_summary['curves'][key]['native']['cached_over_grouped'][96]
        values[prefix+'Direct']=f'{direct[0]:.3f}'
        values[prefix+'DirectCI']=f'{direct[1]:.3f}--{direct[2]:.3f}'
        for mode, arm in [('fields','Raw'),('grouped','Grouped'),('cached','Cached')]:
            for q, suffix in [(32,'Short'),(96,'Long')]:
                triple = reuse_summary['curves'][key]['native']['ratios'][mode][q]
                values[prefix+arm+suffix] = f'{triple[0]:.3f}'
                values[prefix+arm+suffix+'CI'] = f'{triple[1]:.3f}--{triple[2]:.3f}'
    values['ReuseChecks'] = f"{reuse_summary['checked_evaluations']:,}"
    for name, case in [('OriginalScore','original'),('ProtectedScore','protected_weights'),('PublicScore','public_weights')]:
        values[name] = f"{updates['fields'][case]['q']:,}"
    values['RepaymentGain'] = f"{float(x6['delta_asr'])*100:.1f}"
    values['WithoutX']=f"{100*float(default_mean['without_x6']):.2f}"
    for case,name in [('public_heavy','MixedPublic'),('protected_heavy','MixedProtected'),('short_lived','MixedShort')]:
        values[name]=f"{mixed[case]['grouped_over_subtotal'][0]:.2f}"
    minimum = thresholds['first_favorable_refresh_count']
    costs = thresholds['costs_ms']
    values['PeriodPremium'] = f"{costs['grouped']['initial_ms'] - costs['subtotal']['initial_ms']:.1f}"
    values['ScorePremium'] = f"{costs['grouped']['score_ms'] - costs['subtotal']['score_ms']:.1f}"
    values['PaillierRefreshMs'] = f"{costs['subtotal']['refresh_ms']:.1f}"
    values['OnePeriodRefreshes'] = str(minimum['subtotal'][1])
    values['TwoPeriodRefreshes'] = str(minimum['subtotal'][2])
    values['EightPeriodRefreshes'] = str(minimum['subtotal'][8])
    values['GcmRefreshes'] = str(minimum['gcm'][1])
    for name, record, field in [('MeanGain',default_mean,'delta_asr'),('MeanPublic',default_mean,'public_asr_0p1sd'),
                                ('MeanFull',default_mean,'aggregate_asr_0p1sd'),('ExactPublic',x6,'public_exact'),
                                ('ExactFull',x6,'aggregate_exact')]:
        values[name] = f'{float(record[field])*100:.2f}'
    values.update(diagnostic_macros)
    (dest/'numbers.tex').write_text(''.join('\\newcommand{\\'+k+'}{'+v+'}\n' for k,v in values.items()), encoding='utf-8')
    summary = dict(policy=policy_summary, placement=estimates, compatible_reuse=reuse_summary,
                   service_updates=updates,relay_fixed=relay,mixed_workloads=mixed,refresh_thresholds=thresholds,
                   disclosure_without_x6=default_mean['without_x6'],timed_record_evaluations=n,
                   service_diagnostics=diagnostics)
    (dest/'summary.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')


if __name__ == '__main__':
    main()
