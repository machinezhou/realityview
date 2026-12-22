"""Check the frozen inputs and paired metrics, then export small, deterministic tables."""
import csv,hashlib,json,sys,io,subprocess,re
from pathlib import Path
from collections import Counter
src=Path(__file__).resolve().parent
root=src.parents[2]
report=root/'reports/phase4/interval'
exp=sys.argv[1]
assert re.fullmatch('phase4_5[a-zA-Z0-9_]+',exp)
base=root/'runs'/exp
routes=['straight','turn']
old=['A_verify','long','adaptive']
arms=json.loads((src/'protocol.json').read_text())['new_arms']
extra=['fill','prefer']
modes=old+extra+arms
check='--check' in sys.argv
def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):
    return json.loads(p.read_text())
def rows(p):
    with p.open() as f:
        return list(csv.DictReader(f))
def publish(name,s):
    if check:
        assert (report/name).read_bytes()==s.encode(),name
    else:
        with (report/name).open('xb') as f:
            f.write(s.encode())
def put(name,rs):
    f=io.StringIO()
    w=csv.DictWriter(f,fieldnames=list(rs[0]),lineterminator='\n')
    w.writeheader()
    w.writerows(rs)
    exports[name]=f.getvalue()
def ratio(a,b):
    return round(a/b,10) if b else ''
def group_by(items,cols):
    groups={}
    for item in items:
        groups.setdefault(tuple(item[k] for k in cols),[]).append(item)
    return groups
def summed(records,skip):
    result=Counter()
    for r in records:
        result.update({k:int(v) for k,v in r.items() if k not in skip})
    return result
def numbers(data):
    return summed(data,{'t','route','arm','group','strict_gain_angle','strict_loss_angle','strict_gain_fill','strict_loss_fill'})
def verify(p,h):
    assert sha(p)==h,p
def seal(route):
    r=base/route
    for mode in arms+extra+['ranges','follow','moreranges','morefollow']:
        log=base/'logs'/(mode+'_'+route)
        m=read(log/'execution.json')
        original=log.name
        if mode=='follow' and (r/'follow2').is_dir():
            prior=rows(log/'resources.csv')
            assert 'exit_code' not in m
            receipt.setdefault('interrupted',{})[original]=dict(last_sample_s=float(prior[-1]['elapsed_s']),
                **{k:sha(log/k) for k in ('resources.csv','execution.json','stdout.log')})
            mode='follow2'
            log=base/'logs'/(mode+'_'+route)
            m=read(log/'execution.json')
            assert m['timeout_s']+float(prior[-1]['elapsed_s'])<read(root/'work/configs/resource_limits.json')['model_experiment_seconds']
        recovery=log.with_name('project_'+log.name)
        if recovery.is_dir():
            assert 'exit_code' not in m and mode in ('angle','witness')
            prior=rows(log/'resources.csv')
            spent=float(prior[-1]['elapsed_s'])
            receipt.setdefault('interrupted',{})[original]=dict(last_sample_s=spent,
                **{k:sha(log/k) for k in ('resources.csv','execution.json','stdout.log')})
            gpu.extend(int(x['gpu_used_mib']) for x in prior if x['gpu_used_mib'])
            ram.extend(int(x['system_available_kib']) for x in prior if x['system_available_kib'])
            log=recovery
            m=read(log/'execution.json')
            assert m['timeout_s']+spent<read(root/'work/configs/resource_limits.json')['model_experiment_seconds']
            assert sha(src/'recover.py') in (log/'stdout.log').read_text()
            assert read(r/mode/'input.json')==read(r/mode/'replayed_input.json')
        assert m['exit_code']==0 and not m['stop_reason'] and m['elapsed_s']<=m['timeout_s']
        receipt['execution'][log.name]=dict(elapsed_s=round(m['elapsed_s'],2),**{k:sha(log/k) for k in ('resources.csv','execution.json','stdout.log')})
        for a in rows(log/'resources.csv'):
            if a['gpu_used_mib']:
                gpu.append(int(a['gpu_used_mib']))
            if a['system_available_kib']:
                ram.append(int(a['system_available_kib']))
        d=r/mode
        if mode in arms+extra:
            info=read(d/'input.json')
            for k,h in info['code'].items():
                verify(root/k,h)
            assert info['arm']==mode and info['lookahead']==0
            frozen=read(d/'freeze.json')
            verify(d/'ranges.json',frozen['ranges'])
            measurements=read(d/'ranges.json')
            verify(d/'input.json',measurements['input'])
            assert len(measurements['frames'])==len(frozen['frames'])==101
            counts=summed(measurements['frames'],{'raw','digest','t','witness_lag'})
            for t,(rec,h) in enumerate(zip(measurements['frames'],frozen['frames'])):
                assert rec['t']==t
                verify(d/f'd{t:03d}.npz',rec['digest'])
                verify(d/f'{t:03d}.npz',h)
            receipt['predictions'][original]=dict(freeze=sha(d/'freeze.json'),inputs=info['inputs'],weights=info['weights'],pi3x=info['pi3x'],counts=counts)
        else:
            tr=read(d/'trace.json')
            assert tr['status']=='PASS' and tr['route']==route
            verify(d/'inputs.json',tr['manifest'])
            for k,h in read(d/'inputs.json').items():
                if k in pinned:
                    assert pinned[k]==h
                else:
                    verify(root/k,h)
                    pinned[k]=h
            for k,h in tr['outputs'].items():
                verify(d/k,h)
            receipt['evaluation'][log.name]=sha(d/'trace.json')

def load(route,name):
    sub='ranges' if name=='source.csv' else 'follow'
    primary='follow2' if sub=='follow' and (base/route/'follow2').is_dir() else sub
    prior=rows(base/route/primary/name)
    additional=rows(base/route/('more'+sub)/name)
    pre={'A_verify','long'}
    key=lambda item: (item['arm'],item.get('group',''),item.get('t',''))
    look={key(r):r for r in prior}
    for j in additional:
        if j['arm'] in pre:
            oldrec=look[key(j)]
            assert all(oldrec[k]==j[k] for k in oldrec.keys()&j.keys())
        else:
            assert j['arm'] in extra
            prior.append(j)
    return [dict(route=route,**j) for j in prior]
def compare():
    keys=['route','arm','group']
    framegroups=group_by(frames,keys)
    result=[]
    for (r,a,g),data in framegroups.items():
        assert [int(e['t']) for e in data]==list(range(101))
        tot=numbers(data)
        def metric(ref,k):
            return sum(int(e[k]) for e in framegroups[r,ref,g])
        net=tot['gain']-tot['loss']
        strict=tot['strict_gain']-tot['strict_loss']
        assert net==tot['correct']-metric('A_verify','correct')
        assert strict==tot['strict']-metric('A_verify','strict')
        assert tot['n']==tot['holes']+tot['wrong']+tot['correct']
        assert tot['gain_long']-tot['loss_long']==tot['correct']-metric('long','correct')
        assert tot['strict_gain_long']-tot['strict_loss_long']==tot['strict']-metric('long','strict')
        d=dict(route=r,arm=a,group=g,**tot)
        d.update(net=net,strict_net=strict,hole_delta=tot['holes']-metric('A_verify','holes'),
                 wrong_delta=tot['wrong']-metric('A_verify','wrong'),
                 vs_fill=tot['correct']-metric('fill','correct'),strict_vs_fill=tot['strict']-metric('fill','strict'),
                 positive=sum(int(e['gain'])>int(e['loss']) for e in data),
                 negative=sum(int(e['gain'])<int(e['loss']) for e in data),
                 strict_pos=sum(int(e['strict_gain'])>int(e['strict_loss']) for e in data),
                 strict_neg=sum(int(e['strict_gain'])<int(e['strict_loss']) for e in data))
        result.append(d)
    return result

def summarize():
    output=[]
    for region in routes+['all']:
        for a in modes:
            def sel(source,g='environment'):
                return [r for r in source if r['arm']==a and (region=='all' or r['route']==region) and r.get('group',g)==g]
            total=numbers(sel(targets))
            assert total['n']==dict(straight=37842315,turn=30972065,all=68814380)[region]
            time=numbers(sel(stream))
            def ss(g,k):
                return sum(float(r[k]) for r in sel(source,g))
            v=dict(route=region,arm=a,**total)
            v.update(net_pp=round(100*total['net']/total['n'],5),strict_pp=round(100*total['strict_net']/total['n'],5),
               flip=ratio(time['flip'],time['pairs']),coverage_flip=ratio(time['coverage_flip'],time['pairs']),
               color_change=ratio(time['color_abs'],3*time['color_pairs']),leak=time['vehicle_leak'],
               fixed=ratio(ss('common','abs_sum'),ss('common','covered')),fixed_lost=int(ss('common','lost')),
               severe_delta_both=int(ss('all','joint20')-ss('all','A_joint20')),
               new=int(ss('all','new')),lost=int(ss('all','lost')),moving_change=int(ss('moving','new')-ss('moving','lost')))
            for g in ['vegetation','buildings','bridge','sidewalk','traffic','road','markings']:
                part=numbers(sel(targets,g))
                v[g]=part['net']
                v[g+'_strict']=part['strict_net']
            output.append(v)
    return output

exports={}
gpu=[]; ram=[]; pinned={}
receipt=dict(experiment=exp,config=sha(root/'work/configs/resource_limits.json'),previous=sha(report.parent/'controls/receipt.json'),
             source={p.name:sha(p) for p in sorted(src.iterdir()) if p.is_file()},execution={},predictions={},evaluation={})
for route in routes:
    seal(route)
def combined(f):
    return [d for r in routes for d in load(r,f)]
frames=combined('frames.csv')
stream=combined('temporal.csv')
source=combined('source.csv')
targets=compare()
allrows=summarize()
rank=sorted([a for a in allrows if a['route']=='all'],key=lambda x:(-x['strict_net'],-x['net'],x['flip']))
for a in rank:
    print(a['arm'],a['gain'],a['loss'],a['net'],a['strict_net'],a['strict_vs_fill'],a['hole_delta'],a['traffic'],a['markings'],a['flip'])
put('overview.csv',allrows)
put('targets.csv',targets)
put('source.csv',source)
put('temporal.csv',stream)
# Extra pair-specific columns are only defined within the respective replay cohort.
for r in frames:
    for k in ('strict_gain_angle','strict_loss_angle','strict_gain_fill','strict_loss_fill'):
        r.setdefault(k,'')
put('frames.csv',frames)
receipt.update(files={k:hashlib.sha256(v.encode()).hexdigest() for k,v in exports.items()},
               inputs_checked=len(pinned),gpu_mib_whole_peak=max(gpu),available_kib_min=min(ram))
if not check:
    report.mkdir()
for k,v in exports.items():
    publish(k,v)
publish('receipt.json',json.dumps(receipt,ensure_ascii=False,indent=2)+'\n')
print('PASS',len(pinned),receipt['gpu_mib_whole_peak'],receipt['available_kib_min'])
