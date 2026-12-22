"""Reconcile full-film counts, verify all receipts and generate lightweight tables."""
from pathlib import Path
import json,hashlib,io,csv,sys,re
from collections import Counter,defaultdict
src=Path(__file__).resolve().parent
root=src.parents[2]
exp=sys.argv[1]
assert re.fullmatch('phase4_5b[a-z0-9_]*',exp)
base=root/'runs'/exp
report=root/'reports/phase4/canopy'
check='--check' in sys.argv
routes=['straight','turn']
def read(p):
    return json.loads(p.read_text())
def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()
def rows(p):
    with p.open() as f:
        return list(csv.DictReader(f))
def put(name,ls):
    f=io.StringIO()
    w=csv.DictWriter(f,fieldnames=list(ls[0]),lineterminator='\n')
    w.writeheader()
    w.writerows(ls)
    exports[name]=f.getvalue()
def verify(p,h):
    assert sha(p)==h,p
def ratio(n,d):
    return round(n/d,10) if d else ''
plan=read(base/'plan.json')
winner=plan['winner']
arms=['A_verify',winner]+plan['arms']
verify(report.parent/'interval/overview.csv',plan['interval'])
inputs={}
exports={}
receipt=dict(experiment=exp,config=sha(root/'work/configs/resource_limits.json'),plan=sha(base/'plan.json'),
        code={p.name:sha(p) for p in sorted(src.iterdir()) if p.is_file()},interval=sha(report.parent/'interval/receipt.json'),
        execution={},proof={},initial=plan['initial'],timer=winner)
gpu=[]; mem=[]
def audit(r):
    d=base/r
    rec=read(d/'source/trace.json')
    manifest=read(d/'sources/manifest.json')
    for arm in ['sources',*plan['arms'],'source','follow']:
        log=base/'logs'/(arm+'_'+r)
        m=read(log/'execution.json')
        assert m['exit_code']==0 and not m['stop_reason'] and m['elapsed_s']<m['timeout_s']
        receipt['execution'][log.name]=dict(seconds=round(m['elapsed_s'],2),**{p:sha(log/p) for p in ['resources.csv','execution.json','stdout.log']})
        for row in rows(log/'resources.csv'):
            if row['gpu_used_mib']:gpu.append(int(row['gpu_used_mib']))
            if row['system_available_kib']:mem.append(int(row['system_available_kib']))
        p=d/arm
        if arm in ('source','follow'):
            tr=read(p/'trace.json')
            assert tr['status']=='PASS'
            receipt['proof'][log.name]=sha(p/'trace.json')
            verify(p/'inputs.json',tr['manifest'])
            for k,h in read(p/'inputs.json').items():
                if k not in inputs:
                    verify(root/k,h)
                    inputs[k]=h
                else:
                    assert inputs[k]==h
            for k,h in tr['outputs'].items():
                verify(p/k,h)
        elif arm=='sources':
            receipt['proof'][log.name]=sha(p/'manifest.json')
            assert len(manifest['frames'])==101
            for i,obj in enumerate(manifest['frames']):
                for k,m in obj['arms'].items():
                    verify(p/k/f'{i:03d}.npz',m['sha'])
        else:
            receipt['proof'][log.name]=sha(p/'freeze.json')
            h=read(p/'freeze.json')
            verify(p/'ranges.json',h['ranges'])
            tr=read(p/'ranges.json')
            assert [v['raw'] for v in tr['frames']]==rec['fingerprints'][arm]
            assert len(h['frames'])==101
            for t,v in enumerate(h['frames']):
                verify(p/f'{t:03d}.npz',v)

def load(task,name):
    return [dict(route=r,**s) for r in routes for s in rows(base/r/task/name)]
def group(items,fields):
    bins=defaultdict(list)
    for item in items:
        bins[tuple(item[k] for k in fields)].append(item)
    return bins
def sumcols(ls):
    return {k:sum(float(v[k]) if k.endswith('sum') else int(v[k]) for v in ls) for k in ls[0] if k not in ('t','route','arm','group')}
def select(data,r,a,g=None):
    return [x for x in data if x['route']==r and x['arm']==a and (g is None or x['group']==g)]
def combine(data):
    return data+[dict(row,route='all') for row in data]
for r in routes:
    audit(r)
frames=load('follow','frames.csv')
temporal=load('follow','temporal.csv')
source=load('source','source.csv')
upper=load('source','upper.csv')
targets=[]
for (r,a,g),ls in group(combine(frames),('route','arm','group')).items():
    n=202 if r=='all' else 101
    assert len(ls)==n
    t=sumcols(ls)
    net=t['gain']-t['loss']
    strict=t['strict_gain']-t['strict_loss']
    delta=t['gain_timer']-t['loss_timer']
    change=t['strict_gain_timer']-t['strict_loss_timer']
    pos=sum(int(q['gain'])>int(q['loss']) for q in ls)
    neg=sum(int(q['gain'])<int(q['loss']) for q in ls)
    ps=sum(int(q['strict_gain_timer'])>int(q['strict_loss_timer']) for q in ls)
    ns=sum(int(q['strict_gain_timer'])<int(q['strict_loss_timer']) for q in ls)
    assert t['holes']+t['wrong']+t['correct']==t['n']
    targets.append(dict(route=r,arm=a,group=g,**t,net=net,strict_net=strict,positive=pos,negative=neg,
                        vs_timer=delta,strict_vs_timer=change,strict_plus_timer=ps,strict_minus_timer=ns))
for v in targets:
    q=lambda a:select(targets,v['route'],a,v['group'])[0]
    ref=q('A_verify')
    first=q(winner)
    assert v['correct']-ref['correct']==v['net'] and v['strict']-ref['strict']==v['strict_net']
    assert v['correct']-first['correct']==v['vs_timer'] and v['strict']-first['strict']==v['strict_vs_timer']
    v.update(hole_change=v['holes']-ref['holes'],wrong_change=v['wrong']-ref['wrong'])
up=[]
for (r,a,g),ls in group(combine(upper),('route','arm','group')).items():
    u=sumcols(ls)
    assert u['valid']==u['n']+u['missing']
    up.append(dict(route=r,arm=a,group=g,**u,absrel=ratio(u['abs_sum'],u['n'])))
source_for_totals=combine(source)
temporal_for_totals=combine(temporal)
overview=[]
for r in routes+['all']:
    for a in arms:
        t=select(targets,r,a,'environment')[0]
        assert t['n']==dict(straight=37842315,turn=30972065,all=68814380)[r]
        srcs=lambda g:sumcols(select(source_for_totals,r,a,g))
        time=sumcols(select(temporal_for_totals,r,a))
        fixed=srcs('common')
        allsrc=srcs('all')
        assert fixed['lost']==0 and allsrc['lost']==0
        z=dict(**t,geometry_rate=ratio(t['correct'],t['n']),strict_rate=ratio(t['strict'],t['n']),
              flips=ratio(time['flip'],time['pairs']),coverage_flips=ratio(time['coverage_flip'],time['pairs']),
              color_change=ratio(time['color_abs'],3*time['color_pairs']),leak=time['vehicle_leak'],
              fixed=ratio(fixed['abs_sum'],fixed['covered']),added=allsrc['new'],lost=allsrc['lost'],
              severe=allsrc['over20'],severe_both_delta=allsrc['joint20']-allsrc['A_joint20'])
        for g in ('moving','far','edge'):
            item=srcs(g)
            z[g+'_error']=ratio(item['abs_sum'],item['covered'])
            z[g+'_coverage']=item['new']-item['lost']
        for g in ('vegetation','buildings','bridge','traffic','sidewalk','road','markings'):
            item=select(targets,r,a,g)[0]
            z[g]=item['net']
            z[g+'_strict']=item['strict_net']
        overview.append(z)
def global_row(a):
    return select(overview,'all',a)[0]
def eligible(a):
    if a==winner:
        return True
    def error(a):
        return select(up,'all',a,'vegetation')[0]['absrel']
    return (global_row(a)['vs_timer']>0 and error(a[3:])<error('A_verify'))
mixed=[a for a in arms if a.startswith('mix')]
pick=max([a for a in [winner]+mixed if eligible(a)],key=lambda a:global_row(a)['strict_vs_timer'])
receipt.update(pick=pick,gpu_mib_whole_peak=max(gpu),available_kib_min=min(mem),inputs_checked=len(inputs))
for r in overview:
    if r['route']=='all':
        print(r['arm'],*(r[k] for k in ('net','strict_net','vs_timer','strict_vs_timer','hole_change','flips','traffic','sidewalk')))
print('Recommended for combined review:',pick)
for key,data in [('overview',overview),('targets',targets),('frames',frames),('temporal',temporal),('upper',up),('source',source)]:
    put(key+'.csv',data)
receipt.update(files={k:hashlib.sha256(v.encode()).hexdigest() for k,v in exports.items()})
exports['receipt.json']=json.dumps(receipt,ensure_ascii=False,indent=2)+'\n'
if not check:
    report.mkdir()
for k,v in exports.items():
    if check:
        assert (report/k).read_bytes()==v.encode(),k
    else:
        with (report/k).open('xb') as f:
            f.write(v.encode())
print('PASS',len(inputs),receipt['gpu_mib_whole_peak'],receipt['available_kib_min'])

