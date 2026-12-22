"""Pair the three distance fields and three history policies with both fixed references."""
import json,hashlib,io,csv,re,sys
from pathlib import Path
from collections import defaultdict
here=Path(__file__).resolve().parent
root=here.parents[2]
name=sys.argv[1]
assert re.fullmatch('phase4_5c[a-z0-9_]*',name)
exp=root/'runs'/name
validated='extra' in json.loads((exp/'plan.json').read_text())
report=root/'reports/phase4'/('surfaces' if validated else 'surface_search')
check='--check' in sys.argv
seal='--seal' in sys.argv or check
def read(p):
    return json.loads(p.read_text())
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def verify(p,h):
    if sha(p)!=h:raise ValueError(str(p))
def put(p,s):
    if check or p.exists():
        assert p.read_text()==s,p
    else:
        with p.open('x') as f:f.write(s)
def encoded(obj):
    return json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+'\n'
def table(rows):
    f=io.StringIO()
    w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
    return f.getvalue()
def csv_rows(p):
    with p.open() as f:return list(csv.DictReader(f))
def total(items):
    return {k:sum((float if k.endswith('_sum') else int)(s[k]) for s in items)
            for k in items[0] if k not in ('route','arm','group','t')}
def ratio(a,b):
    return round(a/b,10) if b else None
def split(rows,fields):
    groups=defaultdict(list)
    for r in rows:
        for site in (r['route'],'all'):groups[(site,)+tuple(r[k] for k in fields)].append(r)
    return groups
def pool(filename):
    return [dict(route=r,**row) for r in sites for row in csv_rows(exp/r/'score'/filename)]
def meta_path(r,p):
    if p.startswith('runs/input/'):
        key=Path(p).relative_to('runs/input')
        first,*rest=key.parts
        folder={'a':f'night_pair_{r}','prior':f'phase4_5a/{r}/prefer','mixlocal':f'phase4_5b/{r}/mixlocal',
                'sources':f'phase4_5b/{r}/sources'}.get(first,f'{name}/{r}/{first}')
        if first=='a':
            if rest==['road.json']:rest=['study','roadview','frozen.json']
            elif rest[0]=='native5':rest.insert(0,'study')
        if first=='selection.json':return exp/first
        return root/'runs'/folder/Path(*rest)
    return root/p

sites=['straight','turn']
protocol=read(here/'protocol.json')
arms=protocol['surface']
steps=['sweep',*arms]+(['votes'] if validated else [])+['score']+(['review'] if seal and validated else [])
verify(here/'protocol.json',read(exp/'plan.json')['protocol'])
verify(here/'batch.py',read(exp/'plan.json')['launcher'])
receipt=dict(run=name,plan=sha(exp/'plan.json'),config=sha(root/'work/configs/resource_limits.json'),
             previous=sha(root/'reports/phase4/canopy/receipt.json'),proof={},executions={},code={},files={})
if validated:
    plan=read(exp/'plan.json')
    verify(here/'validation.json',plan['extra'])
    verify(here/'validated.py',plan['driver'])
    parent=root/'runs'/read(here/'validation.json')['parent']
    verify(parent/'selection.json',plan['first'])
    for r in sites:
        verify(parent/r/'sweep/freeze.json',read(exp/r/'sweep/freeze.json')['parent'])
        assert (exp/r/'base').resolve()==(parent/r/'base').resolve()
    if seal:
        receipt.update(parent=sha(report.parent/'surface_search/receipt.json'),viewer=sha(exp/'index.html'),
                       style=sha(here.parent/'visual_review/index.html'))
if (exp/'failures').exists():
    receipt['failures']={str(p.relative_to(exp)):sha(p) for p in sorted((exp/'failures').rglob('*')) if p.is_file()}
gpu=[];avail=[]
cache={}
for r in sites:
    for s in steps:
        label=s+'_'+r
        log=exp/'logs'/label
        m=read(log/'execution.json')
        assert m['exit_code']==0 and not m['stop_reason'] and m['elapsed_s']<=m['timeout_s']
        receipt['executions'][label]=dict(seconds=round(m['elapsed_s'],2),**{k:sha(log/k) for k in ('stdout.log','execution.json','resources.csv')})
        for x in csv_rows(log/'resources.csv'):
            if x['gpu_used_mib']:gpu.append(int(x['gpu_used_mib']))
            if x['system_available_kib']:avail.append(int(x['system_available_kib']))
        p=exp/r/s
        receipt['proof'][label]=sha(p/'freeze.json')
        spec=read(p/'freeze.json')
        if s in ('score','review'):
            verify(p/'inputs.json',spec['manifest'])
            for k,h in read(p/'inputs.json').items():
                a=meta_path(r,k)
                if a not in cache:
                    verify(a,h)
                    cache[a]=h
                assert cache[a]==h
            for k,h in spec['files'].items():verify(p/k,h)
        elif s=='votes':
            for a,items in spec['records'].items():
                assert len(items)==101
                for t,row in enumerate(items):
                    verify(p/f'{a}_{t:03d}.npz',row['sha'])
        else:
            assert len(spec['frames'])==101
            for t,row in enumerate(spec['frames']):verify(p/f'{t:03d}.npz',row['sha'])
            if s!='sweep':verify(p/'input.json',spec['input'])
            else:
                for k,h in spec['space'].items():verify(root/'work/scripts/space'/k,h)
frames=pool('frames.csv')
temporal=pool('temporal.csv')
sources=pool('source.csv')
source={}
for (r,a,g),records in split(sources,['arm','group']).items():
    x=total(records)
    assert x['lost']==0 and x['covered']==sum(int(rec['covered']) for rec in records)
    source[r,a,g]=dict(route=r,arm=a,group=g,**x,mean=ratio(x['abs_sum'],x['covered']))
targets={}
for (r,a,g),rows in split(frames,['arm','group']).items():
    x=total(rows)
    assert x['correct']+x['wrong']+x['holes']==x['n']
    if g=='environment':assert x['n']==dict(straight=37842315,turn=30972065,all=68814380)[r]
    delta=[int(v['gain'])-int(v['loss']) for v in rows]
    plus=sum(d>0 for d in delta)
    minus=sum(d<0 for d in delta)
    targets[r,a,g]=dict(route=r,arm=a,group=g,**x,net=sum(delta),strict_net=x['strict_gain']-x['strict_loss'],
        earlier_net=x['gainA']-x['lossA'],earlier_strict=x['strict_gainA']-x['strict_lossA'],
        history_net=x['gainS']-x['lossS'],history_strict=x['strict_gainS']-x['strict_lossS'],
        positive=plus,negative=minus,minimum=min(delta),maximum=max(delta))
for (r,a,g),x in targets.items():
    for ref,k,l in [('base','net','strict_net'),('A','earlier_net','earlier_strict'),(a.split('_')[0],'history_net','history_strict')]:
        y=targets[r,ref,g]
        assert x['correct']-y['correct']==x[k] and x['strict']-y['strict']==x[l]
    b=targets[r,'base',g]
    x['hole_change']=x['holes']-b['holes']
    x['wrong_change']=x['wrong']-b['wrong']
    assert x['hole_change']==x['coverage_minus']-x['coverage_plus']
    if '_' in a:assert x['holes']==targets[r,a.split('_')[0],g]['holes']
overview={}
for (r,a),series in split(temporal,['arm']).items():
    env=targets[r,a,'environment']
    tm=total(series)
    spec=dict(**env,geometry=ratio(env['correct'],env['n']),accuracy=ratio(env['strict'],env['n']),
         flip=ratio(tm['flip'],tm['pairs']),coverage_flip=ratio(tm['coverage_flip'],tm['pairs']),
         temporal_error=ratio(tm['color_abs'],3*tm['color_pairs']))
    for k in ('vegetation','buildings','bridge','traffic','road','sidewalk','markings','shore','water'):
        row=targets.get((r,a,k),{})
        spec[k]=row.get('net',0)
        spec[k+'_strict']=row.get('strict_net',0)
    overview[r,a]=spec
def admissible(a):
    arm=a.split('_')[0]
    reasons=[]
    for site in sites:
        curr=overview[site,a]
        if curr['net']<=0 or curr['strict_net']<=0: reasons.append(site+'/vs_base')
        if '_' in a and (curr['history_net']<=0 or curr['history_strict']<=0):reasons.append(site+'/vs_surface')
    if overview['all',a]['flip']>overview['all','base']['flip']+.0025:reasons.append('temporal')
    if source['all',arm,'common']['mean']>source['all','base','common']['mean']:reasons.append('fixed')
    if source['all',arm,'all']['over20']>source['all','base','all']['over20']:reasons.append('severe')
    return reasons
def rank(a):
    row=overview['all',a]
    return row['strict_net'],row['net'],-row['flip']
names=[a for r,a in overview if r=='all' and a!='A']
exclusions={a:admissible(a) for a in names if a!='base'}
eligible=[a for a in arms if a!='base' and not exclusions[a]]
surface=max(eligible,key=rank,default='base')
combos=[a for a in names if a.startswith(surface+'_') and not exclusions[a]]
pick=max(combos,key=rank,default=surface)
choice=dict(surface=surface,pick=pick,rejected=exclusions,scores={r:sha(exp/r/'score/freeze.json') for r in sites},
    protocol=sha(here/'protocol.json'))
put(exp/'selection.json',encoded(choice))
for (r,a),x in overview.items():
    if r=='all':print(a,*[x[k] for k in ('net','strict_net','hole_change','bridge','traffic','road','sidewalk','markings','shore','water','flip')])
print('selection',surface,pick,exclusions)
if seal:
    if not check:report.mkdir(exist_ok=False)
    for k,items in [('overview',overview.values()),('source',source.values()),('targets',targets.values()),
          ('frames',[x for x in frames if x['group']=='environment']),('temporal',temporal)]:
        file=report/(k+'.csv')
        put(file,table(list(items)))
        receipt['files'][file.name]=sha(file)
    receipt.update(selection=choice,gpu_peak_mib=max(gpu),minimum_available_kib=min(avail),
                   code={p.name:sha(p) for p in sorted(here.iterdir()) if p.is_file()})
    put(report/'receipt.json',encoded(receipt))
    print('PASS',len(cache),max(gpu),min(avail))
