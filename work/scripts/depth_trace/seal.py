"""Validate existing 4.2 evidence and export local lightweight tables. No compute jobs."""
from pathlib import Path
import re,json,csv,sys,hashlib
from collections import defaultdict,Counter

ROOT=Path(__file__).resolve().parents[3]
name=sys.argv[1]
assert re.fullmatch('phase4_2[a-zA-Z0-9_]*',name) and sys.flags.optimize==0
runs=ROOT/'runs'/name
report=ROOT/'reports/phase4'/('trace' if name=='phase4_2' else name)
assert report.resolve().parent==ROOT/'reports/phase4' and not report.exists()
source=ROOT/'reports/phase4/evidence'
results={}
evidence={}
ranking=defaultdict(Counter)
log={}
files={}


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def read(path):
    return json.loads(path.read_text())


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def emit(path,x):
    with path.open('x') as f:
        if isinstance(x,str):
            f.write(x)
        else:
            json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False)
            f.write('\n')
    files[str(path.relative_to(report))]=sha(path)


def log_info(folder):
    item=read(folder/'execution.json')
    samples=rows(folder/'resources.csv')
    log[str(folder.relative_to(ROOT))]=dict(elapsed_s=item['elapsed_s'],exit_code=item['exit_code'],
        project_disk_last=item['last_project_disk_bytes'],peak_whole_gpu_mib=max(int(x['gpu_used_mib']) for x in samples),
        receipt=sha(folder/'execution.json'),stdout=sha(folder/'stdout.log'),samples=sha(folder/'resources.csv'))
    return item['exit_code']


for route in ('straight','turn'):
    parsed={}
    for task in ['surfaces','distance','plane','offset','holes','scope']:
        if task=='surfaces' and route=='straight':
            continue
        work=runs
        if task=='distance' and name=='phase4_2':
            assert log_info(runs/'logs'/('distance_'+route))==1
            work=ROOT/'runs/phase4_2b'
        path=work/route/task
        assert log_info(work/'logs'/(task+'_'+route))==0
        z=read(path/'trace.json')
        assert z['status']=='PASS' and z['manifest']==sha(path/'inputs.json')
        proof=read(path/'inputs.json')
        for file,digest in proof.items():
            if file=='work/scripts/depth_trace/run.sh' and name=='phase4_2' and task!='scope':
                prior=(ROOT/file).read_text().replace('holes|scope)','holes)')
                assert hashlib.sha256(prior.encode()).hexdigest()==digest
            elif not file.startswith('runs/'):
                assert sha(ROOT/file)==digest,file
        evidence[str(path.relative_to(ROOT))]=dict(result=sha(path/'trace.json'),inputs=z['manifest'],
            files=z['files'],launcher=proof['work/scripts/depth_trace/run.sh'])
        parsed[task]=z
    target={r['group']:r for r in rows(source/route/'target.csv')}
    totals=parsed['scope']['groups']
    frame=rows(runs/route/'scope/by_frame.csv')
    for v in totals:
        key=v['group']
        values=[r for r in frame if r['group']==key]
        assert [int(r['t']) for r in values]==list(range(101))
        for field in ('gain','loss','net','n','A','B','both_empty','B_empty','A_mid'):
            assert sum(int(r[field]) for r in values)==v[field]
        ranking[key].update({k:q for k,q in v.items() if k not in ('group','median_net','peak_net','top10_gain')})
    all_ref=target['environment']
    for key in ('net','loss','gain','n'):
        assert sum(x[key] for x in totals)==int(all_ref[key])
    for key in ('A','B'):
        assert sum(x[key] for x in totals)==int(all_ref[key+'_ok'])
    cases=read(source/route/'cases.json')['cases']
    book=[]
    for n,prior in enumerate(cases):
        event=dict(index=n,title=prior['title'],t=prior['t'],target=[prior['u'],prior['v']],kind=prior['kind'])
        for arm in 'AB':
            key=f'{n:02d}{arm}'
            x=parsed['distance']['samples'].get(key)
            pos=parsed['offset']['cases'].get(key)
            last=parsed['holes']['examples'][key]
            assert (x is None)==(pos is None)==(prior[arm+'_owner'] is None)
            assert last['state']==prior[arm]
            if pos:
                assert pos['st']==x['t'] and x['p']==pos['p'] and x['truth']==pos['gt']
            event[arm]=dict(source=x,point=pos,stages=last)
        book.append(event)
    results[route]=dict(cases=book,metrics=dict(
        surfaces=parsed.get('surfaces'),distance=parsed['distance']['groups'],raw48=parsed['distance']['raw48'],
        supplementary={k:v for k,v in parsed['distance']['samples'].items() if not k[0].isdigit()},
        plane=parsed['plane'],offset=parsed['offset']['groups'],holes=parsed['holes']['groups'],
        water=parsed['holes']['water'],windows=parsed['holes']['windows']))
    for file,digest in parsed['scope']['tables'].items():
        assert sha(runs/route/'scope'/file)==digest

report.mkdir()
for route,sections in results.items():
    dest=report/route
    dest.mkdir()
    for key,value in sections.items():
        emit(dest/(key+'.json'),value)
    for key in ['targets','by_frame','gain_sources']:
        emit(dest/(key+'.csv'),(runs/route/'scope'/(key+'.csv')).read_text())
ranked=[]
for key,c in sorted(ranking.items(),key=lambda r:-r[1]['net']):
    ranked.append(dict(group=key,net_share=c['net']/sum(x['net'] for x in ranking.values()),**c))
with (report/'priority.csv').open('x') as f:
    w=csv.DictWriter(f,fieldnames=list(ranked[0]),lineterminator='\n')
    w.writeheader()
    w.writerows(ranked)
files['priority.csv']=sha(report/'priority.csv')
emit(report/'receipt.json',dict(protocol=sha(source/'baseline.json'),configuration=sha(ROOT/'work/configs/resource_limits.json'),
    programs={p.name:sha(p) for p in sorted(Path(__file__).parent.glob('*')) if p.is_file()},
    results=evidence,execution=log,files=files))
print('PASS',report,len(evidence),len(ranked),len(files))
