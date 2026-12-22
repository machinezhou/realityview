"""Reconcile local diagnostics to both frozen baselines before exporting lightweight evidence."""
from pathlib import Path
from collections import Counter,defaultdict
import csv,hashlib,json,re,sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
RUN=ROOT/'runs'
REPORT=ROOT/'reports/phase4'
PREV=REPORT/'trace'
EV=REPORT/'evidence'
name=sys.argv[1]
assert re.fullmatch('phase4_3[a-zA-Z0-9_]*',name) and sys.flags.optimize==0
official=name=='phase4_3'
dest=REPORT/('observability' if official else name)
assert not dest.exists()
routes=['straight','turn']
jobs=dict(reach='a',pairs='a',audit='b',support='d')


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def table(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def values(row):
    return Counter({k:int(v) for k,v in row.items() if k not in ('t','group','subset')})


def total(items):
    result=Counter()
    for row in items:
        result.update(row)
    return result


proto=read(HERE/'protocol.json')
order=list(proto['order'])
all_groups=order+['environment']
prior=read(PREV/'receipt.json')
base=read(EV/'baseline.json')
for root,record in [(PREV,prior),(ROOT,base)]:
    for f,h in record['files'].items():
        assert sha(root/f)==h,f
assert sha(ROOT/'work/configs/resource_limits.json')==prior['configuration']
assert order==[x['group'] for x in table(PREV/'priority.csv')]
receipt=dict(status='PASS',base=base['base'],configuration=prior['configuration'],
    previous={str(p.relative_to(ROOT)):sha(p) for p in [EV/'baseline.json',PREV/'receipt.json']},
    code={p.name:sha(p) for p in sorted(HERE.iterdir()) if p.is_file()},
    execution={},results={},files={})
logs=receipt['execution']
for suffix in ('','a','b','c','d') if official else ('',):
    for folder in sorted((RUN/(name+suffix)/'logs').glob('*')):
        e=read(folder/'execution.json')
        log=dict(exit_code=e['exit_code'],elapsed_s=e['elapsed_s'],started_unix=e['started_unix'],
             last_project_disk_bytes=e['last_project_disk_bytes'],
             peak_whole_gpu_mib=max([int(x['gpu_used_mib']) for x in table(folder/'resources.csv')],default=None),
             hashes={x:sha(folder/x) for x in ['execution.json','stdout.log','resources.csv']})
        logs[str(folder.relative_to(ROOT))]=log
packed=defaultdict(list)
totals=defaultdict(Counter)
by_frame=defaultdict(Counter)
for r in routes:
    target={(v['group'],int(v['t'])):values(v) for v in table(PREV/r/'by_frame.csv')}
    for v in table(EV/r/'frames.csv'):
        t=int(v['t'])
        for k in ('gain','loss'):
            assert sum(target[g,t][k] for g in order)==int(v[k])
    for task,suffix in jobs.items():
        directory=RUN/(name+(suffix if official else ''))
        path=directory/r/task
        z=read(path/'trace.json')
        assert logs[str((directory/'logs'/(task+'_'+r)).relative_to(ROOT))]['exit_code']==0
        assert z['status']=='PASS' and z['route']==r and z['protocol']==proto
        assert sha(path/'inputs.json')==z['manifest']
        inputs=read(path/'inputs.json')
        assert len(inputs)==z['files']
        for f,h in inputs.items():
            if not f.startswith('runs/') or f.startswith('runs/phase4_3'):
                assert sha(ROOT/f)==h,f
        for f,h in z['outputs'].items():
            assert sha(path/f)==h
        receipt['results'][str(path.relative_to(ROOT))]=dict(trace=sha(path/'trace.json'),
            inputs=z['manifest'],files=z['files'],outputs=z['outputs'],
            **{k:z[k] for k in ['checked','angles','checks_per_point','f_tangent','f_fisheye'] if k in z})
        if task=='support' and r=='turn':
            packed['tag23']=z['tag23']
            for sub in ('all','A_fail','B_fail','gain'):
                assert total(Counter({k:v for k,v in x.items() if k not in ('instance','subset')})
                    for x in z['tag23'] if x['subset']==sub)==totals[r,'tag23','reach',sub]
        if official and task=='support' and r=='straight':
            for f in ('summary.csv','frames.csv'):
                assert sha(RUN/(name+'c')/r/task/f)==sha(path/f)
        for row in table(path/'summary.csv'):
            g,sub=row['group'],row['subset']
            assert (r,g,task,sub) not in totals
            totals[r,g,task,sub]=values(row)
            packed[task].append(dict(route=r,**row))
        for row in table(path/'frames.csv'):
            g,t=row['group'],int(row['t'])
            sub=row.get('subset','gain')
            key=(r,g,t,task,sub)
            assert 0<=t<101 and g in order and key not in by_frame
            by_frame[key]=values(row)
        subsets=dict(reach=['all','gain','A_fail','B_fail','both_empty'],pairs=['gain','both'],
                     audit=['gain'],support=['gain','all'])[task]
        for g in order:
            for sub in subsets:
                rows=[by_frame[r,g,t,task,sub] for t in range(101)]
                for t,v in enumerate(rows):
                    w=target[g,t]
                    assert v['n']==dict(all=w['n'],gain=w['gain'],A_fail=w['n']-w['A'],B_fail=w['n']-w['B'],
                              both_empty=w['both_empty'],both=w['B']-w['gain'])[sub],(r,g,t,task,sub)
                assert total(rows)==totals[r,g,task,sub],(r,g,task,sub)
    for g in order:
        ref=total(target[g,t] for t in range(101))
        for key in ('loss','both_fail','B_empty','A_wrong_gain','A_empty_gain'):
            assert totals[r,g,'reach',key]['n']==ref[key]
        for sub in ('gain','both'):
            x,y,z,u=[totals[r,g,q,sub] for q in jobs]
            assert x['n']==y['n']==z['n']==u['n']
            assert x['p_rgb']==z['under_p'] and y['error_strong']==z['triangulable_error']
            assert not z['conflict']
            assert sum(v for k,v in y.items() if k.startswith('partition_'))==x['n']
            assert y['partition_bank_gap']==u['bank'] and y['partition_extra_time_only']==u['alt']
            assert u['alt_main']==sum(u['alt_main_'+k] for k in ['short','7to15','16to30','31to50'])
            assert u['alt_main_err_distinct']<=u['alt_main_distinct']<=u['alt_main']<=u['alt']
            assert u['bank_with_P']+u['alt_with_P']==(z['bank_or_time_overlap_p'] if sub=='gain' else 0)
        for arm in 'AB':
            end=totals[r,g,'support','all']
            assert end[arm+'_all']==totals[r,g,'reach',arm+'_fail']['p_rgb' if arm=='A' else 'b_rgb']
            assert end[arm+'_all']==sum(v for k,v in end.items() if k.startswith(arm+'_') and k!=arm+'_all')
    ref=next(x for x in table(EV/r/'target.csv') if x['group']=='environment')
    for key in ('gain','loss','net','n','A','B'):
        assert sum(x[key] for x in target.values())==int(ref[key+('_ok' if key in 'AB' else '')])

# Pooled target exposures and frame support. Repeated witnesses at one position count once.
for route in routes+['pooled']:
    for group in all_groups:
        members=[(r,g) for r in routes if route in (r,'pooled') for g in order if group in (g,'environment')]
        def agg(task,sub):
            return total(totals[r,g,task,sub] for r,g in members)
        def seen(task,sub,k):
            return sum(sum(by_frame[r,g,t,task,sub][k] for rr,g in members if r==rr)>0
                       for r in routes for t in range(101))
        a,b=[agg('reach',sub) for sub in ('A_fail','B_fail')]
        p=agg('pairs','gain')
        e=agg('support','all')
        u=agg('support','gain')
        loss=agg('reach','loss')['n']
        n=agg('reach','all')['n']
        assert a['n']-b['n']==p['n']-loss
        assert a['n']==a['hit']+sum(a[k] for k in ['blocked','outside','identity','box','uncertain'])
        row=dict(route=route,group=group,n=n,gain=p['n'],loss=loss,net=p['n']-loss,
            A_fail=a['n'],observed=a['hit'],repeated=a['repeated'],single=a['hit']-a['repeated'],
            blocked=a['blocked'],outside=a['outside'],unknown=a['identity']+a['box']+a['uncertain'],
            P_rgb=a['p_rgb'],P_wrong_fill=e['A_wrong_fill'],B_fail=b['n'],B_observed=b['hit'],
            B_hard=b['blocked']+b['outside'],B_rgb=b['b_rgb'],B_wrong_fill=e['B_wrong_fill'])
        for k,v in p.items():
            if k.startswith('partition_'):
                row[k]=v
        for k in ['half_px','one_px','two_px','error_strong','error_distinct']:
            row[k]=p[k]
        for k in ['bank_noindex_up','bank_err_without_P','alt_main','alt_main_err_without_P','alt_main_err_distinct']:
            row[k]=u[k]
        for task,sub,keys in [('reach','all',['n']),('reach','A_fail',['p_rgb','blocked']),('reach','B_fail',['b_rgb']),
                ('pairs','gain',['one_px','error_strong','error_distinct']),
                ('support','gain',['bank','bank_noindex_up','bank_err_without_P','alt','alt_main',
                                'alt_main_err_without_P','alt_main_err_distinct'])]:
            for k in keys:
                row['frames_'+k]=seen(task,sub,k)
        packed['overview'].append(row)
for v,w in zip(table(PREV/'priority.csv'),[x for x in packed['overview'] if x['route']=='pooled'],strict=False):
    assert v['group']==w['group'] and all(w[k]==int(v[k]) for k in ['n','gain','loss','net','B_fail'])
dest.mkdir()
for key,rows in packed.items():
    path=dest/(key+'.csv')
    with path.open('x',newline='') as f:
        out=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        out.writeheader()
        out.writerows(rows)
    receipt['files'][path.name]=sha(path)
with (dest/'receipt.json').open('x') as f:
    json.dump(receipt,f,ensure_ascii=False,indent=2,allow_nan=False)
    f.write('\n')
print('PASS',dest,len(receipt['results']),'jobs',max(x['peak_whole_gpu_mib'] or 0 for x in logs.values()))
