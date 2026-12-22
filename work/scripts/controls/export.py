"""Verify receipts and paired denominators, aggregate both routes. Pure posterior bookkeeping."""
from pathlib import Path
from functools import cache
import sys,hashlib,json,csv,statistics,collections,math,re
here=Path(__file__).resolve().parent
root=here.parents[2]
run=root/'runs'/sys.argv[1]
assert sys.flags.optimize==0 and re.fullmatch('phase4_4[a-zA-Z0-9_]*',run.name)
dry='--check' in sys.argv
report=root/'reports/phase4'
dest=report/('controls' if run.name=='phase4_4a' else run.name)
assert not dest.exists() or dry
routes=['straight','turn']
def read(p):
    return json.loads(p.read_text())
def table(p):
    with p.open() as f:
        return list(csv.DictReader(f))
@cache
def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()
def pin(p,h):
    assert sha(p)==h,p
def numeric(row):
    return collections.Counter({k:int(v) for k,v in row.items() if k not in ('t','why') and re.fullmatch('-?[0-9]+',v)})
def sumrows(rows):
    s=collections.Counter()
    for row in rows:
        s.update(numeric(row))
    return dict(s)
def pathname(p):
    return str(p.relative_to(root))
protocol=read(here/'protocol.json')
protocol['arms'].update(read(here/'interaction.json'))
pairs=read(here/'pairs.json')
order=list(read(root/'work/scripts/observability/protocol.json')['order'])
baseline=read(report/'evidence/baseline.json')
syscfg=root/'work/configs/resource_limits.json'
assert protocol['base']==baseline['base']
receipt=dict(base=protocol['base'],config=sha(syscfg),
   code={p.name:sha(p) for p in sorted(here.iterdir()) if p.is_file()},
   previous={pathname(p):sha(p) for p in (report/'evidence/baseline.json',report/'trace/receipt.json',report/'observability/receipt.json')},
   execution={},results={},files={})
book=collections.defaultdict(list)
record={}
space={p.name:sha(p) for p in sorted((here.parent/'space').iterdir()) if p.is_file()}
receipt['space']=space
if run.name=='phase4_4a':
    boot=root/'runs/phase4_4/logs/gpu_repeat_straight'
    assert read(boot/'execution.json')['exit_code']!=0
    receipt['failed_bootstrap']={pathname(p):sha(p) for p in boot.iterdir() if p.is_file()}
assert receipt['config']==read(report/'trace/receipt.json')['configuration']
for p in sorted((run/'logs').iterdir()):
    e=read(p/'execution.json')
    samples=table(p/'resources.csv')
    fields=['exit_code','elapsed_s','stop_reason','started_unix','last_project_disk_bytes']
    d={k:e.get(k) for k in fields}
    d['peak_gpu_mib']=max([int(x['gpu_used_mib']) for x in samples if x['gpu_used_mib']]+[0])
    d['last_sample_s']=float(samples[-1]['elapsed_s']) if samples else 0
    d['hashes']={x.name:sha(x) for x in sorted(p.iterdir()) if x.is_file()}
    d['timeout_s']=e['timeout_s']
    d['status']='PASS' if d['exit_code']==0 else ('INTERRUPTED' if 'exit_code' not in e else 'FAIL')
    if not dry and (d['exit_code']!=0 or d['stop_reason']):
        second=('bridge_turn','bridgefill_turn','gate_straight')
        if p.name.startswith('resume_'):
            name=p.name[7:]
            assert name in second and 'exit_code' not in e
            more='continue_'+name
        elif p.name.startswith('continue_'):
            name=p.name[9:]
            assert name in second and e['exit_code']==1 and not d['stop_reason']
            assert 'FileExistsError' in (p/'stdout.log').read_text()
            more='finalize_'+name
        else:
            assert p.name.startswith(('skygt_','skyfill_','sensor_','bothpose_','longsensor_','bridge_','bridgefill_','gate_')) and 'exit_code' not in e,p
            more='resume_'+p.name
        resumed=read(run/'logs'/more/'execution.json')
        assert resumed['timeout_s']+max(d['last_sample_s'],e.get('elapsed_s',0))+30<=e['timeout_s']
        d['continued_by']=more
    if not dry and d['exit_code']==0:
        assert e['elapsed_s']<=e['timeout_s'] and not d['stop_reason']
    receipt['execution'][p.name]=d
if not dry:
    for name,d in receipt['execution'].items():
        while d['status']!='PASS':
            d=receipt['execution'][d['continued_by']]

def verify_stage(p):
    trace=read(p/'trace.json')
    assert trace['status']=='PASS'
    pin(p/'inputs.json',trace['manifest'])
    for k,h in trace['outputs'].items():
        pin(p/k,h)
    for k,h in read(p/'inputs.json').items():
        if not k.startswith('runs/') or not dry:
            pin(root/k,h)
    receipt['results'][pathname(p)]=dict(trace=sha(p/'trace.json'),inputs=trace['manifest'],files=trace['files'])
    return trace


def check_layers(data):
    manifest={}
    for path in sorted(data.rglob('frozen.json')):
        cfg=read(path)
        manifest[str(path.relative_to(data))]=sha(path)
        if 'frames' in cfg:
            assert len(cfg['frames'])==101
            for t,h in enumerate(cfg['frames']):
                pin(path.parent/f'{t:03d}.npz',h)
        if path.parent.name=='roadview':
            assert len(cfg['source_range'])==101
            for t,h in enumerate(cfg['source_range']):
                pin(data/f'distance/{t:03d}.npy',h)
    return manifest


def collect(rows,names):
    group=collections.defaultdict(list)
    for x in rows:
        group[tuple(x[k] for k in names)].append(x)
    for ks,members in group.items():
        assert [int(x['t']) for x in members]==list(range(101))
        m=sumrows(members)
        if 'net' in m:
            assert m['gain']-m['loss']==m['net']
            values=[int(x['net']) for x in members]
            m.update(positive=sum(v>0 for v in values),negative=sum(v<0 for v in values),
               median=int(statistics.median(values)),min=min(values),max=max(values),after30=sum(values[30:]))
        yield {**dict(zip(names,ks)),**m}


def ratio(a,b):
    return round(a/b,10) if b else ''


def gpu(folder):
    stamp=folder/'frozen.json'
    if not stamp.is_file() and dry:
        return
    g=read(stamp)
    assert g['lookahead']==0 and g['seed']==0 and len(g['frames_used'])==101
    assert g['weights']==read(root/'data/models/pi3x/verified.json')
    for k,h in g['code44'].items():
        pin(syscfg if k==syscfg.name else here/k,h)
    prev=read(root/'runs'/('night01_'+r)/'joint/frozen.json')
    assert g['weights']==prev['weights'] and g['pi3x']==prev['pi3x']
    assert g['code']==space and g['torch']==prev['torch'] and g['camera']==prev['camera']
    assert g['base']==sha(root/'runs'/('night01_'+r)/'joint/frozen.json')
    if g['arm'].endswith('sensor'):
        pin(known,g['pose'])
    else:
        assert g['pose']==prev['pose']
    if g['arm']=='adaptive':
        pin(folder/'history.json',g['history'])
        cfg=read(folder/'history.json')
        pin(here/'history.py',cfg['protocol'])
        assert cfg['pose']==g['pose']
        assert cfg['distances']==read(original/'study/roadview/frozen.json')['source_range']
    for t,(i,j,v,h) in enumerate(g['frames_used']):
        assert t==i and 0<=j<=i and g['frames'][t]==h
        pin(folder/f'{t:03d}.npz',h)
        if v=='A':
            assert h==prev['frames'][t]
        elif v=='repeat':
            assert t==0 and h==read(folder.parent/'gpu_repeat/frozen.json')['frames'][0]
        else:
            assert v>0 and math.isfinite(v)
        if g['arm']=='adaptive':
            q=cfg['selection'][t]
            assert q['lag']==t-j
            want=q['hits'].index(max(q['hits'])) if max(q['hits']) else min(t,6)
            assert t-j==want
            book['timing'].append(dict(route=r,t=t,lag=t-j,proxy_count=q['n'],matches=q['hits'][t-j],
              lag6=q['hits'][min(t,6)],lag30=q['hits'][min(t,30)]))
        else:
            assert j==max(0,t-g['lag'])
    receipt['results'][pathname(folder)]=dict(trace=sha(stamp),torch=g['torch'],peak=g['peak'],reserved=g['reserved'],
        seed=g['seed'],pi3x=g['pi3x'],pose=g['pose'],camera=g['camera'],weights=g['weights'][-1]['sha256'])


for r in routes:
    d=run/r
    original=root/'runs'/('night_pair_'+r)
    known=root/'runs'/('space01' if r=='straight' else 'transfer01_turn')/'study/native5/pose.npy'
    ev=report/'evidence'/r/'target.csv'
    pin(ev,baseline['files'][pathname(ev)])
    truth={v['group']:v for v in table(ev)}
    reference={x['group']:x for x in table(report/'observability/overview.csv') if x['route']==r}
    for g in sorted(d.glob('gpu_*')):
        gpu(g)
    for arm in protocol['arms']:
        identity=r=='straight' and arm in ('bridge','bridgefill')
        if identity:
            assert not any(q['scope']=='native_P' and q['group']=='tag/26' and int(q['valid'])
               for q in table(report/'evidence/straight/source.csv'))
        actual='A_verify' if identity else arm
        folder=d/('score_'+actual)
        if dry and not (folder/'trace.json').is_file():
            continue
        tr=verify_stage(folder)
        assert tr['route']==r and tr['arm']==actual
        data=d/actual/'data'
        summary=receipt['results'][pathname(folder)]
        if '_' not in actual:
            manifest=read(data/'study/native5/frozen.json')
            assert manifest['arm']==actual and not manifest['lookahead']
            pin(original/'study/native5/frozen.json',manifest['baseline'])
            pin(data/'study/native5/pose.npy',manifest['pose'])
            if actual in ('pose','bothpose'):
                pin(known,manifest['pose_input'])
            else:
                pin(original/'study/native5/pose.npy',manifest['pose'])
            if 'implementation' in manifest:
                pin(here/'prepare.py',manifest['implementation'])
            for k,h in manifest['code44'].items():
                pin(syscfg if k==syscfg.name else here/k,h)
            for k,h in manifest.get('inputs',{}).items():
                pin(d/('gpu_'+k)/'frozen.json',h)
            summary['native']=sha(data/'study/native5/frozen.json')
            if (data/'resume.json').exists():
                rec=read(data/'resume.json')
                pin(here/('resume_ground.py' if actual in ('bridge','bridgefill','gate') else 'resume_interval.py'),rec['script'])
                for layer,digest in rec['verified'].items():
                    pin(data/'study'/layer/'frozen.json',digest)
                for f,digest in rec['original'].items():
                    pin(data/rec['unfinished']/f,digest)
                summary['recovery']=sha(data/'resume.json')
            for stage,script in [('continuation','continue_ground.py'),('finalize','finalize_ground.py')]:
                path=data/(stage+'.json')
                if path.exists():
                    rec=read(path)
                    pin(here/script,rec['script'])
                    for layer,digest in rec['verified'].items():
                        pin(data/'study'/layer/'frozen.json',digest)
                    for f,digest in rec.get('original',{}).items():
                        pin(data/rec['unfinished']/f,digest)
                    summary[stage]=sha(path)
        else:
            rec=read(data/'lateral/switch.json')
            pin(data/'lateral/frozen.json',rec['result'])
            for k,f in [('script','selection.py'),('launcher','selection.sh'),('replay','replay.py')]:
                if actual.endswith('_hold'):
                    f=f.replace('selection','timing')
                pin(here/f,rec[k])
        summary['lateral']=sha(data/'lateral/frozen.json')
        assert read(data/'lateral/frozen.json')['code']==space
        if not dry:
            summary['layers']=check_layers(data)
            assert (data/'resume.json').exists()==('resume_'+actual+'_'+r in receipt['execution'] and not actual.startswith('sky'))
        if not dry:
            assert receipt['execution']['score_'+actual+'_'+r]['exit_code']==0
        ctx=dict(route=r,arm=arm,identity=int(identity))
        rows=table(folder/'frames.csv')
        c={q['group']:q for q in collect(rows,['group'])}
        for g,row in c.items():
            assert row['n']==row['correct']+row['wrong']+row['holes']
            assert row['net']==row['correct']-row['A']
            assert row['gain']==row['hole_to_ok']+row['wrong_to_ok']
            if g in reference:
                assert row['n']==int(reference[g]['n'])
            record[r,arm,g]=row
            book['targets'].append({**ctx,**row})
        x=c['environment']
        assert x['n']==int(truth['environment']['n']) and x['A']==int(truth['environment']['A_ok'])
        for k in ('A','gain','loss','correct','n','wrong','holes','net'):
            assert sum(c[g][k] for g in order)==x[k]
        for g,k in [('P_endpoint','P_rgb'),('bank','partition_bank_gap'),('alt','partition_extra_time_only'),('strong_error','error_strong')]:
            assert c[g]['n']==int(reference['environment'][k])
        while0=table(folder/'temporal.csv')
        time=sumrows(while0)
        book['temporal'].append({**ctx,**time,'flip_rate':ratio(time['flip'],time['pairs']),
            'color_mae':ratio(time['color_abs'],time['color_pairs']*3),'correct_mae':ratio(time['correct_diff'],3*x['correct'])})
        for line in rows:
            if line['group']=='environment':
                book['frames'].append({**ctx,**line})
        src=table(folder/'source.csv')
        for z in src:
            assert int(z['A_n'])+int(z['new'])-int(z['lost'])==int(z['covered'])
            def err(k):
                return ratio(float(z[k]),int(z['joint']))
            book['source'].append({**ctx,**z,'A_absrel_on_joint':err('A_abs_sum'),'absrel_on_joint':err('joint_abs_sum')})
        fixed=next(v for v in src if v['group']=='common')
        assert int(fixed['n'])==baseline['routes'][r]['count']['common']
        total=src[0]
        y=record[r,'A_verify','environment']
        book['overview'].append({**ctx,**x,'net_pp':ratio(100*x['net'],x['n']),
            'hole_change':x['holes']-y['holes'],'wrong_change':x['wrong']-y['wrong'],
            'leak':time['vehicle_leak'],'red':time['red'],'fixed_lost':fixed['lost'],
            'fixed_remaining_absrel':ratio(float(fixed['joint_abs_sum']),int(fixed['joint'])),
            'source_coverage_change':int(total['new'])-int(total['lost']),
            **{g:c[g]['net'] for g in order}})
    stats=verify_stage(d/'score_chain')['summary']
    vals=table(d/'score_chain/chain.csv')
    assert sumrows(vals)==stats
    for line in collect(vals,['group']):
        assert line['n']==int(reference[line['group']]['P_rgb'])
        book['chain'].append({'route':r,**line})
    verify_stage(d/'score_plane')
    for z in collect(table(d/'score_plane/rows.csv'),['arm','group']):
        assert z['loss']==record[r,z['arm'],z['group']]['loss']
        assert z['hole']==record[r,z['arm'],z['group']]['lost_empty']
        book['plane'].append(dict(route=r,**z))
    verify_stage(d/'score_scale')
    values=table(d/'score_scale/scale.csv')
    for line in collect(values,['group']):
        part=[z for z in values if z['group']==line['group']]
        for k in ('abs_sum','oracle_sum'):
            line[k]=sum(float(z[k]) for z in part)
        assert line['oracle_sum']<=line['abs_sum']+1e-7
        assert line['near']+line['far']<=line['n']
        book['scale'].append({'route':r,**line})
    checks={}
    for path in sorted(d.glob('identity_*')):
        if dry and not (path/'trace.json').exists():
            continue
        verify_stage(path)
        for z in collect(table(path/'rows.csv'),['arm','group']):
            a,g=z['arm'],z['group']
            assert z['native']==record[r,a,g]['correct'] and z['n']==record[r,a,g]['n']
            z['id_net']=z['id_gain']-z['id_loss']
            z['strict_net']=z['strict_gain']-z['strict_loss']
            assert z['correct_id']==z['native']-z['id_unknown']-z['id_mismatch']
            z['mae_change_common']=ratio(z['new_color']-z['old_color'],3*z['common'])
            z['mae_change_passed']=ratio(z['new_pass_color']-z['old_pass_color'],3*z['both_pass'])
            if (a,g) in checks:
                assert checks[a,g]==z
                continue
            checks[a,g]=z
            book['identity'].append(dict(route=r,**z))
    for (arm,g),z in checks.items():
        assert z['correct_id']-z['id_net']==checks['A_verify',g]['correct_id']
        assert z['strict']-z['strict_net']==checks['A_verify',g]['strict']
    path=d/'exchange_swap'
    if not dry or (path/'trace.json').exists():
        verify_stage(path)
        for z in collect(table(path/'rows.csv'),['base','arm','group']):
            a,g,b=z['arm'],z['group'],z['base']
            assert z['native']==record[r,a,g]['correct']
            for k,n in [('strict','strict'),('id','correct_id')]:
                z[k+'_net']=z[k+'_gain']-z[k+'_loss']
                assert z[n]-z[k+'_net']==checks[b,g][n]
                if (a,g) in checks:
                    assert z[n]==checks[a,g][n]
            book['exchange'].append(dict(route=r,**z))
    param=d/'rules_perrule'
    res=read(param/'frozen.json')
    pin(param/'rules.csv',res['file'])
    pin(here/'by_rule.py',res['code'])
    pin(here/'by_rule.sh',res['launcher'])
    rr=list(collect(table(param/'rules.csv'),['base','group','why']))
    book['rules']+= [dict(route=r,**v) for v in rr]
    for a,b in [('A_verify','A_keep'),('A_open','A_openkeep')]:
        for k in ('net','holes','wrong'):
            assert record[r,b,'environment'][k]-record[r,a,'environment'][k]==sum(z[k] for z in rr if z['base']==a and z['group']=='environment')
    for path in sorted(d.glob('contrast_*')):
        if not (path/'frozen.json').exists() and dry:
            continue
        q=read(path/'frozen.json')
        assert [','.join(pair) for pair in q['pairs']]==pairs[path.name[9:]]
        pin(path/'frames.csv',q['frames'])
        pin(here/'contrast.py',q['script'])
        pin(here/'contrast.sh',q['launcher'])
        for k,h in q['scores'].items():
            pin(d/('score_'+k)/'trace.json',h)
        receipt['results'][pathname(path)]=dict(trace=sha(path/'frozen.json'))
        for z in collect(table(path/'frames.csv'),['base','arm','group']):
            g=z['group']
            def count(k):
                return int(reference[g]['n'])-int(reference[g]['B_fail']) if k=='B' else record[r,k,g]['correct']
            assert z['before']==count(z['base']) and z['correct']==count(z['arm'])
            book['contrasts'].append(dict(route=r,**z))
lookup={(x['route'],x['base'],x['arm'],x['group']):x for x in book['contrasts']}
assert len(lookup)==len(book['contrasts'])
strict={}
for x in book['identity']+book['exchange']:
    if x['group']=='environment':
        key=x['route'],x['arm']
        assert strict.setdefault(key,x['strict'])==x['strict']
for tag,tests in pairs.items():
    for pair in tests:
        a,b=pair.split(',')
        if dry and not all((r,a,b,'environment') in lookup for r in routes):
            continue
        def combine(k,g='environment'):
            return sum(lookup[r,a,b,g][k] for r in routes)
        vals={k:combine(k) for k in ('n','before','correct','gain','loss','net','positive','negative','hole_change')}
        assert vals['gain']-vals['loss']==vals['net']==vals['correct']-vals['before']
        by_class={g:combine('net',g) for g in order}
        assert sum(by_class.values())==vals['net']
        extra=''
        if all((r,k) in strict for r in routes for k in (a,b)):
            extra=sum(strict[r,b]-strict[r,a] for r in routes)
        book['effects'].append(dict(test=tag,base=a,arm=b,**vals,
            net_pp=ratio(100*vals['net'],vals['n']),strict_net=extra,
            wrong_change=-vals['net']-vals['hole_change'],
            **{r:lookup[r,a,b,'environment']['net'] for r in routes},**by_class))
print('verified',len(book['overview']),'arms/routes',len(book['contrasts']),'contrasts')
if not dry:
    assert len(book['timing'])==202
    assert len(book['overview'])==2*len(protocol['arms'])
    assert len(book['identity'])==2*8*16
    assert len(book['exchange'])==2*8*3
    assert {p.name for p in (run/'straight').glob('contrast_*')}=={'contrast_'+t for t in pairs}
    assert len(book['contrasts'])==2*13*sum(len(read(k/'frozen.json')['pairs']) for k in (run/'straight').glob('contrast_*'))
    receipt['verified_files']=sha.cache_info().currsize
    for name,rows in book.items():
        assert all(row.keys()==rows[0].keys() for row in rows),name
    dest.mkdir()
    for name,rows in book.items():
        path=dest/(name+'.csv')
        with path.open('x') as f:
            writer=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)
        receipt['files'][path.name]=sha(path)
    with (dest/'receipt.json').open('x') as f:
        json.dump(receipt,f,ensure_ascii=False,indent=2,allow_nan=False)
        f.write('\n')
    print('PASS',dest)
