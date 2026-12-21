"""Prepare the local viewer, paired frame table and small reproducibility record."""
import csv
import json
from pathlib import Path
import subprocess
from paired_common import ROOT, digest, meta, save, verify_video
from report_fidelity import color, edge, timing, ratio, summary, verify

SRC=Path(__file__).resolve().parent
BASE=ROOT/'runs/phase3_C'
ORDER=('A','C1','B','C2')
PAIRS=(('A','C1'),('B','C2'))


def pair(v):
    means=summary(v,ORDER+('C1_change','C2_change','off_geometry_change'),3)
    changes={off+'_minus_'+on:ratio(v[off]-v[on],3*v['n']) for on,off in PAIRS}
    changes['C2_minus_C1']=ratio(v['C2']-v['C1'],3*v['n'])
    for _,off in PAIRS:
        for k in ('worse10','better10'):
            name=off+'_'+k
            changes[name+'_pct']=ratio(v[name],v['n'],100)
    return dict(n=v['n'],**means,**changes)


def pack(s):
    raw=s['totals']
    cols={k:color(v) for k,v in raw['color'].items()}
    edges={k:edge(v) for k,v in raw['edges'].items()}
    times={k:timing(v) for k,v in raw['time'].items()}
    win={k:{name:timing(v) for name,v in group.items()} for k,group in s['windows'].items()}
    return dict(color=cols,edges=edges,time=times,windows=win)


def route_report(route,writer,seal):
    folder=BASE/route
    data=meta(folder/'scores.json')
    hashes=data['hashes']
    assert digest(BASE/'sealed.json')==hashes['seal']
    assert digest(folder/'joint.json')==hashes['joint']
    for name,h in data['media'].items():
        assert verify_video(folder/(name+'.mp4'))==h
    paths={'A':ROOT/'runs/phase3_fidelity'/route/'frames.json','B':ROOT/'runs/phase3_B'/route/'review/frames.json',
           'C1':folder/'C1_frames.json','C2':folder/'C2_frames.json'}
    prior={'A':meta(ROOT/'reports/phase3/fidelity.json')['routes'][route],
           'B':meta(ROOT/'reports/phase3/depth_b.json')['routes'][route]}
    for name,h in meta(ROOT/'reports/phase3/fidelity.json')['scripts'].items():
        assert any(p.is_file() and digest(p)==h for p in [ROOT/'work/scripts'/d/name for d in ('phase3','space','')])
    raw=data['groups']
    packed={}
    frames={}
    for tag,path in paths.items():
        assert hashes[tag+'_frames']==digest(path)
        frames[tag]=meta(path)
        verify(frames[tag],raw[tag])
        p=pack(raw[tag])
        if tag in prior:
            for key in ('edges','time','windows'):
                assert p[key]==prior[tag][key]
            for k,v in p['color'].items():
                assert all(prior[tag]['color'][k][name]==mean for name,mean in v.items())
        else:
            assert hashes['native_hash'][tag]==seal[tag]['native']
            p['luminance']={k:dict(n=v['n'],**summary(v,('signed','abs','centered_abs'),1),
                                    bias_sse_pct=ratio(v['bias_sq'],v['sse'],100))
                            for k,v in data['luminance'][tag].items()}
        packed[tag]=p
    spec=raw['A']['config'][route]
    joint=meta(folder/'joint.json')
    summary_by_area={}
    for k,v in data['joint'].items():
        values=[row['stats'][k] for row in joint]
        assert all(sum(x[key] for x in values)==n for key,n in v.items())
        s=pair(v)
        s['nonempty_frames']=sum(x['n']>0 for x in values)
        for on,off in PAIRS:
            s[off+'_better_frames']=sum(x[off]<x[on] for x in values)
            s[off+'_worse_frames']=sum(x[off]>x[on] for x in values)
        summary_by_area[k]=s
    events={}
    for event,(i,j) in spec['events'].items():
        ev={}
        for name in spec['actors']:
            key='car_'+name
            values=[f['stats'][key] for f in joint[i:j+1] if f['stats'][key]['n']]
            if not values:
                continue
            ev[name]=dict(n=sum(x['n'] for x in values),frames=len(values))
            for tag in ORDER:
                part=raw[tag]['events'][event]
                ev[name][tag]=dict(mae=color(part['color'][key])['after'],
                  boundary_pct=edge(part['edges'][key])['b'],temporal=timing(part['time'][name])['after'])
            for on,off in PAIRS:
                ev[name][off+'_worse_frames']=sum(x[off]>x[on] for x in values)
        events[event]=ev
    # All viewer series use the same target support across the four clips.
    chart=[]
    actors=list(spec['actors'])
    for i,row in enumerate(joint):
        assert row['t']==i and row['pts_ms']==100*i
        values={}
        for region,v in row['stats'].items():
            s=pair(v)
            values[region]=[s[tag] for tag in ORDER]
            writer.writerow([route,i,100*i,int(frames['A'][i]['cut']),row['marked'],'rgb_mae',region,v['n'],
                             *values[region],s['C1_change'],s['C2_change']])
        for name in ['traffic',*['car_'+k for k in actors]]:
            curves=[frames[tag][i]['edges'][name] for tag in ORDER]
            assert len({x['n'] for x in curves})==1
            values['edge_'+name]=[edge(x)['b'] for x in curves]
            writer.writerow([route,i,100*i,int(frames['A'][i]['cut']),row['marked'],'boundary_pct',name,
                             curves[0]['n'],*values['edge_'+name],None,None])
        for name in ['moving','static',*actors]:
            curves=[frames[tag][i]['time'][name] for tag in ORDER] if i else []
            values['time_'+name]=[timing(x)['after'] for x in curves] if i else [None]*4
            if i:
                assert len({x['n'] for x in curves})==1
                writer.writerow([route,i,100*i,int(frames['A'][i]['cut']),row['marked'],'temporal',name,
                                 curves[0]['n'],*values['time_'+name],None,None])
        chart.append(values)
    hashes['scores']=digest(folder/'scores.json')
    return dict(hashes=hashes,media=data['media'],groups=packed,paired=summary_by_area,events=events),chart


def main():
    seal=meta(BASE/'sealed.json')
    assert digest(BASE/'inputs.json')==seal['inputs']
    gates=meta(BASE/'inputs.json')
    assert digest(BASE/'baseline.json')==gates['baseline']
    result=dict(stage='3.4 C',baseline=meta(BASE/'baseline.json'),inputs=gates,seal=seal,
                seed=0,protocol=digest(SRC.parent/'fidelity/protocol.json'),post_composite=False,
                scripts={p.name:digest(p) for p in sorted(SRC.iterdir()) if p.is_file()},
                imported_comparison=digest(SRC.parent/'depth_b/compare.py'),routes={},execution={})
    assert result['imported_comparison']==meta(ROOT/'reports/phase3/depth_b.json')['scripts']['compare.py']
    assert result['scripts']['preflight.py']==result['baseline']['script']
    assert result['scripts']['seal.py']==seal['script']
    series={}
    with (BASE/'metrics.csv').open('x',newline='') as f:
        w=csv.writer(f)
        w.writerow(['route','frame','pts_ms','cut','original_motion_pixels','metric','region','n',*ORDER,
                    'A_C1_mean_abs_change','B_C2_mean_abs_change'])
        for r in ('straight','turn'):
            result['routes'][r],series[r]=route_report(r,w,seal['routes'][r])
    template=(SRC/'view.html').read_text()
    with (BASE/'index.html').open('x') as f:
        f.write(template.replace('__DATA__',json.dumps(series,allow_nan=False,separators=(',',':'))))
    result['local']={p:digest(BASE/p) for p in ('index.html','metrics.csv')}
    for base in (BASE,ROOT/'runs/phase3_C1',ROOT/'runs/phase3_C2'):
        for log in (base/'logs').iterdir():
            file=log/'execution.json'
            samples=log/'resources.csv'
            task=meta(file)
            assert task['exit_code']==0 and task['stop_reason'] is None
            with samples.open() as f:
                peak=max(int(x['gpu_used_mib']) for x in csv.DictReader(f) if x['gpu_used_mib'])
            result['execution'][base.name+'/'+log.name]=dict(started_unix=task['started_unix'],
                 seconds=task['elapsed_s'],whole_device_mib=peak,execution=digest(file),samples=digest(samples))
    assert len(result['execution'])==7
    result['disk_before_receipt']=sum(int(subprocess.check_output(['du','-sB1',ROOT/'runs'/('phase3_'+k)]).split()[0])
                                     for k in ('C','C1','C2'))
    save(BASE/'receipt.json',result)
    print('PASS',len(series),'routes, 4 native generations, 6 synchronous comparisons')


if __name__=='__main__':
    main()
