"""Check final comparison media and write a standalone local review and lightweight receipt."""
from pathlib import Path
import csv
import json
import subprocess

from paired_common import ROOT, meta, save, verify_video, digest
from report_fidelity import ratio, summary, color, timing, edge, verify


def mean(v,k):
    return ratio(v[k],v['n']*3) if k in v else None


def route_report(base,route,writer,sealed):
    here = base/route
    out = here/'review'
    stats = meta(out/'scores.json')
    frames = meta(out/'frames.json')
    vehicles = meta(here/'traffic/traffic.json')
    h = stats['hashes'].copy()
    verify(frames,stats)
    assert digest(out/'frames.json') == h['per_frame'] == vehicles['source']
    assert digest(here/'native/model/measurements.json') == sealed['measures']
    assert h['native'] == verify_video(here/f'native/model/{route}_input/generated.mp4') == sealed['native']
    for name in ['comparison','paired','fidelity']:
        assert verify_video(out/(name+'.mp4')) == h[name]
    for name,x in meta(ROOT/'reports/phase3/fidelity.json')['scripts'].items():
        paths = [ROOT/'work/scripts'/folder/name for folder in ('phase3','space','')]
        assert any(p.is_file() and digest(p)==x for p in paths)
    h.update(scores=digest(out/'scores.json'),traffic=digest(here/'traffic/traffic.json'))
    raw = stats['totals']
    colors = {}
    n = raw['color']['zone']['n']
    for k,v in raw['color'].items():
        colors[k] = color(v)
        colors[k]['worse_frames'] = sum(r['color'][k]['after'] > r['color'][k]['before'] for r in frames)
        if k in ['covered','hole','zone']:
            colors[k]['contribution'] = ratio(v['after']-v['before'],n*3)
    joint = {}
    for k,v in stats['joint'].items():
        joint[k] = dict(n=v['n'], **summary(v,('pa','pb','ga','gb','projection_change','generated_change'),3),
            B_win10_pct=ratio(v['gen_win10'],v['n'],100),B_loss10_pct=ratio(v['gen_loss10'],v['n'],100),
            projection_gain=ratio(v['pa']-v['pb'],v['n']*3),generation_gain=ratio(v['ga']-v['gb'],v['n']*3),
            B_better_frames=sum(x['joint'][k]['ga']>x['joint'][k]['gb'] for x in frames))
    traffic = {k:dict(n=v['n'],**summary(v,('ga','gb'),3),contribution=ratio(v['gb']-v['ga'],colors['traffic']['n']*3))
               for k,v in vehicles['groups'].items()}
    time = {k:timing(v) for k,v in raw['time'].items()}
    windows = {k:{name:timing(v) for name,v in group.items()} for k,group in stats['windows'].items()}
    events = {name:{k:color(v) for k,v in group['color'].items()
                   if v['n'] and (k in ('zone','hole','match') or k.startswith('car_'))}
              for name,group in stats['events'].items()}
    light = {k:dict(n=v['n'],**summary(v,('signed','abs','centered_abs'),1),bias_sse_pct=ratio(v['bias_sq'],v['sse'],100))
             for k,v in stats['luminance'].items()}
    chart = []
    for row,veh in zip(frames,vehicles['frames'],strict=True):
        cell = {}
        for k,v in row['joint'].items():
            cell[k] = [mean(v,key) for key in ('pa','pb','ga','gb')]
            writer.writerow([route,row['t'],row['pts_ms'],int(row['cut']),k,v['n'],*cell[k]])
        for k,v in veh.items():
            name = 'traffic_blank' if k=='both_empty' else 'external_'+k
            if k=='both_empty':
                # Only generated errors are retained here, so leave both projections missing.
                cell[name] = [None,None,mean(v,'ga'),mean(v,'gb')]
            writer.writerow([route,row['t'],row['pts_ms'],int(row['cut']),name,v['n'],None,None,mean(v,'ga'),mean(v,'gb')])
        chart.append(cell)
    return dict(hashes=h,check=sealed['check'],rollout=sealed['rollout'],timelog=sealed['timelog'],measurements=sealed['measures'],
                color=colors,edges={k:edge(v) for k,v in raw['edges'].items()},time=time,windows=windows,
                events=events,luminance=light,joint=joint,traffic_split=traffic),chart


def main():
    src = Path(__file__).resolve().parent
    base = ROOT/'runs/phase3_B'
    sealed = meta(base/'sealed.json')
    assert sealed['baseline'] == digest(base/'baseline.json')
    assert sealed['script'] == digest(src/'seal.py')
    past = meta(base/'baseline.json')
    assert past['script'] == digest(src/'baseline.py')
    result = dict(stage='3.4 B',run=base.name,baseline=past,seal=digest(base/'sealed.json'),seed=0,
                  A='phase3_8m',A_metrics=digest(ROOT/'reports/phase3/fidelity.json'),
                  source_depth='CARLA',camera='A',motion='A',alpha='B owner >= 0',
                  protocol=digest(src.parent/'fidelity/protocol.json'),post_composite=False,
                  scripts={p.name:digest(p) for p in sorted(src.iterdir()) if p.is_file()},routes={},execution={})
    data = {}
    with (base/'metrics.csv').open('x',newline='') as f:
        w = csv.writer(f)
        w.writerow(['route','frame','pts_ms','window_start','region','pixels','A_projection','B_projection','A_native','B_native'])
        for route in ('straight','turn'):
            result['routes'][route],data[route] = route_report(base,route,w,sealed['routes'][route])
    with (base/'index.html').open('x') as f:
        f.write((src/'view.html').read_text().replace('__DATA__',json.dumps(data,allow_nan=False)))
    for log in sorted((base/'logs').iterdir()):
        ex,sm = log/'execution.json',log/'resources.csv'
        m = meta(ex)
        assert m['exit_code']==0 and m['stop_reason'] is None
        with sm.open() as f:
            peak = max(int(s['gpu_used_mib']) for s in csv.DictReader(f) if s['gpu_used_mib'])
        result['execution'][log.name] = dict(started_unix=m['started_unix'],elapsed_s=m['elapsed_s'],
            device_sample_peak_mib=peak,execution=digest(ex),samples=digest(sm))
    assert len(result['execution']) == 8
    result['local'] = {k:digest(base/k) for k in ('index.html','metrics.csv')}
    result['disk_before_receipt'] = int(subprocess.check_output(['du','-sB1',base]).split()[0])
    save(base/'receipt.json',result)
    print('PASS',base/'index.html')


if __name__ == '__main__':
    main()
