"""Validate saved 3.3 counts. Write a local viewer, per-frame CSV and portable receipt."""
import csv
import json
import sys
from collections import Counter
from pathlib import Path

from paired_common import ROOT, digest, meta, save, verify_video

HERE = Path(__file__).parent
TEMPLATE = HERE/'fidelity_view.html'
GROUPS = ('frame','zone','covered','match','mismatch','direction','hole','strong','wrong_color',
          'traffic','traffic_match','traffic_seen','traffic_hole','road_match','green_match','structure_match')


def ratio(num, den, scale=1):
    return round(scale*num/den, 4) if den else None


def summary(x, keys, factor):
    return {k:ratio(x[k],x['n']*factor) for k in keys}


def color(v):
    result = dict(n=v['n'], **summary(v, ('before','after','edited','replay','codec'), 3))
    for metric in ('gain','loss','pre10','post10','pre20','post20','pre30','post30'):
        result[metric+'_pct'] = ratio(v[metric],v['n'],100)
    for q in (10,20,30):
        result[f'retained{q}_pct'] = ratio(v['kept'+str(q)],v['pre'+str(q)],100)
    return result


def edge(v):
    if 'ref' not in v:
        return dict(n=v['n'], **{k:ratio(v[k],v['n'],100) for k in ('a','b','gt')})
    result = dict(n=v['n'], ref=v['ref'])
    for k in ('a','b'):
        p = v[k+'_near']/v[k] if v[k] else 0
        r = v['ref_'+k]/v['ref'] if v['ref'] else 0
        result[k] = dict(precision=round(p,5), recall=round(r,5), f1=ratio(2*p*r,p+r) or 0)
    return result


def timing(v):
    return dict(n=v['n'], **summary(v, ('before','after','pc','gen','gt'), 1))


def verify(rows, data):
    assert len(rows) == 101 and [row['pts_ms'] for row in rows] == list(range(0,10001,100))
    assert [r['t'] for r in rows if r['cut']] == data['config']['starts']
    for group in ('time','color','edges'):
        for label, total in data['totals'][group].items():
            counts = Counter()
            for row in rows:
                counts.update(row[group].get(label, {}))
            assert dict(counts) == total
    for row in rows:
        c = row['color']
        for whole, parts in [('frame', ('ego','outside','zone')), ('zone', ('covered','hole')),
                             ('covered', ('match','mismatch','direction')),
                             ('traffic', ('traffic_seen','traffic_hole'))]:
            for field, val in c[whole].items():
                assert val == sum(c[g][field] for g in parts)
        for s in c.values():
            assert s['after']-s['before'] == s['added']-s['saved']
            assert s['gain']+s['loss'] <= s['n']
            for q in ('10','20','30'):
                assert s['kept'+q] <= min(s['pre'+q],s['post'+q]) <= s['n']
        assert c['strong']['n'] == c['match']['pre10']
        assert c['hole']['edited'] + c['hole']['before'] >= c['hole']['after']
    assert sum(s['n'] for k,s in data['totals']['time'].items()
               if k in data['config'][data['route']]['actors']) == data['totals']['time']['moving']['n']


def packed(route, base, table):
    dest = base/route
    data = meta(dest/'scores.json')
    rows = meta(dest/'frames.json')
    light = meta(dest/'photometry.json')
    verify(rows, data)
    hashes = data['hashes'].copy()
    assert light['measurements'] == digest(dest/'scores.json')
    assert hashes['per_frame'] == digest(dest/'frames.json')
    assert hashes['diagnostic'] == verify_video(dest/'fidelity.mp4')
    assert hashes['native'] == digest(ROOT/f'runs/phase3_8m/{route}/native/model/{route}_input/generated.mp4')
    assert light['script'] == digest(HERE/'photometry.py')
    for f,h in hashes['code'].items():
        assert h == digest(HERE/'fidelity'/f)
    hashes.update(photometry=digest(dest/'photometry.json'), scores=light['measurements'])
    total = data['totals']
    colors = {}
    for k,v in total['color'].items():
        m = color(v)
        m['better_frames'] = sum(r['color'][k]['before'] > r['color'][k]['after'] for r in rows)
        m['worse_frames'] = sum(r['color'][k]['before'] < r['color'][k]['after'] for r in rows)
        colors[k] = m
    timeline = []
    for row in rows:
        mini = {}
        for k in GROUPS:
            v = row['color'][k]
            pair = summary(v, ('before','after'), 3)
            table.writerow([route,row['t'],row['pts_ms'],int(row['cut']),k,v['n'],pair['before'],pair['after'],
                            ratio(v['gain'],v['n'],100),ratio(v['loss'],v['n'],100),ratio(v['post20'],v['n'],100)])
            if k in ('zone','match','hole','traffic'):
                mini[k] = list(pair.values())
        timeline.append(mini)
    events = {name:{k:color(v) for k,v in ev['color'].items()
                    if v['n'] and (k in ('zone','match','hole') or k.startswith('car_'))}
              for name,ev in data['events'].items()}
    timed = {k:timing(v) for k,v in total['time'].items()}
    cuts = {name:{k:timing(v) for k,v in group.items()} for name,group in data['windows'].items()}
    photo = {k:dict(n=v['n'], **summary(v, ('signed','abs','centered_abs'), 1),
                    bias_sse_pct=ratio(v['bias_sq'], v['sse'],100)) for k,v in light['totals'].items()}
    result = dict(hashes=hashes, color=colors, edges={k:edge(v) for k,v in total['edges'].items()},
                  time=timed, windows=cuts, events=events, luminance=photo)
    return result, timeline


def main(base):
    spec = meta(HERE/'fidelity/protocol.json')
    files = [Path(__file__), TEMPLATE, HERE/'photometry.py', HERE/'photometry.sh', HERE.parent/'paired_common.py']
    files.extend(HERE.parent/'space'/name for name in ['night_media.py','night_data.py','environment.py'])
    doc = dict(config=spec, seed=0, model_runs=0, inputs='reports/phase3/native.json',
               scripts={p.name:digest(p) for p in files}, execution={}, routes={})
    history = {}
    with (base/'metrics.csv').open('x',newline='') as f:
        table = csv.writer(f)
        table.writerow(['route','frame','pts_ms','window_start','region','pixels','projection_mae','native_mae',
                        'improved_over_10_pct','worse_over_10_pct','native_within_20_pct'])
        for route in ('straight','turn'):
            doc['routes'][route], history[route] = packed(route, base, table)
            for prefix in ('','light_'):
                file = base/'logs'/(prefix+route)/'execution.json'
                record = meta(file)
                assert record['exit_code'] == 0 and record['stop_reason'] is None
                doc['execution'][prefix+route] = dict(hash=digest(file), seconds=record['elapsed_s'])
    html = TEMPLATE.read_text().replace('__DATA__',json.dumps(history,allow_nan=False))
    with (base/'index.html').open('x') as f:
        f.write(html)
    doc['local'] = {n:digest(base/n) for n in ('metrics.csv','index.html')}
    save(base/'receipt.json', doc)
    print('PASS',sum(map(len, history.values())),'frames, 2 diagnostic clips, 4 CPU tasks')


if __name__ == '__main__':
    main(Path(sys.argv[1]))
