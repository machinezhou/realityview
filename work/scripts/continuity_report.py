"""Score raw validation windows, with matched cuts and one vote per route."""
from pathlib import Path
import hashlib
import json
import shutil
import numpy as np
from PIL import Image

R = Path('runs/continuity')
B = Path('runs/continuity_mirror')
O = Path('reports/g3_selection/continuity')
O.mkdir(exist_ok=True)
old = Path('runs/selection')
cuts = [13,27,41,55]
new = [20,41]
common = sorted(set(range(63))-set(cuts+new))

def read(p):
    return json.loads(Path(p).read_text())

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def save(name,x):
    (O/name).write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')

def mae(x):
    return float(np.abs(x).mean())

def avg(xs):
    xs = [x for x in xs if x is not None]
    return float(np.mean(xs)) if xs else None

def half(x):
    return x.reshape(64,128,2,192,2,3).mean((2,4))

def sequence(w):
    if w.shape[1]==14:
        return np.concatenate([*w[:4],w[4,-8:]])
    return np.concatenate([w[0,:21],w[1,:21],w[2]])

def score(w,gt,ids,q):
    x = sequence(w)
    p,g = half(x),half(gt)
    err = p-g
    d = np.abs(np.diff(x-gt,axis=0)).mean((1,2,3))
    boundary = new if w.shape[1]==22 else cuts
    out = dict(mae=mae(x-gt),ego=mae(err[ids==q['hero']]),
               other=mae(err[(ids!=0)&(ids!=q['hero'])]),temporal=avg(d),
               inside=avg(np.delete(d,boundary)),common=avg(d[common]),
               cut=avg(d[boundary]),removed=avg(d[[13,27,55]]),added=float(d[20]),
               retained=float(d[41]),worst=float(max(d)),motion=mae(np.diff(x,axis=0)),
               gt_motion=mae(np.diff(gt,axis=0)))
    dx = np.abs(np.diff(x,axis=0)).mean((1,2,3))
    dg = np.abs(np.diff(gt,axis=0)).mean((1,2,3))
    out.update(common_motion=avg(dx[common]),common_gt=avg(dg[common]),
               cut_motion=avg(dx[boundary]),cut_gt=avg(dg[boundary]),
               motion_gap=mae(dx[common]-dg[common]))
    tracks = {}
    events = set(map(tuple,q['events']))
    groups = {k:[] for k in ('edge','jitter','event','vacated','interior_vehicle','small','large')}
    for i,v in q['traffic']:
        mask = ids[i]==v
        e = mae(err[i][mask])
        groups['small' if mask.sum()<100 else 'large'].append(e)
        if (i,v) in events:
            groups['event'].append(e)
        if i in common and i-1 in common:
            groups['interior_vehicle'].append(e)
        color = err[i][mask].mean(0)
        if (i-1,v) in tracks:
            groups['jitter'].append(mae(color-tracks[i-1,v]))
        tracks[i,v] = color
        edge = mask[:,1:]!=mask[:,:-1]
        if edge.any():
            groups['edge'].append(abs(mae(np.diff(p[i],axis=1)[edge])-mae(np.diff(g[i],axis=1)[edge])))
        if i and (ids[i-1]==v).sum()>=24:
            zone = (ids[i-1]==v)&(ids[i]==0)
            if zone.sum()>=24 and mae(g[i-1][zone]-g[i][zone])>.12:
                groups['vacated'].append(mae(err[i][zone])-mae(p[i][zone]-g[i-1][zone]))
    out.update({k:avg(v) for k,v in groups.items()})
    return out

def diagnostic(w,b,gt):
    a = b['short']
    shift = b['shift']
    pairs = []
    for i,start,y in zip(cuts,[7,21,35,50],[*shift,a[4]],strict=True):
        j = i-start
        pairs.append(mae(y[j+1]-y[j]-(gt[i+1]-gt[i])))
    return dict(original_overlap=mae(w[3,8:]-w[4,:6]),absolute_overlap=mae(a[3,8:]-a[4,:6]),
                matched=avg(pairs),natural=mae(a[0,7:]-shift[0,:7]),
                position=mae(b['position'][:7]-b['position'][7:]),
                context=mae(shift[0,:7]-b['context'][:7]),
                peripheral_noise=mae(b['context'][:7]-b['position'][:7]))

def strip(n,frames,images):
    tiles = np.vstack([np.hstack([x[i] for i in frames]) for x in images])
    Image.fromarray((tiles*255).round().astype('uint8')).save(O/f'{n}.jpg',quality=94)

meta = read(R/'result.json')
assert meta['status']=='PASS' and meta['reference']==read(old/'result.json')
mirror = read(B/'result.json')
assert mirror['status']=='PASS' and mirror['reference']==meta['reference']
assert mirror['noise_sha256']==meta['noise_sha256']
names = meta['reference']['names']
routes = read('reports/g3_scale/freeze.json')['routes']
previous = read('reports/g3_selection/scenes.json')
rows,diagnostics = {},{}
for n in names:
    assert routes[n]['split']=='val'
    path = Path('data/carla/g3_scale')/n
    assert sha(path/'qc.json')==routes[n]['qc_sha'] and sha(path/'instances.npz')==routes[n]['labels_sha']
    q = read(path/'qc.json')
    ids = np.load(path/'instances.npz')['ids'][:,6]
    gt = np.stack([np.array(Image.open(p)) for p in sorted((path/'follow').glob('*.png'))]).astype('f')/255
    rows[n] = {}
    for step in ('7200','2700','0'):
        w = np.load(old/f'{step}_{n}.npz')['windows'].astype('f')/255
        with np.load(R/f'{step}_{n}.npz') as data:
            b = {k:data[k].astype('f')/255 for k in data.files}
        z = np.load(B/f'{step}_{n}.npz')['mirror'].astype('f')/255
        assert np.array_equal(z[[0,2]],w[[0,2]])
        for arm,y in [('original',w),('absolute',b['short']),('long',b['long']),('mirror',z)]:
            out = score(y,gt,ids,q)
            rows[n][step+'_'+arm] = out
            if arm=='original':
                for k in set(out)&set(previous[n][step]):
                    assert out[k]==previous[n][step][k] or abs(out[k]-previous[n][step][k])<1e-6
        if step=='7200':
            diagnostics[n] = diagnostic(w,b,gt)
            frames = {'001':[22,23,24,25],'024':[5,6,7,8],'026':[20,21,41,42]}.get(n[-3:])
            if frames:
                strip(n,frames,[gt,sequence(w),sequence(b['short']),sequence(b['long']),sequence(z)])

def means(records):
    return {k:avg([r[k] for r in records]) for k in records[0]}

groups = {}
for tag in ('all','turn','other'):
    subset = [n for n in names if tag=='all' or ('turn' in routes[n]['tags'])==(tag=='turn')]
    groups[tag] = {a:means([rows[n][a] for n in subset]) for a in rows[names[0]]}
m = groups['all']
rng = np.random.default_rng(1234)
indices = rng.integers(0,len(names),(10000,len(names)))
comparisons = {}
for arm in m:
    base = arm.split('_')[0]+'_original'
    results = {}
    for ref in dict.fromkeys([base,'0_original',arm.split('_')[0]+'_absolute']):
        diff = np.array([rows[n][arm]['temporal']-rows[n][ref]['temporal'] for n in names])
        results[ref] = dict(wins=int(sum(diff<0)),delta=avg(diff),
                            ci=np.quantile(diff[indices].mean(1),[.025,.975]).tolist())
    results['gate'] = (m[arm]['temporal']<=m['0_original']['temporal']
        and all(m[arm][k]<=1.05*m[base][k] for k in ('common','edge','jitter'))
        and (arm==base or results[base]['wins']>=15 and results[base]['delta']<0))
    results['protected'] = (results['gate'] and m[arm]['common_motion']>=.95*m[base]['common_motion']
                            and m[arm]['other']<=1.05*m[base]['other'])
    comparisons[arm] = results
save('summary.json',dict(groups=groups,comparisons=comparisons,diagnostics=means(list(diagnostics.values()))))
save('routes.json',dict(rows=rows,diagnostics=diagnostics))
shutil.copy(R/'result.json',O/'result.json')
shutil.copy('runs/continuity_monitor/execution.json',O/'execution.json')
shutil.copy(B/'result.json',O/'mirror_result.json')
shutil.copy('runs/continuity_mirror_monitor/execution.json',O/'mirror_execution.json')
save('hashes.json',{str(p):sha(p) for p in [*Path('work/scripts').glob('continuity_*.py'),
    *sorted(B.glob('*.npz')),*sorted(R.glob('*.npz')),*sorted(old.glob('*.npz'))]})
