"""Paired, route-weighted stage-one RGB evaluation. Labels never enter inference."""
import argparse
import json
import secrets
import shutil
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image,ImageDraw
from continuity_metrics import avg, cuts, half, mae, read, score, sequence, sha

parser = argparse.ArgumentParser()
parser.add_argument('--five',action='store_true')
five = parser.parse_args().five
T = Path('runs/temporal_ab')
R = Path('runs/temporal_replay')
O = Path('reports/g3_selection/temporal')
if five:
    R = Path('runs/five_replay')
    O = Path('reports/g3_five')
O.mkdir(exist_ok=True)
meta = read(R/'result.json')
training = read(T/'result.json')
assert meta['status']==training['status']=='PASS'
if five:
    assert meta['adapters']=={a:read(f'runs/five_{a}/result.json')['adapters']['18000'] for a in ('A','B')}
else:
    assert meta['adapters']=={a:r['hash'] for a,r in training['arms'].items()}
previous = read('reports/g3_selection/paired/routes.json')['scores']
if five:
    previous = {n:{s:{'raw':d['A']} for s,d in v.items()}
                for n,v in read('reports/g3_selection/temporal/routes.json')['scores'].items()}
routes = read('reports/g3_scale/freeze.json')['routes']
reference = read('reports/g3_selection/paired/summary.json')['reference']
assert len(meta['names'])==20 and set(meta['names'])==set(previous)
assert meta['seeds']==[1234,2345,3456] and meta['starts']==[0,14,28,42,50]
hashes = read('reports/g3_selection/paired/hashes.json')
hashes.update(read('reports/g3_selection/continuity/hashes.json'))
if five:
    hashes.update(read('reports/g3_selection/temporal/hashes.json'))
keyfile = R/'key.json'
arms = ['start','A','B']

def save(p,x):
    p.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')

def means(records):
    return {k:avg([r[k] for r in records]) for k in records[0]}

def load_start(n,seed):
    if five:
        p = f'runs/temporal_replay/A_{seed}_{n}.npz'
        assert sha(p)==hashes[p]
        return np.load(p)['windows']
    if seed==1234:
        p = f'runs/selection/7200_{n}.npz'
        assert sha(p)==hashes[p]
        return np.load(p)['windows'][:5]
    p = f'runs/final_pairs/{seed}_{n}.npz'
    assert sha(p)==hashes[p]
    with np.load(p) as x:
        return np.stack([x[k] for k in ('F0','F1','F2','F3','raw4')])

def moving(q,ids):
    # One pixel at label resolution equals two RGB pixels. Only same-ID,
    # within-window transitions with both masks in the accepted traffic list.
    tracks = {}
    for i,v in q['traffic']:
        mask = ids[i]==v
        tracks[i,v] = np.argwhere(mask).mean(0)
    return [(i,v) for (i,v),center in tracks.items() if (i-1,v) in tracks
            and i-1 not in cuts and np.linalg.norm(center-tracks[i-1,v])>=1.]

def metrics(w,gt,ids,q,pairs):
    r = score(w,gt,ids,q)
    x = sequence(w)
    err = x-gt
    for t in cuts:
        r[f'cut{t}'] = mae(err[t+1]-err[t])
    p,g = half(x),half(gt)
    if five:
        residual = p-g
        colors = np.array([e[mask==q['hero']].mean(0) for e,mask in zip(residual,ids)])
        r['ego_jitter'] = mae(np.diff(colors,axis=0))
        r['ego_cut'] = mae(np.diff(colors,axis=0)[cuts])
        yaw = np.abs(np.gradient(np.unwrap(np.deg2rad(np.array(q['poses'])[:,2]))))*1800/np.pi
        r['turning_vehicle'] = avg([mae(residual[i][ids[i]==v]) for i,v in q['traffic'] if yaw[i]>=10])
    detail = []
    for i,v in pairs:
        mask = ids[i]==v
        both = mask|(ids[i-1]==v)
        dp = p[i][both]-p[i-1][both]
        dg = g[i][both]-g[i-1][both]
        detail.append([mae(p[i][mask]-g[i][mask]),mae(dp-dg),mae(dp),mae(dg),abs(mae(dp)-mae(dg))])
    for j,k in enumerate(('dynamic','dynamic_delta','dynamic_motion','dynamic_gt','dynamic_gap')):
        r[k] = avg([a[j] for a in detail])
    return r

def plate(n,seed,sample,ids,q,gt,windows):
    area,i,v = sample
    y,x = np.where(ids[i]==v)
    l = int(np.clip(x.min()+x.max()-88,0,208))
    t = int(np.clip(y.min()+y.max()-64,0,128))
    order = arms.copy()
    secrets.SystemRandom().shuffle(order)
    canvas = Image.new('RGB',(528,512))
    for row,video in enumerate([gt]+[sequence(windows[k]) for k in order]):
        for col,j in enumerate((i-1,i,i+1)):
            tile = Image.fromarray(np.rint(video[j]*255).astype('uint8'))
            if row==0 and col==1:
                ImageDraw.Draw(tile).rectangle((2*x.min()-2,2*y.min()-2,2*x.max()+3,2*y.max()+3),outline='red')
            canvas.paste(tile.crop((l,t,l+176,t+128)),(176*col,128*row))
    yaw = np.abs(np.gradient(np.unwrap(np.deg2rad(np.array(q['poses'])[:,2]))))*1800/np.pi
    return dict(scene=n,seed=seed,frame=i,vehicle=v,area=area,turning=bool(yaw[i]>=10),turn=q['yaw']>=30,
                event=[i,v] in q['events'],order=order),canvas

def unblind():
    lock = read(O/'hashes.json')
    assert sha(keyfile)==lock[str(keyfile)]
    records = []
    for i,(a,labels) in enumerate(zip(read(keyfile),read(O/'ratings.json'),strict=True),1):
        p = O/f'case{i:02}.jpg'
        assert sha(p)==lock[str(p)] and set(labels)<=set('MSPUK')
        records.append(dict(a,**dict(zip(a['order'],labels,strict=True))))
    save(O/'blind.json',dict(cases=records,counts={
        tag:{k:dict(Counter(a[k] for a in records if tag=='all' or a[tag])) for k in arms}
        for tag in (('all','turn','turning','event') if five else ('all','turn','event'))}))

if (O/'ratings.json').exists():
    unblind()
    raise SystemExit(0)

rows,items,counts = {},[],{}
assert not keyfile.exists()
for n in meta['names']:
    path = Path('data/carla/g3_scale')/n
    assert routes[n]['split']=='val' and sha(path/'qc.json')==routes[n]['qc_sha']
    assert sha(path/'instances.npz')==routes[n]['labels_sha']
    q = read(path/'qc.json')
    ids = np.load(path/'instances.npz')['ids'][:,6]
    gt = np.stack([np.array(Image.open(p)) for p in sorted((path/'follow').glob('*.png'))]).astype('f')/255
    pairs = moving(q,ids)
    counts[n] = len(pairs)
    options = [(int((ids[i]==v).sum()),i,v) for i,v in pairs if i<63 and i not in cuts]
    if five and q['yaw']>=30:
        speed = np.abs(np.gradient(np.unwrap(np.deg2rad(np.array(q['poses'])[:,2]))))*1800/np.pi
        options = [a for a in options if speed[a[1]]>=10] or options
    blind_seed = meta['seeds'][len(items)%3]
    rows[n] = {}
    for seed in meta['seeds']:
        w = {'start':load_start(n,seed)}
        for k in ('A','B'):
            w[k] = np.load(R/f'{k}_{seed}_{n}.npz')['windows']
        w = {k:x.astype('f')/255 for k,x in w.items()}
        w['static'] = np.broadcast_to(w['start'][0,0],w['start'].shape)
        scores = {k:metrics(x,gt,ids,q,pairs) for k,x in w.items()}
        for k,old in [('start','raw'),('static','static')]:
            if five and old=='static':
                assert scores[k]['motion']==0
                continue
            for metric,val in previous[n][str(seed)][old].items():
                if metric in scores[k]:
                    assert val==scores[k][metric] or abs(val-scores[k][metric])<1e-6
        rows[n][seed] = scores
        if options and seed==blind_seed:
            items.append(plate(n,seed,max(options),ids,q,gt,w))
secrets.SystemRandom().shuffle(items)
for i,(_,img) in enumerate(items,1):
    img.save(O/f'case{i:02}.jpg',quality=94)
save(keyfile,[r for r,_ in items])
save(O/'routes.json',dict(dynamic_counts=counts,scores=rows))

def compare(a,b,metric,names,seeds):
    ds = np.array([avg([rows[n][s][a][metric]-rows[n][s][b][metric] for s in seeds])
                   for n in names if rows[n][seeds[0]][a][metric] is not None])
    samples = np.random.default_rng(1234).integers(0,len(ds),(10000,len(ds)))
    return dict(delta=avg(ds),wins=int(sum(ds<0)),n=len(ds),
                ci=np.quantile(ds[samples].mean(1),[.025,.975]).tolist())

report = {}
for tag in [*meta['seeds'],'pooled']:
    seeds = meta['seeds'] if tag=='pooled' else [tag]
    groups = {}
    for subset in ('all','turn','other'):
        names = [n for n in rows if subset=='all' or ('turn' in routes[n]['tags'])==(subset=='turn')]
        groups[subset] = {k:means([rows[n][s][k] for n in names for s in seeds]) for k in arms+['static']}
    m = groups['all']
    base = m['start']
    gates = {}
    if tag!='pooled':
        for k in ('A','B','static'):
            r = m[k]
            wins = compare(k,'start','temporal',rows,seeds)['wins']
            checks = dict(reference=r['temporal']<=reference,improves=r['temporal']<base['temporal'],
                          wins=wins>=15,motion=r['common_motion']>=.95*base['common_motion'])
            checks.update({u:r[u]<=1.05*base[u] for u in ('common','edge','jitter','other')})
            gates[k] = dict(wins=wins,motion_ratio=r['common_motion']/base['common_motion'],
                            failed=[u for u,v in checks.items() if not v])
        assert gates['static']['failed'] and m['static']['motion']==0
    report[tag] = dict(groups=groups,gates=gates,
                       A_minus_start={u:compare('A','start',u,rows,seeds) for u in base},
                       B_minus_A={u:compare('B','A',u,rows,seeds) for u in base})
save(O/'summary.json',dict(reference=reference,results=report))
train_runs = [(Path('runs/five_'+key),key) for key in ('cache','A','B')] if five else [(T,'train')]
for folder,name in train_runs+[(R,'replay')]:
    shutil.copy(folder/'result.json',O/f'{name}.json')
    shutil.copy(Path(str(folder)+'_monitor')/'execution.json',O/f'{name}_execution.json')
files = [*sorted(R.glob('*.npz')),*sorted(T.glob('*.json')),*sorted(T.glob('*.pt')),keyfile,
         *sorted(O.glob('case*.jpg')),*sorted(Path('work/scripts').glob('temporal*.py')),
         *[Path('work/scripts')/p for p in ('continuity_replay.py','continuity_metrics.py',
            'g3_controlled_v2.py','g3_six_adapter.py','g3_gcd_common.py','g3_gcd_lora.py')],
         Path('upstream/gcd/gcd-model/sgm/modules/diffusionmodules/loss.py')]
if five:
    for folder,_ in train_runs:
        files.extend(sorted(folder.glob('*.json')))
        files.extend(sorted(folder.glob('*.pt')))
    files.extend(sorted(Path('work/scripts').glob('five*.py')))
    files.extend(Path('work/scripts')/p for p in ('collect_scale.py','scale_capture_helpers.py','run_g3_capture.py'))
    files.extend([Path('work/configs/g3_five.json'),O/'freeze.json'])
save(O/'hashes.json',{str(p):sha(p) for p in files})
print('Blind cases',len(items),'dynamic pairs',sum(counts.values()),sha(keyfile))
