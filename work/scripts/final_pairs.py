"""Matched switch analysis and protocol-blind vehicle review on validation only."""
from pathlib import Path
import json
import secrets
import shutil
import numpy as np
from PIL import Image, ImageDraw
from continuity_metrics import avg, common, cuts, mae, read, score, sequence, sha

R = Path('runs/final_pairs')
O = Path('reports/g3_selection/paired')
O.mkdir(exist_ok=True)
meta = read(R/'result.json')
assert meta['status']=='PASS' and meta['seeds']==[1234,2345,3456]
routes = read('reports/g3_scale/freeze.json')['routes']
prior = read('reports/g3_selection/continuity/summary.json')['groups']['all']
reference = prior['0_original']['temporal']
assert len(set(meta['names']))==20 and all(routes[n]['split']=='val' for n in meta['names'])
orders = meta['orders']
paths = dict(raw='FFFFF', mirror='FRFRF', inverse='RFRFR', forward='FFFFF', reverse='RRRRR')
pairs = ('FF','FR','RF','RR')

def save(p,x):
    p.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')

def means(rows):
    return {k:avg([r[k] for r in rows]) for k in rows[0]}

def load(seed,n):
    with np.load(R/f'{seed}_{n}.npz') as archive:
        w = {k:archive[k] for k in archive.files}
    if seed==1234:
        x = np.load(f'runs/selection/7200_{n}.npz')['windows']
        y = np.load(f'runs/continuity_mirror/7200_{n}.npz')['mirror']
        w.update({f'F{j}':x[j] for j in range(4)})
        w.update(raw4=x[4],R1=y[1],R3=y[3],F4=y[4])
    assert w.keys()==orders.keys()
    return {k:v.astype('f')/255 for k,v in w.items()}

def arm(w,key):
    return np.stack([w['raw4' if j==4 and key=='raw' else sign+str(j)]
                     for j,sign in enumerate(paths[key])])

def switches(w,gt):
    # Pair names refer to the local left/right order, not the full 5-window path.
    d = {}
    for pair in pairs:
        values = []
        for j,i in enumerate(cuts):
            left,right = pair[0]+str(j), pair[1]+str(j+1)
            t = i+1-[14,28,42,50][j]
            assert t==(6 if j==3 else 0)
            assert (orders[left][13]==orders[right][t])==(pair in ('FR','RF'))
            values.append(mae(w[right][t]-w[left][13]-(gt[i+1]-gt[i])))
        d[pair] = values
    return d

def assess(w,gt,q,ids):
    scores = {}
    for key in [*paths,'static']:
        windows = arm(w,key) if key!='static' else np.broadcast_to(w['F0'][0],(5,*w['F0'].shape))
        r = score(windows,gt,ids,q)
        dx = np.abs(np.diff(sequence(windows),axis=0)).mean((1,2,3))
        dg = np.abs(np.diff(gt,axis=0)).mean((1,2,3))
        r.update(bias=avg(dx[common]-dg[common]),full_gap=mae(dx-dg),cut_gap=mae(dx[cuts]-dg[cuts]))
        scores[key] = r
    d = switches(w,gt)
    for key in ('mirror','inverse','forward','reverse'):
        path = paths[key]
        assert abs(scores[key]['cut']-avg([d[path[j:j+2]][j] for j in range(4)]))<1e-6
    for metric in ('inside','common_motion','common','motion_gap','mae'):
        assert abs(sum(scores[k][metric] for k in ('mirror','inverse'))-
                   sum(scores[k][metric] for k in ('forward','reverse')))<1e-6
    return scores,d

def gate(m,key,ds):
    base,r = m['raw'],m[key]
    tests = dict(reference=r['temporal']<=reference,improves=avg(ds)<0,wins=int(sum(ds<0))>=15,
                 motion=r['common_motion']>=.95*base['common_motion'])
    tests.update({k:r[k]<=1.05*base[k] for k in ('common','edge','jitter','other')})
    return dict(wins=int(sum(ds<0)),motion_ratio=r['common_motion']/base['common_motion'],
                failed=[k for k,v in tests.items() if not v])

def blind(n,gt,w,q,ids,seed,items):
    # Pick by GT area only, in the windows where predictions differ.
    options = [(int((ids[i]==v).sum()),i,v) for i,v in q['traffic'] if 14<=i<28 or 42<=i<63]
    if not options:
        return
    area,i,v = max(options)
    y,x = np.where(ids[i]==v)
    left = int(np.clip(x.min()+x.max()-88,0,384-176))
    top = int(np.clip(y.min()+y.max()-64,0,256-128))
    order = ['raw','mirror']
    if keyfile.exists():
        order = next(a['order'] for a in read(keyfile) if a['scene']==n)
    else:
        secrets.SystemRandom().shuffle(order)
    item = dict(scene=n,seed=seed,frame=i,vehicle=v,area=area,turn=q['yaw']>=30,
                event=[i,v] in q['events'],order=order)
    canvas = Image.new('RGB',(528,384))
    for row,video in enumerate([gt]+[sequence(arm(w,k)) for k in order]):
        for col,t in enumerate((i-1,i,i+1)):
            tile = Image.fromarray(np.rint(video[t]*255).astype('uint8'))
            if row==0 and col==1:
                ImageDraw.Draw(tile).rectangle((2*x.min()-2,2*y.min()-2,2*x.max()+3,2*y.max()+3),outline='red')
            canvas.paste(tile.crop((left,top,left+176,top+128)),(176*col,128*row))
    items.append((item,canvas))

rows,local,items = {},{},[]
keyfile = R/'blind_key.json'
if not keyfile.exists() and (O/'ratings.json').exists():
    # Published ratings must never be matched to a fresh randomization.
    save(keyfile,[{k:v for k,v in a.items() if k not in ('raw','mirror')}
                  for a in read(O/'blind.json')['cases']])
if keyfile.exists() and (O/'hashes.json').exists():
    assert sha(keyfile)==read(O/'hashes.json')[str(keyfile)]
for n in meta['names']:
    path = Path('data/carla/g3_scale')/n
    assert sha(path/'qc.json')==routes[n]['qc_sha'] and sha(path/'instances.npz')==routes[n]['labels_sha']
    q = read(path/'qc.json')
    ids = np.load(path/'instances.npz')['ids'][:,6]
    gt = np.stack([np.array(Image.open(p)) for p in sorted((path/'follow').glob('*.png'))]).astype('f')/255
    rows[n],local[n] = {},{}
    eligible = any(14<=i<28 or 42<=i<63 for i,v in q['traffic'])
    for seed in meta['seeds']:
        w = load(seed,n)
        rows[n][seed],local[n][seed] = assess(w,gt,q,ids)
        if eligible and seed==meta['seeds'][len(items)%3]:
            blind(n,gt,w,q,ids,seed,items)
            eligible = False
if keyfile.exists():
    locked = read(keyfile)
    items.sort(key=lambda pair:locked.index(pair[0]))
    assert [a for a,_ in items]==locked
else:
    secrets.SystemRandom().shuffle(items)
    save(keyfile,[r for r,img in items])
for j,(_,img) in enumerate(items):
    img.save(O/f'case{j+1:02}.jpg',quality=94)

save(O/'routes.json',dict(scores=rows,switches=local))
summary = {}
rng = np.random.default_rng(1234)
samples = rng.integers(0,20,(10000,20))
for seed in meta['seeds']:
    m = {k:means([r[seed][k] for r in rows.values()]) for k in [*paths,'static']}
    if seed==1234:
        for k,prior_key in [('raw','7200_original'),('mirror','7200_mirror')]:
            for metric,v in prior[prior_key].items():
                assert abs(m[k][metric]-v)<1e-6
    gates = {}
    for k in ('mirror','static'):
        ds = np.array([r[seed][k]['temporal']-r[seed]['raw']['temporal'] for r in rows.values()])
        gates[k] = gate(m,k,ds)
        gates[k]['ci'] = np.quantile(ds[samples].mean(1),[.025,.975]).tolist()
    assert gates['static']['failed'] and m['static']['motion']==0
    matrix = np.array([[r[seed][k] for k in pairs] for r in local.values()])
    diff = (matrix[:,1]+matrix[:,2]-matrix[:,0]-matrix[:,3])/2
    summary[seed] = dict(metrics=m,gates=gates,local={k:avg(matrix[:,j]) for j,k in enumerate(pairs)},
                         by_cut=diff.mean(0).tolist(),delta=avg(diff),wins=int(sum(diff.mean(1)<0)),
                         ci=np.quantile(diff[samples].mean((1,2)),[.025,.975]).tolist())
save(O/'summary.json',dict(reference=reference,seeds=summary))
shutil.copy(R/'result.json',O/'result.json')
shutil.copy('runs/final_pairs_monitor/execution.json',O/'execution.json')
save(O/'hashes.json',{str(p):sha(p) for p in [*sorted(R.glob('*.np*')),keyfile,
     *sorted(O.glob('case*.jpg')),*sorted(Path('work/scripts').glob('continuity*.py')),Path(__file__)]})
print('Blind cases',len(read(keyfile)),sha(keyfile))
if (O/'ratings.json').exists():
    from collections import Counter
    results = []
    for item,marks in zip(read(keyfile),read(O/'ratings.json'),strict=True):
        results.append(dict(item,**dict(zip(item['order'],marks,strict=True))))
    save(O/'blind.json',dict(cases=results,counts={
        tag:{k:dict(Counter(a[k] for a in results if tag=='all' or a[tag])) for k in ('raw','mirror')}
        for tag in ('all','turn','event')}))
