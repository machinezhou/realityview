"""Recompute matched metrics, camera visibility strata and randomized blind plates."""
import json,secrets,shutil
from collections import Counter
from PIL import Image,ImageDraw
from scipy.ndimage import distance_transform_edt
from diag_common import O,R,config,seeds,names,meta,sources,masks,source,windows,Path,np
from vehicle_metrics import moving,metrics
from continuity_metrics import avg,mae,half,sequence,sha,read

def save(p,x):
    p.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')

def unblind():
    lock=read(O/'hashes.json')
    key=R/'blind_key.json'
    assert sha(key)==lock[str(key)]
    records=[]
    for i,(a,labels) in enumerate(zip(read(key),read(O/'ratings.json'),strict=True),1):
        p=O/f'case{i:02}.jpg'
        assert sha(p)==lock[str(p)] and set(labels)<=set('MSPUK')
        records.append(dict(a,**dict(zip(a['order'],labels,strict=True))))
    save(O/'blind.json',dict(cases=records,counts={
        tag:{k:dict(Counter(a[k] for a in records if tag=='all' or a[tag])) for k in masks}
        for tag in ('all','turn','hidden','left','right','rear')}))

def visibility(ids,q):
    result=[]
    for i,v in q['events']:
        sizes=(ids[i,:6]==v).sum((1,2))
        assert sizes[0]==0 and sizes.max()>=24
        left=bool(max(sizes[4:])>=24)
        right=bool(max(sizes[1:3])>=24)
        rear=bool(sizes[3]>=24)
        start=min(i//14*14,50)
        hidden=not (ids[start:start+14,0]==v).any()
        result.append(dict(frame=i,vehicle=v,area=int((ids[i,6]==v).sum()),hidden=hidden,
                           left=left,right=right,rear=rear,turn=q['yaw']>=30,
                           left_only=left and not (right or rear),right_only=right and not (left or rear),
                           rear_only=rear and not (left or right)))
    return result

def edge_distance(x):
    # Distance to a local RGB contrast, in half-resolution pixels.
    edge=np.zeros(x.shape[:2],bool)
    edge[:,:-1]|=np.abs(np.diff(x,axis=1)).mean(2)>=.08
    edge[:-1]|=np.abs(np.diff(x,axis=0)).mean(2)>=.08
    return np.minimum(distance_transform_edt(~edge),8) if edge.any() else np.full(edge.shape,8.)

def details(x,gt,ids,events,full):
    distances={}
    scores=[]
    for a in events:
        i,v=a['frame'],a['vehicle']
        m=ids[i,6]==v
        boundary=np.zeros_like(m)
        boundary[:,:-1]|=m[:,1:]!=m[:,:-1]
        boundary[:-1]|=m[1:]!=m[:-1]
        if i not in distances:
            distances[i]=edge_distance(x[i])
        scores.append(dict(region=mae(x[i][m]-gt[i][m]),response=mae(x[i][m]-full[i][m]),
                           distance=avg(distances[i][boundary])))
    return scores

def plate(n,seed,item,gt,images):
    i,v=item['frame'],item['vehicle']
    y,x=np.where(ids[i,6]==v)
    l=int(np.clip(x.min()+x.max()-80,0,224))
    t=int(np.clip(y.min()+y.max()-56,0,144))
    order=masks.copy()
    secrets.SystemRandom().shuffle(order)
    canvas=Image.new('RGB',(480,672))
    for row,video in enumerate([gt]+[images[k] for k in order]):
        for col,j in enumerate((i-1,i,i+1)):
            tile=Image.fromarray(np.rint(video[j]*255).astype('uint8'))
            if row==0 and col==1:
                ImageDraw.Draw(tile).rectangle((2*x.min()-2,2*y.min()-2,2*x.max()+3,2*y.max()+3),outline='red')
            canvas.paste(tile.crop((l,t,l+160,t+112)),(160*col,112*row))
    return dict(item,scene=n,seed=seed,order=order),canvas

def paired(seq):
    v=np.array(seq)
    if not len(v):return None
    indices=np.random.default_rng(1234).integers(0,len(v),(10000,len(v)))
    return dict(n=len(v),delta=avg(v),lower=int(sum(v<0)),
                ci=np.quantile(v[indices].mean(1),[.025,.975]).tolist())

def summary(selected):
    means={a:{k:avg([rows[n][s][a][k] for n in names for s in selected]) for k in keys} for a in sources}
    diffs={}
    comparisons=[('A13','full'),('B13','full'),('A18','A13'),('B18','B13'),('B13','A13'),
                 ('A18','full'),('B18','full')]+[(k,'full') for k in masks[1:]]
    for a,b in comparisons:
        diffs[a+'-'+b]={k:paired([avg([rows[n][s][a][k]-rows[n][s][b][k] for s in selected])
            for n in names if rows[n][selected[0]][a][k] is not None]) for k in keys}
    strata={}
    for tag in ('all','left','right','rear','hidden','left_only','right_only','rear_only','turn','visible_front_elsewhere'):
        which={n:[j for j,e in enumerate(events[n]) if tag=='all' or
                  (not e['hidden'] if tag=='visible_front_elsewhere' else e[tag])] for n in names}
        ns=[n for n in names if which[n]]
        group=dict(routes=len(ns),instances=sum(map(len,which.values())),metrics={})
        for k in ('region','response','distance'):
            scores={a:[avg([local[n][s][a][j][k] for j in which[n] for s in selected]) for n in ns] for a in masks}
            group['metrics'][k]={a:dict(mean=avg(vals),vs_full=paired(np.subtract(vals,scores['full'])))
                                  for a,vals in scores.items()}
        strata[tag]=group
    return dict(means=means,paired=diffs,events=strata)

if (O/'ratings.json').exists():
    unblind()
    raise SystemExit(0)
O.mkdir(exist_ok=True)
R.mkdir(exist_ok=False)
previous=read('reports/g3_five/routes.json')['scores']
routes=read('reports/g3_scale/freeze.json')['routes']
assert set(names)==set(previous)
hashes={}
for job in config['jobs']:
    src=Path('runs')/('diag_'+job)
    record=read(src/'result.json')
    assert record['status']=='PASS' and record['names']==names and record['seeds']==seeds
    assert record['baseline']==sha('runs/temporal_ab/A_9000.pt')
    shutil.copy(src/'result.json',O/f'{job}.json')
    shutil.copy(Path(str(src)+'_monitor')/'execution.json',O/f'{job}_execution.json')
rows,events,local,items={},{},{},[]
for index,n in enumerate(names):
    path=Path('data/carla/g3_scale')/n
    assert routes[n]['split']=='val' and sha(path/'qc.json')==routes[n]['qc_sha']
    assert sha(path/'instances.npz')==routes[n]['labels_sha']
    q=read(path/'qc.json')
    ids=np.load(path/'instances.npz')['ids']
    gt=np.stack([np.array(Image.open(p)) for p in sorted((path/'follow').glob('*.png'))]).astype('f')/255
    pairs=moving(q,ids[:,6])
    events[n]=visibility(ids,q)
    valid=[e for e in events[n] if 0<e['frame']<63]
    assert valid
    chosen=max(valid,key=lambda e:(e['right'],e['area']))
    rows[n],local[n]={},{}
    g=half(gt)
    for s in seeds:
        scores,detail,images={},{},{}
        for k in sources:
            p=source(k,n,s)
            hashes[str(p)]=sha(p)
            w=windows(k,n,s).astype('f')/255
            r=metrics(w,gt,ids[:,6],q,pairs)
            if k in ('full','A18','B18'):
                prior=previous[n][str(s)]['start' if k=='full' else k[0]]
                for key,v in prior.items():
                    assert v==r[key] or abs(v-r[key])<1e-6
            x=sequence(w)
            if k=='full':
                full=x
                f=half(full)
            r['change_from_full']=mae(x-full)
            if k in masks:
                detail[k]=details(half(x),g,ids,events[n],f)
                if s==seeds[index%3]:images[k]=x
            scores[k]=r
        rows[n][s]=scores
        local[n][s]=detail
        if images:items.append(plate(n,s,chosen,gt,images))
secrets.SystemRandom().shuffle(items)
for i,(_,image) in enumerate(items,1):
    image.save(O/f'case{i:02}.jpg',quality=94)
save(R/'blind_key.json',[a for a,_ in items])
keys=list(rows[names[0]][1234]['full'])
save(O/'routes.json',rows)
save(O/'events.json',dict(labels=events,scores=local))
save(O/'summary.json',{k:summary(seeds if k=='pooled' else [k]) for k in [*seeds,'pooled']})
files=[*sorted(O.glob('case*.jpg')),R/'blind_key.json',Path('work/configs/g3_diagnostic.json'),
       *sorted(Path('work/scripts').glob('diag_*.py')),*[Path('work/scripts')/(s+'.py') for s in
       ('continuity_replay','g3_controlled_v2','g3_six_adapter','vehicle_metrics','continuity_metrics')]]
hashes.update({str(p):sha(p) for p in files})
save(O/'hashes.json',hashes)
print('Blind cases',len(items),sha(R/'blind_key.json'))
