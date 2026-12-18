"""Separate aligned RGB movement from total change on within-window vehicle transitions."""
from diag_common import O,config,names,seeds,masks,sources,windows,Path,np
from continuity_metrics import avg,half,read,sequence,sha
from vehicle_metrics import moving
from PIL import Image
import json

rows={}
for n in names:
    p=Path('data/carla/g3_scale')/n
    ids=np.load(p/'instances.npz')['ids'][:,6]
    q=read(p/'qc.json')
    pairs=moving(q,ids)
    hidden=set(map(tuple,q['events']))
    gt=half(np.stack([np.array(Image.open(i)) for i in sorted((p/'follow').glob('*.png'))]).astype('f')/255)
    def extract(x):
        result=[]
        for i,v in pairs:
            region=(ids[i]==v)|(ids[i-1]==v)
            result.append((x[i][region]-x[i-1][region]).astype('d').ravel())
        return result
    dg=extract(gt)
    rows[n]={}
    for tag in ('dynamic','event'):
        idx=[j for j,key in enumerate(pairs) if tag=='dynamic' or key in hidden]
        if not idx:continue
        g=np.concatenate([dg[j] for j in idx])
        signals={}
        for a in sources:
            scores=[]
            for seed in seeds:
                dx=extract(half(sequence(windows(a,n,seed)).astype('f')/255))
                x=np.concatenate([dx[j] for j in idx])
                scores.append(float((x*g).sum()/np.sqrt((x*x).sum()*(g*g).sum())))
            signals[a]=scores
        rows[n][tag]=dict(count=len(idx),cosine=signals)
report={}
for tag in ('dynamic','event'):
    subset=[d[tag] for d in rows.values() if tag in d]
    means={k:np.array([avg(d['cosine'][k]) for d in subset]) for k in sources}
    samples=np.random.default_rng(1234).integers(0,len(subset),(10000,len(subset)))
    report[tag]=dict(routes=len(subset),pairs=sum(d['count'] for d in subset),
        cosine={k:dict(mean=avg(v),vs_full=np.quantile((v-means['full'])[samples].mean(1),[.025,.975]).tolist())
                for k,v in means.items()})
(O/'motion.json').write_text(json.dumps(dict(summary=report,routes=rows,code=sha(__file__)),indent=2,allow_nan=False)+'\n')
print(report)
