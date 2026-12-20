"""After freezing the model branch, score native range, scale and confidence."""
from common import BASE, ROOT, N, camera, verify, np, save, file_at
from synthetic import setup
from surface import native_depth
from collections import defaultdict,Counter

verify(BASE/'depth')
rig = camera()
_,idx,factor,_ = setup(rig)
stats = defaultdict(Counter)
for t in range(N):
    with np.load(file_at(BASE/'depth',t)) as f:
        r,q = native_depth(f['z'],f['confidence'],idx,factor)
    truth = np.load(BASE/f'distance/{t:03d}.npy')
    with np.load(file_at(ROOT/'runs/paired_study/source_truth',t)) as f:
        cls = f['category']
    # One native pixel per five in each dimension; never fit on truth.
    keep = (truth>.25)&(truth<=120)&(idx>=0)
    keep = keep[:,::5,::5]
    d,p,c,s = [a[:,::5,::5][keep] for a in (truth,r,cls,q)]
    full = p>0
    for name,mask in dict(all=d>0,road=c==1,truck=c==15,sedan=c==14,veg=c==9,near=d<5,
                          mid=(d>=5)&(d<20),far=d>=20,low=s<.5,medium=(s>=.5)&(s<.8),high=s>=.8).items():
        ratio = (p/d)[mask&full]
        stats[name].update(n=int(mask.sum()),valid=len(ratio),rel=float(abs(1-ratio).sum()),
                           scale=float(ratio.sum()),under10=int((abs(1-ratio)<.1).sum()))
save(BASE/'review/depth.json',dict(stats=stats,stride=5))
for k,v in stats.items():
    print(k,v['n'],v['valid'],*[round(v[m]/max(1,v['valid']),4) for m in ('rel','scale','under10')])
