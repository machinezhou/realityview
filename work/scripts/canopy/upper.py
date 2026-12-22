"""Upper-only source distances. Frozen P defines which old measurements existed."""
from common import *
from synthetic import setup
from night_refine import wide_table
from surface import native_depth
from roadview import samples
from pathlib import Path
from paired_common import FC
import hashlib

here=Path(__file__).parent
src=ROOT/'runs/input'
dest=Path(sys.argv[1])
rig=camera()
v=samples(rig)[0]
_,index,factor,_=setup(rig)
unit,valid=rays()
wid,wfac=wide_table(rig,v,valid)
up=(wid>=0)&((wid//(504*294))%2==0)&(v[...,2]>0)
region=(index<0)&up
assert not (ROOT/'reports').exists()
isolate()
record=meta(src/'a/native5/frozen.json')
assert record['streams']==digest(CAM/'streams.json')
for k in ('joint','wide','upper'):
    spec=verify(src/k)
    if k=='upper':
        assert spec['base']==record['sources']['joint'] and spec['arm']=='upper' and spec['lookahead']==0
    else:
        assert digest(src/k/'frozen.json')==record['sources'][k]
ref=meta(src/'a/road.json')
assert ref['source_range']==[digest(src/f'a/distance/{t:03d}.npy') for t in range(N)]
codes=[here/k for k in ('upper.py','protocol.json','visual.sh')]
save(dest/'input.json',dict(code={p.name:digest(p) for p in codes},space=version(),
    raw={k:digest(src/k/'frozen.json') for k in ('joint','wide','upper')},camera=record['streams'],
    baseline=digest(src/'a/road.json'),seed=0,future=0,weights=spec['weights'],pi3x=spec['pi3x']))
keys=['raw','local','pair']
for k in keys:
    (dest/k).mkdir()

# 12 horizontal bearing sectors. Adjacent sectors contribute with a triangular
# kernel. Non-overlapping terrain is never used as a calibration reference.
theta=np.arctan2(unit[...,0],unit[...,2])
node=np.clip((theta/(np.pi/2)+1)*6,0,12)
low=np.minimum(node.astype('i'),11)
frac=node-low
def correct(main,score,d,q,j,active):
    good=up[j]&(score>.2)&(q>.2)&(main>0)&(d>0)&(abs(main-d)<.25*main)
    x=node[good]
    y=main[good]/d[good]
    coefs=np.ones(13,'f')
    for i in range(13):
        b=y[abs(x-i)<1.5]
        if len(b)<100:
            continue
        m=np.median(b)
        mad=np.median(abs(b-m))
        a=min(1.,len(b)/800)*max(0.,1.-mad/.10)
        coefs[i]=1.+a*np.clip(m-1.,-.15,.15)
    f=low[active]
    w=frac[active]
    return coefs[f]*(1-w)+coefs[f+1]*w,coefs.tolist(),len(x)

def extract(k,t):
    with np.load(file_at(src/k,t)) as obj:
        return obj['z'],obj['confidence']

def propose(t):
    path=src/f'a/distance/{t:03d}.npy'
    p=np.load(path,mmap_mode='r')
    main,mc=native_depth(*extract('joint',t),index,factor)
    raw,q=native_depth(*extract('wide',t),wid,wfac)
    z,c=extract('upper',t)
    duo,confidence=native_depth(z,c,np.where(up,(wid//(2*504*294))*504*294+wid%(504*294),-1),wfac)
    row=dict(t=t,lenses=[],arms={})
    old=p[region]
    rawout=old.copy()
    local=old.copy()
    pair=old.copy()
    pos=0
    for j in range(4):
        active=region[j]&(p[j]>0)
        assert (q[j][active]>.14).all()
        # Reconstruct the old per-camera scale on exactly the old support.
        support=(mc[j]>.2)&(q[j]>.2)&(main[j]>0)&(raw[j]>0)&(abs(main[j]-raw[j])<.25*main[j])
        scale=np.clip(np.median(main[j][support]/raw[j][support]),.80,1.20) if support.sum()>200 else 1.
        raw0=raw[j][active]
        np.testing.assert_array_equal(raw0*scale,p[j][active])
        a,coefs,n=correct(main[j],mc[j],raw[j],q[j],j,active)
        fixed=(raw0*a).astype('f')
        alt=duo[j][active]
        score=confidence[j][active]
        agree=(score>.14)&(alt>.25)&(alt<=120)&(abs(fixed-alt)<=.18*np.minimum(fixed,alt))
        weight=np.where(agree,score/(score+q[j][active]),0.)
        combined=fixed+(alt-fixed)*weight
        sel=np.flatnonzero(p[j][region[j]]>0)+pos
        pos+=int(region[j].sum())
        for y,out in zip((raw0,fixed,combined),(rawout,local,pair)):
            ok=(y>.25)&(y<=120)
            out[sel[ok]]=y[ok]
        row['lenses'].append(dict(old=float(scale),n=int(support.sum()),up_n=n,coeff=coefs,used=len(sel),pair=int(agree.sum())))
    assert pos==len(old)
    for k,y in zip(keys,(rawout,local,pair)):
        assert np.array_equal(y>0,old>0) and np.isfinite(y).all()
        f=file_at(dest/k,t)
        np.savez_compressed(f,d=y)
        row['arms'][k]=dict(sha=digest(f),changed=int((y!=old).sum()))
    return row

np.save(dest/'mask.npy',region)
save(dest/'manifest.json',dict(input=digest(dest/'input.json'),mask=digest(dest/'mask.npy'),frames=[propose(t) for t in range(N)]))
print('PASS upper proposals',digest(dest/'manifest.json'))
