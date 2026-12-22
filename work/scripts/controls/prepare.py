"""Build a controlled source branch and check exact reconstruction of the old branch first."""
import os
from common import *
from synthetic import setup
from night_refine import field,wide_table
from surface import native_depth

arm=os.environ['ARM']
isolate()
rig=camera()
root=ROOT/'runs/input'
meta0=meta(root/'native5/frozen.json')
assert meta0['variant']=='pair' and meta0['streams']==digest(CAM/'streams.json')
assert meta0['pose']==digest(root/'native5/pose.npy')
for label in ('depth','joint','wide'):
    assert meta0['sources'][label]==digest(root/label/'frozen.json')
    verify(root/label)
assert meta(root/'road.json')['source_range']==[digest(root/f'distance/{t:03d}.npy') for t in range(N)]
gpu={'repeat':['repeat'],'upper':['upper'],'long':['long'],'both':['long','upper'],
     'sensor':['sensor'],'longsensor':['longsensor'],'pose':[],'bothpose':['sensor'],
     'flat':[],'longflat':['long'],'gate':[],'nosky':[]}[arm]
for k in gpu:
    cfg=verify(root/k)
    assert cfg['arm']==k and cfg['base']==meta0['sources']['joint']
    assert cfg['lookahead']==0
_,idx,fac,_=setup(rig)
v,valid=rays()
vec=np.stack([v@m[:3,:3].T for m in rig['mounts']])
table=wide_table(rig,vec,valid)
wid=table[0]
sky=(idx<0)&(wid>=0)&((wid//(504*294))%2==0)&(vec[...,2]>0)
plane=(rig['mounts'][:,None,None,2,3]-rig['mid'][2,3]+6)/np.maximum(1.e-4,-vec[...,2])
dest=BASE/'study/native5'
dest.mkdir(parents=True)
poses=root/('known.npy' if arm in ('pose','bothpose') else 'native5/pose.npy')
np.save(dest/'pose.npy',np.load(poses).astype('f'))
def read(name,t):
    with np.load(file_at(root/name,t)) as z:
        return z['z'],z['confidence']


def assemble(j,solo,w,thr=.1):
    if thr==.1:
        d,q=native_depth(*j,idx,fac)
    else:
        conf=j[1].ravel()[idx].astype('f')
        z=j[0].ravel()[idx].astype('f')/np.maximum(fac,1.e-6)
        ok=(idx>=0)&(conf>thr)&(z>.25)&(z<=120)
        d,q=np.where(ok,z,0),np.where(ok,conf,0)
    d[d==0]=solo[d==0]
    more,score=native_depth(*w,*table)
    for c in range(4):
        support=(q[c]>.2)&(score[c]>.2)&(d[c]>0)&(more[c]>0)&(abs(d[c]-more[c])<.25*d[c])
        if support.sum()>200:
            more[c]*=np.clip(np.median(d[c][support]/more[c][support]),.80,1.20)
    add=(d==0)&(score>.14)&(more<120)&(more>.25)
    d[add]=more[add]
    return d


def constrain(d):
    valid=(d>0)&(abs(d-plane)<.15*plane)&(plane<20)
    match=np.stack([cv.boxFilter(v.astype('f'),-1,(11,11))>.91 for v in valid])&valid
    return np.where(match,plane,d).astype('f')

for p in ('distance','legacy','refine','scene','final','clean','lateral'):
    (BASE/p).mkdir()
changes=[]
for t in range(N):
    solo=native_depth(*read('depth',t),idx,fac)[0]
    main=read('joint',t)
    wide=read('wide',t)
    base=assemble(main,solo,wide)
    orig=np.load(root/f'distance/{t:03d}.npy')
    np.testing.assert_array_equal(constrain(base),orig)
    j=next((s for s in gpu if s in ('long','sensor','longsensor')),None)
    if j:
        main=read(j,t)
    d=assemble(main,solo,wide,0. if arm=='gate' else .1) if j or arm=='gate' else base
    if arm in ('upper','repeat','both'):
        sky_views=read('repeat' if arm=='repeat' else 'upper',t)
        new=tuple(x.copy() for x in wide)
        for raw,rep in zip(new,sky_views):
            raw[::2]=rep
        supplement=assemble(main,solo,new)
        d[sky]=supplement[sky]
    if arm=='nosky':
        d[sky]=0
    p=d if arm in ('flat','longflat') else constrain(d)
    assert np.isfinite(p).all() and p.dtype=='f' and p.min()>=0 and p.max()<=120
    delta=(orig!=p)
    if arm in ('upper','repeat','nosky'):
        assert not delta[~sky].any()
    if arm=='pose':
        assert not delta.any()
    np.save(BASE/f'distance/{t:03d}.npy',p)
    changes.append([int(x.sum()) for x in (delta,delta&(orig==0),delta&(p==0),delta&sky)])
save(dest/'frozen.json',dict(arm=arm,pose=digest(dest/'pose.npy'),pose_input=digest(poses),lookahead=0,
    baseline=digest(root/'native5/frozen.json'),streams=meta0['streams'],changes=changes,
    inputs={s:digest(root/s/'frozen.json') for s in gpu},sources=meta0['sources'],
    code44={p.name:digest(p) for p in [Path(__file__),Path(__file__).with_name('cpu.sh'),Path(__file__).with_name('replay.py'),ROOT/'work/configs/resource_limits.json']}))
print('PASS native',arm,np.sum(changes,0))
