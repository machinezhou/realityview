"""Counterexamples independent of the two routes, including actual CUDA matching."""
from gpu import *
from shared import *
from select_range import decide
from paired_common import rays
from common import cv
torch.manual_seed(0)
cam=np.repeat(np.eye(4,dtype="f")[None],4,axis=0)
cam[1:,:3,:3]=np.diag([-1,1,-1])
rr=rays()[0]
rng=np.random.default_rng(0)
pattern=cv.GaussianBlur(rng.integers(0,256,(1024,1024),dtype=np.uint8),(5,5),.95)
def plane(x,kind):
    u=rr[...,:2]/np.maximum(.01,rr[...,2:])
    a=512+232*(u[...,0]+x/48)
    b=512+232*u[...,1]
    gray=cv.remap(pattern,a,b,cv.INTER_LINEAR)
    if kind=="uniform":
        gray[:]=93
    if kind=="periodic":
        gray=(115+80*np.cos(a*.36)).astype("B")
    return gpu(np.broadcast_to(gray[None,:,:,None],(4,768,768,4)).copy())

ids=gpu(np.array([a*768+b for a in range(370,399,2) for b in range(370,399,2)],"i"))
summary={}
for x,kind in [(0,"texture"),(10,"uniform"),(10,"periodic"),(10,"texture")]:
    other=cam.copy()
    other[:,0,3]=x
    out=torch.zeros((len(ids),8),device="cuda")
    run("pairs",len(ids),128,ids,gpu(cam),gpu(other),plane(0,kind),plane(x,kind),gpu(np.array([0],"i")),out)
    values=out.cpu().numpy()[:,0]
    good=values[values>0]
    summary[str(x)+kind]=len(good)
    if x and kind=="texture":
        assert len(good)>30 and abs(np.median(good)-48)<1.5,(len(good),np.median(good))
    elif kind=="periodic":
        assert len(good)<len(ids)*.05,len(good)
    else:
        assert not len(good)
a=np.zeros((2,8),"f")
a[:,0]=[49,49.2]
a[:,1]=[1,1.2]
centers=np.zeros((2,4,3),"f")
assert decide(12.,a,1,centers)[0]==0
centers[1,:,0]=2
assert decide(12.,a,1,centers)[0]==4
assert decide(49.,a,1,centers)[0]==2
a[1,0]=12
assert decide(12.,a,1,centers)[0]==0
a[0,0]=12
assert decide(49.,a,1,centers)[0]==0  # uncertainty exceeds the relative precision requirement
a[:,1]=[.25,.3]
assert decide(49.,a,1,centers)[0]==4
# The first match is chosen even if the runner-up better fits the held-out data.
data=np.zeros((4,8),"f")
data[:,0]=[47,12,12,47]
data[:,1]=[.6,.45,.2,2]
pts=np.zeros((4,4,3),"f")
pts[2:,:,0]=4
assert decide(20.,data,2,pts)==(0,0,2)
data[2,0]=47
assert decide(20.,data,2,pts)[1:]==(0,2)
save(OUT/"checks.json",dict(tests=summary,seed=0,binary=binary,code={p.name:digest(p) for p in
    [HERE/n for n in ("curve.cu","gpu.py","select_range.py","checks.py")]}))
print("PASS",summary)
