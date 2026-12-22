"""Raw-ray diagnostic pass. Only write proposals, never change the input depth."""
from gpu import *
from shared import *
from select_range import classify
from yaw import relative
from paired_common import rays
import time
s=Session("measure.py","gpu.py","curve.cu","select_range.py")
spec=approved(s)
motion=guard(s)
cfg=meta(HERE/"plan.json")
search,test=cfg["search"],cfg["holdout"]
assert not set(search)&set(test)
avail={name:s.record(name+".json")["source_range"] for name in ("flat","longflat")}
rig=s.rig["mounts"].astype("f")
poses=s.poses.astype("d")
window={}
coords=np.arange(768)-383.5
disc=coords**2+coords[:,None]**2<378**2
start=time.monotonic()
for t in range(N):
    d=distance("original/distance",spec,t)
    assert sha(d)==spec[t]["raw"]
    raw=frame(t)
    now=np.empty((*d.shape,4),"B")
    now[...,:3]=raw
    textured=np.zeros_like(d,dtype=bool)
    for lens in range(4):
        gray=cv.cvtColor(raw[lens],cv.COLOR_BGR2GRAY)
        gray=cv.GaussianBlur(gray,(3,3),.7)
        now[lens,...,3]=gray
        mu=cv.blur(gray.astype("f"),(5,5))
        spread=cv.sqrBoxFilter(gray,cv.CV_32F,(5,5))-mu*mu
        textured[lens]=disc&(spread>=16)
    window[t]=gpu(now)
    a,b=(np.load(checked(SRC/name/f"{t:03d}.npy",row[t]),mmap_mode="r") for name,row in avail.items())
    disputed=(a>0)&(b>0)&(abs(a-b)>.1*np.minimum(a,b))
    # Include every textured ray even if the two initial estimates agree.
    ids=np.flatnonzero(textured&(d>0)).astype("i")
    primary=[h for h in search if h<=t]
    ages=primary+[h for h in test if h<=t]
    cams=(relative(poses,t,np.array(ages))[:,None]@rig).astype("f")
    samples_raw=np.empty((len(ids),len(ages),8),"f")
    gi=gpu(ids)
    for j,h in enumerate(ages):
        out=torch.zeros((len(ids),8),device="cuda")
        if len(ids):
            run("pairs",len(ids),128,gi,gpu(rig),gpu(cams[j]),window[t],window[t-h],
                gpu(np.array([h==0],"i")),out)
        samples_raw[:,j]=out.cpu().numpy()
    assert np.isfinite(samples_raw).all()
    state,pair=classify(ids,samples_raw,len(primary),cams,s.v.reshape(-1,3),motion[t],d.ravel())
    labels=np.zeros(d.size,np.uint8)
    labels[ids]=state+1
    use=np.flatnonzero((state>=2)&(state<=4))
    k=ids[use]
    p=pair[use]
    obs=samples_raw[use[:,None],p]
    assert (obs[:,:,0]>.25).all() and (obs[:,:,0]<=120).all()
    flags=np.bincount(state,minlength=6)
    path=file_at(OUT,t)
    # Position, prior status, fitted and held-out match including reverse error.
    # The original baselines remain available even if the recommendation changes.
    np.savez_compressed(path,labels=labels.reshape(d.shape),key=k,observations=obs,
        lag=np.asarray(ages,"B")[p],short=a.ravel()[k],long=b.ravel()[k])
    stats={"t":t,"sha":digest(path),"raw":sha(d),"tested":len(ids),"usable":len(k),
           "flags":flags.tolist(),"disputed":int(disputed.ravel()[ids].sum()),
           "recommend_disputed":int(disputed.ravel()[ids[state==4]].sum()),"ages":ages,
           "whole":int((d>0).sum()),"sync_confirmed":int((p[:,0]==0).sum()),
           "direct":int((samples_raw[:,:,0]>0).any(1).sum())}
    s.rows.append(stats)
    window.pop(t-50,None)
    if t in (0,10,30,60,100):
        print("progress",t,round(time.monotonic()-start,2),len(ids),flags,flush=True)
    if t==10:
        save(OUT/"estimate.json",dict(seconds=time.monotonic()-start,n=sum(r["tested"] for r in s.rows)))
    assert sum(p.stat().st_size for p in OUT.glob("*.npz"))<8_000_000_000
s.finish(binary=binary,compiler=digest(lib),device=torch.cuda.get_device_name(),torch=torch.__version__,
    peak=torch.cuda.max_memory_allocated(),labels=["unsearched","weak","conflict","consistent","uncertain","replace","motion"])
