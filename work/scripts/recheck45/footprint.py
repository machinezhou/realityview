"""Check the support of each nine-sample template on the original simulator rays.
This is evaluation only. Neither the source pipeline nor history can read these masks.
"""
from frozen import *
from collections import defaultdict,Counter
from pathlib import Path
import csv
from roadview import samples
from paired_common import pixels,FC

src=RUN/"input"
for p in ("footprint.py","footprint.sh"):
    pin(Path(__file__).parent/p)
m=meta(pin(src/"measure/freeze.json"))
h=meta(pin(src/"history/freeze.json"))
ref=next(x for x in meta(pin(ROOT/"reports/phase4/follow8.json"))["routes"] if x["route"]==ROUTE)
old_rec=meta(pin(src/"original/source.json",ref["source"]))
output=meta(pin(src/"original/result.json",ref["result"]))
d=np.stack([dist(PRIOR,t).ravel() for t in range(N)])
tags=np.empty_like(d,dtype="B")
obj=np.empty_like(d,dtype="uint16")
flag=np.empty_like(tags)
mixed=np.zeros_like(tags)
range_gap=np.zeros_like(tags)
b=np.empty_like(d)
new=np.zeros_like(d)
cfg=meta(pin(Path(__file__).parent/"plan.json"))
gps=np.load(old(PRIOR/"study/native5/pose.npy")).astype("d")
visual=np.load(pin(src/"native/pose.npy",m["pose"])).astype("d")
rig=RIG_DATA["mounts"].astype("d")
axis=samples(RIG_DATA)[0].reshape(-1,3).astype("d")
offsets=np.asarray([0,-2,2,-1536,1536,-1538,-1534,1534,1538])
results=defaultdict(Counter)
slope=[]
for t in range(N):
    tags[t],obj[t]=[x.ravel() for x in audit(t,"tag","obj")]
    b[t]=np.load(pin(src/f"original/distance/{t:03d}.npy",old_rec["frames"][t]["file"])).ravel()
    with np.load(pin(file_at(src/"measure",t),m["frames"][t]["sha"])) as f:
        flag[t]=f["labels"].ravel()
        k=f["key"]
        new[t,k]=f["observations"][:,0,0]
    q=np.flatnonzero((flag[t]==5)&(d[t]>.25)&(d[t]<=120))
    if TURN:
        q=np.union1d(q,np.flatnonzero((obj[t]==49834)&(tags[t]==23)&(flag[t]>0)))
    if len(q):
        nei=q[:,None]+offsets
        gap=abs(d[t,nei]-d[t,q,None])>np.maximum(.20,.10*d[t,q,None])
        mismatch=(tags[t,nei]!=tags[t,q,None])|(obj[t,nei]!=obj[t,q,None])
        mixed[t,q]=mismatch.sum(1)
        range_gap[t,q]=gap.sum(1)
    k=q[flag[t,q]==5]
    true=d[t,k]
    ok=(true>.25)&(true<=120)
    orig=abs(b[t,k]-true)
    updated=abs(new[t,k]-true)
    for group,mask in (("total",ok),("fixed20",ok&(orig>.2*true)&(updated<=.2*true)),
                       ("broken20",ok&(orig<=.2*true)&(updated>.2*true)),("broken50",ok&(orig<=.5*true)&(updated>.5*true))):
        for label,sub in (("all",ok),("road",tags[t,k]==1),("walk",tags[t,k]==2),("vegetation",tags[t,k]==9),("buildings",tags[t,k]==3)):
            i=k[mask&sub]
            results[group,label].update(n=len(i),object_mix=(mixed[t,i]>0).sum(),distance_mix=(range_gap[t,i]>0).sum(),
                either=((mixed[t,i]+range_gap[t,i])>0).sum(),mixed_majority=((mixed[t,i]>=5)|(range_gap[t,i]>=5)).sum())
    _,z,who,tag,ego=truth(t)
    valid=(z>.25)&(z<=120)&~ego
    with np.load(pin(file_at(src/"history",t),h["frames"][t]["sha"])) as a:
        p=a["removed"]
        p=p[valid.flat[p]]
    with np.load(pin(file_at(src/"original/frames",t),output["frames"][t])) as a:
        at=t-a["age"].ravel()[p].astype("i")
        key=a["owner"].T.copy().view("i").ravel()[p]
        pred=a["depth"].T.copy().view("f").ravel()[p]
    measured=flag[at,key]==5
    known=(d[at,key]>.25)&(d[at,key]<=120)
    old_error=abs(b[at,key]-d[at,key])
    new_error=abs(new[at,key]-d[at,key])
    lost=(tag.flat[p]==tags[at,key])&(abs(pred-z.flat[p])<=np.maximum(.20,.02*z.flat[p]))
    for group,mask in (("removed",known),("prior_pass",known&lost),("prior_fail",known&~lost)):
        mask=mask&measured
        results["history",group].update(n=mask.sum(),better=(mask&(new_error<old_error)).sum(),
           prior5_new20=(mask&(old_error<=.05*d[at,key])&(new_error>.20*d[at,key])).sum(),
           prior20_new20=(mask&(old_error<=.2*d[at,key])&(new_error>.2*d[at,key])).sum(),
           prior_wrong_new_good=(mask&(old_error>.20*d[at,key])&(new_error<=.20*d[at,key])).sum())
    if TURN:
        k,age,_=provenance(1,t)
        keep=(states(t)[1]==3)&(who==49834)&(tag==23)&(k>=0)&(obj[t-age,k]==who)&(b[t-age,k]>0)
        slope.extend(zip(t-age[keep],k[keep]))
if TURN:
    a=np.array(slope,"i")
    for t in np.unique(a[:,0]):
        k=a[a[:,0]==t,1]
        g=d[t,k]
        origin=rig[k//PIX,:3,3]
        x=origin+axis[k]*g[:,None]
        selection=origin+axis[k]*35
        counts=[]
        for lags in (cfg["search"],cfg["holdout"]):
            possible=np.zeros(len(k),bool)
            detailed=possible.copy()
            goodpose=possible.copy()
            for age in lags:
                if age>t:
                    continue
                h0=t-age
                vg=np.linalg.inv(visual[t])@visual[h0]@rig
                true_pose=np.linalg.inv(gps[t])@gps[h0]@rig
                direction=selection[:,None]-vg[None,:,:3,3]
                affinity=(direction*vg[None,:,:3,2]).sum(2)/np.linalg.norm(direction,axis=2)
                if not age:
                    affinity[np.arange(len(k)),k//PIX]=-2.
                ix=affinity.argmax(axis=1)
                c=true_pose[ix]
                relative=x-c[:,:3,3]
                uv=pixels(np.einsum("ni,nij->nj",relative,c[:,:3,:3]))
                predicted=pixels(np.einsum("ni,nij->nj",x-vg[ix,:3,3],vg[ix,:3,:3]))
                r=np.linalg.norm(relative,axis=1)
                u,v=np.clip(np.rint(uv),3,764).astype("i").T
                pos=ix*PIX+v*768+u
                mask=(affinity.max(1)>=-.15)&(np.linalg.norm(uv-383.5,axis=1)<378)
                mask&=(obj[h0,pos]==49834)&(tags[h0,pos]==23)&(abs(d[h0,pos]-r)<=np.maximum(.2,.02*r))
                base=np.linalg.norm(np.cross(c[:,:3,3]-origin,axis[k]),axis=1)
                sigma=r*r/(FC*np.maximum(.001,base))+(.01*g if age else 0.)
                mask&=sigma<=(.075 if lags==cfg["search"] else .10)*g
                possible|=mask
                goodpose|=mask&(np.linalg.norm(uv-predicted,axis=1)<=2)
                # Nearest native footprint, not a claim of actual matchability.
                nnei=pos[:,None]+offsets
                detailed|=mask&np.all((obj[h0,nnei]==49834)&(tags[h0,nnei]==23),axis=1)
            counts.append((possible,detailed,goodpose))
        both,detail,alignment=[i&j for i,j in zip(*counts)]
        seen=flag[t,k]>0
        for label,q in (("textured",seen),("weak",flag[t,k]==1),("both",seen&both)):
            results["slope",label].update(n=q.sum(),object_mix=(q&(mixed[t,k]>0)).sum(),
                distance_mix=(q&(range_gap[t,k]>0)).sum(),both_uniform=(q&detail).sum(),
                all_uniform=(q&detail&(mixed[t,k]==0)).sum(),pose_ok=(q&both&alignment).sum())
records=[dict(condition=k,group=g,**v) for (k,g),v in results.items()]
with (OUT/"footprint.csv").open("x") as f:
    w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in records for k in row)))
    w.writeheader()
    w.writerows(records)
finish(results={"footprint.csv":digest(OUT/"footprint.csv")})
