"""Read-only audit of sealed match pairs against simulator geometry. No fitting."""
from frozen import *
from roadview import samples
from paired_common import FC,pixels
from pathlib import Path
import csv
src=RUN/"input"
for name in ("audit.py","audit.sh"):
    pin(Path(__file__).parent/name)
rec=next(x for x in meta(pin(ROOT/"reports/phase4/follow8.json"))["routes"] if x["route"]==ROUTE)
ospec=meta(pin(src/"original/source.json",rec["source"]))
rspec=meta(pin(src/"original/result.json",rec["result"]))
s=meta(pin(src/"measure/freeze.json"))
h=meta(pin(src/"history/freeze.json"))
gposes=np.load(old(PRIOR/"study/native5/pose.npy")).astype("d")
vposes=np.load(pin(src/"native/pose.npy",s["pose"])).astype("d")
rig=RIG_DATA["mounts"].astype("d")
axis=samples(RIG_DATA)[0].reshape(-1,3).astype("d")
truth_dist=np.stack([dist(PRIOR,t).ravel() for t in range(N)])
tags=np.empty((N,4*PIX),"B")
objs=np.empty_like(tags,dtype="uint16")
flags=np.zeros_like(tags)
old_r=np.empty_like(truth_dist)
new_r=np.zeros_like(old_r)
example=[]
pairs=[]
slopes=[]
drops=[]
samples_count=defaultdict(Counter)


def components(t,k,g):
    return rig[k//PIX,:3,3]+axis[k]*g[:,None]


def projection(x,c):
    relative=x-c[:,:3,3]
    dirs=np.einsum("ni,nij->nj",relative,c[:,:3,:3])
    uv=pixels(dirs)
    r=np.linalg.norm(dirs,axis=1)
    u,v=np.clip(np.rint(uv),0,767).astype("i").T
    return uv,r,v*768+u


def observations(t,name):
    return np.load(pin(file_at(src/name,t),(s if name=="measure" else h)["frames"][t]["sha"]))


for t in range(N):
    tags[t],objs[t]=[v.ravel() for v in audit(t,"tag","obj")]
    old_r[t]=np.load(pin(src/f"original/distance/{t:03d}.npy",ospec["frames"][t]["file"])).ravel()
    with observations(t,"measure") as a:
        flags[t]=a["labels"].ravel()
        ix=a["key"]
        chosen=flags[t,ix]==5
        k=ix[chosen]
        obs,lag=a["observations"][chosen],a["lag"][chosen].astype("i")
    if not len(k):
        continue
    g=truth_dist[t,k].astype("d")
    b=old_r[t,k]
    d=obs[:,0,0]
    new_r[t,k]=d
    valid=(g>.25)&(g<=120)
    norm=np.maximum(g,.25)
    before=abs(b-g)/norm
    after=abs(d-g)/norm
    lab=tags[t,k]
    static=~np.isin(lab,[14,15])
    x=components(t,k,g)
    mismatch=[]
    drift=[]
    hidden=[]
    foreign=[]
    unstable=[]
    separated=[]
    for j in (0,1):
        at=t-lag[:,j]
        lens=obs[:,j,4].astype("i")
        c=np.linalg.inv(gposes[t])@gposes[at]@rig[lens]
        u,r,p=projection(x,c)
        fitted=obs[:,j,5:7]
        err=np.linalg.norm(u-fitted,axis=1)
        mismatch.append(err)
        cvv=np.linalg.inv(vposes[t])@vposes[at]@rig[lens]
        w,_,_=projection(x,cvv)
        v,_,_=projection(components(t,k,b),cvv)
        drift.append(np.linalg.norm(u-w,axis=1))
        separated.append(np.linalg.norm(v-fitted,axis=1))
        p=p+PIX*lens
        seen=truth_dist[at,p]
        hidden.append((np.linalg.norm(u-383.5,axis=1)<383)&(seen>.25)&(seen<r-np.maximum(.20,.02*r)))
        xx,yy=np.rint(fitted).astype("i").T
        ref=lens*PIX+yy*768+xx
        foreign.append((tags[at,ref]!=lab)|(objs[at,ref]!=objs[t,k]))
        unstable.append(np.isin(tags[at,ref],[14,15]))
    wrong=np.minimum(*mismatch)>4
    minor=np.maximum(*drift)<2
    cross=np.logical_or(*foreign)
    both_cross=np.logical_and(*foreign)
    occ=np.logical_or(*hidden)
    undetect=np.minimum(*separated)<2
    groundlevel=components(t,k,d)[:,2]
    same=lag[:,0]==0
    for condition,mask in (("changed",valid),("fixed20",valid&(before>.2)&(after<=.2)),
                           ("broken20",valid&(before<=.2)&(after>.2)),
                           ("broken50",valid&(before<=.5)&(after>.5)),
                           ("large",valid&(abs(b-d)>.3*b))):
        for label,subset in (("all",valid),("static",static),("road",lab==1),("sidewalk",lab==2),
                             ("building",lab==3),("vegetation",lab==9),("traffic",~static),("bridge",lab==26)):
            part=mask&subset
            samples_count[condition,label].update(dict(n=part.sum(),closer=(part&(d<g)).sum(),
                past=(part&~same).sum(),both_off4=(part&wrong).sum(),both_off4_pose_under2=(part&wrong&minor).sum(),
                both_within2=(part&(np.maximum(*mismatch)<2)).sum(),other_object=(part&cross).sum(),
                both_other_object=(part&both_cross).sum(),potential_occlusion=(part&occ).sum(),
                pose_over2=(part&~minor).sum(),low_separation=(part&undetect).sum(),
                below_minus_half=(part&(groundlevel<-.50)).sum(),over_half=(part&(groundlevel>.50)).sum()))
    # Preserve one illustrative mismatch and one correction per frame for visual inspection.
    for kind,mask in (("loss",valid&static&(before<.05)&(after>.5)&wrong&minor),
                      ("gain",valid&static&(before>.5)&(after<.05)&(np.maximum(*mismatch)<2))):
        candidates=np.flatnonzero(mask&(np.minimum(*separated)>4))
        if not len(candidates):
            continue
        i=candidates[len(candidates)//2]
        example.append(dict(t=t,case=kind,key=int(k[i]),tag=int(lab[i]),old=float(b[i]),new=float(d[i]),gt=float(g[i]),
            ages=lag[i].tolist(),matches=obs[i].tolist(),error=[float(m[i]) for m in mismatch],
            pose=[float(m[i]) for m in drift]))

for t in range(N):
    _,gt_z,who,tag,ego=truth(t)
    valid=(gt_z>.25)&(gt_z<=120)&~ego
    with observations(t,"history") as f:
        lost=f["removed"]
    p=lost[valid.flat[lost]]
    with np.load(pin(file_at(src/"original/frames",t),rspec["frames"][t])) as a:
        age=a["age"].ravel().astype("i")[p]
        owner=a["owner"].T.copy().view("i").ravel()[p]
        z=a["depth"].T.copy().view("f").ravel()[p]
    b=old_r[t-age,owner]
    d=new_r[t-age,owner]
    g=truth_dist[t-age,owner]
    paired=d>.25
    ok=(g>.25)&(g<=120)
    was=(tags[t-age,owner]==tag.flat[p])&(abs(z-gt_z.flat[p])<=np.maximum(.2,.02*gt_z.flat[p]))
    for key,m in (("removed",p>=0),("lost",was),("prior_wrong",~was)):
        drops.append(dict(t=t,group=key,n=m.sum(),valid=(m&ok).sum(),
            with_new=(m&ok&paired).sum(),prior_good=(m&ok&(abs(b-g)<.05*g)).sum(),new_bad=(m&ok&paired&(abs(d-g)>.2*g)).sum(),
            new_better=(m&ok&paired&(abs(d-g)<abs(b-g))).sum(),current=(m&(age==0)).sum()))
    if TURN:
        k,h0,_=provenance(1,t)
        sel=(who==49834)&(tag==23)&(states(t)[1]==3)&(k>=0)&(objs[t-h0,k]==who)
        for at,ix in zip(t-h0[sel],k[sel]):
            if old_r[at,ix]>0:
                slopes.append((at,ix))

if TURN:
    a=np.asarray(slopes,dtype="i")
    assert len(a)==58181
    cfg=meta(pin(Path(__file__).parent/"plan.json"))
    # Keep multiplicity to reproduce the original slope diagnostic exactly.
    for t in np.unique(a[:,0]):
        k=a[a[:,0]==t,1]
        stage=flags[t,k]
        g=truth_dist[t,k]
        x=components(t,k,g)
        new=components(t,k,np.full(len(k),35.))
        evidence=[]
        for times in (cfg["search"],cfg["holdout"]):
            any_ok=np.zeros(len(k),bool)
            picked_ok=any_ok.copy()
            good_angle=any_ok.copy()
            for age in times:
                if age>t:
                    continue
                at=t-age
                cvv=np.linalg.inv(vposes[t])@vposes[at]@rig
                rays0=new[:,None,:]-cvv[:,:3,3]
                priority=np.sum(rays0*cvv[None,:,:3,2],axis=2)/np.linalg.norm(rays0,axis=2)
                if age==0:
                    priority[np.arange(len(k)),k//PIX]=-2
                pick=priority.argmax(axis=1)
                c=np.linalg.inv(gposes[t])@gposes[at]@rig
                for lens in range(4):
                    u,r,p=projection(x,np.broadcast_to(c[lens],(len(k),4,4)))
                    p+=lens*PIX
                    good=(np.linalg.norm(u-383.5,axis=1)<378)&(objs[at,p]==49834)&(tags[at,p]==23)
                    good&=abs(truth_dist[at,p]-r)<=np.maximum(.2,.02*r)
                    if age==0:
                        good&=k//PIX!=lens
                    any_ok|=good
                    usable=good&(pick==lens)&(priority[:,lens]>=-.15)
                    picked_ok|=usable
                    delta=c[lens,:3,3]-rig[k//PIX,:3,3]
                    baseline=np.linalg.norm(np.cross(delta,axis[k]),axis=1)
                    sigma=r**2/(FC*np.maximum(.001,baseline))+(.01*g if age else 0.)
                    good_angle|=usable&(sigma<=(.075 if times==cfg["search"] else .10)*g)
            evidence.append((any_ok,picked_ok,good_angle))
        available,picked,strong=[a0&b0 for a0,b0 in zip(*evidence)]
        for typ,m in (("all",stage>=0),("textured",stage>0),("weak",stage==1),("edited",stage==5)):
            samples_count["slope",typ].update(n=m.sum(),both_visible=(m&available).sum(),
                both_selected=(m&picked).sum(),both_angle=(m&strong).sum(),search_angle=(m&evidence[0][2]).sum(),
                held_angle=(m&evidence[1][2]).sum())

save(OUT/"cases.json",example)
rows=[dict(condition=condition,group=group,**counts) for (condition,group),counts in samples_count.items()]
for file,table in [("pairs",rows),("removed",drops)]:
    with (OUT/(file+".csv")).open("x") as stream:
        w=csv.DictWriter(stream,fieldnames=list(dict.fromkeys(key for x in table for key in x)))
        w.writeheader()
        w.writerows(table)
finish(results={p.name:digest(p) for p in OUT.iterdir() if p.is_file()})
