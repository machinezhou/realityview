"""Post-freeze evaluation and review material. Does not import the new decisions."""
import csv,hashlib
import sys,os
os.environ["PATH"]=str(__import__("pathlib").Path(sys.executable).parent)+os.pathsep+os.environ["PATH"]
from numba import njit
from frozen import *
from night_media import row as panel,Video

here=Path(__file__).parent
src=RUN/"input"
for p in (here/"score.py",here/"advance.py",here/"plan.json"):
    pin(p)
approved=meta(pin(ROOT/"reports/phase4/follow8.json"))
prior=next(x for x in approved["routes"] if x["route"]==ROUTE)
origin=src/"original"
old_d=meta(pin(origin/"source.json",prior["source"]))["frames"]
old_f=meta(pin(origin/"result.json",prior["result"]))["frames"]
sealed={}
for name in ["measure","range","project_range","history","both"]:
    spec=meta(pin(src/name/"freeze.json"))
    assert spec["arm"]==name and spec["lookahead"]==0 and spec["seed"]==0
    for file,h in spec["code"].items():
        pin(ROOT/file,h)
    for file,h in spec["space"].items():
        pin(here.parent/"space"/file,h)
    for file,h in spec["inputs"].items():
        if (src/file).is_file():
            pin(src/file,h)
    sealed[name]=spec["frames"]
    assert len(sealed[name])==N

# Reuse the previously sealed scoring definitions, registration and denominators.
report=ROOT/"reports/phase4/surfaces"
receipt=meta(pin(report/"receipt.json"))
metrics=pin(here.parent/"surfaces/score.py",receipt["code"]["score.py"])
body=metrics.read_text()
exec(compile(body[body.index("source_names="):body.index("frozen_csv=")],str(metrics),"exec"))
with pin(report/"frames.csv",receipt["files"]["frames.csv"]).open() as f:
    expected_rows={(int(r["t"]),r["group"]):r for r in csv.DictReader(f) if r["route"]==ROUTE and r["arm"]=="base"}
with pin(report/"source.csv",receipt["files"]["source.csv"]).open() as f:
    expected_src={r["group"]:r for r in csv.DictReader(f) if r["route"]==ROUTE and r["arm"]=="base"}
names=meta(here/"plan.json")["comparison"]
assert names==["mixlocal","range","history","both"]


def sha(x):
    return hashlib.sha256(np.ascontiguousarray(x)).hexdigest()


def store(name,items):
    with (OUT/(name+".csv")).open("x") as f:
        w=csv.DictWriter(f,fieldnames=items[0])
        w.writeheader()
        w.writerows(items)


def archive(name,t):
    return np.load(pin(file_at(src/name,t),sealed[name][t]["sha"]))


def source(name,t):
    if name=="mixlocal":
        return np.load(pin(origin/f"distance/{t:03d}.npy",old_d[t]["file"]),mmap_mode="r")
    return np.load(pin(src/f"range/{t:03d}.npy",sealed["range"][t]["distance"]),mmap_mode="r")


def outputs(t):
    with np.load(pin(file_at(origin/"frames",t),old_f[t])) as a:
        images={"mixlocal":(a["color"],a["depth"].T.copy().view("f").reshape(480,832),
                a["owner"].T.copy().view("i").reshape(480,832),a["age"])}
    with archive("project_range",t) as a:
        images["range"]=tuple(a[k] for k in ("color","depth","owner","age"))
    choices={}
    for arm,base in [("history","mixlocal"),("both","range")]:
        im,z,key,age=[x.copy() for x in images[base]]
        with archive(arm,t) as a:
            f,k,h,r,drop,revoked=[a[x] for x in ("f","k","h","z","removed","revoked")]
            assert np.all(key.flat[f]>=0) and np.all(key.flat[drop]>=0) and not np.intersect1d(f,drop).size
            assert (h>0).all() and (h<=min(50,t)).all()
            im.reshape(-1,3)[drop]=0
            key.flat[drop],age.flat[drop],z.flat[drop]=-1,0,0
            im.reshape(-1,3)[f]=inputs[t-h,k]
            key.flat[f],age.flat[f],z.flat[f]=k,h,r
            choices[arm]={"near":f[a["mode"]==1],"far":f[a["mode"]==2],"same":f[a["mode"]==3],
                "removed":drop,"invalid":revoked,"offered":a["offered"],"fresh":a["fresh"]}
        images[arm]=im,z,key,age
    return images,choices


inputs=np.stack([rgb(t).reshape(-1,3) for t in range(N)])
totals={x:np.zeros((len(source_names),len(source_cols))) for x in names[:2]}
states_all=np.empty_like(cats)
rays_before=np.empty(cats.shape,"f") if TURN else None
rays_after=np.empty_like(rays_before) if TURN else None
rays_true=np.empty_like(rays_before) if TURN else None
sources,marks,temporal_rows,transitions,decisions,roi_rows,ray_rows=[],[],[],[],[],[],[]
changes,track={},{}
previous=None
movie=Video(OUT/"comparison.mp4",1664,1048)
truth_movie=Video(OUT/"review.mp4",1664,1048)
single=Video(OUT/"both.mp4",832,480)
y,x=np.indices((480,832))
for t in range(N):
    lab,obj,edge,fix=audit(t,"tag","obj","edge","common")
    cats[t],objs[t]=lab.ravel(),obj.ravel()
    motion=np.isin(obj,[v for v in REF["source_actors"][1:] if v is not None])&np.isin(lab,[14,15])
    gt=dist(PRIOR,t)
    b,d=[source(n,t) for n in names[:2]]
    assert sha(b)==old_d[t]["mixlocal"]==sealed["measure"][t]["raw"]
    assert sha(d)==sealed["range"][t]["raw"]==sealed["project_range"][t]["raw"]
    assert np.array_equal(b>0,d>0)
    with archive("measure",t) as a:
        states_all[t]=a["labels"].ravel()
        assert np.array_equal(states_all[t]==5,(b!=d).ravel())
        key=a["key"]
        obs=a["observations"]
        short,long=a["short"],a["long"]
        agree=(short>0)&(long>0)&(abs(short-long)<=.1*np.minimum(short,long))
        use=(gt.flat[key]>.25)&(gt.flat[key]<=120)&(states_all[t,key]==5)
        olderr=abs(b.flat[key]/np.maximum(.001,gt.flat[key])-1)
        newerr=abs(d.flat[key]/np.maximum(.001,gt.flat[key])-1)
        limit=np.maximum(obs[:,0,1]*4,obs[:,1,1]*4)
        high=(abs(obs[:,0,0]-b.flat[key])>limit)&(abs(obs[:,1,0]-b.flat[key])>limit)
        for n,part in [("all",use),("short_long_agree",use&agree),("both_far_wrong",use&agree&(olderr>.5)),
                       ("large_shift",use&(abs(b.flat[key]-d.flat[key])>.30*b.flat[key])),
                       ("same_time",use&(a["lag"][:,0]==0)),("past",use&(a["lag"][:,0]>0)),("high",use&high)]:
            ray_rows.append(dict(t=t,group=n,changed=part.sum(),better=(part&(newerr<olderr)).sum(),
                fixed20=(part&(olderr>.2)&(newerr<=.2)).sum(),broken20=(part&(olderr<=.2)&(newerr>.2)).sum(),
                fixed50=(part&(olderr>.5)&(newerr<=.5)).sum(),broken50=(part&(olderr<=.5)&(newerr>.5)).sum()))
    if TURN:
        rays_before[t]=b.ravel()
        rays_after[t]=d.ravel()
        rays_true[t]=gt.ravel()
    for name,v in [("mixlocal",b),("range",d)]:
        totals[name]+=source_stats(*[a.ravel() for a in (gt,v,b,lab,obj,edge,fix,motion)],TURN)
    current=truth(t)
    gt_rgb,z0,who,tag,ego=current
    valid=(z0>.25)&(z0<=120)&~ego
    expected=lookup[tag,who]
    cls=idx[tag]
    sub=np.full_like(cls,-1)
    roi=np.full_like(cls,-1)
    if TURN:
        sub[(who==49834)&(tag==23)]=13
        sub[(who==49836)&(tag==23)]=14
        if 79<=t<=81:
            roi[(x>=704)&(x<=767)&(y>=196)&(y<=220)&(tag==23)]=15
            roi[(x>=726)&(x<=780)&(y>=285)&(y<=310)&(tag==23)]=16
        k,h,_=provenance(1,t)
        sel=(sub==13)&(states(t)[1]==3)&(k>=0)&(objs[t-h,k]==who)
        times=t-h[sel]
        ids=k[sel]
        a1=rays_before[times,ids]
        b1=rays_after[times,ids]
        g1=rays_true[times,ids]
        st=states_all[times,ids]
        roi_rows.append(dict(t=t,tracked=len(ids),valid=(a1>0).sum(),below_half=((a1>0)&(a1<g1*.5)).sum(),
            textured=(st>0).sum(),weak=(st==1).sum(),conflict=(st==2).sum(),supports_prior=(st==3).sum(),
            uncertain=(st==4).sum(),changed=(st==5).sum(),motion=(st==6).sum(),
            corrected20=((b1>0)&(abs(b1-g1)<=.2*g1)).sum()))
    if t:
        i,j=temporal(t,grid,VIEW[:3,3],poses,VIEW[:3,:3]@K.T,previous,current)
    images,choices=outputs(t)
    scores={}
    for name,(im,z,k,h) in images.items():
        assert k.min()>=-1 and k.max()<4*PIX and h.max()<=min(50,t) and np.isfinite(z).all()
        dt=t-h.astype("i")
        src_tag=cats[dt,k]
        has=k>=0
        good=valid&has&(z>0)&(tag==src_tag)&(abs(z-z0)<=np.maximum(.20,.02*z0))
        same=good&(expected==objs[dt,k])
        error=cv.absdiff(im,gt_rgb).sum(-1,dtype=np.int32)
        strict=same&(error<=45)
        hist=valid&has&(h>0)
        leak=hist&np.isin(src_tag,[14,15])&~np.isin(tag,[14,15])
        scores[name]=(has,good,strict,same,hist,leak,error)
        if t:
            ph,pg,pi=track[name]
            both=ph.flat[i]&has.flat[j]
            temporal_rows.append(dict(t=t,arm=name,pairs=len(i),flip=(pg.flat[i]!=good.flat[j]).sum(),
                cover_flip=(ph.flat[i]!=has.flat[j]).sum(),covered=both.sum(),
                color=cv.absdiff(pi.reshape(-1,3)[i[both]],im.reshape(-1,3)[j[both]]).sum()))
        track[name]=has,good,im
    for name,base in [("mixlocal","mixlocal"),("range","mixlocal"),("history","mixlocal"),
                      ("both","mixlocal"),("both","range"),("both","history")]:
        r=scores[name]
        ref=scores[base]
        delta=cv.absdiff(images[name][0],images[base][0]).sum(-1,dtype=np.int32)
        rows=tally(*[a.ravel() for a in (cls,sub,roi,valid,*r,*ref[:3],ref[-1],*scores["mixlocal"][1:3],*scores["range"][1:3],delta)])
        for group,values in zip(group_names,rows):
            q=dict(zip(fields,values))
            assert q["correct"]+q["holes"]+q["wrong"]==q["n"]
            if name=="mixlocal" and group=="environment":
                assert all(int(expected_rows[t,group][m])==q[m] for m in ("n","correct","strict","same","holes","history","leak"))
            marks.append(dict(t=t,arm=name,reference=base,group=group,**{k:v for k,v in q.items() if k not in fields[12:20]}))
        if name in choices and base==("mixlocal" if name=="history" else "range"):
            for group,a in choices[name].items():
                v=a[valid.flat[a]]
                was=ref[1].flat[v]
                after=r[1].flat[v]
                decisions.append(dict(t=t,arm=name,group=group,n=len(v),correct_before=was.sum(),correct_after=after.sum(),
                    gain=(after&~was).sum(),loss=(was&~after).sum(),strict_gain=(r[2].flat[v]&~ref[2].flat[v]).sum(),
                    strict_loss=(~r[2].flat[v]&ref[2].flat[v]).sum(),unknown=(~r[0].flat[v]).sum()))
    for arm in names:
        changes.setdefault(arm,[]).append(sha(images[arm][0]))
    movie.write(np.vstack([panel(t,images["mixlocal"][0],images["range"][0],"正式版 · 前两项","仅加入第三项 · 重新测距"),
        panel(t,images["history"][0],images["both"][0],"仅加入第四项 · 来源重选","同时加入第三、第四项")]))
    feed=inputs[t].reshape(4,768,768,3)[3 if TURN else 0]
    original=cv.copyMakeBorder(cv.resize(feed,(480,480),interpolation=cv.INTER_AREA),0,0,176,176,cv.BORDER_CONSTANT)
    truth_movie.write(np.vstack([panel(t,original,images["mixlocal"][0],"原始鱼眼 · "+("右" if TURN else "前"),"正式版"),
                                panel(t,images["both"][0],gt_rgb,"实验组合","模拟器参考 · 仅评估")]))
    single.write(images["both"][0])
    previous=current
for name,values in totals.items():
    for group,nums in zip(source_names,values):
        item={k:float(v) if k=="abs_sum" else int(v) for k,v in zip(source_cols,nums)}
        if name=="mixlocal" and group in expected_src:
            assert all(item[k]==int(expected_src[group][k]) for k in ("n","covered","over20","over50")),group
        sources.append(dict(arm=name,group=group,**item))
store("source",sources)
store("frames",marks)
store("temporal",temporal_rows)
store("decisions",decisions)
store("rays",ray_rows)
if TURN:
    store("slope",roi_rows)
videos=[v.finish() for v in (movie,truth_movie,single)]
finish(videos=videos,frames=changes,csv={p.name:digest(p) for p in OUT.glob("*.csv")})
