"""After inference, evaluate probes and outputs on the same reference masks."""
from pathlib import Path
import sys

import cv2
import numpy as np

from collect24 import digest, read, write
from diagnostics.detail27 import detail
from diagnostics.trail30 import CLIP
from diagnostics.trail30_score import backproject, load_frame, summarize
from rebuild.codec import decode_rgb

Y,X = np.ogrid[:720,:1280]


def boxes(ids,sem,gm,frame,previous,cam,main):
    areas = dict(all=np.ones_like(ids,bool),ego=ids==1,road=sem==1,paint=sem==24)
    for i,prefix in ((2,"lead"),(3,"side")):
        own = ids==i
        areas[prefix] = own
        near = cv2.dilate(own.astype("u1"),np.ones((49,49),"u1"))>0
        areas[prefix+"Band"] = near&(ids==0)
        areas[prefix+"Outer"] = near&(ids==0)&(cv2.dilate(own.astype("u1"),np.ones((17,17),"u1"))==0)
    if previous is not None:
        last,prior = previous
        z,c = gm["z"],gm["c"]
        y,x = np.where((c==1)&((sem==1)|(sem==24))&(ids==0)&(X>150)&(X<1100))
        mat = np.linalg.inv(last["poses"][0]@cam)@frame["poses"][0]@cam
        u,v = np.rint(backproject(y,x,z[y,x],mat)).astype(int).T
        inside = (u>=0)&(v>=0)&(u<1280)&(v<720)
        old = prior[v.clip(0,719),u.clip(0,1279)]
        for i,name in ((2,"leadReveal"),(3,"sideReveal")):
            area = np.zeros_like(ids,bool)
            area[y,x] = inside&(old==i)
            areas[name] = area
    if main:
        areas.update(wall=(sem==4)&(X>=1050),rail=(sem==28)&(X<640)&(gm["k"]!=2),
            adjacent=(sem==4)&(X>=900)&(X<1050),rock=(X>=364)&(X<474)&(Y>=166)&(Y<243),
            pole=(X>=455)&(X<550)&(Y>=175)&(Y<225),crown=(X>=1060)&(X<1240)&(Y>=340)&(Y<407)&(sem==4),
            trail=(X>=920)&(X<1060)&(Y>=410)&(Y<504)&(sem==1))
    return {k:v for k,v in areas.items() if v.any()}


def summed(array,where):
    return [len(where),*array.reshape(len(array),-1)[:,where].sum(1,dtype="f8").tolist()]


def check(path,sha):
    if digest(path)!=sha:
        raise ValueError(path)
    return path


def assess(out,previous,*others):
    cv2.setNumThreads(1)
    base = read(previous/"audit.json")
    spec = base["spec"]
    main = spec["name"]==CLIP
    traces = [p for p in others if (p/"trace.json").exists()]
    versions = [p for p in others if p not in traces]
    geom = Path("runs/trail30"+("a" if main else spec["name"]))
    origin = read(geom/"audit.json")
    entries = {p:read(p/"audit.json") for p in [previous,*versions]}
    assert all(all(r[k]==base[k] for k in ("sources","spec","weights")) for r in [origin,*entries.values()])
    variants = {p:meta.get("variant","contact") for p,meta in entries.items()}
    assert len(set(variants.values()))==len(entries)
    records = {p:read(p/"trace.json") for p in traces}
    for r in records.values():
        assert r["baseline"]==digest(previous/"audit.json")
    src,dst = Path(spec["src"]),Path(spec["dst"])
    labels = read(check(dst/"supervision.json",spec["labels"]))
    cam = np.array(read(src/"rig.json")["sensors"]["target"][0])
    rows = []
    last = None
    yy,xx = np.indices((720,1280),dtype="f4")
    for t in range(100):
        gt = decode_rgb((src/f"{t:03}_gt.png").read_bytes(),(720,1280,3),labels[t]["gt"])
        with np.load(check(dst/f"{t:03}.npz",labels[t]["mask"])) as data:
            ids,sem = data["target"],data["semantic"]
        with np.load(check(geom/f"{t:03}.npz",origin["frames"][t]["geom"])) as data:
            gm = {k:data[k] for k in ("k","z","c","valid","m")}
        frame = read(src/f"{t:03}.json")
        assert [frame["frame"],frame["ns"]]==spec["times"][t]
        regions = boxes(ids,sem,gm,frame,last,cam,main)
        last = (frame,ids)
        ix = {k:np.flatnonzero(mask) for k,mask in regions.items()}
        imgs = [load_frame(p,v,t,entries[p]) for p,v in variants.items()]
        err = np.stack([a.astype("f4")-gt for a in imgs])
        absolute = abs(err).mean(3)
        row = dict(score={k:summed(absolute,w) for k,w in ix.items()},time={},screen={},probe={},used={},t=t)
        row["edge"] = {str(i):detail([gt,*imgs],(gm["k"]==i)&(ids==i)) for i in (1,2,3)}
        if t:
            dx,dy = gm["m"].astype("f4")
            warped = np.stack([cv2.remap(a,xx+dx,yy+dy,cv2.INTER_LINEAR) for a in old])
            motion = abs(err-warped).mean(3)
            screen = abs(err-old).mean(3)
            for k,mask in regions.items():
                row["time"][k] = summed(motion,np.flatnonzero(mask&gm["valid"]))
                if k in ("wall","rock","pole","rail","trail","crown","sideBand","leadBand"):
                    row["screen"][k] = summed(screen,np.flatnonzero(mask&prior[k]))
        old,prior = err,regions
        stats = [np.load(check(p/f"{t:03}.npy",entries[p]["frames"][t]["stats"])) for p in entries]
        for k in ("wall","crown","trail","rail","rock","pole"):
            if k in regions:
                sub = regions[k][4::8,4::8]
                row["used"][k] = [int(sub.sum()),*[float((a[sub]>0).sum()) for s in stats for a in (s[0],s[1],s[-2],s[-1])]]
        for p,r in records.items():
            a = np.load(check(p/f"{t:03}.npy",r["frames"][t]),mmap_mode="r")
            tag = r["mode"]+str(r["actor"])
            for k in ["wall","rock","pole","rail","trail","crown","sideBand","leadBand","sideOuter",
                      "leadOuter","leadReveal","sideReveal"]:
                if k in ix:
                    total = summed(a,ix[k])
                    row["probe"][tag+"_"+k] = [total[0],*[v/3 for v in total[1:]]]
        for j,(p,name) in enumerate(variants.items()):
            for key in entries[p]["frames"][t]["png"]:
                if key==name:
                    continue
                a = np.abs(load_frame(p,key,t,entries[p]).astype("i2")-imgs[j]).mean(2)
                for k,w in ix.items():
                    if k not in ("all","road","paint"):
                        row["probe"][key+"_"+k] = summed(a[None],w)
        rows.append(row)
    summary = {k:summarize(rows,k) for k in ("score","time","screen","probe","used")}
    summary["edge"] = {k:np.sum([r["edge"][k] for r in rows],0).tolist() for k in rows[0]["edge"]}
    for name,line in summary["score"].items():
        print(name,line[0],np.round(line[1:],3))
    write(out/"scores.json",dict(source=digest(Path(__file__)),versions=list(variants.values()),
        audits={str(p):digest(p/"audit.json") for p in entries},branches=next(iter(records.values()),{}).get("keys"),
        traces={str(p):digest(p/"trace.json") for p in traces},summary=summary,rows=rows))


if __name__=="__main__":
    assess(*map(Path,sys.argv[1:]))
