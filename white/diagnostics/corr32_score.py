"""Evaluate sealed contact, volume and current replays. Never load targets in the predictor."""
from pathlib import Path
import sys

import cv2
import numpy as np

from collect24 import digest, read, write
from diagnostics.detail27 import detail
from diagnostics.echo31_score import boxes,check
from diagnostics.trail30 import CLIP
from diagnostics.trail30_appearance import blue
from diagnostics.trail30_score import load_frame, summarize
from rebuild.codec import decode_rgb


def l1(im):
    return cv2.transform(cv2.absdiff(im,(0,0,0,0)),np.full((1,3),1/3,"f4"))


def means(arrays,indices):
    flat = [a.ravel() for a in arrays]
    return {k:[len(x),*[float(a[x].sum(dtype="f8")) for a in flat]] for k,x in indices.items() if len(x)}


def baseline(spec):
    if spec["name"]==CLIP:
        return Path("runs/trail30g"),Path("runs/echo31final"),Path("runs/trail30a")
    assert spec["split"]=="dev"
    p = Path("runs/echo31dev_"+spec["name"])
    return p,p,p


def assess(paths):
    spec = read(paths[0]/"audit.json")["spec"]
    fixed = spec["name"]==CLIP
    a,b,geom = baseline(spec)
    names = ["contact","volume"]
    all_paths = [a,b]
    for path in paths:
        receipt = read(path/"audit.json")
        variants = receipt["variants"] if "variants" in receipt else [receipt["variant"]]
        all_paths.extend([path]*len(variants))
        names.extend(variants)
    receipts = [read(p/"audit.json") for p in all_paths]
    for p,r in zip(all_paths,receipts,strict=True):
        assert read(p/"execution.json")["exit_code"]==0
        assert all(r[k]==receipts[0][k] for k in ("spec","sources","weights","seed","config"))
    assert len(set(names))==len(names)
    original = read(geom/"audit.json")
    assert spec==original["spec"]
    src,dst = Path(spec["src"]),Path(spec["dst"])
    labels = read(check(dst/"supervision.json",spec["labels"]))
    cam = np.array(read(src/"rig.json")["sensors"]["target"][0])
    yy,xx = np.indices((720,1280),dtype="f4")
    rows = []
    last = None
    for t in range(100):
        assert all(r["frames"][t]["ns"]==spec["times"][t][1] for r in receipts)
        gt = decode_rgb((src/f"{t:03}_gt.png").read_bytes(),(720,1280,3),labels[t]["gt"])
        with np.load(check(dst/f"{t:03}.npz",labels[t]["mask"])) as d:
            ids,sem = d["target"],d["semantic"]
        with np.load(check(geom/f"{t:03}.npz",original["frames"][t]["geom"])) as d:
            valid = d["valid"]
            dx,dy = d["m" if fixed else "motion"].astype("f4")
            if fixed:
                g = {k:d[k] for k in ("c","z","k")}
        if fixed:
            frame = read(src/f"{t:03}.json")
            assert [frame["frame"],frame["ns"]]==spec["times"][t]
            regions = boxes(ids,sem,g,frame,last,cam,True)
            last = (frame,ids)
        else:
            regions = dict(all=np.ones_like(ids,bool),ego=ids==1,road=sem==1,wall=sem==4,paint=sem==24)
        regions.update(others=ids>1,building=sem==3,
            near=(ids==0)&(cv2.dilate((ids>1).astype("u1"),np.ones((49,49),"u1"))>0))
        if "rail" not in regions:
            regions["rail"] = sem==28
        idx = {k:np.flatnonzero(v) for k,v in regions.items() if v.any()}
        imgs = [load_frame(p,name,t,r) for p,name,r in zip(all_paths,names,receipts,strict=True)]
        err = [im.astype("f4")-gt for im in imgs]
        entry = dict(t=t,score=means(map(l1,err),idx),time={},screen={},edge={},colour={},probe={})
        if fixed:
            for i in (1,2,3):
                entry["edge"][str(i)] = detail([gt,*imgs],(ids==i)&(g["k"]==i))
            entry["colour"] = means([abs(blue(e)) for e in err],{k:idx[k] for k in ("rock","pole","leadBand")})
            probe_idx = {k:v for k,v in idx.items() if k in ("wall","crown","trail","rock","pole","rail",
                                                               "leadReveal","sideReveal","leadBand","sideBand")}
            for j,(p,name,r) in enumerate(zip(all_paths,names,receipts,strict=True)):
                for key in r["frames"][t]["png"]:
                    if key==name or not key.endswith(name):
                        continue
                    delta = l1(cv2.absdiff(load_frame(p,key,t,r),imgs[j]).astype("f4"))
                    entry["probe"].update({key+"_"+k:v for k,v in means([delta],probe_idx).items()})
        if t:
            u,v = xx+dx,yy+dy
            differences = [l1(e-cv2.remap(o,u,v,cv2.INTER_LINEAR)) for e,o in zip(err,old,strict=True)]
            entry["time"] = means(differences,{k:np.flatnonzero(m&valid) for k,m in regions.items()})
            if fixed:
                screen = {k:np.flatnonzero(regions[k]&prior[k]) for k in ("pole","rock","wall","crown","leadBand","sideBand")}
                entry["screen"] = means([l1(e-o) for e,o in zip(err,old,strict=True)],screen)
        old,prior = err,regions
        rows.append(entry)
    summary = {k:summarize(rows,k) for k in ("score","time","screen","colour","probe")}
    summary["edge"] = {k:np.sum([r["edge"][k] for r in rows],0).tolist() for k in rows[0]["edge"]}
    print(spec["name"],names,flush=True)
    for k in ("all","near","others","building","leadBand","sideBand","leadReveal","wall","crown","rock","trail"):
        if k in summary["score"]:
            print(k,*[np.round(summary[f][k][1:],3) for f in ("score","time")])
    return dict(name=spec["name"],versions=names,paths=[str(p) for p in all_paths],
                audits=[digest(p/"audit.json") for p in all_paths],summary=summary,rows=rows)


if __name__=="__main__":
    cv2.setNumThreads(1)
    out,*items = sys.argv[1:]
    grouped = {}
    for item in items:
        path = Path(item)
        grouped.setdefault(read(path/"audit.json")["spec"]["name"],[]).append(path)
    write(Path(out)/"scores.json",dict(source=digest(Path(__file__)),clips=[assess(paths) for paths in grouped.values()]))
