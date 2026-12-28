"""Post-hoc four-camera coverage at true-depth ray centres, independent of learned offsets."""
from pathlib import Path
import sys

import numpy as np

from collect24 import digest, guard, read, write
from expand.reader import MixedReader


def evidence(x, y, z, ids, rig, source):
    """Use capture matrices in CARLA coordinates. Report only white-geometry evidence."""
    pose,settings = rig["sensors"]["target"]
    pose = np.asarray(pose)
    f = 640/np.tan(np.deg2rad(float(settings["fov"])/2))
    uv = np.column_stack([np.ones_like(x),(x+.5-640)/f,(360-y-.5)/f])
    p = (uv*z[:,None])@pose[:3,:3].T+pose[:3,3]
    seen,blocked,side,match = np.zeros((4,len(x)),dtype=int)
    for (name,*_),buffer in zip(rig["rig"],source,strict=True):
        view = np.asarray(rig["sensors"][name+"forward"][0])
        local = (p-view[:3,3])@view[:3,:3]
        dist = np.linalg.norm(local,axis=1)
        tol = np.maximum(.15,.03*dist)
        xy = local[:,1:]*[1,-1]
        r = np.linalg.norm(xy,axis=1)
        a = np.arctan2(r,local[:,0])
        pixels = 319.5+xy*(640/np.pi*a/np.maximum(r,1e-12))[:,None]
        u,v = np.rint(pixels).astype(int).T
        valid = (local[:,0]>0)&(u>=0)&(v>=0)&(u<640)&(v<640)
        depth,owner = buffer[v.clip(0,639),u.clip(0,639)].T
        veto = valid&(depth>0)&(owner!=ids)&(depth+tol<dist)
        seen += valid
        blocked += veto
        side += veto&(owner==3)
        match += valid&(depth>0)&(owner==ids)&(np.abs(depth-dist)<=tol)
    return dict(confirmed=match>0,all_blocked=(seen>0)&(blocked==seen),
                all_side=(seen>0)&(side==seen),offscreen=seen==0)


def run(out, catalog, source, replay):
    guard(100_000_000)
    meta = read(source/"sources.json")
    results = read(replay/"result.json")
    assert digest(catalog)==meta["catalog"] and results["views"]==digest(source/"sources.json")
    assert meta["lut"]==digest(Path("white/capture.py"))
    spec = next(s for s in read(catalog) if s["name"]==meta["clip"])
    dst = Path(spec["dst"])
    rig = Path(spec["src"])/"rig.json"
    assert digest(rig)==meta["rig"] and digest(dst/"supervision.json")==results["labels"]
    labels = read(dst/"supervision.json")
    rig = read(rig)
    assert len(meta["frames"])==len(labels)==len(results["frames"])==100
    rows = []
    with MixedReader(catalog) as reader:
        for t,obs in enumerate(labels):
            file = source/f"{t:03}.npy"
            mask = dst/f"{t:03}.npz"
            assert digest(file)==meta["frames"][t]["sha"] and digest(mask)==obs["mask"]
            _,z,_,cat,ids,*_ = reader.read(spec["name"],t)
            with np.load(mask) as m:
                wall = (cat==8)&(m["semantic"]==4)
                on_car = (m["target"]==ids)
            y,x = np.mgrid[4:720:8,4:1280:8]
            y,x = y.flatten(),x.flatten()
            select = (z[y,x]>0)&((wall[y,x]&(x>=900))|(on_car[y,x]&np.isin(ids[y,x],[2,3])))
            y,x = y[select],x[select]
            owners = ids[y,x]
            result = evidence(x,y,z[y,x],owners,rig,np.load(file))
            masks = dict(wall=wall[y,x]&(x>=1050),adjacent=wall[y,x]&(x<1050),
                         front=owners==2,side=owners==3)
            counts = {key:dict(total=int(m.sum()),**{k:int(r[m].sum()) for k,r in result.items()})
                      for key,m in masks.items()}
            assert counts["wall"]["total"]==results["frames"][t]["paths"][0]["coarse"]
            rows.append(counts)
    totals = {key:{k:sum(row[key][k] for row in rows) for k in counts[key]} for key in counts}
    write(out/"coverage.json",dict(totals=totals,frames=rows,replay=digest(replay/"result.json"),
                                    script=digest(Path(__file__))))
    print(totals)


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
