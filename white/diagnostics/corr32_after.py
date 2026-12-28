"""Track the last observed occluder of a road point and the decay after a brief perturbation."""
from collections import deque
from pathlib import Path
import sys

import cv2
import numpy as np

from collect24 import digest,read,write
from diagnostics.echo31_score import check
from diagnostics.trail30_score import backproject,load_frame
from rebuild.codec import decode_rgb


def measure(out,final,pulse):
    cv2.setNumThreads(1)
    geom,old = Path("runs/trail30a"),Path("runs/echo31final")
    g,a,b,r = [read(p/"audit.json") for p in (geom,old,final,pulse)]
    assert r["base"]==digest(final/"audit.json")
    assert all(read(p/"execution.json")["exit_code"]==0 for p in (geom,old,final,pulse))
    assert all(g[k]==a[k]==b[k]==r[k] for k in ("spec","sources","weights"))
    spec = r["spec"]
    src,dst = Path(spec["src"]),Path(spec["dst"])
    labels = read(check(dst/"supervision.json",spec["labels"]))
    cam = np.array(read(src/"rig.json")["sensors"]["target"][0])
    prior = deque(maxlen=5)
    versions = [(old,a,"volume"),(final,b,"verified"),(final,b,"boundary")]
    rows = []
    yy,xx = np.ogrid[:720,:1280]
    for t in range(100):
        frame = read(src/f"{t:03}.json")
        assert [frame["frame"],frame["ns"]]==spec["times"][t]
        assert r["frames"][t]["pulse"]==(t%10==0)
        pose = frame["poses"][0]@cam
        with np.load(check(geom/f"{t:03}.npz",g["frames"][t]["geom"])) as d:
            z,c = d["z"],d["c"]
        gt = decode_rgb((src/f"{t:03}_gt.png").read_bytes(),(720,1280,3),labels[t]["gt"])
        with np.load(check(dst/f"{t:03}.npz",labels[t]["mask"])) as d:
            ids,sem = d["target"],d["semantic"]
        pavement = (ids==0)&((sem==1)|(sem==24))
        y,x = np.where((c==1)&pavement&(xx>150)&(xx<1100))
        history = {}
        for age,(inv,previous,was_road) in enumerate(reversed(prior),1):
            u,v = np.rint(backproject(y,x,z[y,x],inv@pose)).astype(int).T
            ok = (u>=0)&(v>=0)&(u<1280)&(v<720)
            u,v = u.clip(0,1279),v.clip(0,719)
            for i in (2,3):
                hit = ok&(previous[v,u]==i)
                if hit.any():
                    history[i,age] = (y[hit],x[hit])
            keep = ok&was_road[v,u]
            y,x = y[keep],x[keep]
        prior.append((np.linalg.inv(pose),ids,pavement))
        row = dict(t=t,exposed={},pulse={})
        images = [load_frame(p,k,t,meta) for p,meta,k in versions]
        pulse_delta = [cv2.absdiff(load_frame(pulse,k,t,r),im) for im,(_,_,k) in zip(images,versions,strict=True)]
        band = (ids==0)&(cv2.dilate((ids>1).astype("u1"),np.ones((49,49),"u1"))>0)
        for key,mask in dict(near=band,wall=(sem==4)&(xx>=1050),rock=(xx>=364)&(xx<474)&(yy>=166)&(yy<243),
                             pole=(xx>=455)&(xx<550)&(yy>=175)&(yy<225),body=ids>1).items():
            row["pulse"][key] = [int(mask.sum()),*[float(d[mask].sum()/3) for d in pulse_delta]]
        zone = (sem==1)&(xx>=760)&(xx<1050)&(yy>=520)
        light = gt.sum(2)
        dark = zone&(light<.7*np.median(light[zone]))
        row["road"] = {}
        for (i,age),ix in history.items():
            values = [len(ix[0]),*[float(abs(im[ix].astype("i2")-gt[ix]).sum()/3) for im in images],
                      *[float(v[ix].sum()/3) for v in pulse_delta]]
            row["exposed"][f"{i}-{age}"] = values
            for group,mask in (("dark",dark),("lit",zone&~dark),("else",~zone)):
                keep = mask[ix]
                if keep.any():
                    pts = tuple(q[keep] for q in ix)
                    row["road"][f"{i}-{age}-{group}"] = [int(keep.sum()),
                        *[float(abs(im[pts].astype("i2")-gt[pts]).sum()/3) for im in images]]
        rows.append(row)
    def summary(values):
        x = np.sum(values,0)
        return [int(x[0]),*(x[1:]/x[0]).tolist()]
    exposed = {}
    for key in sorted(set().union(*(r["exposed"] for r in rows))):
        vals = [r["exposed"][key] for r in rows if key in r["exposed"]]
        exposed[key] = [len(vals),*summary(vals)]
    after = {k:[summary([row["pulse"][k] for row in rows[lag::10]]) for lag in range(10)]
             for k in rows[0]["pulse"]}
    road = {key:summary([r["road"][key] for r in rows if key in r["road"]])
            for key in sorted(set().union(*(r["road"] for r in rows)))}
    print(road)
    write(out/"result.json",dict(source=digest(Path(__file__)),pulse=digest(pulse/"audit.json"),
          versions=[k for p,m,k in versions],exposed=exposed,after=after,road=road,rows=rows))


if __name__=="__main__":
    measure(*map(Path,sys.argv[1:]))
