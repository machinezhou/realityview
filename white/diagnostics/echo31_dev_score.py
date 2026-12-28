"""Evaluate sealed development replays. Target RGB and labels stay in this process."""
from pathlib import Path
import sys

import cv2
import numpy as np

from collect24 import digest, read, write
from diagnostics.echo31_score import check
from diagnostics.trail30_score import load_frame, summarize
from rebuild.codec import decode_rgb


def stats(values,area):
    return [int(area.sum()),*[float(a[area].sum(dtype="f8")) for a in values]]


def measure(path):
    receipt = read(path/"audit.json")
    spec = receipt["spec"]
    assert spec["split"]=="dev"
    src,dst = Path(spec["src"]),Path(spec["dst"])
    labels = read(check(dst/"supervision.json",spec["labels"]))
    yy,xx = np.indices((720,1280),dtype="f4")
    rows = []
    for t in range(100):
        f = receipt["frames"][t]
        assert f["ns"]==spec["times"][t][1]
        gt = decode_rgb((src/f"{t:03}_gt.png").read_bytes(),(720,1280,3),labels[t]["gt"])
        with np.load(check(dst/f"{t:03}.npz",labels[t]["mask"])) as data:
            ids,sem = data["target"],data["semantic"]
        with np.load(check(path/f"{t:03}.npz",f["geom"])) as data:
            valid = data["valid"]
            dx,dy = data["motion"].astype("f4")
        err = [load_frame(path,k,t,receipt).astype("f4")-gt for k in ("contact","volume")]
        absolute = [cv2.transform(abs(a),np.full((1,3),1/3,"f4")) for a in err]
        if t:
            motion = [cv2.transform(abs(a-cv2.remap(b,xx+dx,yy+dy,cv2.INTER_LINEAR)),
                                   np.full((1,3),1/3,"f4")) for a,b in zip(err,last,strict=True)]
        areas = dict(all=np.ones_like(ids,bool),others=ids>1,ego=ids==1,
                     near=(ids==0)&(cv2.dilate((ids>1).astype("u1"),np.ones((49,49),"u1"))>0),
                     road=sem==1,wall=sem==4,rail=sem==28,paint=sem==24)
        row = dict(t=t,score={},time={})
        for key,area in areas.items():
            if area.any():
                row["score"][key] = stats(absolute,area)
                if t:
                    row["time"][key] = stats(motion,area&valid)
        rows.append(row)
        last = err
    summary = {k:summarize(rows,k) for k in ("score","time")}
    return dict(name=spec["name"],kind=spec["kind"],map=spec["map"],audit=digest(path/"audit.json"),
                source=receipt["source"]["white/volume_visibility.py"],summary=summary,rows=rows)


def run(out,*paths):
    cv2.setNumThreads(1)
    items = []
    for path in paths:
        assert read(path/"execution.json")["exit_code"]==0
        item = measure(path)
        items.append(item)
        print(item["name"],*[np.round(item["summary"][k]["all"][1:],3) for k in ("score","time")])
    assert len({r["name"] for r in items})==len(items)
    write(out/"scores.json",dict(source=digest(Path(__file__)),clips=items))


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
