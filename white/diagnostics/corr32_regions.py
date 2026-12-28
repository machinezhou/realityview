"""Post-seal dark road, auxiliary false positives and disocclusion coverage."""
from pathlib import Path
import sys

import cv2
import numpy as np

from collect24 import digest,read,write
from diagnostics.echo31_score import check
from diagnostics.trail30 import archive
from diagnostics.trail30_score import load_frame,summarize
from rebuild.codec import decode_rgb


def measure(out,aux,final):
    cv2.setNumThreads(1)
    pairs = [(Path("runs/trail30g"),"contact"),(Path("runs/echo31final"),"volume"),
             (Path("runs/corr32b"),"patch"),(Path("runs/corr32cur"),"nocache"),
             (Path("runs/corr32zero"),"zero"),(final,"verified"),(final,"boundary")]
    base = read(final/"audit.json")
    control = read(aux/"audit.json")
    spec = base["spec"]
    assert spec==control["spec"]
    records = [(p,key,read(p/"audit.json")) for p,key in pairs]
    for p,_,a in records:
        assert read(p/"execution.json")["exit_code"]==0
        assert all(base[k]==a[k] for k in ("spec","weights","config","sources"))
    src,dst = Path(spec["src"]),Path(spec["dst"])
    labels = read(check(dst/"supervision.json",spec["labels"]))
    yy,xx = np.ogrid[:720,:1280]
    rows = []
    for t in range(100):
        gt = decode_rgb((src/f"{t:03}_gt.png").read_bytes(),(720,1280,3),labels[t]["gt"])
        with np.load(check(dst/f"{t:03}.npz",labels[t]["mask"])) as d:
            sem,ids = d["semantic"],d["target"]
        with np.load(check(aux/f"{t:03}.npz",control["frames"][t])) as d:
            predicted = d["decision"]>1
        road = (sem==1)&(xx>=760)&(xx<1050)&(yy>=520)
        y = gt.sum(2)
        dark = road&(y<.7*np.median(y[road]))
        band = (ids==0)&(cv2.dilate((ids>1).astype("u1"),np.ones((49,49),"u1"))>0)
        areas = dict(dark=dark,lit=road&~dark,fp=band&predicted,bg=band&~predicted)
        arrays = [archive(t,0),archive(t,1),*[load_frame(p,k,t,r) for p,k,r in records]]
        scores = {k:[int(m.sum()),*[float(cv2.absdiff(im,gt)[m].sum()/3) for im in arrays]]
                  for k,m in areas.items()}
        cand,age,w,other,extra,_,_ = np.load(check(final/f"{t:03}.npy",base["frames"][t]["stats"]))
        wall = ((xx>=1050)&(sem==4))[4::8,4::8]
        stats = [int(wall.sum()),*[int(a[wall].sum()) for a in (cand,age>0,other,extra)],
                 int(other.sum()),int(extra.sum())]
        rows.append(dict(t=t,score=scores,stats=stats))
    summary = summarize(rows,"score")
    print(summary)
    write(out/"regions.json",dict(source=digest(Path(__file__)),aux=digest(aux/"audit.json"),
          versions=["raw","base",*[key for p,key in pairs]],roots=[digest(p/"audit.json") for p,k in pairs],
          summary=summary,rows=rows))


if __name__=="__main__":
    measure(*map(Path,sys.argv[1:]))
